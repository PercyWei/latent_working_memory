"""B3：固定局部检索或证据窗，修复全局槽并探测冻结解码器的首步响应。"""

from dataclasses import dataclass
from hashlib import sha256
from itertools import batched
import json
from statistics import fmean
import subprocess
from time import perf_counter

import torch
import torch.nn.functional as F
from benchmarks.io import run_lock, write_json, write_jsonl
from benchmarks.scoring import score_locomo

from ..backends import load_backend
from ..probe import eos_margin
from ..soft_inputs import SoftHistory
from . import ROOT, _intervention as common, decode_batch_size, require_single_gpu
from ._length_windows import nested_document, nested_layout, select_questions
from .aligned import write_windows
from .analyze import holm, paired
from .data import Question, documents
from .memory import _tokenizer, encode_queries, fine_queries
from .replay import _batch_read
from .retrieval import slot_ranks
from .run import model_paths

REPAIRS = ("G_mean_shift", "G_pc4_denoise", "G_block_affine_oracle", "G_ridge_to_L")
FEEDS = ("G_raw", *REPAIRS, "G_rand_ctrl", "L_raw")


def fit_ref_stats(local_docs: list[torch.Tensor]):
    """每个槽等权。返回训练文档的 L 均值向量及去均值后的标量 RMS。"""
    n = sum(map(len, local_docs))
    if not n:
        raise ValueError("empty out-of-sample reference")
    mu = sum(x.float().sum(0) for x in local_docs) / n
    energy = sum((x.float() - mu).square().sum() for x in local_docs)
    return mu, (energy / (n * mu.numel())).sqrt()


def apply_mean_shift(x, mu_ref):
    x = x.float()
    return x - x.mean(0) + mu_ref


def apply_pc_denoise(x, mu_ref, rms_ref):
    """在整篇 G 上拟合主轴，不接触同篇 L。零残差时只保留参考均值。"""
    x = x.float()
    centered = x - x.mean(0)
    u, s, vh = torch.linalg.svd(centered, full_matrices=False)
    # 数值秩不超过 4 时，不将舍入误差放大为有效信号。
    if len(s) <= 4 or s[4] <= s[0] * max(centered.shape) * torch.finfo(s.dtype).eps:
        return mu_ref.expand_as(centered)
    residual = (u[:, 4:] * s[4:]) @ vh[4:]
    residual -= residual.mean(0)
    rms = residual.square().mean().sqrt()
    return residual * (rms_ref / rms.clamp_min(1e-12)) + mu_ref


def apply_block_affine(x, local):
    """单块共用一个正比例系数，保留每个槽在块中心坐标系下的方向。"""
    mu, rms = fit_ref_stats([local])
    x = x.float()
    centered = x - x.mean(0)
    return centered * (rms / centered.square().mean().sqrt().clamp_min(1e-12)) + mu


def apply_random_shift(x, mu_ref, doc_id):
    x = x.float()
    shift = (mu_ref - x.mean(0)).double()
    seed = int.from_bytes(sha256(f"42/{doc_id}".encode()).digest()[:8], "little")
    z = torch.randn(shift.shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    axis = F.normalize(shift, dim=0)
    z = z.to(x.device)
    z -= z.dot(axis) * axis
    return x + (F.normalize(z, dim=0) * shift.norm()).float()


def fit_predict_ridge(pairs: list[tuple[torch.Tensor, torch.Tensor]], device=None):
    """按文档序号奇偶交叉拟合，逐篇返回 (序号, 预测)。仅在内存中累积正规方程。"""
    if len(pairs) < 2 or any(x.shape != y.shape for x, y in pairs):
        raise ValueError("two-fold ridge requires at least two aligned documents")
    for fold in (0, 1):
        train = pairs[1 - fold :: 2]
        n = sum(len(x) for x, _ in train)
        mx = sum(x.float().sum(0) for x, _ in train).to(device) / n
        my = sum(y.float().sum(0) for _, y in train).to(device) / n
        gram = mx.new_zeros((mx.numel(), mx.numel()))
        cross = torch.zeros_like(gram)
        for x, y in train:
            a = x.to(device=device, dtype=torch.float32) - mx
            b = y.to(device=device, dtype=torch.float32) - my
            gram.addmm_(a.T, a)
            cross.addmm_(a.T, b)
        gram.diagonal().add_(gram.diagonal().mean().clamp_min(1e-12))
        weight = torch.linalg.solve(gram, cross)
        for i in range(fold, len(pairs), 2):
            x = pairs[i][0].to(device=device, dtype=torch.float32)
            yield i, (x - mx) @ weight + my


@dataclass
class Document:
    key: str
    inputs: str | list[int]
    questions: list[Question]
    spec: dict | None = None


def _samples(tokenizer, split, limit):
    if split == "locomo":
        items = [Document(*item) for item in documents(split)]
        if len(items) != 10 or sum(len(d.questions) for d in items) != 1540:
            raise ValueError("expected the complete LoCoMo cohort")
    else:
        path = ROOT / "controlled_length/manifest.json"
        n = json.loads(path.read_text())["n_questions"]
        selected = select_questions(tokenizer, n, max(2, limit) if limit else None)
        items = [Document(q.qid, ids, [q], spec) for q, ids, spec in selected]
    ids = [q.qid for d in items for q in d.questions][:limit]
    if not ids or len(set(ids)) != len(ids) or len({d.key for d in items}) != len(items):
        raise ValueError("expected distinct documents and questions")
    return items, ids


def _encode(backend, doc, questions):
    if doc.spec is None:
        windows = write_windows(backend, doc.inputs, (1,))
        g, local = windows["G"].blocks, windows["w1"].blocks
        queries = [
            pair
            for batch in batched(questions, 64)
            for pair in encode_queries(backend, [q.query for q in batch], 8)
        ]
        ranks = [r["fine"] for r in slot_ranks(local, queries)] if queries else []
    else:
        tok = _tokenizer(backend)
        tokens, _ = nested_document(doc.inputs, doc.spec, 32768, tok.eos_token_id)
        ids = tok(doc.questions[0].query, add_special_tokens=False).input_ids
        query = F.normalize(fine_queries(backend, [ids])[0].float())
        memories, _, orders = common.encode(backend, tokens, query)
        g, local = memories["G"], memories["L"]
        ranks = [orders["L"]] if questions else []
    if any(a.shape != b.shape for a, b in zip(g, local, strict=True)):
        raise ValueError(f"{doc.key}: pooling boundaries differ")
    pair = torch.cat(g).cpu(), torch.cat(local).cpu()
    return pair, list(map(len, g)), ranks


def _feeds(pair, sizes, stats, ridge, key):
    g, local = (x.to(ridge.device) for x in pair)
    mu, rms = (v.to(ridge.device) for v in stats)
    blocks = zip(g.split(sizes), local.split(sizes), strict=True)
    values = {
        "G_raw": g,
        "G_mean_shift": apply_mean_shift(g, mu),
        "G_pc4_denoise": apply_pc_denoise(g, mu, rms),
        "G_block_affine_oracle": torch.cat([apply_block_affine(a, b) for a, b in blocks]),
        "G_ridge_to_L": ridge,
        "G_rand_ctrl": apply_random_shift(g, mu, key),
        "L_raw": local,
    }
    result = {k: v.bfloat16() for k, v in values.items()}
    if not torch.stack([torch.isfinite(v).all() for v in result.values()]).all():
        raise ValueError(f"{key}: nonfinite decoder inputs")
    return {k: v.split(sizes) for k, v in result.items()}


def _probe(backend, sink, inputs):
    """各条件单独前向，包含完整前缀。排除输入嵌入，逐层与 L 的末位置对齐。"""
    decoder = backend.decoder
    no_id = backend.tokenizer.encode("No", add_special_tokens=False)[0]
    result = {}
    for name in ("L_raw", *FEEDS[:-1]):
        out = decoder.base_model(
            inputs_embeds=torch.cat((sink, inputs[name]))[None],
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        h = torch.stack([layer[0, -1] for layer in out.hidden_states[1:]]).float()
        if len(h) != decoder.config.num_hidden_layers:
            raise ValueError("incomplete hidden states")
        if name == "L_raw":
            reference = h
        logits = decoder.get_output_embeddings()(out.last_hidden_state[0, -1])
        logits = logits[: backend.vocab_size].float()
        result[name] = {
            "eos_margin": eos_margin(logits, backend.eos_id),
            "p_no": logits.softmax(0)[no_id].item(),
            "hidden_cos": F.cosine_similarity(h, reference).tolist(),
        }
    return result


def _selectors(rank, spec):
    selected = {"L": sorted(rank[:4])}
    if spec is not None:
        selected["O"] = nested_layout(spec, 32768)["evidence_block_indices"]
    return selected


def _decode(backend, doc, questions, sizes, ranks, feeds, plan):
    locomo = plan["split"] == "locomo"
    budget = plan["generation_budget"]
    rows, probes, requests = [], {}, []
    for q, rank in zip(questions, ranks, strict=True):
        row = {
            "id": q.qid,
            "doc": doc.key,
            "query": q.query,
            "category": q.category,
            "prompt": q.prompt,
            "reference": q.reference,
            "spec": doc.spec,
            "rank_L": rank,
            "block_slots": sizes,
            "selections": {},
        }
        for source, chosen in _selectors(rank, doc.spec).items():
            selected = {k: torch.cat([v[i] for i in chosen]) for k, v in feeds.items()}
            history = SoftHistory(selected["L_raw"], {}, [], {})
            prefix, suffix, _ = backend.prepare(history, q.prompt, budget)
            sink = prefix[: -len(history.slots)]
            outputs = {}
            row["selections"][source] = {"generation": outputs}
            inputs = {k: torch.cat((v, suffix)) for k, v in selected.items()}
            for k in inputs:
                requests.append((q, outputs, k, inputs[k], chosen, len(selected[k])))
            if q.qid in plan["probe_ids"]:
                probes.setdefault(q.qid, {})[source] = _probe(backend, sink, inputs)
        rows.append(row)
    _batch_read(backend, sink, requests, budget, locomo, plan["sparse_batch_size"])
    return {"rows": rows, "probe": probes}


def summarize(rows, plan):
    locomo = plan["split"] == "locomo"
    ids = [r["id"] for r in rows]
    if not ids or ids != plan["question_ids"] or len(set(ids)) != len(rows):
        raise ValueError("questions differ from plan")
    if not locomo:
        manifest = json.loads((ROOT / "controlled_length/manifest.json").read_text())
        if [r["spec"] for r in rows] != manifest["questions"][: len(rows)]:
            raise ValueError("controlled-length document specifications changed")
    for row in rows:
        sizes, rank = row["block_slots"], row["rank_L"]
        if (
            len(sizes) < 4
            or sorted(rank) != list(range(len(sizes)))
            or sizes[:-1] != [32] * (len(sizes) - 1)
            or not 1 <= sizes[-1] <= 32
            or (row["spec"] is None) != locomo
            or (not locomo and (sizes != [32] * 128 or row["spec"]["id"] != row["id"]))
        ):
            raise ValueError(f"{row['id']}: invalid block layout or local ranking")
        choices = _selectors(rank, row["spec"])
        if choices.keys() != row["selections"].keys():
            raise ValueError("unexpected selectors")
        for source, blocks in choices.items():
            outputs = row["selections"][source]["generation"]
            if set(outputs) != set(FEEDS):
                raise ValueError("incomplete repair conditions")
            for name, out in outputs.items():
                if (
                    out["blocks"] != blocks
                    or out["slots"] != sum(sizes[i] for i in blocks)
                    or not isinstance(out["prediction"], str)
                ):
                    raise ValueError(f"{row['id']}/{name}: selection/readout mismatch")
                if locomo and out["f1"] != score_locomo(
                    out["prediction"], row["reference"], int(row["category"])
                ):
                    raise ValueError("incorrect official LoCoMo F1")
    metric = "f1" if locomo else "token_f1"
    return {
        "n": len(rows),
        "metric": metric,
        "scores": {
            s: {k: fmean(r["selections"][s]["generation"][k][metric] for r in rows) for k in FEEDS}
            for s in rows[0]["selections"]
        },
    }


@torch.inference_mode()
def _run_pending(backend, docs, questions, paths, pending, plan, start):
    # 全部 G、L 在主存保留 BF16。每次只把一篇正文或一组正规方程送上 GPU。
    ids = plan["question_ids"]
    locomo = plan["split"] == "locomo"
    pairs, layouts = [], []
    for i, doc in enumerate(docs):
        pair, sizes, ranks = _encode(backend, doc, questions[i] if i in pending else [])
        pairs.append(pair)
        layouts.append((sizes, ranks))
        if (i + 1) % 10 == 0 or i + 1 == len(docs):
            print(f"write {i + 1}/{len(docs)} | {perf_counter() - start:.1f}s", flush=True)
    references = {}
    count = len(ids) - sum(len(questions[i]) for i in pending)
    for i, ridge in fit_predict_ridge(pairs, backend.decoder.device):
        if i not in pending:
            continue
        fold = i if locomo else i % 2
        if fold not in references:
            train = [y for j, (_, y) in enumerate(pairs) if (j if locomo else j % 2) != fold]
            references[fold] = fit_ref_stats(train)
        sizes, ranks = layouts[i]
        feeds = _feeds(pairs[i], sizes, references[fold], ridge, docs[i].key)
        result = _decode(backend, docs[i], questions[i], sizes, ranks, feeds, plan)
        write_json(paths[i], result)
        count += len(questions[i])
        print(
            f"read {count}/{len(ids)} {docs[i].key} | {perf_counter() - start:.1f}s",
            flush=True,
        )
        if count == len(ids):
            break


def run(args):
    start = perf_counter()
    visible = require_single_gpu()
    method, split = args.method, args.split
    batch_size = decode_batch_size(method, args.sparse_batch_size)
    base, checkpoint, _ = model_paths(method, 8)
    directory = ROOT / "mech_repair" / f"{split}-{method}"
    parts = directory / "docs"
    parts.mkdir(parents=True, exist_ok=True)
    with run_lock(directory):
        print(f"{split}-{method} | loading {checkpoint}", flush=True)
        backend = load_backend(method, base, checkpoint)
        docs, ids = _samples(_tokenizer(backend), split, args.limit)
        locomo = split == "locomo"
        plan = {
            "split": split,
            "method": method,
            "checkpoint": str(checkpoint),
            "base": str(base) if method == "sdcc" else None,
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "device": torch.cuda.get_device_name(),
            "cuda_visible_devices": visible,
            "torch": torch.__version__,
            "dtype": "bfloat16",
            "attention": "flash_attention_2",
            "factor": 8,
            "block_tokens": 256,
            "k": 4,
            "seed": 42,
            "generation_budget": 50 if locomo else 128,
            "sparse_batch_size": batch_size,
            "ref_fit": "leave_one_document_out" if locomo else "opposite_parity",
            "ridge_fit": "opposite_parity",
            "alpha": "mean_diag_centered_XtX",
            "document_ids": [d.key for d in docs],
            "documents_sha256": sha256(
                json.dumps([d.inputs if locomo else d.spec for d in docs], sort_keys=True).encode()
            ).hexdigest(),
            "question_ids": ids,
            "probe_ids": [] if args.skip_probe else ids[:100],
            "decoder_layers": backend.decoder.config.num_hidden_layers,
            "feeds": list(FEEDS),
        }
        path = directory / "plan.json"
        if path.exists() and json.loads(path.read_text()) != plan:
            raise ValueError(f"run plan changed in {directory}")
        write_json(path, plan)
        questions = [[q for q in d.questions if q.qid in ids] for d in docs]
        paths = [parts / f"{d.key}.json" for d in docs]
        pending = {i for i, qs in enumerate(questions) if qs and not paths[i].exists()}
        print(f"{len(ids)} questions | {len(pending)} pending documents | {directory}", flush=True)
        if pending:
            _run_pending(backend, docs, questions, paths, pending, plan, start)
        rows, probes = [], {}
        for doc, qs, path in zip(docs, questions, paths, strict=True):
            if not qs:
                continue
            part = json.loads(path.read_text())
            for q, r in zip(qs, part["rows"], strict=True):
                if (r["doc"], r["id"], r["query"], r["prompt"], r["category"], r["reference"]) != (
                    doc.key,
                    q.qid,
                    q.query,
                    q.prompt,
                    q.category,
                    q.reference,
                ):
                    raise ValueError(f"{q.qid}: cached question changed")
                rows.append(r)
            probes.update(part["probe"])
        if list(probes) != plan["probe_ids"]:
            raise ValueError("probe question IDs differ from plan")
        for qid, sources in probes.items():
            if sources.keys() != ({"L"} if locomo else {"L", "O"}):
                raise ValueError(f"{qid}: incomplete probe selectors")
            for stats in sources.values():
                if stats.keys() != set(FEEDS) or any(
                    len(v["hidden_cos"]) != plan["decoder_layers"] or not 0 <= v["p_no"] <= 1
                    for v in stats.values()
                ):
                    raise ValueError(f"{qid}: incomplete decoder probe")
        summary = summarize(rows, plan)
        if probes:
            write_json(directory / "probe.json", probes)
        write_jsonl(directory / "details.jsonl", rows)
        write_json(directory / "summary.json", summary)
        print(f"{len(rows)} questions | {len(probes)} probed | {perf_counter() - start:.1f}s")


def compare(split, judge_labels=None):
    start = perf_counter()
    tests, results = [], {}
    cohort = None
    for method in ("sdcc", "lclm"):
        directory = ROOT / "mech_repair" / f"{split}-{method}"
        plan = json.loads((directory / "plan.json").read_text())
        details = (directory / "details.jsonl").read_bytes()
        rows = [json.loads(line) for line in details.splitlines()]
        if (plan["method"], plan["split"], plan["factor"], plan["block_tokens"], plan["k"]) != (
            method,
            split,
            8,
            256,
            4,
        ):
            raise ValueError(f"unexpected plan in {directory}")
        summary = summarize(rows, plan)
        if summary != json.loads((directory / "summary.json").read_text()):
            raise ValueError(f"{method}: cannot reproduce summary")
        inputs = [
            {k: r[k] for k in ("id", "doc", "category", "query", "prompt", "reference", "spec")}
            for r in rows
        ]
        key = (plan["document_ids"], plan["documents_sha256"], inputs)
        if cohort is not None and key != cohort:
            raise ValueError("different questions or document layouts")
        cohort = key
        labels = None
        if judge_labels is not None:
            labels = common.read_judge_labels(judge_labels / f"{method}.json", details, rows)
        results[method] = {}
        for source in summary["scores"]:
            scores = {
                k: [
                    labels[r["id"]][f"selections/{source}/generation/{k}"]
                    if labels is not None
                    else r["selections"][source]["generation"][k][summary["metric"]]
                    for r in rows
                ]
                for k in FEEDS
            }
            means = {k: fmean(v) for k, v in scores.items()}
            gap = means["L_raw"] - means["G_raw"]
            results[method][source] = {
                "scores": means,
                "recovery_fraction": {
                    k: (value - means["G_raw"]) / gap if gap else None for k, value in means.items()
                },
            }
            for k in REPAIRS:
                for control in ("G_raw", "G_rand_ctrl"):
                    delta = [a - b for a, b in zip(scores[k], scores[control], strict=True)]
                    tests.append(
                        {
                            "method": method,
                            "selector": source,
                            "contrast": f"{k}-{control}",
                            **paired([r["doc"] for r in rows], delta),
                        }
                    )
    holm(tests)
    report = {
        "n": len(rows),
        "metric": "gpt-6-luna_accuracy" if labels else summary["metric"],
        "results": results,
        "tests": tests,
    }
    path = ROOT / "report/mech_repair_paired.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with run_lock(path.parent):
        by_split = json.loads(path.read_text()) if path.exists() else {}
        by_split[split] = report
        write_json(path, by_split)
    print(
        f"{split} | {len(rows)} pairs | {len(tests)} tests | {path} | {perf_counter() - start:.1f}s"
    )
    return report


def main():
    parser = common.parser_for(__doc__)
    parser.add_argument("--split", choices=("locomo", "lme32k"), default="locomo")
    parser.add_argument("--skip-probe", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.judge_labels is not None and (args.method != "compare" or args.split != "lme32k"):
        parser.error("use --judge-labels only with compare --split lme32k")
    if args.method == "compare":
        compare(args.split, args.judge_labels)
    else:
        run(args)


if __name__ == "__main__":
    main()
