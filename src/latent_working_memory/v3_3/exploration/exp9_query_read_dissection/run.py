"""在 LongMemEval、MuSiQue-Ext 或 SQuAD-Ext 上缓存历史、拟合跨折基、快筛读取干预并贪心解码。"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean
from time import perf_counter

import torch
import torch.nn.functional as F

from benchmarks.documents import mean_score
from benchmarks.io import run_lock, write_json, write_jsonl
from benchmarks.musique.data import SYSTEM_PROMPT as MUSIQUE_SYSTEM_PROMPT
from benchmarks.qa_extension import normalized
from benchmarks.vendor.musique import score_answer

from .. import add_longmemeval_pool_args, checkpoint_name, model_name
from ..backends import load_backend
from ..exp1p_behavior_eval.benchmarks import get_benchmark
from ..exp4_causal_intervention.run import _open_conditions
from ..probe import _lm, prefill
from ..results import generation_metrics
from ..runtime import backend_info
from . import EXPERIMENT_ARTIFACT_ROOT
from .cache import (
    assign_stratified_folds,
    cache_fixed_histories,
    cache_sdcc_histories,
    cache_tag,
    extract_d0_prefix,
    fit_oos_basis,
    load_cached_history,
    log_progress,
    prefill_with_positions,
    prepare_prefixes,
    select_stratified_ids,
)
from .read_engine import (
    ReadSpec,
    build_presets,
    greedy_decode_with_spec,
    prepare_rotary_prefix,
    score_teacher_forced,
)


_METRICS = ("gold_nll_mean", "refusal_nll_mean", "first_eos_logprob", "delta_eos")
_BOOTSTRAP_SAMPLES = 2000


def _conditions(args, depth):
    presets = build_presets(depth)
    names = args.conditions
    if names is None:
        names = ["B"]
        if args.stage == "screen":
            names = [name for name, spec in presets.items()
                     if not spec.use_cross_basis or args.cross_basis is not None]
    specs = {name: presets[name] for name in names}
    if args.cross_basis is None and any(s.use_cross_basis for s in specs.values()):
        raise ValueError("cross-domain conditions require --cross-basis")
    if args.soft_logit_bias is not None:
        layer_range = args.soft_logit_bias_layers or f"0-{min(6, depth - 1)}"
        start, _, stop = layer_range.partition("-")
        left, right = int(start), int(stop or start)
        if not 0 <= left <= right < depth:
            raise ValueError(f"invalid bias layer range for {depth} layers: {layer_range}")
        name = f"bias-L{left}-{right}_{args.soft_logit_bias:g}"
        specs[name] = ReadSpec(name, soft_logit_bias_layers=frozenset(range(left, right + 1)),
                               soft_logit_bias=args.soft_logit_bias)
    return specs


def _load_basis(path, ids, folds, device):
    state = torch.load(path, map_location=device, weights_only=True)
    if state["question_ids"] != ids or state["folds"] != folds:
        raise ValueError(f"{path}: OOS questions or fold assignments differ from this selection")
    return state["basis"]


def _load_cross_basis(path, decoder, device):
    """供体与目标题集独立，只校验两折统计量和当前解码器的 KV 维度。"""
    state = torch.load(path, map_location=device, weights_only=True)
    bases = state.get("basis")
    if (not isinstance(bases, dict) or bases.keys() != {0, 1}
            or any(type(fold) is not int for fold in bases)):
        raise ValueError(f"{path}: expected cross basis folds 0 and 1")
    lm = _lm(decoder)
    layers = lm.model.layers
    shape = (len(layers), lm.config.num_key_value_heads, layers[0].self_attn.head_dim)
    shapes = {
        "k_pre_mean_soft": shape, "k_pre_mean_text": shape,
        "v_mean_soft": shape, "v_mean_text": shape, "k_pre_top4_soft": (*shape, 4),
    }
    for fold, basis in bases.items():
        if not isinstance(basis, dict):
            raise ValueError(f"{path}: expected a tensor dictionary for fold {fold}")
        for key, expected in shapes.items():
            value = basis.get(key)
            if not isinstance(value, torch.Tensor) or value.shape != expected:
                raise ValueError(f"{path}: fold {fold} expected {key} with shape {expected}")
    return bases


def _baseline_diff(a, b):
    diffs = [abs(a[key] - b[key]) for key in (*_METRICS, "gold_nll_sum")]
    for layer, vector in a["q_hidden_probe"].items():
        diffs.append((vector - b["q_hidden_probe"][layer]).abs().max().item())
    return max(diffs)


def _ban_first_token_ids(tokenizer, texts: tuple[str, ...]) -> tuple[int, ...]:
    ids = set()
    for text in texts:
        for variant in (text, " " + text):
            tokens = tokenizer.encode(variant, add_special_tokens=False)
            if tokens:
                ids.add(tokens[0])
    return tuple(sorted(ids))


def _read_question(args, backend, tag, item, specs, basis, check_b=False, cross_basis=None):
    """同题同类前缀只预填一次，切换到明文对照前释放 full 的长 KV。"""
    decoder = backend.decoder
    lm = _lm(decoder)
    qid = item.question_id
    device = lm.get_input_embeddings().weight.device
    history, payload = load_cached_history(args.cache_dir, tag, qid, device)
    budget = args.max_new_tokens
    if args.stage == "screen":
        encode = backend.tokenizer.encode
        gold = encode(str(payload["reference"]), add_special_tokens=False) + [backend.eos_id]
        refusal = encode("No information available.", add_special_tokens=False) + [backend.eos_id]
        budget = max(len(gold), len(refusal))
    need_text = any(s.prefix_kind == "text" for s in specs.values())
    full, text, suffix, regions = prepare_prefixes(backend, history, payload, budget, need_text)
    modified = {}
    for name, spec in specs.items():
        if spec.prompt_suffix:
            mod_prefix, mod_suffix, _ = backend.prepare(
                history, payload["question_prompt"] + spec.prompt_suffix, budget,
            )
            if len(mod_prefix) != len(full):
                raise ValueError(f"{qid}: {name} changed the prefix length")
            modified[name] = mod_suffix, {
                **regions, "question_suffix": [(len(full), len(full) + len(mod_suffix))],
            }
            del mod_prefix
    del history
    prefixes = {"full": (full, regions, None), "text": (text, regions, None)}
    if any(s.prefix_kind in ("d0", "d0_pos") for s in specs.values()):
        d0, d0_positions, d0_regions = extract_d0_prefix(full, suffix, regions)
        prefixes["d0"] = (d0, d0_regions, None)
        prefixes["d0_pos"] = (d0, d0_regions, d0_positions)
    check_b = check_b and args.stage == "screen"
    results, diff = {}, None
    for kind, (prefix, prefix_regions, positions) in prefixes.items():
        group = {name: s for name, s in specs.items() if s.prefix_kind == kind}
        if kind == "full" and check_b:
            group.setdefault("B", ReadSpec("B"))
        if not group:
            continue
        options = dict(vocab_size=backend.vocab_size, chunk_size=args.chunk_size)
        if any(s.k_debias_layers for s in group.values()):
            options["rotary_prefix"] = prepare_rotary_prefix(lm, len(prefix), device, prefix.dtype)
        if positions is not None:
            cache = prefill_with_positions(decoder, prefix, positions)
            options.update(prefix_positions=positions, prefix_pos_offset=len(full))
        else:
            cache = prefill(decoder, prefix, chunk_size=args.chunk_size)
        for name, spec in group.items():
            options["fold_basis"] = cross_basis if spec.use_cross_basis else basis
            query, query_regions = modified.get(name, (suffix, prefix_regions))
            if args.stage == "screen":
                inputs = (decoder, cache, query, gold, refusal, backend.eos_id, query_regions, spec)
                result = score_teacher_forced(*inputs, **options)
                if check_b and name == "B":
                    diff = _baseline_diff(result, score_teacher_forced(*inputs, **options))
                    if diff > 1e-4:
                        raise RuntimeError(f"{qid}: B determinism diff {diff:.6g} > 1e-4")
                if name in specs:
                    results[name] = result
                del inputs
            else:
                banned = _ban_first_token_ids(backend.tokenizer, spec.ban_first_tokens)
                result = greedy_decode_with_spec(
                    decoder, cache, query, backend.eos_id, budget, query_regions, spec,
                    ban_first_token_ids=banned, **options,
                )
                answer = backend.tokenizer.decode(result.token_ids, skip_special_tokens=True).strip()
                results[name] = {
                    "question_id": qid, "question_type": payload["question_type"],
                    "cohort": item.cohort, "hypothesis": answer, "reference": item.reference,
                    "session_order": payload["order"], "reader_tokens": len(prefix) + len(query),
                    "token_ids": result.token_ids, "delta_eos": result.delta_eos,
                    **generation_metrics(result.token_ids, result.stop_reason, answer, item.reference),
                }
        del cache
    if args.stage == "screen":
        target = results["T"]["q_hidden_probe"] if "T" in results else {}
        for result in results.values():
            probes = result.pop("q_hidden_probe")
            result["cos_vs_T"] = {
                f"L{layer}": F.cosine_similarity(probes[layer], vector, dim=0).item()
                for layer, vector in target.items()
            }
    return results, diff


def _summarize(rows, seed):
    """对题目做配对重采样。每次先对 NLL 差取均值，再计算恢复比例。"""
    summary = {"n": len(rows), "conditions": {}}
    if not rows:
        return summary
    scores = [r["conditions"] for r in rows]
    nll = {}
    for name in scores[0]:
        values = [q[name] for q in scores]
        nll[name] = torch.tensor([v["gold_nll_mean"] for v in values], dtype=torch.float64)
        summary["conditions"][name] = {
            **{key: fmean(v[key] for v in values) for key in _METRICS},
            "cos_vs_T": {k: fmean(v["cos_vs_T"][k] for v in values) for k in values[0]["cos_vs_T"]},
            "G": None, "G_ci95": None,
        }
    if not {"B", "T"} <= nll.keys():
        return summary

    gap = nll["B"] - nll["T"]
    mean_gap = gap.mean().item()
    summary["B_minus_T"] = mean_gap
    if mean_gap:
        draws = torch.randint(
            len(rows), (_BOOTSTRAP_SAMPLES, len(rows)), generator=torch.Generator().manual_seed(seed),
        )
        sampled_gap = gap[draws].mean(dim=1)
        valid = sampled_gap != 0
        summary["valid_bootstrap_samples"] = valid.sum().item()
        for name, metrics in summary["conditions"].items():
            gain = nll["B"] - nll[name]
            metrics["G"] = gain.mean().item() / mean_gap
            ratios = gain[draws].mean(dim=1)[valid] / sampled_gap[valid]
            if len(ratios):
                metrics["G_ci95"] = torch.quantile(ratios, ratios.new_tensor([0.025, 0.975])).tolist()
    for group in ("s", "d"):
        qb, tqb = f"QB-{group}", f"TQB-{group}"
        if qb in nll and tqb in nll:
            did = ((nll["B"] - nll[qb]) - (nll["T"] - nll[tqb])).mean().item()
            summary[f"DiD_{group}"] = did
            summary[f"DiD_{group}_share"] = did / mean_gap if mean_gap else None
    return summary


def _print_summary(label, summary):
    print(f"\n{label} (n={summary['n']})")
    print(f"{'condition':<18} {'G [95% CI]':>25} {'NLL':>8} {'RefNLL':>8} {'ΔEOS':>8}  cos_vs_T")
    for name, metrics in summary["conditions"].items():
        gain = "-" if metrics["G"] is None else f"{metrics['G']:.3f}"
        if metrics["G_ci95"]:
            lo, hi = metrics["G_ci95"]
            gain += f" [{lo:.3f}, {hi:.3f}]"
        cos = " ".join(f"{k}={v:.4f}" for k, v in metrics["cos_vs_T"].items())
        print(f"{name:<18} {gain:>25} {metrics['gold_nll_mean']:8.4f} "
              f"{metrics['refusal_nll_mean']:8.4f} {metrics['delta_eos']:8.3f}  {cos or '-'}")
    for key in ("DiD_s", "DiD_d"):
        if key in summary:
            share = summary[f"{key}_share"]
            fraction = "-" if share is None else f"{share:.1%}"
            print(f"{key}={summary[key]:.4f}  share={fraction}")


def _screen(args, backend, items, specs, bases, plan, directory, cross_bases=(None, None)):
    started = perf_counter()
    path = directory / "screen_records.jsonl"
    summary_path = directory / "screen_summary.json"
    plan_path = directory / "screen_plan.json"
    if plan_path.exists():
        if not args.resume:
            raise FileExistsError(f"{directory}: screen already exists, use --resume")
        if json.loads(plan_path.read_text(encoding="utf-8")) != plan:
            raise ValueError(f"{plan_path}: screen settings differ")
    elif path.exists() or summary_path.exists():
        raise FileExistsError(f"{directory}: missing screen plan for existing results")
    else:
        write_json(plan_path, plan)
    rows = []
    if path.exists():
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if [row["question_id"] for row in rows] != plan["question_ids"][:len(rows)]:
            raise ValueError(f"{path}: screen question order differs")
    device = backend.decoder.get_input_embeddings().weight.device
    tag = plan["compression"]
    for index, item in enumerate(items[len(rows):], len(rows) + 1):
        qid = item.question_id
        fold = plan["folds"][qid]
        results, diff = _read_question(
            args, backend, tag, item, specs, bases[fold], check_b=index <= 3,
            cross_basis=cross_bases[fold],
        )
        rows.append({
            "question_id": qid, "question_type": item.data["question_type"], "fold": fold,
            "b_determinism_diff": diff, "conditions": {name: results[name] for name in specs},
        })
        write_jsonl(path, rows)
        log_progress(f"screen {tag} × {len(specs)}", index, len(items), qid, device, started)

    compression_key = "ratio" if args.method == "sdcc" else "compression_factor"
    summary = {
        compression_key: plan[compression_key],
        "seed": args.seed, "bootstrap_samples": _BOOTSTRAP_SAMPLES,
        "max_b_determinism_diff": max(r["b_determinism_diff"] for r in rows[:3]),
        "all": _summarize(rows, args.seed),
    }
    if plan["benchmark"] == "longmemeval":
        summary["non_pref"] = _summarize(
            [r for r in rows if r["question_type"] != "single-session-preference"], args.seed,
        )
    write_json(summary_path, summary)
    print(f"{tag} | max_b_determinism_diff={summary['max_b_determinism_diff']:.3g}")
    _print_summary("all", summary["all"])
    if "non_pref" in summary:
        _print_summary("non_pref", summary["non_pref"])


def _export_musique(directory, question_ids):
    """从已完成的记录按计划顺序导出，续跑时包含先前作答的题目。"""
    details = {}
    with (directory / "records.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            qid = row["question_id"]
            details[qid] = {
                "question_id": qid, "question": row["question"], "hops": row["hops"],
                "references": row["references"], "predicted_answer": row["hypothesis"],
                "score": row["musique_f1"], "exact_match": row["musique_em"],
            }
    rows = [details[qid] for qid in question_ids]

    def metrics(group):
        return {
            "samples": len(group), "answered_samples": len(group),
            "skipped_samples": 0, "coverage": 1.0,
            "score": mean_score(group), "exact_match": mean_score(group, "exact_match"),
        }

    groups = [
        {"hops": h, **metrics([row for row in rows if row["hops"] == h])} for h in (2, 3, 4)
    ]
    fingerprint = hashlib.sha256("\n".join(question_ids).encode()).hexdigest()
    write_jsonl(directory / "details.jsonl", rows)
    write_json(directory / "summary.json", {
        "benchmark": "musique", "split": "dev",
        "data": {"samples": len(rows), "fingerprint": fingerprint},
        "metrics": {"metric": "answer_f1", **metrics(rows), "groups": groups},
    })


def _decode(args, backend, items, specs, bases, plan, directory, cross_bases=(None, None)):
    started = perf_counter()
    predictions = _open_conditions(directory, plan, args.resume)
    tag = plan["compression"]
    device = backend.decoder.get_input_embeddings().weight.device
    for index, item in enumerate(items, 1):
        qid = item.question_id
        pending = {name: spec for name, spec in specs.items() if qid not in predictions[name]}
        if not pending:
            continue
        fold = plan["folds"][qid]
        results, _ = _read_question(
            args, backend, tag, item, pending, bases[fold], cross_basis=cross_bases[fold],
        )
        for name, row in results.items():
            row["fold"] = fold
            if plan["benchmark"] == "musique_ext":
                references = item.data["references"]
                f1, em = score_answer(row["hypothesis"], references)
                row.update(question=item.data["question"], hops=item.data["hops"],
                           references=references, musique_f1=f1, musique_em=em)
            elif plan["benchmark"] == "squad_ext":
                references = item.data["references"]
                f1, em = score_answer(row["hypothesis"], references)
                contains_answer = None
                if item.cohort == "answerable":
                    hypothesis = f" {normalized(row['hypothesis'])} "
                    contains_answer = any(
                        f" {phrase} " in hypothesis for phrase in map(normalized, references) if phrase
                    )
                row.update(question=item.data["question"], references=references,
                           article_title=item.data["article_title"], squad_f1=f1, squad_em=em,
                           contains_answer=contains_answer)
            with (directory / name / "records.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            predictions[name][qid] = row["hypothesis"]
        log_progress(f"decode {tag} × {len(pending)}", index, len(items), qid, device, started)
    for name, answers in predictions.items():
        write_jsonl(directory / name / "predictions.jsonl", (
            {"question_id": qid, "hypothesis": answers[qid]} for qid in plan["question_ids"]
        ))
        if plan["benchmark"] == "musique_ext":
            _export_musique(directory / name, plan["question_ids"])


def _read_compression(args, backend, items, specs, bases, folds, settings, source_tag, cross_bases):
    compression = settings["compression"]
    label = f"{compression}_{source_tag}"
    if args.stage == "screen":
        directory = args.output_root / (compression if args.distractors == "all" else label)
        evaluate = _screen
    else:
        directory = (args.output_root / "decode" / settings["benchmark"] / settings["pool"]
                     / args.method / settings["checkpoint"] / label)
        evaluate = _decode
    conditions = {}
    for name, spec in specs.items():
        fields = {k: sorted(v) if isinstance(v, frozenset) else v for k, v in vars(spec).items()}
        # 新增选项只记录非默认值，已有 SDCC 计划可直接续跑。
        for key in ("v_scope", "ban_first_tokens", "prompt_suffix", "use_cross_basis"):
            if fields[key] == getattr(ReadSpec, key):
                del fields[key]
        if spec.ban_first_tokens:
            fields["ban_first_tokens"] = list(spec.ban_first_tokens)
        conditions[name] = {**settings, "condition": name, **fields}
    plan = {
        **settings, **backend_info(backend), "autocast": False,
        "model_path": str(args.model_path.expanduser().resolve()),
        "checkpoint_path": str(args.checkpoint.expanduser().resolve()),
        "cache_dir": str(args.cache_dir.resolve()),
        "question_ids": [i.question_id for i in items], "folds": folds, "conditions": conditions,
    }
    if args.cross_basis is not None:
        plan["cross_basis"] = str(args.cross_basis.expanduser().resolve())
    directory.mkdir(parents=True, exist_ok=True)
    print(f"{compression} | {', '.join(specs)} | {directory}", flush=True)
    with run_lock(directory), backend.read_mode():
        evaluate(args, backend, items, specs, bases, plan, directory, cross_bases)
    return directory


@torch.inference_mode()
@torch.autocast("cuda", enabled=False)
def run(args):
    started = perf_counter()
    args = argparse.Namespace(**vars(args))
    benchmark = get_benchmark(args.benchmark)
    args.benchmark_data = args.benchmark_data or benchmark.default_data_dir
    musique = benchmark.name == "musique_ext"
    squad = benchmark.name == "squad_ext"
    backend_options = {}
    if musique:
        label = "MuSiQue-Ext"
        args.max_guards = 0
        source = "ext"
        backend_options["system_prompt"] = MUSIQUE_SYSTEM_PROMPT
    elif squad:
        label = "SQuAD-Ext"
        target = 100000 if args.target_tokens is None else args.target_tokens
        args.target_tokens = target
        source = f"t{target // 1000}k" if target >= 1000 and target % 1000 == 0 else f"t{target}"
    else:
        label = "LongMemEval"
        source = args.source
    # 判分仍按原始 source 选择数据划分。非全量历史及其跨折基按干扰数隔离。
    source_tag = source
    if args.distractors != "all":
        source_tag = f"{args.source}_d{args.distractors}"
        args.cache_dir /= source_tag
    if (musique or squad) and args.method == "icae":
        backend_options["whole_document"] = True
    settings = {
        "benchmark": benchmark.name, "method": args.method, "model": model_name(args.model_path),
        "checkpoint": checkpoint_name(args.method, args.checkpoint), "pool": args.pool,
        "source": source, "position": args.position, "distractors": args.distractors,
        "max_new_tokens": args.max_new_tokens, "chunk_size": args.chunk_size, "seed": args.seed,
    }
    items, pool = benchmark.plan_items(args, settings)
    alignment = {"questions": {item.question_id: item.data for item in items}}
    answerable = {item.question_id: item for item in items if item.cohort == "answerable"}
    ids = select_stratified_ids(alignment, list(answerable), args.subset_size)
    if all("fold" in item.data for item in answerable.values()):
        folds = {qid: answerable[qid].data["fold"] for qid in ids}
    else:
        folds = assign_stratified_folds(alignment, ids)
    subset_tag = "all" if len(ids) == len(answerable) else f"n{len(ids)}"
    guards = [item for item in items if item.cohort == "guard"]
    items = [answerable[qid] for qid in ids] + guards
    if args.method == "sdcc":
        backend = load_backend(args.method, args.model_path, args.checkpoint, **backend_options)
        tags = [cache_tag(r) for r in args.ratios]
    elif args.method in ("cocom", "latentpress", "pisco"):
        backend = load_backend(args.method, args.model_path, args.checkpoint,
                               enc_window=args.enc_window, **backend_options)
        tags = [f"cr{backend.factor}"]
        settings.update(compression_factor=backend.factor, enc_window=backend.adapter.enc_window)
    elif args.method == "icae":
        rate = 4 if args.icae_compression_rate is None else args.icae_compression_rate
        backend = load_backend("icae", args.model_path, args.checkpoint,
                               icae_compression_rate=rate, **backend_options)
        tags = [f"cr{rate}"]
        settings.update(compression_factor=rate)
    elif args.method == "gmsa":
        backend = load_backend("gmsa", args.model_path, args.checkpoint,
                               merge_size=16, enc_window=0, **backend_options)
        tags = [f"cr{backend.factor}"]
        settings.update(compression_factor=backend.factor, enc_window=backend.adapter.enc_window)
    else:
        backend = load_backend("lclm", None, args.checkpoint, lclm_mode="compressed", **backend_options)
        ratio = backend.adapter.compression_ratio
        tags = [f"cr{ratio}"]
        settings.update(compression_factor=ratio)
    if not musique and args.method != "sdcc" and args.stage == "decode":
        settings["include_guards"] = args.include_guards
    if args.donor_basis is not None:
        settings["donor_basis"] = str(args.donor_basis.expanduser().resolve())
    print(f"{label} {source_tag} | {pool['pool']} | {args.stage} | {len(ids)} 可答 + "
          f"{len(guards)} 护栏 | {', '.join(tags)} | cache={args.cache_dir}", flush=True)
    device = backend.decoder.get_input_embeddings().weight.device
    cache_items = items if args.stage == "cache" else guards
    if cache_items:
        if args.method == "sdcc":
            cache_sdcc_histories(args, backend, cache_items, args.ratios, args.cache_dir,
                                 benchmark_name=benchmark.name, distractors=args.distractors)
        else:
            cache_fixed_histories(args, backend, cache_items, tags[0], args.cache_dir,
                                  benchmark_name=benchmark.name, distractors=args.distractors)
    outputs = []
    if args.stage == "cache":
        outputs = [args.cache_dir / tag for tag in tags]
    elif args.stage == "basis":
        for tag in tags:
            path = args.cache_dir / tag / f"oos_basis_{subset_tag}.pt"
            if args.resume and path.exists():
                _load_basis(path, ids, folds, "cpu")
            else:
                fit_oos_basis(backend.decoder, backend, args.cache_dir, tag, ids, folds,
                              subset_tag, args.chunk_size)
            outputs.append(path)
            print(f"basis | {path}", flush=True)
    else:
        specs = _conditions(args, len(_lm(backend.decoder).model.layers))
        need_basis = any((s.k_debias_layers or s.v_recenter_layers) and not s.use_cross_basis
                         for s in specs.values())
        cross_bases = (None, None)
        if args.cross_basis is not None:
            cross_bases = _load_cross_basis(args.cross_basis.expanduser(), backend.decoder, device)
        read_folds = folds.copy()
        unassigned = []
        for guard in guards:
            if "fold" in guard.data:
                read_folds[guard.question_id] = guard.data["fold"]
            else:
                unassigned.append(guard.question_id)
        if unassigned:
            # 同源护栏题沿用可答题的样本外基，不改变拟合题集和分折。
            guard_folds = assign_stratified_folds(alignment, unassigned)
            for qid, fold in guard_folds.items():
                read_folds[qid] = folds.get(qid.removesuffix("_abs"), fold)
        for index, tag in enumerate(tags):
            bases = (None, None)
            selected = specs
            if need_basis:
                path = (args.donor_basis if args.donor_basis is not None
                        else args.cache_dir / tag / f"oos_basis_{subset_tag}.pt")
                bases = _load_basis(path, ids, folds, device)
                # 旧 SDCC 基仅含 top4。默认快筛保留可用条件，显式请求 top8 时提示重新拟合。
                if args.method == "sdcc" and "k_pre_top8_soft" not in bases[0]:
                    selected = {n: s for n, s in specs.items() if s.k_mode != "proj_top8"}
                    if args.conditions and len(selected) != len(specs):
                        raise ValueError(f"{path}: proj_top8 requires --stage basis without --resume")
            base = {**settings, **pool, "compression": tag}
            if args.method == "sdcc":
                base["ratio"] = args.ratios[index]
            outputs.append(_read_compression(
                args, backend, items, selected, bases, read_folds, base, source_tag, cross_bases,
            ))
    log_progress(args.stage, len(items), len(items), "完成", device, started)
    return outputs


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stage", choices=("cache", "basis", "screen", "decode"), required=True)
    parser.add_argument("--benchmark", choices=("longmemeval", "musique_ext", "squad_ext"),
                        default="longmemeval")
    parser.add_argument("--method", default="sdcc",
                        choices=("sdcc", "cocom", "icae", "latentpress", "lclm", "gmsa", "pisco"))
    parser.add_argument("--model-path", type=Path, help="LCLM 外的方法必填")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--ratios", type=float, nargs="+", help="SDCC 保留比例，支持多个值")
    parser.add_argument("--enc-window", type=int, help="COCOM/LatentPress/PISCO 编码窗长")
    parser.add_argument("--icae-compression-rate", type=int, help="ICAE 目标压缩率，默认 4")
    add_longmemeval_pool_args(parser)
    parser.set_defaults(pool="common-a120-g30", position="chronological", max_questions=None)
    parser.add_argument("--source", choices=("s", "oracle"), default="s")
    parser.add_argument("--distractors", default="all", help="LongMemEval 干扰会话数，默认 all")
    parser.add_argument("--target-tokens", type=int, help="SQuAD-Ext 上下文 token 预算，默认 100000")
    parser.add_argument("--benchmark-data", type=Path)
    parser.add_argument("--cache-dir", type=Path, required=True,
                        help="按模型、checkpoint、source 和编码窗长分开存放。指定干扰数时自动追加如 s_d32 的子目录")
    parser.add_argument("--subset-size", type=int)
    parser.add_argument("--output-root", type=Path, default=EXPERIMENT_ARTIFACT_ROOT)
    parser.add_argument("--donor-basis", type=Path,
                        help="用外部供体的样本外基替换本模型基（用于健康模型偏移移植实验）")
    parser.add_argument("--cross-basis", type=Path, help="跨域条件使用的外部两折样本外基")
    parser.add_argument("--conditions", nargs="+", choices=build_presets(0),
                        help="screen 默认全部可用预设（跨域条件需 --cross-basis），decode 默认 B")
    parser.add_argument("--soft-logit-bias", type=float, help="附加一个全软槽 logit 偏置条件")
    parser.add_argument("--soft-logit-bias-layers", help="偏置作用的闭区间，默认 0-6")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--include-guards", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    args.max_guards = None if args.stage == "decode" and args.include_guards else 0
    if args.target_tokens is not None and args.target_tokens < 0:
        parser.error("--target-tokens must be nonnegative")
    if args.distractors != "all":
        if args.benchmark != "longmemeval":
            parser.error("--distractors requires --benchmark longmemeval")
        if not args.distractors.isdecimal() or int(args.distractors) < 1:
            parser.error("--distractors must be all or a positive integer")
        args.distractors = int(args.distractors)
    if args.icae_compression_rate is not None and (
        args.method != "icae" or args.icae_compression_rate < 1
    ):
        parser.error("--icae-compression-rate requires --method icae and a positive integer")
    if args.method == "sdcc":
        if not args.ratios:
            parser.error("--ratios is required for sdcc")
        unique_ratios = {cache_tag(r) for r in args.ratios}
        if not all(0 < r <= 1 for r in args.ratios) or len(unique_ratios) != len(args.ratios):
            parser.error("--ratios must be distinct retention fractions in (0, 1]")
    else:
        if args.ratios is not None:
            parser.error(f"--ratios is not supported for {args.method}")
        if (args.method in ("cocom", "latentpress", "pisco") and args.enc_window is not None
                and args.enc_window < 1):
            parser.error(f"--enc-window must be positive for {args.method}")
    if args.method == "lclm":
        if args.model_path is None:
            args.model_path = args.checkpoint / "decoder"
    elif args.model_path is None:
        parser.error(f"--model-path is required for {args.method}")
    if args.conditions and len(set(args.conditions)) != len(args.conditions):
        parser.error("--conditions must be distinct")
    if (args.chunk_size < 1 or args.max_new_tokens < 1
            or (args.subset_size is not None and args.subset_size < 1)):
        parser.error("chunk size, generation budget and subset size must be positive")
    if args.soft_logit_bias_layers and args.soft_logit_bias is None:
        parser.error("--soft-logit-bias-layers requires --soft-logit-bias")
    if args.soft_logit_bias is not None and not math.isfinite(args.soft_logit_bias):
        parser.error("--soft-logit-bias must be finite")
    return args


def main(argv=None):
    return run(parse_args(argv))


if __name__ == "__main__":
    main()
