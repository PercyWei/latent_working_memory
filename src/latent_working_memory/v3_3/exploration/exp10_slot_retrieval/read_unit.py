"""按同一 128 槽预算，分离问题表示、选取单位和解码器读取的顺序。"""

import argparse
from itertools import batched, pairwise
import json
import os
import random
from statistics import fmean
import subprocess
from time import perf_counter

import torch
import torch.nn.functional as F
from benchmarks.io import run_lock, write_json, write_jsonl
from benchmarks.scoring import score_locomo

from ..backends import SDCCBackend, load_backend
from .aligned import local_memory
from .analyze import ROOT, LOCOMO, paired, holm, read_run
from .data import documents, evidence_blocks
from .memory import Memory, _tokenizer, encode_document, fine_queries
from .replay import replay


PAIRS = (
    ("decoder_group", "decoder_single"),
    ("writer_group", "writer_single"),
    ("writer_group", "writer_round"),
    ("writer_group", "decoder_group"),
    ("writer_group", "decoder_single"),
    ("writer_group", "writer_reverse"),
    ("writer_group", "writer_shuffle"),
    ("writer_reverse", "writer_shuffle"),
)


def choose(slots, decoder, writer, qid):
    choices = {}
    for key, query in (("decoder", decoder.mean(0, keepdim=True)), ("writer", writer)):
        sim = slots @ F.normalize(query).T
        score = sim.mean(1)
        indices = score.argsort(descending=True, stable=True)[:128].tolist()
        choices[key + "_single"] = sorted(indices)
        group = sim.view(-1, 32, sim.shape[1]).amax(1).mean(1)
        selected = group.argsort(descending=True, stable=True)[:4].tolist()
        choices[key + "_group"] = [i for j in sorted(selected) for i in range(32 * j, 32 * j + 32)]
        if key == "writer":
            queue = sim.argsort(dim=0, descending=True, stable=True)[:128]
            choices["writer_round"] = sorted(list(dict.fromkeys(queue.flatten().tolist()))[:128])
    blocks = list(batched(choices["writer_group"], 32))
    rng = random.Random(f"42/{qid}")
    choices["writer_reverse"] = [i for b in reversed(blocks) for i in b]
    choices["writer_shuffle"] = [i for b in blocks for i in rng.sample(b, 32)]
    return choices


@torch.inference_mode()
def evaluate(backend, key, text, questions, base):
    memory = encode_document(backend, text, 8, 256, True)
    raw = _tokenizer(backend)(text, add_special_tokens=False, return_offsets_mapping=True)
    pad = 0
    if isinstance(backend, SDCCBackend):
        ids = [*raw.input_ids, backend.adapter.writer_eos_id]
        pad = -len(ids) % 8
        memory = local_memory(backend, memory, ids, 1)
    values = torch.cat(memory.blocks)
    usable = len(values) // 32 * 32
    slots = F.normalize(values[:usable].float())
    queries = [q.query for q in questions]
    tokens = _tokenizer(backend)(queries, add_special_tokens=False).input_ids
    contextual = [x for batch in batched(tokens, 64) for x in fine_queries(backend, batch)]
    ids = backend.tokenizer(queries, add_special_tokens=False).input_ids
    embed = backend.decoder.get_input_embeddings()
    choices = []
    for q, indices, writer in zip(questions, ids, contextual, strict=True):
        decoder = embed(torch.tensor(indices, device=values.device)).float()
        choices.append(choose(slots, decoder, writer.float(), q.qid))

    # 名义池边界包括不可选尾槽，纯 EOS 槽对应空区间。
    offsets = [*raw.offset_mapping, (len(text), len(text))]
    cuts = [0, *(offsets[i * 8 - pad][0] for i in range(1, len(values))), len(text)]
    spans = list(pairwise(cuts))
    rows = []
    for q in questions:
        hits, centers = evidence_blocks(spans, q.evidence)
        if [i // 32 for i in centers] != base[q.qid]["centers"]:
            raise ValueError(f"slot mapping changed for {q.qid}")
        rows.append(
            {
                "id": q.qid,
                "doc": key,
                "centers": centers,
                "overlap": hits,
                "usable": usable,
                "tail": len(values) - usable,
            }
        )
    single = Memory(list(values.split(1)), spans, memory.tokens)
    replay(backend, single, questions, rows, choices, True, False, 128)
    return rows


def summarize(rows):
    valid = [r for r in rows if r["centers"]]
    report = {
        "n": len(rows),
        "labeled": len(valid),
        "unavailable_centers": fmean(fmean(i >= r["usable"] for i in r["centers"]) for r in valid),
        "conditions": {},
    }
    for r in rows:
        outputs = r["generation"]
        for k, y in outputs.items():
            order = y["blocks"]
            if (
                len(set(order)) != 128
                or y["slots"] != 128
                or not 0 <= min(order) <= max(order) < r["usable"]
            ):
                raise ValueError(f"selection budget changed for {r['id']}/{k}")
            if (
                k in ("writer_reverse", "writer_shuffle")
                and sorted(order) != outputs["writer_group"]["blocks"]
            ):
                raise ValueError(f"order intervention changed selection for {r['id']}/{k}")
    for k in rows[0]["generation"]:
        outputs = [r["generation"][k] for r in rows]
        sets = [set(r["generation"][k]["blocks"]) for r in valid]
        report["conditions"][k] = {
            "f1": fmean(y["f1"] for y in outputs),
            "refusal": fmean(y["template_refusal"] for y in outputs),
            "adjacent": fmean(fmean(b == a + 1 for a, b in pairwise(y["blocks"])) for y in outputs),
            "recall": fmean(
                fmean(i in selected for i in r["centers"])
                for r, selected in zip(valid, sets, strict=True)
            ),
            "contained": fmean(
                all(set(hit) <= selected for hit in r["overlap"])
                for r, selected in zip(valid, sets, strict=True)
            ),
        }
    return report


def compare():
    tests = []
    for name in LOCOMO:
        directory = ROOT / "read_unit" / name
        base = {r["id"]: r for r in read_run(name)[2]}
        with (directory / "details.jsonl").open() as stream:
            rows = list(map(json.loads, stream))
        if [r["id"] for r in rows] != list(base) or summarize(rows) != json.loads(
            (directory / "summary.json").read_text()
        ):
            raise ValueError(f"unexpected summary or question order for {name}")
        for r in rows:
            ref = base[r["id"]]
            for y in r["generation"].values():
                if (
                    abs(
                        score_locomo(y["prediction"], ref["reference"], int(ref["category"]))
                        - y["f1"]
                    )
                    > 1e-10
                ):
                    raise ValueError(f"incorrect F1 for {r['id']}")
        for a, b in PAIRS:
            diff = [r["generation"][a]["f1"] - r["generation"][b]["f1"] for r in rows]
            tests.append(
                {"name": name, "contrast": a + "-" + b, **paired([r["doc"] for r in rows], diff)}
            )
    holm(tests)
    write_json(ROOT / "report/read_unit.json", tests)
    for t in tests:
        print(t["name"], t["contrast"], t["delta"], t["holm"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=(*LOCOMO, "compare"))
    name = parser.parse_args().source
    if name == "compare":
        compare()
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or torch.cuda.device_count() != 1:
        parser.error("use CUDA_VISIBLE_DEVICES=0 on zcy-memory4")
    plan, _, old = read_run(name)
    base = {r["id"]: r for r in old}
    directory = ROOT / "read_unit" / name
    parts = directory / "docs"
    parts.mkdir(parents=True, exist_ok=True)
    protocol = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source": name,
        "source_commit": plan["commit"],
        "question_ids": list(base),
        "writing": "aligned-w1" if name == LOCOMO[0] else "native",
        "budget_slots": 128,
        "block_slots": 32,
        "seed": 42,
        "batch_size": 128,
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "dtype": "bfloat16",
        "attention": "flash_attention_2",
    }
    with run_lock(directory):
        path = directory / "plan.json"
        if path.exists() and json.loads(path.read_text()) != protocol:
            raise ValueError("read unit plan changed")
        write_json(path, protocol)
        start = perf_counter()
        backend = load_backend(plan["method"], plan["base"], plan["checkpoint"])
        rows = []
        for key, text, questions in documents("locomo"):
            path = parts / f"{key}.json"
            if not path.exists():
                write_json(path, evaluate(backend, key, text, questions, base))
            rows.extend(json.loads(path.read_text()))
            print(f"{key} · {len(rows)}/{len(base)} · {perf_counter() - start:.1f}s")
        if [r["id"] for r in rows] != list(base):
            raise ValueError("unmatched question ids")
        report = summarize(rows)
        write_jsonl(directory / "details.jsonl", rows)
        write_json(directory / "summary.json", report)
        print("f1", {k: v["f1"] for k, v in report["conditions"].items()})


if __name__ == "__main__":
    main()
