"""由 #23 最终采样游标重放监督 QA，核对题目与证据暴露。只使用 CPU。"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import random
import re
import time
import unicodedata

import numpy as np
import torch
from transformers import AutoTokenizer

from latent_working_memory.v3_3_1.config import (
    QA_LENGTHS,
    QA_SOURCES,
    SINGLEHOP_SOURCES,
    config_from_dict,
)
from latent_working_memory.v3_3_1.training.pools import SamplePool
from latent_working_memory.v3_3_1.training.samples import qa_length_orders
from .statistics import completed


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def bigrams(text):
    words = re.findall(r"[^\W_]+", normalize(text))
    return set(zip(words, words[1:]))


def targets(root, eva):
    benchmark = root / "data/benchmarks"
    questions = {
        name: {r["id"]: r["question"] for r in completed(eva / ("soft-" + name))}
        for name in ("musique_dev", "hotpotqa", "2wikimqa")
    }
    qasper = json.loads((benchmark / "qasper/qasper-test-v0.3.json").read_text())
    questions["qasper_test"] = {
        q["question_id"]: q["question"] for paper in qasper.values() for q in paper["qas"]
    }
    passages = defaultdict(list)
    with (benchmark / "musique/musique_ans_v1.0_dev.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if r["question"] != questions["musique_dev"][r["id"]]:
                raise ValueError("MuSiQue 题面与待查数据不同")
            for p in r["paragraphs"]:
                if p["is_supporting"]:
                    passages[normalize(p["paragraph_text"])].append((r["id"], p["idx"]))
    calibration = {normalize(r["question"]): r["id"] for r in completed(eva / "soft-train")}
    if len(calibration) != 256:
        raise ValueError("校准题有重复")
    return questions, passages, calibration


def replay(source, pool, config, order, offsets, questions, passages, calibration):
    tokenizer = AutoTokenizer.from_pretrained(
        Path(config.model_name_or_path).expanduser(), local_files_only=True
    )
    lengths = config.training.data.qa_length_ratios
    used = Counter()
    seen = set()
    matches = defaultdict(dict)
    paired = defaultdict(list)
    for dataset, qs in questions.items():
        for qid, text in qs.items():
            words = bigrams(text)
            for pair in words:
                paired[pair].append((dataset, qid, len(words)))

    evidence = defaultdict(set)
    distractors = defaultdict(set)
    overlap = Counter()
    replaced = Counter()
    row_ids = Counter()
    start = time.monotonic()
    total = sum(offsets.values())
    for n in range(1, total + 1):
        length = max(QA_LENGTHS, key=lambda k: n * lengths[k] - used[k])
        seq = order[length]
        index = seq[used[length]]
        used[length] += 1
        row = pool[index]
        # 原长保留原始文档。最高档的池在构造时限制为至多 32K，整池都进入正文。
        if length == "original":
            selected = range(row["native_paragraph_count"])
        elif length == "16k-32k":
            selected = range(len(row["paragraphs"]))
        else:
            options = qa_length_orders(row, tokenizer, config, index, length)
            if length not in options:
                replaced[length] += 1
                pos = random.Random(f"{config.seed}:{length}:{n}").randrange(len(seq))
                for j in range(len(seq)):
                    index = seq[(pos + j) % len(seq)]
                    row = pool[index]
                    options = qa_length_orders(row, tokenizer, config, index, length)
                    if length in options:
                        break
                else:
                    raise ValueError(f"{source} 无法选到 {length} 的训练输入")
            selected = options[length]

        if row["source"] != source:
            raise ValueError("题库位置和训练来源不符")
        row_ids[row["id"]] += 1
        q = normalize(row["question"])
        if q in calibration:
            overlap[calibration[q]] += 1
        if q not in seen:
            seen.add(q)
            terms = bigrams(q)
            common = Counter(item for pair in terms for item in paired[pair])
            for (dataset, qid, width), count in common.items():
                dice = 2 * count / (len(terms) + width)
                if dice >= 0.8:
                    scores = matches[dataset]
                    scores[qid] = max(scores.get(qid, 0), dice)
        support = set(row["supporting_indices"])
        if not support.issubset(selected):
            raise ValueError("选中视图缺少原有证据")
        for i in selected:
            text = normalize(row["paragraphs"][i]["text"])
            if text in passages:
                hit = evidence if i in support else distractors
                for qid, idx in passages[text]:
                    hit[qid].add(idx)
        if n % 1000 == 0 or n == total:
            print(f"{source} {n}/{total}, {time.monotonic() - start:.1f}s", flush=True)
    pool.close()
    if dict(used) != offsets:
        raise ValueError("重建的请求数与 checkpoint 的长度档游标不同")
    return dict(
        draws=total,
        ids=len(row_ids),
        questions=len(seen),
        lengths=used,
        replaced=replaced,
        calibration=overlap,
        similar=matches,
        evidence={i: sorted(s) for i, s in evidence.items()},
        distractors={i: sorted(s) for i, s in distractors.items()},
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--checkpoint", required=True, type=Path)
    cli.add_argument("--input", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    # 只取配置与游标。训练 checkpoint 的 NumPy 随机数状态用 uint32 存储。
    with torch.serialization.safe_globals(
        [
            np.dtype,
            np.ndarray,
            np.dtypes.UInt32DType,
            (np.core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
        ]
    ):
        state = torch.load(args.checkpoint, weights_only=True, map_location="meta", mmap=True)
    config = config_from_dict(state["config"])
    cur = state["cursor_state"]
    if (config.stage, state["step"], cur["step"]) != ("stage_b", 1600, 1600) or any(
        cur["epoch"].values()
    ):
        raise ValueError("要求 stage B 首轮洗牌序列和第 1600 步游标")
    data = config.training.data
    questions, passages, calibration = targets(args.root, args.input)
    pools = {}
    for name in ("qa", "qa_singlehop"):
        pool = SamplePool(
            args.root / getattr(data, name + "_path"), name, None, False, online_config=config
        )
        if pool.identity != cur["identity"][name]:
            raise ValueError("训练题库与游标的采样标识不相同")
        pools[name] = pool
        print(f"{name} 题库与采样游标一致", flush=True)
    jobs = {}
    with ProcessPoolExecutor(
        max_workers=len(QA_SOURCES), mp_context=multiprocessing.get_context("spawn")
    ) as workers:
        for source in QA_SOURCES:
            pool = pools["qa_singlehop" if source in SINGLEHOP_SOURCES else "qa"]
            orders = {k: cur["order"][f"{source}/{k}"] for k in QA_LENGTHS}
            offsets = {k: cur["offsets"][f"{source}/{k}"] for k in QA_LENGTHS}
            jobs[source] = workers.submit(
                replay, source, pool, config, orders, offsets, questions, passages, calibration
            )
    result = {k: f.result() for k, f in jobs.items()}
    with args.output.open("x") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"{sum(x['draws'] for x in result.values())} 个 QA 输入 → {args.output}")


if __name__ == "__main__":
    main()
