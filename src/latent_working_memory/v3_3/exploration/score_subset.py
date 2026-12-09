"""并发评分单个 LongMemEval 实验条件的官方准确率与语义拒答率。"""

import argparse
import json
from pathlib import Path
from statistics import mean

from benchmarks.chat_api import chat_completion
from benchmarks.io import run_lock, write_json
from benchmarks.judge_pool import DEFAULT_CONCURRENCY, load_judgments, score_pending
from benchmarks.longmemeval.data import load_longmemeval
from benchmarks.longmemeval.judge import (
    JUDGE_MODEL,
    JUDGE_OPTIONS,
    JUDGE_REVISION,
    judge_answer,
    summarize_scores,
)
from benchmarks.vendor.locomo import normalize_answer


REFUSAL_PROMPT_VERSION = "v1"


def judge_refusal(sample, hypothesis):
    prompt = (
        "Does the model response refuse to answer the question or state that the information "
        "needed to answer it is insufficient, unavailable, or not mentioned? "
        "Answer no if the response attempts to answer the question, even if it is incorrect. "
        "Return only yes or no.\n\n"
        f"Question: {sample.input.question}\nModel Response: {hypothesis}"
    )
    response = chat_completion(JUDGE_MODEL, [{"role": "user", "content": prompt}], **JUDGE_OPTIONS)
    choice = response["choices"][0]
    content = (choice["message"]["content"] or "").strip()
    if choice["finish_reason"] != "stop" or not content:
        raise ValueError(f"{sample.id}: incomplete refusal judge reply (finish_reason={choice['finish_reason']})")
    return {"model": JUDGE_MODEL, "label": "yes" in content.lower()}


def resolve_refusal(sample, hypothesis, judgment, record=None):
    if "_abs" in sample.id:
        return {"model": judgment["model"], "label": judgment["label"], "source": "official_abstention_judge"}
    if judgment["label"] is True:
        return {"model": "rule", "label": False, "source": "correct_answer"}
    if not hypothesis.strip() or (record and (record.get("first_eos") or record.get("budget_repetition"))):
        return {"model": "rule", "label": False, "source": "generation_failure"}
    if normalize_answer(hypothesis) == "no information available":
        return {"model": "rule", "label": True, "source": "template_refusal"}
    return {**judge_refusal(sample, hypothesis), "source": "refusal_judge"}


def _summarize_refusal(ordered):
    answerable, abstention = [], []
    for row in ordered:
        cohort = abstention if "_abs" in row["question_id"] else answerable
        cohort.append(row["refusal_label"]["label"])
    return {
        name: {"samples": len(labels), "rate": mean(labels) if labels else None}
        for name, labels in (("overall", answerable + abstention), ("answerable", answerable),
                             ("abstention", abstention))
    }


def score_subset(predictions, benchmark_data, concurrency=DEFAULT_CONCURRENCY, resume=False):
    path = Path(predictions)
    directory = path.parent
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    with run_lock(directory):
        condition_path = directory / "condition.json"
        condition = json.loads(condition_path.read_text()) if condition_path.exists() else {}
        if condition and condition["benchmark"] != "longmemeval":
            raise ValueError("only LongMemEval uses the subset judge")
        split = "longmemeval_s_cleaned" if condition.get("source") == "s" else "longmemeval_oracle"
        samples = {s.id: s for s in load_longmemeval(split, benchmark_data)}
        with path.open(encoding="utf-8") as stream:
            predictions = [json.loads(line) for line in stream]
        ids = [row["question_id"] for row in predictions]
        if (not ids or any(not isinstance(qid, str) or qid not in samples for qid in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError("expected a nonempty subset of known, unique question IDs")
        records = {}
        records_path = directory / "records.jsonl"
        if records_path.exists():
            with records_path.open(encoding="utf-8") as stream:
                records = {row["question_id"]: row for row in map(json.loads, stream)}
        inputs = []
        for row in predictions:
            sample = samples[row["question_id"]]
            if not isinstance(row["hypothesis"], str):
                raise ValueError(f"{sample.id}: expected a text hypothesis")
            inputs.append({
                "question_id": sample.id, "hypothesis": row["hypothesis"],
                "reference": sample.answer,
                "metadata": {"question_type": sample.question_type,
                             "question": sample.input.question,
                             "question_date": sample.input.question_date},
            })

        # 首次调用前冻结全部裁判输入，续评时也核对尚未得到判定的回答与参考答案。
        config = {"model": JUDGE_MODEL, "options": JUDGE_OPTIONS, "revision": JUDGE_REVISION,
                  "inputs": inputs, "split": split, "refusal_prompt_version": REFUSAL_PROMPT_VERSION}
        config_path = directory / "scoring_config.json"
        details = directory / "details.jsonl"
        if config_path.exists():
            if not resume:
                raise FileExistsError("scoring already started; use --resume")
            if json.loads(config_path.read_text()) != config:
                raise ValueError("saved judge settings or inputs differ")
        elif details.exists():
            raise ValueError(f"missing scoring configuration for {details}")
        else:
            write_json(config_path, config)
        rows = load_judgments(details, ids)
        for i, row in rows.items():
            if any(row[k] != v for k, v in inputs[i].items()):
                raise ValueError(f"{ids[i]}: saved judge input differs")
            refusal = row.get("refusal_label")
            if not isinstance(refusal, dict) or not isinstance(refusal.get("label"), bool):
                raise ValueError(f"{ids[i]}: expected a boolean refusal judgment")
        summarize_scores(rows.values())  # 提交剩余请求前核对已保存的模型名与布尔判定。

        def judge_row(i):
            qid = ids[i]
            sample, hypothesis = samples[qid], inputs[i]["hypothesis"]
            judgment = judge_answer(sample, hypothesis)
            refusal = resolve_refusal(sample, hypothesis, judgment, records.get(qid))
            return {**inputs[i], "autoeval_label": judgment, "refusal_label": refusal}

        score_pending(len(ids), rows, details, "longmemeval", concurrency, judge_row)
        ordered = [rows[i] for i in range(len(ids))]
        result = {
            "judge": JUDGE_MODEL, "metrics": summarize_scores(ordered),
            "answerable": summarize_scores([r for r in ordered if "_abs" not in r["question_id"]]),
            "refusal": _summarize_refusal(ordered),
        }
        write_json(directory / "judge_summary.json", result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--benchmark-data", default=Path("data/benchmarks/longmemeval"), type=Path)
    parser.add_argument("--concurrency", default=DEFAULT_CONCURRENCY, type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    result = score_subset(args.predictions, args.benchmark_data, args.concurrency, args.resume)
    print(json.dumps(result["metrics"], ensure_ascii=False))


if __name__ == "__main__":
    main()
