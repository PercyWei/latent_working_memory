"""逐题生成指标与按实验条件发布的本地产物。"""

import json
from pathlib import Path

from benchmarks.io import write_json, write_jsonl
from benchmarks.vendor.locomo import f1_score, normalize_answer


def generation_metrics(token_ids, reason, hypothesis, reference):
    """三元组独特比例低于 0.2 且耗尽预算时标记复读。token_ids 含生成的 EOS。"""
    grams = list(zip(token_ids, token_ids[1:], token_ids[2:]))
    distinct = len(set(grams)) / len(grams) if grams else None
    target = normalize_answer(str(reference))
    answer = normalize_answer(hypothesis)
    return {
        "generated_tokens": len(token_ids),
        "stop_reason": reason,
        "first_eos": reason == "eos" and len(token_ids) == 1,
        "distinct_trigram_ratio": distinct,
        "budget_repetition": reason == "max_new_tokens" and distinct is not None and distinct < 0.2,
        "token_f1": float(f1_score(hypothesis, str(reference))),
        "contains_reference": bool(target) and f" {target} " in f" {answer} ",
        "template_refusal": answer == "no information available",
    }


class RunOutput:
    """逐题落盘。所有题完成后，按条件发布可单独送评的 predictions.jsonl。"""

    def __init__(self, directory: Path, plan):
        directory.mkdir(parents=True, exist_ok=False)
        write_json(directory / "plan.json", plan)
        self.directory = directory
        self.predictions = {}

    def record(self, name, condition, row):
        path = self.directory / name
        if name not in self.predictions:
            path.mkdir()
            write_json(path / "condition.json", condition)
            self.predictions[name] = {}
        predictions = self.predictions[name]
        qid = row["question_id"]
        if qid in predictions:
            raise ValueError(f"duplicate result for {name}/{qid}")
        with (path / "records.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        predictions[qid] = row["hypothesis"]

    def finish(self):
        if not self.predictions:
            raise ValueError("no eligible questions for these settings")
        for name, records in self.predictions.items():
            write_jsonl(
                self.directory / name / "predictions.jsonl",
                ({"question_id": qid, "hypothesis": answer} for qid, answer in records.items()),
            )
        print(f"{sum(map(len, self.predictions.values()))} predictions | {self.directory}")
