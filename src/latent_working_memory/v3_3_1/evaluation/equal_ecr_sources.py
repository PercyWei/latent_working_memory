"""等 ECR 诊断的同题校验、已有判定索引和基线指标。"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from benchmarks.answer_judge import JUDGE_MODEL, JUDGE_OPTIONS, judge_system_prompt

from ..preparation.records import read_rows
from .judge import _load_judgments, _question_key, _question_views


@dataclass
class ScoredRun:
    directory: Path
    summary: dict
    judge: dict
    details: list
    judgments: dict

    @classmethod
    def load(cls, directory, benchmark):
        directory = Path(directory)
        summary = json.loads((directory / "summary.json").read_text())
        judge = json.loads((directory / "judge_summary.json").read_text())
        protocol = dict(benchmark=benchmark, model=JUDGE_MODEL, system_prompt=judge_system_prompt(benchmark), **JUDGE_OPTIONS)
        if summary["benchmark"] != benchmark or any(judge[k] != v for k, v in protocol.items()):
            raise ValueError(f"{directory}: incompatible Judge protocol")
        content = (directory / "details.jsonl").read_bytes()
        if hashlib.sha256(content).hexdigest() != judge["details_sha256"]:
            raise ValueError(f"{directory}: Judge predictions changed")
        details = [json.loads(line) for line in content.splitlines()]
        path = directory / "judge_details.jsonl"
        if summary.get("method") == "full-context":
            if summary["data"]["fingerprint"] != judge["data_fingerprint"]:
                raise ValueError(f"{directory}: Full Context data changed")
            source = benchmark
            if benchmark == "musique":
                source = {"official": "musique", "v331-ext": "musique-dev-ext"}[summary["settings"]["input_variant"]]
            labels = list(read_rows(path))
            by_id = {r["question_id"]: r for r in labels}
            if len(by_id) != len(labels) or len(labels) != len(details):
                raise ValueError(f"{directory}: incomplete or duplicate Full Context judgments")
            judgments = {}
            for i, row in enumerate(details):
                if benchmark == "locomo":
                    row.update(question=row["metadata"]["question"], group=row["metadata"]["category_name"])
                else:
                    row.update(id=row["question_id"], prediction=row["predicted_answer"])
                row["source"] = source
                label = by_id.pop(row["id"])
                if type(label["correct"]) is not bool or not label["reason"].strip():
                    raise ValueError(f"{directory}: invalid judgment for {row['id']}")
                judgments[i] = label
        else:
            if summary["task"] not in ("qa", "qa_halting_grid") or judge["task"] != summary["task"]:
                raise ValueError(f"{directory}: expected QA or halting grid")
            judgments = _load_judgments(path, details, judge)
            if len(judgments) != len(details) or len(details) != summary["overall"]["samples"]:
                raise ValueError(f"{directory}: incomplete Judge results")
        return cls(directory, summary, judge, details, judgments)

    def answers(self):
        for i, row in enumerate(self.details):
            label = self.judgments[i]
            key = _question_key(row)
            if self.summary.get("method") == "full-context":
                yield key, row["prediction"], label["correct"], label["reason"]
            else:
                for view in _question_views(self.judge, row):
                    yield key, row[f"{view}_prediction"], label[f"{view}_judge_correct"], label[f"{view}_judge_reason"]

    def metrics(self):
        if self.summary.get("method") == "full-context":
            scores = self.summary["metrics"]
            return {
                "judge_acc": self.judge["metrics"]["score"], "f1": scores["score"], "ecr": 1.0,
                **({"em": scores["exact_match"]} if "exact_match" in scores else {}),
            }
        return {
            "judge_acc": self.judge["overall"]["adaptive_expand_judge_acc"],
            **{k.removeprefix("adaptive_expand_"): v for k, v in self.summary["overall"].items()
               if k.startswith("adaptive_expand_")},
        }


def validate_pair(b, c, fc):
    """确认 B/C 的推理协议完全一致，全文基线使用同题、同预算。"""
    for run, stage in ((b, "stage_b"), (c, "stage_c")):
        s = run.summary
        if (s["task"] != "qa" or s["checkpoint"]["stage"] != stage
                or s["config"].get("halt_supervision") != "continuous_gain"):
            raise ValueError(f"{run.directory}: expected continuous-gain {stage} QA")
        if any(r["index"] != i for i, r in enumerate(run.details)):
            raise ValueError(f"{run.directory}: invalid QA indices")
    if c.summary["config"]["attribution_control"] != "dense_hard":
        raise ValueError("expected Stage C Dense Hard")
    cfg = b.summary["config"]
    for key in ("model_name_or_path", "encoding", "wrapping", "seed", "expansion", "dtype", "attention_implementation"):
        if cfg[key] != c.summary["config"][key]:
            raise ValueError(f"Stage B and C disagree on {key}")
    for key in ("data", "max_tokens", "max_new_tokens", "max_samples", "read_mode"):
        if b.summary["inputs"][key] != c.summary["inputs"][key]:
            raise ValueError(f"Stage B and C disagree on {key}")
    if fc.summary.get("method") != "full-context":
        raise ValueError("--full-context must point to a Full Context evaluation")
    settings = fc.summary["settings"]
    generation = fc.summary["protocol"] if b.summary["benchmark"] == "locomo" else settings
    if (generation["max_new_tokens"] != b.summary["inputs"]["max_new_tokens"]
            or settings["seed"] != cfg["seed"]
            or Path(settings["model"]["model_name_or_path"]).name != Path(cfg["model_name_or_path"]).name):
        raise ValueError("Full Context must use the same generation budget, seed and base model")
    keys = {_question_key(row) for row in b.details}
    if not keys or len(keys) != len(b.details) or len(fc.details) != len(keys) or keys != set(map(_question_key, fc.details)):
        raise ValueError("Full Context question set or references differ")
    for left, right in zip(b.details, c.details, strict=True):
        if _question_key(left) != _question_key(right) or any(
            left.get(k) != right.get(k) for k in ("group", "document_id", "num_chunks", "evidence_sets", "zero_expand_ecr")
        ):
            raise ValueError(f"Stage B and C inputs differ at {left['id']}")


def attach_judgments(details, b, c, fc, extra):
    """固定原 B 同答案的判定。新答案仅复用无冲突的同题判定，冲突留给 Judge。"""
    pending = {}
    for i, row in enumerate(details):
        for name, run in (("stage_b", b), ("stage_c", c)):
            row[f"{name}_correct"] = run.judgments[i]["adaptive_expand_judge_correct"]
        prediction = row["adaptive_expand_prediction"]
        if prediction == b.details[i]["adaptive_expand_prediction"]:
            row["cached_judge"] = {
                "correct": row["stage_b_correct"], "reason": b.judgments[i]["adaptive_expand_judge_reason"],
                "source": str(b.directory),
            }
        else:
            pending[_question_key(row)] = row

    for run in (b, c, fc, *extra):
        for key, answer, correct, reason in run.answers():
            row = pending.get(key)
            if row is None or row["adaptive_expand_prediction"] != answer:
                continue
            cached = row.setdefault("cached_judge", {"correct": correct, "reason": reason, "source": str(run.directory)})
            if cached["correct"] != correct:
                del row["cached_judge"]
                row["judge_conflict"] = True
                del pending[key]
    return {
        "reused": sum("cached_judge" in row for row in details),
        "conflicts": sum("judge_conflict" in row for row in details),
        "requests": sum("cached_judge" not in row for row in details),
    }
