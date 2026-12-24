"""读取已评分的 QA 与基线结果，按题目和预测匹配可复用的 Judge 判定。"""

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from benchmarks.answer_judge import JUDGE_MODEL, JUDGE_OPTIONS, judge_system_prompt
from benchmarks.qa_extension import read_qa_rows

from ..scoring import ANSWER_VIEWS, AUTO_P1_VIEWS, PREFILL_VIEWS, ROUTER_CAP_VIEWS, SINK_PREFILL_VIEWS
from .dat_scoring import STRATEGIES
from .halting_grid import round_views


FIXED_VIEWS = {
    ANSWER_VIEWS: ("A", "D"),
    PREFILL_VIEWS: ("P0",),
    SINK_PREFILL_VIEWS: ("P0",),
    AUTO_P1_VIEWS: ("A0",),
    ROUTER_CAP_VIEWS: ("cap3",),
}


def dat_views(conditions):
    return [f"{strategy}_{condition}" for strategy in STRATEGIES for condition in conditions]


def _question_views(config, detail):
    if config["task"] == "qa_dat":
        # 三组阅读器共享同一题的可用条件，无证据题仍有零展开和真实轨迹回放。
        return dat_views(detail["expanded"])
    if config["task"] == "qa_halting_grid":
        return round_views(len(detail["expansions"]) + 1)
    if "evidence_sets" in detail and not detail["evidence_sets"]:
        return [view for view in config["views"] if view != "gold_expand"]
    return config["views"]


def _load_judgments(path, details, config):
    rows = {}
    if not path.exists():
        return rows
    previous_index = -1
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            index = row.get("index")
            if type(index) is not int or not previous_index < index < len(details):
                raise ValueError(f"{path}:{line_number}: invalid or out-of-order index")
            if any(row.get(key) != details[index][key] for key in ("id", "source")):
                raise ValueError(f"{path}:{line_number}: judgment does not match the evaluated question")
            for view in _question_views(config, details[index]):
                reason = row.get(f"{view}_judge_reason")
                if type(row.get(f"{view}_judge_correct")) is not bool or not isinstance(reason, str) or not reason.strip():
                    raise ValueError(f"{path}:{line_number}: invalid judgment for {view}")
            rows[index] = row
            previous_index = index
    return rows


def _question_key(detail):
    # QASPER 的每条参考答案还包含类型等结构化信息，LoCoMo 的类别参与 Judge 提示。
    references = json.dumps(detail["references"], ensure_ascii=False, sort_keys=True)
    category = detail.get("group") if detail["source"] == "locomo" else None
    return detail["source"], detail["id"], detail["question"], references, category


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
        if summary.get("method") == "vanilla":
            if summary["data"]["fingerprint"] != judge["data_fingerprint"]:
                raise ValueError(f"{directory}: Vanilla data changed")
            source = benchmark
            if benchmark == "musique":
                variant = summary["settings"]["input_variant"]
                source = {"official": "musique", "ext": "musique-dev-ext"}[variant]
            labels = list(read_qa_rows(path))
            by_id = {r["question_id"]: r for r in labels}
            if len(by_id) != len(labels) or len(labels) != len(details):
                raise ValueError(f"{directory}: incomplete or duplicate Vanilla judgments")
            judgments = {}
            for i, row in enumerate(details):
                if benchmark == "locomo":
                    row.update(question=row["metadata"]["question"], group=row["metadata"]["category_name"])
                else:
                    row.update(id=row["question_id"], prediction=row["predicted_answer"])
                row["source"] = source
                label = by_id.pop(row["id"])
                if row.get("status") == "skipped":
                    if label.get("status") != "skipped" or label["correct"] is not None:
                        raise ValueError(f"{directory}: expected skipped judgment for {row['id']}")
                elif type(label["correct"]) is not bool or not label["reason"].strip():
                    raise ValueError(f"{directory}: invalid judgment for {row['id']}")
                judgments[i] = label
        else:
            tasks = (
                "qa", "qa_halting_grid", "qa_equal_ecr", "qa_answer_ablation", "qa_block_prefill", "qa_dat",
                "qa_sink_prefill", "qa_auto_p1", "qa_router_cap",
            )
            if summary["task"] not in tasks or judge["task"] != summary["task"]:
                raise ValueError(f"{directory}: expected scored QA predictions")
            judgments = _load_judgments(path, details, judge)
            if len(judgments) != len(details) or len(details) != summary["overall"]["samples"]:
                raise ValueError(f"{directory}: incomplete Judge results")
        return cls(directory, summary, judge, details, judgments)

    def answers(self):
        for i, row in enumerate(self.details):
            if row.get("status") == "skipped":
                continue
            label = self.judgments[i]
            key = _question_key(row)
            if self.summary.get("method") == "vanilla":
                yield key, row["prediction"], label["correct"], label["reason"]
            else:
                for view in _question_views(self.judge, row):
                    yield key, row[f"{view}_prediction"], label[f"{view}_judge_correct"], label[f"{view}_judge_reason"]

    def metrics(self):
        if self.summary.get("method") == "vanilla":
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


def matching_judgments(pending, runs):
    """只索引待评的题目和预测。来源之间的正误判定冲突时交给 Judge 重判。"""
    found = {}
    conflicts = set()
    for run in runs:
        for key, text, correct, reason in run.answers():
            pair = key, text
            if pair not in pending:
                continue
            label = found.setdefault(pair, {"source": str(run.directory), "correct": correct, "reason": reason})
            if label["correct"] != correct:
                conflicts.add(pair)
    return found, conflicts


def attach_answer_judgments(details, runs, views=ANSWER_VIEWS):
    """固定原评估的判定。同题同答案优先沿用固定判定，其余从无冲突的同协议来源复用。"""
    fixed = FIXED_VIEWS[views]
    pending = defaultdict(list)
    unresolved = set()
    for row in details:
        cache = row["cached_judgments"]
        for v in views:
            if v in cache:
                continue
            prediction = row[f"{v}_prediction"]
            if v in row.get("judge_conflicts", ()):
                unresolved.add((_question_key(row), prediction))
                continue
            anchors = [cache[k] for k in fixed if prediction == row[f"{k}_prediction"]]
            if anchors and len({a["correct"] for a in anchors}) == 1:
                cache[v] = anchors[0]
            else:
                pending[_question_key(row), prediction].append((row, v))

    found, conflicts = matching_judgments(pending, runs)
    for pair, targets in pending.items():
        for row, v in targets:
            if pair in conflicts:
                row.setdefault("judge_conflicts", []).append(v)
            elif pair in found:
                row["cached_judgments"][v] = found[pair]
    return {
        "reused_views": sum(len(r["cached_judgments"]) for r in details),
        "conflicts": len(conflicts) + len(unresolved),
        "requests": len(pending) - len(found) + len(conflicts) + len(unresolved),
    }
