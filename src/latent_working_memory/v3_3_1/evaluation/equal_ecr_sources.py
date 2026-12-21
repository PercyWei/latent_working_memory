"""等 ECR 诊断的同题校验和判定复用。"""

from pathlib import Path

from .qa_sources import _question_key, matching_judgments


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
            pending[_question_key(row), prediction] = row

    found, conflicts = matching_judgments(pending, (b, c, fc, *extra))
    for pair, judgment in found.items():
        if pair in conflicts:
            pending[pair]["judge_conflict"] = True
        else:
            pending[pair]["cached_judge"] = judgment
    return {
        "reused": sum("cached_judge" in row for row in details),
        "conflicts": sum("judge_conflict" in row for row in details),
        "requests": sum("cached_judge" not in row for row in details),
    }
