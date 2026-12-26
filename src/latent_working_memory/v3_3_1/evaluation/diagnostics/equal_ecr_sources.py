"""等 ECR 诊断的同题校验和判定复用。"""

from pathlib import Path

from ...config import ExpansionConfig
from ..qa_sources import _question_key, matching_judgments


def validate_pair(candidate, c, fc, name):
    """核对待匹配组与固定 C 的推理协议，全文基线使用同题、同预算。"""
    for run, stage in ((candidate, "stage_c" if name == "stage_c1" else "stage_b"), (c, "stage_c")):
        s = run.summary
        if (s["task"] != "qa" or s["checkpoint"]["stage"] != stage
                or s["config"].get("halt_supervision") != "continuous_gain"):
            raise ValueError(f"{run.directory}: expected continuous-gain {stage} QA")
        if any(r["index"] != i for i, r in enumerate(run.details)):
            raise ValueError(f"{run.directory}: invalid QA indices")
    if c.summary["config"]["attribution_control"] != "dense_hard":
        raise ValueError("expected Stage C Dense Hard")
    cfg = candidate.summary["config"]
    if name == "stage_c1" and cfg["attribution_control"] != "c1_frozen_comp":
        raise ValueError("expected Stage C-1 frozen compressor")
    for key in ("model_name_or_path", "encoding", "wrapping", "seed", "expansion", "dtype", "attention_implementation"):
        left, right = cfg[key], c.summary["config"][key]
        if key == "expansion":
            left, right = ExpansionConfig(**left), ExpansionConfig(**right)
        if left != right:
            raise ValueError(f"{name} and stage_c disagree on {key}")
    for key in ("fine_prefill_loop", "fine_prefill_answer"):
        if cfg.get(key, "independent") != c.summary["config"].get(key, "independent"):
            raise ValueError(f"{name} and stage_c disagree on {key}")
    for key in ("data", "max_tokens", "max_new_tokens", "max_samples", "read_mode"):
        if candidate.summary["inputs"][key] != c.summary["inputs"][key]:
            raise ValueError(f"{name} and stage_c disagree on {key}")
    if fc.summary.get("method") != "vanilla":
        raise ValueError("--full-context must point to a Vanilla evaluation")
    settings = fc.summary["settings"]
    generation = fc.summary["protocol"] if candidate.summary["benchmark"] == "locomo" else settings
    if (generation["max_new_tokens"] != candidate.summary["inputs"]["max_new_tokens"]
            or settings["seed"] != cfg["seed"]
            or Path(settings["model"]["model_name_or_path"]).name != Path(cfg["model_name_or_path"]).name):
        raise ValueError("Vanilla must use the same generation budget, seed and base model")
    keys = {_question_key(row) for row in candidate.details}
    if not keys or len(keys) != len(candidate.details) or len(fc.details) != len(keys) or keys != set(map(_question_key, fc.details)):
        raise ValueError("Vanilla question set or references differ")
    for left, right in zip(candidate.details, c.details, strict=True):
        if _question_key(left) != _question_key(right) or any(
            left.get(k) != right.get(k) for k in ("group", "document_id", "num_chunks", "evidence_sets", "zero_expand_ecr")
        ):
            raise ValueError(f"{name} and stage_c inputs differ at {left['id']}")


def attach_judgments(details, candidate, c, fc, extra, name):
    """保留待匹配组同答案的原判。新答案仅复用无冲突的同题判定。"""
    pending = {}
    for i, row in enumerate(details):
        for stage, run in ((name, candidate), ("stage_c", c)):
            row[f"{stage}_correct"] = run.judgments[i]["adaptive_expand_judge_correct"]
            row[f"{stage}_f1"] = run.details[i]["adaptive_expand_f1"]
        prediction = row["adaptive_expand_prediction"]
        if prediction == candidate.details[i]["adaptive_expand_prediction"]:
            row["cached_judge"] = {
                "correct": row[f"{name}_correct"], "reason": candidate.judgments[i]["adaptive_expand_judge_reason"],
                "source": str(candidate.directory),
            }
        else:
            pending[_question_key(row), prediction] = row

    found, conflicts = matching_judgments(pending, (candidate, c, fc, *extra))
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
