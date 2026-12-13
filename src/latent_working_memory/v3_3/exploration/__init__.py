"""路线一软压缩诊断实验的共用底座。"""

import argparse
import json
from pathlib import Path

ARTIFACT_ROOT = Path("artifacts/v3-3/exploration")
REGIONS = ("sink_or_system", "evidence_soft", "distractor_soft", "question_suffix")


def validate_name(name: str) -> str:
    if not name.strip() or name in {".", ".."} or "/" in name or "\\" in name:
        raise ValueError(f"expected a single nonempty directory name, got {name!r}")
    return name


def experiment_artifact_root(name: str) -> Path:
    return ARTIFACT_ROOT / validate_name(name)


def checkpoint_name(method: str, checkpoint: str | Path) -> str:
    path = Path(checkpoint).expanduser()
    if method == "icae":
        return validate_name(path.stem)
    if method in {"sdcc", "lclm"}:
        return validate_name(path.name)
    raise ValueError(f"unknown diagnostic method: {method}")


def model_name(model_path: str | Path) -> str:
    return validate_name(Path(model_path).expanduser().name)


class DiagnosticParser(argparse.ArgumentParser):
    """实验 1–3 共用的模型与题池选项。"""

    def __init__(self, description):
        super().__init__(description=description, allow_abbrev=False)
        self.add_argument("--method", required=True, choices=["icae", "sdcc", "lclm"])
        self.add_argument("--model-path", type=Path, help="ICAE 和 SDCC 必填，LCLM 自带解码器")
        self.add_argument("--checkpoint", required=True, type=Path)
        self.add_argument("--lclm-mode", choices=["compressed", "full_context"], default="compressed")
        self.add_argument("--pool-checkpoint", help="LongMemEval 可答题池名称，默认使用当前 checkpoint")
        self.add_argument("--ratio", type=float, help="SDCC 固定保留比例，省略时动态预测")

    def parse_args(self, args=None, namespace=None):
        args = super().parse_args(args, namespace)
        if args.method != "lclm":
            if args.model_path is None:
                self.error(f"--model-path is required for {args.method}")
            if args.lclm_mode != "compressed":
                self.error("--lclm-mode full_context requires --method lclm")
        if args.ratio is not None and (args.method != "sdcc" or not 0 < args.ratio <= 1):
            self.error("--ratio requires SDCC and a retention fraction in (0, 1]")
        return args


def diagnostic_settings(args):
    settings = {
        "method": args.method,
        "checkpoint": checkpoint_name(args.method, args.checkpoint),
        "model": model_name(args.model_path) if args.model_path else "Qwen3-4B-Instruct-2507",
        "ratio": args.ratio,
    }
    if getattr(args, "pool_checkpoint", None) is not None:
        settings["pool_checkpoint"] = validate_name(args.pool_checkpoint)
    if args.method == "lclm":
        settings["lclm_mode"] = args.lclm_mode
        if args.lclm_mode == "full_context":
            compression = "full_context"
        else:
            config = args.checkpoint.expanduser() / "model_config.json"
            ratio = json.loads(config.read_text(encoding="utf-8"))["compression_ratio"]
            if type(ratio) is not int or ratio < 1:
                raise ValueError(f"{config}: compression_ratio must be a positive integer")
            compression = f"cr{ratio}"
    elif args.method == "icae":
        compression = "cr4"
    else:
        compression = "dynamic" if args.ratio is None else f"ratio{args.ratio:g}"
    settings["compression"] = compression
    return settings


def load_question_pool(manifest, settings, max_questions=None):
    subset = json.loads(manifest.read_text(encoding="utf-8"))
    pools = subset["answerable"]
    checkpoint = settings.get("pool_checkpoint", settings["checkpoint"])
    if checkpoint not in pools:
        raise ValueError(
            f"{manifest}: no answerable pool for checkpoint {checkpoint!r}. "
            f"Available checkpoints: {sorted(pools)}"
        )
    ids = pools[checkpoint][:max_questions]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError(f"{manifest}: expected a nonempty set of unique question IDs")
    return subset, ids


def diagnostic_variants(settings, distractors):
    if distractors == 0 or settings.get("lclm_mode") == "full_context":
        return ("full",)
    return ("full", "text")
