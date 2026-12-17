"""路线一软压缩诊断实验的共用底座。"""

import argparse
import json
from pathlib import Path

ARTIFACT_ROOT = Path("artifacts/v3-3/exploration")
DEFAULT_ALIGNMENT = ARTIFACT_ROOT / "longmemeval_alignment.json"
DEFAULT_POOLS_DIR = ARTIFACT_ROOT / "pools"
REGIONS = ("sink_or_system", "evidence_soft", "distractor_soft", "question_suffix")
METHOD_ORDER = ("full_context", "lclm", "icae", "sdcc")
_METHOD_RANK = {method: index for index, method in enumerate(METHOD_ORDER)}


def compression_factor(compression: str) -> float | None:
    if compression.startswith("cr"):
        return int(compression.partition("_w")[0][2:])
    if compression.startswith("ratio"):
        return 1.0 / float(compression[5:])
    return None


def run_order_key(run: str, condition: dict) -> tuple:
    method = condition["method"]
    compression = condition["compression"]
    factor = compression_factor(compression) or float("inf")
    return (
        _METHOD_RANK.get(method, len(METHOD_ORDER)),
        method,
        factor,
        compression,
        condition.get("source", ""),
        run,
    )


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
    if method in {"sdcc", "lclm", "latentpress", "full_context"}:
        return validate_name(path.name)
    raise ValueError(f"unknown diagnostic method: {method}")


def model_name(model_path: str | Path) -> str:
    return validate_name(Path(model_path).expanduser().name)


def pool_path(pools_dir: str | Path, checkpoint: str) -> Path:
    return Path(pools_dir).expanduser() / f"{validate_name(checkpoint)}.json"


def add_longmemeval_pool_args(parser):
    parser.add_argument("--alignment", type=Path, default=DEFAULT_ALIGNMENT)
    parser.add_argument("--pools-dir", type=Path, default=DEFAULT_POOLS_DIR)


class DiagnosticParser(argparse.ArgumentParser):
    """实验 1–3 和 7 共用的模型与题池选项。"""

    def __init__(self, description):
        super().__init__(description=description, allow_abbrev=False)
        self.add_argument(
            "--method", required=True, choices=["icae", "sdcc", "lclm", "latentpress", "full_context"],
        )
        self.add_argument(
            "--model-path", type=Path, help="ICAE、SDCC、LatentPress 和 full_context 必填，LCLM 自带解码器",
        )
        self.add_argument("--checkpoint", type=Path)
        self.add_argument("--lclm-mode", choices=["compressed", "full_context"], default="compressed")
        self.add_argument("--enc-window", type=int, help="LatentPress 编码窗长，默认 512，0 表示整篇编码")
        add_longmemeval_pool_args(self)
        self.add_argument("--pool-checkpoint", help="LongMemEval 可答题池名称，默认使用当前 checkpoint")
        self.add_argument("--ratio", type=float, help="SDCC 固定保留比例，省略时动态预测")

    def parse_args(self, args=None, namespace=None):
        args = super().parse_args(args, namespace)
        if args.method != "lclm":
            if args.model_path is None:
                self.error(f"--model-path is required for {args.method}")
            if args.lclm_mode != "compressed":
                self.error("--lclm-mode full_context requires --method lclm")
        if args.method == "full_context":
            if args.checkpoint is not None:
                self.error("--checkpoint is not used with --method full_context")
        elif args.checkpoint is None:
            self.error(f"--checkpoint is required for {args.method}")
        if args.ratio is not None and (args.method != "sdcc" or not 0 < args.ratio <= 1):
            self.error("--ratio requires SDCC and a retention fraction in (0, 1]")
        if args.enc_window is not None and (args.method != "latentpress" or args.enc_window < 0):
            self.error("--enc-window requires --method latentpress and a nonnegative integer")
        return args


def diagnostic_settings(args):
    model = model_name(args.model_path) if args.model_path else "Qwen3-4B-Instruct-2507"
    settings = {
        "method": args.method,
        "checkpoint": model if args.method == "full_context" else checkpoint_name(args.method, args.checkpoint),
        "model": model,
        "ratio": args.ratio,
    }
    if getattr(args, "pool_checkpoint", None) is not None:
        settings["pool_checkpoint"] = validate_name(args.pool_checkpoint)
    if args.method == "full_context":
        compression = "full_context"
    elif args.method == "lclm":
        settings["lclm_mode"] = args.lclm_mode
        if args.lclm_mode == "full_context":
            compression = "full_context"
        else:
            config = args.checkpoint.expanduser() / "model_config.json"
            ratio = json.loads(config.read_text(encoding="utf-8"))["compression_ratio"]
            if type(ratio) is not int or ratio < 1:
                raise ValueError(f"{config}: compression_ratio must be a positive integer")
            compression = f"cr{ratio}"
    elif args.method == "latentpress":
        config = args.checkpoint.expanduser() / "config.json"
        factor = json.loads(config.read_text(encoding="utf-8"))["factor"]
        if type(factor) is not int or factor < 1:
            raise ValueError(f"{config}: factor must be a positive integer")
        enc_window = 512 if args.enc_window is None else args.enc_window
        if enc_window < 0 or enc_window % factor:
            raise ValueError("--enc-window must be zero or a positive multiple of factor")
        settings["enc_window"] = enc_window
        compression = f"cr{factor}" if enc_window == 512 else f"cr{factor}_w{enc_window}"
    elif args.method == "icae":
        compression = "cr4"
    else:
        compression = "dynamic" if args.ratio is None else f"ratio{args.ratio:g}"
    settings["compression"] = compression
    return settings


def _is_unique_id_list(ids):
    return (
        isinstance(ids, list)
        and all(isinstance(qid, str) for qid in ids)
        and len(ids) == len(set(ids))
    )


def load_question_pool(alignment_path, pools_dir, settings, max_questions=None):
    alignment_path = Path(alignment_path).expanduser()
    alignment = json.loads(alignment_path.read_text(encoding="utf-8"))
    checkpoint = settings.get("pool_checkpoint", settings["checkpoint"])
    target = pool_path(pools_dir, checkpoint)
    if not target.is_file():
        available = sorted(p.stem for p in target.parent.glob("*.json") if p.is_file())
        raise ValueError(
            f"{target.parent}: no answerable pool for checkpoint {checkpoint!r}. "
            f"Available checkpoints: {available}"
        )
    pool = json.loads(target.read_text(encoding="utf-8"))
    if pool.get("checkpoint") != checkpoint:
        raise ValueError(f"{target}: expected checkpoint {checkpoint!r}")
    for key in ("seed", "data_fingerprints"):
        if pool.get(key) is None or pool.get(key) != alignment.get(key):
            raise ValueError(f"{target}: {key} differs from alignment {alignment_path}")

    answerable = pool.get("answerable")
    if not answerable or not _is_unique_id_list(answerable):
        raise ValueError(f"{target}: answerable must be a nonempty list of unique question IDs")
    ids = answerable[:max_questions]
    if not ids:
        raise ValueError(f"{target}: no answerable questions selected")
    guards = alignment.get("guards")
    if not _is_unique_id_list(guards):
        raise ValueError(f"{alignment_path}: guards must be a list of unique question IDs")
    questions = alignment.get("questions")
    if not isinstance(questions, dict):
        raise ValueError(f"{alignment_path}: questions must be a mapping from question IDs")
    missing = sorted(set(ids + guards) - questions.keys())
    if missing:
        raise ValueError(f"{alignment_path}: missing questions for IDs {missing}")
    return alignment, ids


def diagnostic_variants(settings, distractors):
    if (
        distractors == 0
        or settings.get("lclm_mode") == "full_context"
        or settings.get("compression") == "full_context"
    ):
        return ("full",)
    return ("full", "text")
