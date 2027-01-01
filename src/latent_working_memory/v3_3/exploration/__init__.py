"""路线一软压缩诊断实验的共用底座。"""

import argparse
import json
import math
from pathlib import Path
import re

ARTIFACT_ROOT = Path("artifacts/v3-3/exploration")
DEFAULT_ALIGNMENT = ARTIFACT_ROOT / "longmemeval_alignment.json"
DEFAULT_POOLS_DIR = ARTIFACT_ROOT / "pools"
POOL_KINDS = ("independent", "common")
REGIONS = ("sink_or_system", "evidence_soft", "distractor_soft", "question_suffix")
METHOD_ORDER = ("full_context", "lclm", "icae", "sdcc", "latentpress", "gmsa", "cocom", "pisco")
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
    if method == "gmsa":
        return validate_name(path.stem if path.suffix in {".bin", ".pt", ".safetensors"} else path.name)
    if method in {"sdcc", "lclm", "latentpress", "cocom", "pisco", "full_context"}:
        return validate_name(path.name)
    raise ValueError(f"unknown diagnostic method: {method}")


def model_name(model_path: str | Path) -> str:
    return validate_name(Path(model_path).expanduser().name)


def pool_path(pools_dir: str | Path, pool_name: str) -> Path:
    return Path(pools_dir).expanduser() / f"{validate_name(pool_name)}.json"


def longmemeval_pool_bucket(pool: str, pool_kind: str) -> str:
    if pool_kind == "independent":
        return "independent"
    if pool_kind != "common":
        raise ValueError(f"unknown pool_kind: {pool_kind!r}")
    if pool == "independent":
        raise ValueError("pool_name 'independent' is reserved for independent pools")
    return validate_name(pool)


def longmemeval_run_dirname(base_dirname: str, settings: dict) -> str:
    if settings["pool_kind"] == "independent" and settings["pool"] != settings["checkpoint"]:
        return f"{base_dirname}__pool-{validate_name(settings['pool'])}"
    return base_dirname


def longmemeval_run_dir(output_root: str | Path, settings: dict, base_dirname: str) -> Path:
    bucket = longmemeval_pool_bucket(settings["pool"], settings["pool_kind"])
    return (
        Path(output_root) / "longmemeval" / bucket / settings["method"] / settings["checkpoint"]
        / longmemeval_run_dirname(base_dirname, settings)
    )


def add_longmemeval_pool_args(parser):
    parser.add_argument("--alignment", type=Path, default=DEFAULT_ALIGNMENT)
    parser.add_argument("--pools-dir", type=Path, default=DEFAULT_POOLS_DIR)
    parser.add_argument("--pool", help="LongMemEval 题池名，默认使用当前 checkpoint，原生纯文本基线必填")


class DiagnosticParser(argparse.ArgumentParser):
    """实验 1–3 和 7 共用的模型与题池选项。"""

    def __init__(self, description):
        super().__init__(description=description, allow_abbrev=False)
        self.add_argument("--method", required=True, choices=METHOD_ORDER)
        self.add_argument(
            "--model-path", type=Path, help="除自带解码器的 LCLM 外均必填",
        )
        self.add_argument("--checkpoint", type=Path)
        self.add_argument("--lclm-mode", choices=["compressed", "full_context"], default="compressed")
        self.add_argument("--enc-window", type=int,
                          help="编码窗长，LatentPress 默认 512，GMSA 默认 0（整篇），COCOM 和 PISCO 默认 128")
        self.add_argument("--merge-size", type=int, help="GMSA 每组 token 数，默认 16")
        self.add_argument("--gmsa-lora-alpha", type=float, help="GMSA 编码器 LoRA 的 alpha")
        self.add_argument("--icae-compression-rate", type=int, help="ICAE 目标压缩率，默认 4")
        add_longmemeval_pool_args(self)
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
            if args.pool is None:
                self.error("--pool is required for full_context")
        elif args.checkpoint is None:
            self.error(f"--checkpoint is required for {args.method}")
        if args.ratio is not None and (args.method != "sdcc" or not 0 < args.ratio <= 1):
            self.error("--ratio requires SDCC and a retention fraction in (0, 1]")
        if args.enc_window is not None and (
            args.method not in {"latentpress", "gmsa", "cocom", "pisco"} or args.enc_window < 0
        ):
            self.error("--enc-window requires LatentPress, GMSA, COCOM or PISCO and a nonnegative integer")
        if args.merge_size is not None and (args.method != "gmsa" or args.merge_size < 1):
            self.error("--merge-size requires --method gmsa and a positive integer")
        alpha = args.gmsa_lora_alpha
        if alpha is not None and (args.method != "gmsa" or not math.isfinite(alpha) or alpha <= 0):
            self.error("--gmsa-lora-alpha requires --method gmsa and a finite positive value")
        if args.icae_compression_rate is not None and (
            args.method != "icae" or args.icae_compression_rate < 1
        ):
            self.error("--icae-compression-rate requires --method icae and a positive integer")
        return args


def diagnostic_settings(args):
    model = model_name(args.model_path) if args.model_path else "Qwen3-4B-Instruct-2507"
    settings = {
        "method": args.method,
        "checkpoint": model if args.method == "full_context" else checkpoint_name(args.method, args.checkpoint),
        "model": model,
        "ratio": args.ratio,
    }
    settings["pool"] = (
        validate_name(args.pool) if getattr(args, "pool", None) is not None else settings["checkpoint"]
    )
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
    elif args.method == "gmsa":
        merge_size = 16 if args.merge_size is None else args.merge_size
        enc_window = 0 if args.enc_window is None else args.enc_window
        if type(merge_size) is not int or merge_size < 1:
            raise ValueError("--merge-size must be a positive integer")
        if type(enc_window) is not int or enc_window < 0 or enc_window % merge_size:
            raise ValueError("--enc-window must be zero or a positive multiple of --merge-size")
        settings.update(merge_size=merge_size, enc_window=enc_window)
        if args.gmsa_lora_alpha is not None:
            settings["lora_alpha"] = args.gmsa_lora_alpha
        compression = f"cr{merge_size}" if enc_window == 0 else f"cr{merge_size}_w{enc_window}"
    elif args.method in {"cocom", "pisco"}:
        config = args.checkpoint.expanduser() / "config.json"
        compr_rate = json.loads(config.read_text(encoding="utf-8")).get("compr_rate")
        if type(compr_rate) is not int or compr_rate < 1:
            raise ValueError(f"{config}: compr_rate must be a positive integer")
        enc_window = 128 if args.enc_window is None else args.enc_window
        if args.method == "pisco":
            if type(enc_window) is not int or enc_window < compr_rate:
                raise ValueError("--enc-window must be an integer >= compr_rate")
        elif type(enc_window) is not int or enc_window < 1 or enc_window % compr_rate:
            raise ValueError("--enc-window must be a positive multiple of compr_rate")
        settings.update(compr_rate=compr_rate, enc_window=enc_window)
        compression = f"cr{compr_rate}" if enc_window == 128 else f"cr{compr_rate}_w{enc_window}"
    elif args.method == "icae":
        rate = getattr(args, "icae_compression_rate", None)
        if rate is not None:
            if type(rate) is not int or rate < 1:
                raise ValueError("--icae-compression-rate must be a positive integer")
            settings["icae_compression_rate"] = rate
        compression = f"cr{4 if rate is None else rate}"
    else:
        compression = "dynamic" if args.ratio is None else f"ratio{args.ratio:g}"
    settings["compression"] = compression
    return settings


def read_alignment(path: Path) -> dict:
    alignment = json.loads(path.read_text(encoding="utf-8"))
    keys = {"seed", "data_fingerprints", "guard_pool_size", "date_audit", "questions"}
    if not isinstance(alignment, dict) or alignment.keys() != keys:
        raise ValueError(f"{path}: expected alignment fields {sorted(keys)}")
    if type(alignment["seed"]) is not int:
        raise ValueError(f"{path}: seed must be an integer")
    fingerprints = alignment["data_fingerprints"]
    if (
        not isinstance(fingerprints, dict)
        or fingerprints.keys() != {"longmemeval_oracle", "longmemeval_s_cleaned"}
        or not all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in fingerprints.values())
    ):
        raise ValueError(f"{path}: expected Oracle and S SHA-256 data_fingerprints")
    if not isinstance(alignment["questions"], dict):
        raise ValueError(f"{path}: questions must be a mapping from question IDs")
    return alignment


def load_question_pool(alignment_path, pools_dir, settings, max_questions=None):
    alignment_path = Path(alignment_path).expanduser()
    alignment = read_alignment(alignment_path)
    pool_name = settings.get("pool", settings["checkpoint"])
    target = pool_path(pools_dir, pool_name)
    if not target.is_file():
        available = sorted(p.stem for p in target.parent.glob("*.json") if p.is_file())
        raise ValueError(
            f"{target.parent}: no question pool named {pool_name!r}. Available pools: {available}"
        )
    pool = json.loads(target.read_text(encoding="utf-8"))
    keys = {
        "pool_name", "pool_kind", "checkpoint", "seed", "data_fingerprints", "oracle_details",
        "answerable_count", "guard_count", "strata", "answerable", "guards",
    }
    if not isinstance(pool, dict) or pool.keys() != keys:
        raise ValueError(f"{target}: expected pool fields {sorted(keys)}")
    if pool["pool_name"] != pool_name:
        raise ValueError(f"{target}: expected pool_name {pool_name!r}")
    if pool["pool_kind"] not in POOL_KINDS:
        raise ValueError(f"{target}: expected pool_kind in {POOL_KINDS}")
    if pool["pool_kind"] == "independent":
        if pool["checkpoint"] != pool_name:
            raise ValueError(f"{target}: expected checkpoint {pool_name!r}")
        if not isinstance(pool["oracle_details"], str) or not pool["oracle_details"]:
            raise ValueError(f"{target}: independent pool requires oracle_details")
    else:
        longmemeval_pool_bucket(pool_name, "common")
        if pool["checkpoint"] is not None or pool["oracle_details"] is not None:
            raise ValueError(f"{target}: common pool requires null checkpoint and oracle_details")
    if type(pool["seed"]) is not int or pool["seed"] != alignment["seed"]:
        raise ValueError(f"{target}: seed differs from alignment {alignment_path}")
    if pool["data_fingerprints"] != alignment["data_fingerprints"]:
        raise ValueError(f"{target}: data_fingerprints differ from alignment {alignment_path}")

    for key, count_key, minimum in (("answerable", "answerable_count", 1), ("guards", "guard_count", 0)):
        ids, count = pool[key], pool[count_key]
        if (
            not isinstance(ids, list)
            or not all(isinstance(qid, str) and qid for qid in ids)
            or len(ids) != len(set(ids))
        ):
            raise ValueError(f"{target}: {key} must be a list of unique question IDs")
        if type(count) is not int or count < minimum or count != len(ids):
            raise ValueError(f"{target}: invalid {count_key} for {key}")
    answerable, guards = pool["answerable"], pool["guards"]
    if not set(answerable).isdisjoint(guards):
        raise ValueError(f"{target}: answerable and guards must be disjoint")
    missing = sorted(set(answerable + guards) - alignment["questions"].keys())
    if missing:
        raise ValueError(f"{alignment_path}: missing questions for IDs {missing}")
    if max_questions is not None and max_questions < 1:
        raise ValueError(f"{target}: no answerable questions selected")
    return alignment, answerable[:max_questions], guards, pool


def diagnostic_variants(settings, distractors):
    if (
        distractors == 0
        or settings.get("lclm_mode") == "full_context"
        or settings.get("compression") == "full_context"
    ):
        return ("full",)
    return ("full", "text")
