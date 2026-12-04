"""路线一软压缩诊断实验的共用底座。"""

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
    if method == "sdcc":
        return validate_name(path.name)
    raise ValueError(f"unknown diagnostic method: {method}")


def model_name(model_path: str | Path) -> str:
    return validate_name(Path(model_path).expanduser().name)
