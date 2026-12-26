"""Route 2 记忆耦合隐式循环阅读。"""

from importlib import import_module
from typing import TYPE_CHECKING

from .chunking import Chunk, chunk_text, honest_ecr
from .config import (
    DEFAULT_MODEL_PATH,
    FINE_PREFILL_MODES,
    STAGES,
    AdapterLoraConfig,
    ComputeConfig,
    DevConfig,
    EncodingConfig,
    ExpansionConfig,
    ExperimentConfig,
    ModelConfig,
    ModelLoraConfig,
    OnlineStageBObjectiveConfig,
    OnlineStageCObjectiveConfig,
    OptimizerConfig,
    RunConfig,
    SchedulerConfig,
    Stage0ObjectiveConfig,
    StageAObjectiveConfig,
    StageBObjectiveConfig,
    StageCObjectiveConfig,
    SwanLabConfig,
    TrainingConfig,
    TrainingDataConfig,
    TrainingLoopConfig,
    WrappingConfig,
    config_from_dict,
    config_to_dict,
    load_config,
    save_config,
)

if TYPE_CHECKING:
    from .engine import TrainingEngine
    from .memory import ContextMemory
    from .model import MemoryCoupledLatentLoopModel

__all__ = [
    "DEFAULT_MODEL_PATH",
    "FINE_PREFILL_MODES",
    "STAGES",
    "AdapterLoraConfig",
    "Chunk",
    "ComputeConfig",
    "ContextMemory",
    "DevConfig",
    "EncodingConfig",
    "ExpansionConfig",
    "ExperimentConfig",
    "MemoryCoupledLatentLoopModel",
    "ModelConfig",
    "ModelLoraConfig",
    "OnlineStageBObjectiveConfig",
    "OnlineStageCObjectiveConfig",
    "OptimizerConfig",
    "RunConfig",
    "SchedulerConfig",
    "Stage0ObjectiveConfig",
    "StageAObjectiveConfig",
    "StageBObjectiveConfig",
    "StageCObjectiveConfig",
    "SwanLabConfig",
    "TrainingConfig",
    "TrainingDataConfig",
    "TrainingEngine",
    "TrainingLoopConfig",
    "WrappingConfig",
    "chunk_text",
    "config_from_dict",
    "config_to_dict",
    "honest_ecr",
    "load_config",
    "save_config",
]

_LAZY_IMPORTS = {
    "ContextMemory": ".memory",
    "MemoryCoupledLatentLoopModel": ".model",
    "TrainingEngine": ".engine",
}


def __getattr__(name):
    if name not in _LAZY_IMPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_LAZY_IMPORTS[name], __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(globals().keys() | _LAZY_IMPORTS.keys())
