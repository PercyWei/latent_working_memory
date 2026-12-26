"""配置常量与通用校验。"""

import math

DEFAULT_MODEL_PATH = "~/models/Qwen3-4B-Instruct-2507"
STAGES = ("stage0", "stage_a", "stage_b", "stage_c")
FINE_PREFILL_MODES = ("independent", "s_independent", "s_chain")
QA_LENGTHS = ("original", "4k", "8k", "8k-16k", "16k-32k")
MULTIHOP_SOURCES = ("musique", "hotpotqa", "2wiki")
SINGLEHOP_SOURCES = ("squad", "nq")
QA_SOURCES = MULTIHOP_SOURCES + SINGLEHOP_SOURCES


def _integer(name, value, minimum=1, maximum=math.inf):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")


def _number(name, value, minimum=0, maximum=math.inf, positive=False, exclusive_max=False):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or not minimum <= value <= maximum
        or (positive and value == 0)
        or (exclusive_max and value == maximum)
    ):
        raise ValueError(f"invalid {name}: {value!r}")


def _choice(name, value, choices):
    if value not in choices:
        raise ValueError(f"{name} must be one of {choices}")


def _text(name, value, optional=False):
    if optional and value is None:
        return
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _string_tuple(name, values):
    if not isinstance(values, (tuple, list)):
        raise ValueError(f"{name} must be a sequence of strings")
    for value in values:
        _text(name, value)
    return tuple(values)


def _validate_groups(config, types, optional=()):
    for name, cls in types.items():
        value = getattr(config, name)
        if value is None and name in optional:
            continue
        if type(value) is not cls:
            raise ValueError(f"{name} must be a {cls.__name__}")


def _validate_scoped_fields(config, stage, stage_defaults, scoped_fields):
    for name in sorted(scoped_fields):
        value = getattr(config, name)
        if name not in stage_defaults and value is not None:
            raise ValueError(f"{name} is forbidden in {stage}")
        if stage_defaults.get(name) is not None and value is None:
            raise ValueError(f"{name} is required in {stage}")
