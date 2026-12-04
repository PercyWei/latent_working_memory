"""独立于实验版本的原始数据清洗。"""

from importlib import import_module


__all__ = ["clean_hotpotqa", "clean_two_wiki"]


def __getattr__(name):
    # 保留 python -m 单数据集入口，避免包初始化提前加载目标模块。
    if name in __all__:
        module = import_module(f".{name.removeprefix('clean_')}", __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
