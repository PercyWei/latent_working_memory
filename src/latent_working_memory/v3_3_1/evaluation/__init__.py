"""v3.3.1 的独立评估入口。"""

from pathlib import Path

from benchmarks.musique.data import SPLIT_FILES


FINE_PREFILL_TAGS = {"independent": "indep", "s_independent": "s-indep", "s_chain": "s-chain"}
QA_BENCHMARK_IDS = {"locomo": "locomo", "qasper": "qasper_test", "longbench_qa": "longbench_qa"}


def qa_dataset_name(path: Path) -> str:
    if path.name == SPLIT_FILES["dev"]:
        return "musique_dev"
    if path.stem.casefold() in {"qa", "train", "dev", "test"}:
        return path.parent.name
    return path.stem
