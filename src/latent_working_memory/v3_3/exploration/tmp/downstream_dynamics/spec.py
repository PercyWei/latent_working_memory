"""下游动力学演化的设置、层视角和作答结局定义。"""

from dataclasses import dataclass

from benchmarks.vendor.locomo import normalize_answer
from latent_working_memory.v3_3.exploration.exp1_collapse_mechanism.dashboard import (
    SDCC_CHECKPOINT,
    _hex,
    _series_hue,
)


@dataclass(frozen=True)
class SettingSpec:
    key: str
    label: str
    short_label: str
    method: str
    checkpoint: str
    compression: str
    run_relpath: str
    details_relpath: str | None
    exp1_records_relpath: str | None
    sidebar_order: int
    spectrum_order: int


def _setting(
    spectrum_order, sidebar_order, key, label, short_label, method, checkpoint, compression
):
    model = f"{method}/{checkpoint}"
    details = records = None
    if key in ("icae_cr4", "sdcc_dynamic"):
        directory = (
            "artifacts/v3-3/exploration/exp1_collapse_mechanism/step1/"
            f"longmemeval/{model}/{compression}_chronological_s/s_kall_full_g0"
        )
        details = f"{directory}/details.jsonl"
        records = f"{directory}/records.jsonl"
    elif method != "full_context":
        details = (
            f"artifacts/reproductions/{method}/eval/{checkpoint}/"
            f"{compression}_longmemeval_s_cleaned/details.jsonl"
        )
    return SettingSpec(
        key=key,
        label=label,
        short_label=short_label,
        method=method,
        checkpoint=checkpoint,
        compression=compression,
        run_relpath=f"longmemeval/{model}/{compression}_s",
        details_relpath=details,
        exp1_records_relpath=records,
        sidebar_order=sidebar_order,
        spectrum_order=spectrum_order,
    )


DEFAULT_SETTINGS = (
    _setting(
        1, 1, "native_full", "原生纯文本基线", "原生基线",
        "full_context", "Qwen3-4B-Instruct-2507", "full_context",
    ),
    _setting(2, 3, "lclm_cr4", "LCLM cr4 (4×)", "LCLM 4×", "lclm", "0.6b-4b-LCLM-4x", "cr4"),
    _setting(3, 4, "lclm_cr8", "LCLM cr8 (8×)", "LCLM 8×", "lclm", "0.6b-4b-LCLM-8x", "cr8"),
    _setting(
        4, 5, "lclm_cr16", "LCLM cr16 (16×)", "LCLM 16×", "lclm", "0.6b-4b-LCLM-16x", "cr16",
    ),
    _setting(
        5, 8, "sdcc_r00625", "SDCC ratio0.0625 (16×)", "SDCC 16×",
        "sdcc", SDCC_CHECKPOINT, "ratio0.0625",
    ),
    _setting(
        6, 7, "sdcc_r0125", "SDCC ratio0.125 (8×)", "SDCC 8×",
        "sdcc", SDCC_CHECKPOINT, "ratio0.125",
    ),
    _setting(
        7, 6, "sdcc_r025", "SDCC ratio0.25 (4×)", "SDCC 4×", "sdcc", SDCC_CHECKPOINT, "ratio0.25",
    ),
    _setting(
        8, 2, "icae_cr4", "ICAE cr4 (4×)", "ICAE 4×",
        "icae", "qwen3-4b-instruct-2507_finetune-e2_mem128-cr4", "cr4",
    ),
    _setting(
        9, 9, "sdcc_dynamic", "SDCC dynamic (~2×)", "SDCC dyn", "sdcc", SDCC_CHECKPOINT, "dynamic",
    ),
)

COHORTS = {"answerable": "可答题", "guard": "不可答题", "all": "全部"}
DEEP_LAYERS = tuple(range(22, 30))
DEEP_VIEW_KEYS = ("L22–L29", "L24", "L22", "L23", "L25", "L26", "L27", "L28", "L29")
OUTCOME_ORDER = ("correct", "wrong_ans", "no_info", "repeat", "empty", "unlabeled")
OUTCOME_LABELS = {
    "correct": "答对",
    "wrong_ans": "错答",
    "no_info": "拒答",
    "repeat": "复读",
    "empty": "空串",
    "unlabeled": "参考基线",
}
OUTCOME_COLORS = {
    "correct": "#1b9e77",
    "wrong_ans": "#e68613",
    "no_info": "#7f8c8d",
    "repeat": "#d9383a",
    "empty": "#8c564b",
    "unlabeled": "#4c78a8",
}


def setting_color(spec: SettingSpec) -> str:
    """同方法固定色相，按压缩强度由深到浅。"""
    if spec.method == "lclm":
        hue = _series_hue("lclm", "0.6b-4b-LCLM-16x", "cr16")
        lightness = {"cr4": 0.33, "cr8": 0.49, "cr16": 0.65}[spec.compression]
    elif spec.method == "sdcc":
        hue = _series_hue("sdcc", SDCC_CHECKPOINT, "dynamic")
        lightness = {
            "dynamic": 0.30, "ratio0.25": 0.42, "ratio0.125": 0.54, "ratio0.0625": 0.66,
        }[spec.compression]
    else:
        hue = _series_hue(spec.method, spec.checkpoint, spec.compression)
        lightness = 0.40
    return _hex(hue, lightness)


def classify_outcome(detail_row, exp1_record=None) -> str:
    if detail_row is None:
        return "unlabeled"
    if (detail_row.get("autoeval_label") or {}).get("label"):
        return "correct"
    if exp1_record and exp1_record.get("budget_repetition"):
        return "repeat"
    hyp = (detail_row.get("hypothesis") or "").strip()
    if not hyp or (exp1_record and exp1_record.get("first_eos")):
        return "empty"
    if (exp1_record and exp1_record.get("template_refusal")) or (
        normalize_answer(hyp) == "no information available"
    ):
        return "no_info"
    if exp1_record is None:
        words = hyp.split()
        if len(words) >= 40:
            trigrams = set(zip(words, words[1:], words[2:]))
            if len(trigrams) / (len(words) - 2) < 0.2:
                return "repeat"
    return "wrong_ans"
