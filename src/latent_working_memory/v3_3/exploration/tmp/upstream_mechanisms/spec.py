"""上游分析沿用下游动力学的设置定义与配色，统一按基线、LCLM、SDCC、ICAE 排序。"""

from dataclasses import replace

from ..downstream_dynamics.spec import (
    COHORTS as COHORTS,
    DEFAULT_SETTINGS as _DOWNSTREAM_SETTINGS,
    SettingSpec as SettingSpec,
    setting_color as setting_color,
)
from .hist_spec import (
    ATTN_HIST_SCHEMES as ATTN_HIST_SCHEMES,
    DIST_PROFILE_BIN_SIZE as DIST_PROFILE_BIN_SIZE,
)

SETTING_ORDER = (
    "native_full",
    "lclm_cr4", "lclm_cr8", "lclm_cr16",
    "sdcc_dynamic", "sdcc_r025", "sdcc_r0125", "sdcc_r00625",
    "icae_cr4",
)
_BY_KEY = {setting.key: setting for setting in _DOWNSTREAM_SETTINGS}
DEFAULT_SETTINGS = tuple(
    replace(_BY_KEY[key], sidebar_order=index, spectrum_order=index)
    for index, key in enumerate(SETTING_ORDER, 1)
)

SHALLOW_LAYERS = tuple(range(0, 7))
RETRIEVAL_LAYERS = tuple(range(22, 30))
TOP_K = 10
POS_BIN_COUNT = 20
DIST_BIN_EDGES = (
    0, 1_000, 2_000, 4_000, 8_000, 12_000, 16_000,
    20_000, 24_000, 28_000, 32_000, 48_000, 64_000,
)
DIST_BIN_LABELS = (
    "0–1k", "1–2k", "2–4k", "4–8k", "8–12k", "12–16k",
    "16–20k", "20–24k", "24–28k", "28–32k", "32–48k", "48–64k", "64k+",
)
GEOMETRY_REGIONS = {"di": "干扰区", "ev": "证据区"}
GEOMETRY_REGION_FULL = {"di": "distractor", "ev": "evidence"}
GEOMETRY_REGION_SOURCE = {r: f"{name}_soft" for r, name in GEOMETRY_REGION_FULL.items()}

COUNTERFACTUAL_SPECS = (
    {
        "key": "l0_di_eff",
        "title": "L0 干扰区有效打分 di_eff",
        "caption": (
            "替换为纯文本后 L0 干扰区有效打分明显回落，说明异常竞争力来自软压缩干扰表示。"
        ),
        "short_title": "L0 di_eff",
        "full_name": "distractor_eff",
        "group_role": "上游",
        "format": ".2f",
    },
    {
        "key": "l06_di_v_raw",
        "title": "L0–L6 干扰区 V 偏置比（原始）di_v_raw",
        "caption": (
            "替换为纯文本后 L0–L6 干扰区 V 偏置比（原始）回落至纯文本常规水平，印证高 V 偏置源于软干扰。"
        ),
        "short_title": "L0–L6 di_v_raw",
        "full_name": "distractor_v_bias_raw",
        "group_role": "上游",
        "format": ".3f",
    },
    {
        "key": "l1_q_cos",
        "title": "L1 问题区方向余弦 q_cos",
        "caption": (
            "替换为纯文本后 L1 问题区相对 D=0 的方向余弦显著回升，说明浅层方向偏离由软干扰触发。"
        ),
        "short_title": "L1 q_cos",
        "full_name": "question_cos_vs_d0",
        "group_role": "下游",
        "format": ".3f",
    },
    {
        "key": "l7_q_norm_ratio",
        "title": "L7 问题区模长比 q_norm_ratio",
        "caption": (
            "替换为纯文本后 L7 问题区相对 D=0 的模长比回落至 1× 附近，说明中层尺度放大被同步消除。"
        ),
        "short_title": "L7 q_norm_ratio",
        "full_name": "question_norm_ratio_vs_d0",
        "group_role": "下游",
        "format": ".2f",
    },
)


def _column(key, label, title, full_name):
    return {"key": key, "label": label, "help": f"{title} · {full_name}"}


def _contrast_column(key, title):
    metric = next(m for m in COUNTERFACTUAL_SPECS if m["key"] == key)
    return _column(key, metric["short_title"], title, metric["full_name"])


def _window_columns(field, title, full_name):
    return (
        _column(f"{prefix}_{field}", f"{window} {field}", f"{window} {title}", full_name)
        for prefix, window in (("l16", "L1–L6"), ("l2229", "L22–L29"))
    )


OVERVIEW_SPECS = (
    _column("samples", "题数", "题数", "samples"),
    _column("l0_di_norm_ratio", "L0 di_norm_ratio", "L0 干扰区输入模长比（相对词表）",
            "distractor_norm_ratio_vs_vocab"),
    _contrast_column("l0_di_eff", "L0 干扰区有效打分"),
    _column("l0_di_beff", "L0 di_beff", "L0 干扰区仅偏置有效打分", "distractor_bias_only_eff"),
    _column("l0_di_top10_bias_lift", "L0 di_top10_bias_lift", "L0 干扰区 Top-10 偏置增量",
            "distractor_top10_bias_lift"),
    _column("l0_di_top10_res_lift", "L0 di_top10_res_lift", "L0 干扰区 Top-10 残差增量",
            "distractor_top10_residual_lift"),
    _column("l0_di_c10", "L0 di_c10", "L0 干扰区 Top-10 注意力占比", "distractor_top10_conc"),
    _contrast_column("l06_di_v_raw", "L0–L6 干扰区 V 偏置比（原始）"),
    _column("l06_di_v_debias", "L0–L6 di_v_debias", "L0–L6 干扰区 V 偏置比（去均值）",
            "distractor_v_bias_debias"),
    _column("l0_di_o_norm", "L0 di_o_norm", "L0 干扰区输出投影模长", "distractor_post_o_norm"),
    _column("l6_di_o_norm", "L6 di_o_norm", "L6 干扰区输出投影模长", "distractor_post_o_norm"),
    *_window_columns("di_k_erank", "干扰区 RoPE 前 Key 有效秩", "distractor_k_erank"),
    *_window_columns("di_k_cos", "干扰区 RoPE 前 Key 均值与 text 余弦", "distractor_k_cos_vs_text"),
    *_window_columns("di_k_p_global", "干扰区 RoPE 前 Key 均值能量比", "distractor_k_p_global"),
    _contrast_column("l1_q_cos", "L1 问题区方向余弦（相对 D=0）"),
    _contrast_column("l7_q_norm_ratio", "L7 问题区模长比（相对 D=0）"),
    _column("l0_di_mass", "L0 di_mass", "L0 干扰区注意力占比", "distractor_attn_mass"),
    _column("l0_di_jensen_gap", "L0 di_jensen_gap", "L0 干扰区 Jensen 差距", "distractor_jensen_gap"),
    _column("l06_di_cos_to_l0", "L0–L6 di_cos_to_l0", "L0–L6 干扰区相对 L0 方向余弦",
            "distractor_cos_to_l0"),
    _column("l0_di_vocab_angle", "L0 di_vocab_angle (°)", "L0 干扰区相对词表子空间夹角 (°)",
            "distractor_vocab_angle"),
    _column("vocab_mean_norm", "vocab_mean_norm", "词表平均模长", "vocab_mean_norm"),
    _column("l0_di_norm", "L0 di_norm", "L0 干扰区输入模长", "distractor_norm"),
    _column("l0_ev_norm", "L0 ev_norm", "L0 证据区输入模长", "evidence_norm"),
    _column("l0_ev_norm_ratio", "L0 ev_norm_ratio", "L0 证据区输入模长比（相对词表）",
            "evidence_norm_ratio_vs_vocab"),
    *_window_columns("ev_k_erank", "证据区 RoPE 前 Key 有效秩", "evidence_k_erank"),
    *_window_columns("ev_k_p_global", "证据区 RoPE 前 Key 均值能量比", "evidence_k_p_global"),
)
