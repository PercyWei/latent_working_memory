"""LongMemEval 四区探针的本地 Streamlit 看板。"""

import argparse
from collections import Counter
import json
from pathlib import Path

import streamlit as st

from latent_working_memory.dashboard_charts import (
    GROUPED_BAR_CONFIG,
    dashboard_section,
    interactive_bar_chart_spec,
    interactive_line_chart_spec,
    interactive_linked_line_grid_spec,
    linked_grid_panel_size,
    measure_container_width,
    reference_rule_layer,
    render_vega_chart,
)
from latent_working_memory.dashboard_sidebar import (
    sidebar_checkbox_card,
    sidebar_grouped_selector,
    sidebar_overview_card,
    sidebar_view_card,
)
from latent_working_memory.v3_3.exploration import REGIONS, compression_factor, run_order_key
from latent_working_memory.v3_3.exploration.exp1_collapse_mechanism.dashboard import _hex, _series_hue
from latent_working_memory.v3_3.exploration.exp7p_unified_xray_probe import EXPERIMENT_ARTIFACT_ROOT
from latent_working_memory.v3_3.exploration.exp7p_unified_xray_probe.summarize import (
    COHORTS,
    REGION_LABELS,
    REGION_PREFIX,
    SLICE_NAMES,
    _fmt,
    _phase_peak,
)


VIEWS = (
    "残差流（H）",
    "键（K）与打分偏置",
    "注意力（A）",
    "值（V）与输出投影（O）",
    "同题配对",
)
ATTN_METRICS = ("mass", "eff", "mean_logit", "jensen_gap")
K_METRICS = ("k_pre_rope_p_global", "k_pre_rope_erank_centered")
# 以汇总字段索引英文短名、中文图题和表格帮助文字。
REGION_METRICS = {
    "mass": (
        "mass", "注意力占比",
        "问题末位分给该区域的注意力权重之和，再对注意力头取平均。",
    ),
    "eff": (
        "eff", "有效打分",
        "各头区域 LSE 均值减去区域总位置数的自然对数。",
    ),
    "mean_logit": (
        "mean_logit", "平均 logit",
        "区域内可见位置的注意力 logit 算术平均，再对头平均。",
    ),
    "jensen_gap": (
        "jensen_gap", "Jensen 差距",
        "头均 LSE 减去可见位置数的自然对数，再减去平均 logit。",
    ),
    "k_pre_rope_p_global": (
        "k_p_global", "K 均值的能量占比",
        "RoPE 前各 KV 头 K 均值向量能量之和占 K 总平均能量的比例。",
    ),
    "k_pre_rope_erank_centered": (
        "k_erank", "中心化 K 的有效秩",
        "RoPE 前逐 KV 头计算中心化 K 协方差谱熵的指数，再对有效头平均。",
    ),
    "h_cos_vs_l0": (
        "h_cos_vs_l0", "各层输入 H 的余弦相似度",
        "当前层输入 H 与 L0 输入 H 在相同位置的余弦相似度，逐位置计算后取平均。",
    ),
    "v_r_bias_raw": (
        "v_bias_raw", "原始 V 偏置比",
        "在区域全部位置上，逐 KV 头计算 V 均值向量模长与 V 平均模长之比，再对头平均。",
    ),
    "post_o_norm": (
        "o_norm", "O 投影模长",
        "使用全序列归一化注意力权重汇总该区 V，拼接各头并经无偏置 O 投影后取 L2 模长。",
    ),
}
METRIC_SPECS = {
    **{
        f"{REGION_PREFIX[r]}_{metric}": (
            f"{REGION_PREFIX[r]}_{short}", title, f"{REGION_LABELS[r]}：{help_desc}",
        )
        for r in REGIONS
        for metric, (short, title, help_desc) in REGION_METRICS.items()
    },
    "norm_ratio_vs_vocab": (
        "l0_h_norm_ratio_vs_vocab", "L0 输入 H 的模长比",
        "各区 L0 输入 H 平均模长除以词表嵌入平均模长，按 sys / ev / di / ques 顺序排列。",
    ),
    "subspace_cos_vs_vocab": (
        "l0_h_subspace_cos_vs_vocab", "L0 输入 H 的子空间主夹角余弦",
        "分别对区域输入 H 与等权词表嵌入中心化，取前 16 主成分子空间的主夹角余弦均值"
        "（0 正交，1 重合），按 sys / ev / di / ques 顺序排列。",
    ),
    "final_last_ln_h_erank_centered": (
        "final_last_ln_h_erank", "最终输出的中心化有效秩",
        "最终归一化后的末位 H 跨有效题中心化协方差谱熵的指数，理论上限为有效题数 n − 1。",
    ),
    "final_last_ln_h_pair_cos": (
        "final_last_ln_h_pair_cos", "最终输出的异题余弦相似度",
        "最终归一化后的末位 H 在所有有效异题对上的平均余弦相似度。",
    ),
    "final_hidden_pairs": (
        "final_h_pairs", "有效异题对数",
        "排除最终末位 H 为零向量的题目后的有效异题对数。",
    ),
    "max_ques_h_norm_ratio": (
        "max_ques_h_norm_ratio_vs_d0", "问题区输入 H 的模长比峰值",
        "问题区输入 H 相对同题 D=0 full 的模长比先跨题平均，再取各层最大值及层号（含 L0）。",
    ),
    "vocab_baseline.mean_norm": (
        "vocab_mean_norm", "词表嵌入的平均模长",
        "词表中所有词条嵌入向量的等权平均 L2 模长。",
    ),
    "ques_h_cosine_vs_d0": (
        "ques_h_cos_vs_d0", "输入 H 的余弦相似度",
        "问题区输入 H 与同题同层 D=0 full 输入 H 的逐位置余弦相似度均值。",
    ),
    "ques_h_norm_ratio_vs_d0": (
        "ques_h_norm_ratio_vs_d0", "输入 H 的模长比",
        "问题区输入 H 平均模长与同题同层 D=0 full 平均模长之比。",
    ),
    "ques_h_attn_delta_cos_vs_d0": (
        "ques_h_attn_delta_cos_vs_d0", "Attn 写入 H 的余弦相似度",
        "当前条件与 D=0 full 的 Attn 写入增量 H_mid − H_in 的逐位置余弦相似度均值。",
    ),
    "ques_h_mlp_delta_cos_vs_d0": (
        "ques_h_mlp_delta_cos_vs_d0", "MLP 写入 H 的余弦相似度",
        "当前条件与 D=0 full 的 MLP 写入增量 H_out − H_mid 的逐位置余弦相似度均值。",
    ),
    "ques_h_attn_delta_norm_ratio_vs_d0": (
        "ques_h_attn_delta_norm_ratio_vs_d0", "Attn 写入 H 的模长比",
        "当前条件与 D=0 full 的 Attn 写入增量平均模长之比。",
    ),
    "ques_h_mlp_delta_norm_ratio_vs_d0": (
        "ques_h_mlp_delta_norm_ratio_vs_d0", "MLP 写入 H 的模长比",
        "当前条件与 D=0 full 的 MLP 写入增量平均模长之比。",
    ),
    "ques_last_ln_h_erank_centered": (
        "ques_last_ln_h_erank", "中心化有效秩",
        "各层经 input_layernorm 后的问题区末位输入 H 跨有效题中心化协方差谱熵的指数，"
        "理论上限为有效题数 n − 1。",
    ),
    "ques_last_ln_h_pair_cos": (
        "ques_last_ln_h_pair_cos", "异题余弦相似度",
        "各层经 input_layernorm 后的问题区末位输入 H 在所有有效异题对上的平均余弦相似度。",
    ),
    "ques_h_norm": (
        "ques_h_norm", "输入 H 的平均模长",
        "问题区各位置输入 H 的平均 L2 模长。",
    ),
    "ev_minus_di_eff": (
        "ev_minus_di_eff", "证据区与干扰区的有效打分差",
        "证据区有效打分减去干扰区有效打分。",
    ),
    "di_eff_bias_only": (
        "di_eff_bias", "仅保留 K 偏置时的有效打分",
        "用另一折估计的干扰区 K 均值重新旋转并计算的有效打分。",
    ),
    "di_mean_logit_bias_only": (
        "di_mean_logit_bias", "仅保留 K 偏置时的平均 logit",
        "用另一折估计的干扰区 K 均值重新打分计算的可见位置平均 logit。",
    ),
    "di_k_pre_rope_mean_cos_vs_text": (
        "di_k_mean_cos_vs_text", "full 与 text 的 K 均值余弦相似度",
        "同 D 下 full 与 text 干扰区 RoPE 前 K 均值向量的逐 KV 头余弦均值，记录在 full 条件下。",
    ),
    "di_c10": (
        "di_c10", "Top-10 注意力占比",
        "各头干扰区内注意力最高的 10 个位置占干扰区内部注意力总量的比例。",
    ),
    "di_r_eff": (
        "di_r_eff", "有效位置占比",
        "干扰区内注意力分布熵的指数除以可见位置数。",
    ),
    "di_top10_bias_lift": (
        "di_top10_bias_lift", "偏置项增量",
        "Top-10 位置偏置 logit 均值减去干扰区可见位置偏置 logit 均值。",
    ),
    "di_top10_residual_lift": (
        "di_top10_res_lift", "残差项增量",
        "Top-10 总 logit 增量减去偏置项增量。",
    ),
    "di_top10_head_jaccard": (
        "di_top10_jaccard", "跨头位置重合度",
        "不同注意力头 Top-10 位置集合的 Jaccard 相似度，按两头干扰区注意力占比乘积加权。",
    ),
    "di_top10_session_boundary_rate": (
        "di_top10_boundary_rate", "会话首尾位置占比",
        "Top-10 位置中落在会话首个或末个 token 上的比例。",
    ),
    "di_top10_mean_rel_distance": (
        "di_top10_rel_dist", "到问题末位的平均距离",
        "Top-10 位置到问题末位的平均 token 距离 T − j。",
    ),
    "di_v_r_bias_debias_mean": (
        "di_v_bias_debias", "去偏后的 V 偏置比",
        "D=all 下从本题干扰区 V 均值中移除沿另一折 V 均值方向的投影，剩余模长除以原始 V 平均模长。",
    ),
    "post_o_norm_all": (
        "o_norm_all", "全序列 O 投影模长",
        "四区加权汇总向量相加后经无偏置 O 投影得到的 L2 模长。",
    ),
    "phase_lift": (
        "phase_lift", "注意力富集倍数",
        "该槽位累计注意力权重除以均匀分配下的累计期望权重，1 倍为均匀基准。",
    ),
    "phase_mass": (
        "phase_mass", "累计注意力权重",
        "跨题累计分配到该槽位的干扰区内注意力权重。",
    ),
    "phase_exposure": (
        "phase_exposure", "均匀分配期望权重",
        "假设注意力在每题干扰区可见位置均匀分配时，该槽位的累计期望权重。",
    ),
}
CONDITIONS = ((0, "full"), (8, "full"), (8, "text"), ("all", "full"), ("all", "text"))
CONTRASTS = {"full_minus_text": "D=all · full − text", "dall_minus_d0": "full · D=all − D=0"}
DASHES = {"full": [1, 0], "text": [6, 4], "d0": [8, 3, 2, 3]}
METRIC_DASHES = {
    "full": ([1, 0], [5, 4], [2, 2]),
    "d0": ([8, 3, 2, 3], [5, 4], [2, 2]),
    "text": ([10, 4], [2, 2], [6, 2, 2, 2]),
}
METRIC_SHAPES = ("circle", "square", "triangle-up")
NO_POINTS = "当前筛选下暂无有效数据点。"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--input-root", type=Path, default=EXPERIMENT_ARTIFACT_ROOT,
                        help="实验产物目录或 summary.json 文件")
    return parser.parse_args(argv)


def _scan_runs(root):
    report = root / "report"
    directories = sorted({
        path.parent for name in ("plan.json", "done.json")
        for path in root.rglob(name)
        if not path.is_relative_to(report) and path.is_file()
    })
    complete, incomplete = {}, []
    for directory in directories:
        run = str(directory.relative_to(root))
        meta = [directory / name for name in ("plan.json", "done.json", "geometry.json")]
        if not all(path.is_file() for path in meta):
            incomplete.append(run)
            continue
        plan = json.loads(meta[0].read_text(encoding="utf-8"))
        files = [
            directory / name / file
            for name in plan["conditions"] for file in ("condition.json", "records.jsonl")
        ]
        if not all(path.is_file() for path in files):
            incomplete.append(run)
            continue
        complete[run] = max(path.stat().st_mtime_ns for path in (*meta, *files))
    return complete, incomplete


@st.cache_data(show_spinner="正在加载汇总数据…", max_entries=4)
def _load_summary_cached(report_path, size, mtime_ns):
    return json.loads(Path(report_path).read_text(encoding="utf-8"))


def load_dashboard_data(input_root):
    root = Path(input_root).expanduser().resolve()
    report = root if root.suffix == ".json" and not root.is_dir() else root / "report/summary.json"
    complete, incomplete = _scan_runs(root) if root.is_dir() else ({}, [])
    if not report.is_file():
        return {
            "summary_exists": False,
            "summary_path": str(report),
            "conditions": {},
            "geometry": {},
            "paired": [],
            "incomplete_runs": incomplete,
            "stale_runs": sorted(complete),
        }
    stat = report.stat()
    data = _load_summary_cached(str(report), stat.st_size, stat.st_mtime_ns)
    stale_runs = []
    if complete or incomplete:
        summarized = set(data["geometry"])
        stale_runs = sorted(
            (set(complete) ^ summarized)
            | {run for run, mtime in complete.items() if mtime > stat.st_mtime_ns}
        )
        data["incomplete_runs"] = incomplete
    return {**data, "summary_exists": True, "summary_path": str(report), "stale_runs": stale_runs}


def _condition_label(option):
    return f"D={option[0]} · {option[1]}"


def _entries(data, cohort):
    entries = []
    for key, item in data["conditions"].items():
        if cohort not in item["cohorts"]:
            continue
        path = Path(key)
        run = str(path.parent)
        geometry = data["geometry"][run]
        c = item["condition"]
        option = (c["distractors"], c["variant"])
        entries.append({
            **item["cohorts"][cohort], "run": run, "condition": c, "option": option,
            "geometry": geometry["conditions"][path.name][cohort],
            "vocab_norm": geometry["vocab_baseline"]["mean_norm"],
        })
    return sorted(entries, key=lambda e: (run_order_key(e["run"], e["condition"]), CONDITIONS.index(e["option"])))


def _run_labels(entries):
    """图例中省略重复的长路径，设置相同时保留运行标识。"""
    labels = {}
    for entry in entries:
        c = entry["condition"]
        if c["method"] == "full_context":
            labels[entry["run"]] = f"{c['model']} full_context · {c['source']}"
        else:
            comp = c["compression"]
            factor = compression_factor(comp)
            suffix = f" ({factor:g}×)" if factor is not None else ""
            labels[entry["run"]] = f"{_method_label(c['method'])} {comp}{suffix} · {c['source']}"
    counts = Counter(labels.values())
    return {run: label if counts[label] == 1 else run for run, label in labels.items()}


def _method_label(method):
    return {"full_context": "Full-context", "latentpress": "LatentPress"}.get(method, method.upper())


def _legend_run_titles(entries):
    """只在当前图的运行之间消歧，保留完整运行名供表格和 tooltip 使用。"""
    runs = {entry["run"]: entry for entry in entries}
    conditions = [entry["condition"] for entry in entries]
    models = {c["model"] for c in conditions if c.get("model")}
    sources = {c["source"] for c in conditions if c.get("source")}
    titles = {}
    for run, entry in runs.items():
        c = entry["condition"]
        method = c["method"]
        if method == "full_context":
            titles[run] = "Full-context" if len(models) <= 1 else f"{c['model']} full_context"
        else:
            comp = c["compression"]
            factor = compression_factor(comp)
            compression = f"{factor:g}×" if factor is not None else comp
            titles[run] = f"{_method_label(method)} {compression}"

    counts = Counter(titles.values())
    for run, entry in runs.items():
        c = entry["condition"]
        if counts[titles[run]] > 1 and c["method"] != "full_context":
            titles[run] = f"{_method_label(c['method'])} {c['compression']}"
        if len(sources) > 1 and c.get("source"):
            titles[run] += f" · {c['source']}"
    counts = Counter(titles.values())
    return {
        run: titles[run] if counts[titles[run]] == 1 else entry.get("run_label", entry["label"])
        for run, entry in runs.items()
    }


def _build_legend_text(items, multi_metric=False):
    """按实际绘出的 (序列键, 条目, 指标后缀) 生成行头和显示文本。"""
    run_titles = _legend_run_titles([entry for _, entry, _ in items])
    group_conditions = multi_metric and len(run_titles) == 1
    groups, variants = {}, {}
    for series, entry, _ in items:
        group = entry["label"] if group_conditions else entry["run"]
        groups.setdefault(group, []).append(series)
        c = entry["condition"]
        variants.setdefault(c["distractors"], set()).add(c["variant"])

    matrix = len(groups) > 1 and any(len(group) > 1 for group in groups.values())
    titles = {} if group_conditions else run_titles
    labels = {}
    for series, entry, suffix in items:
        parts = []
        if not matrix:
            parts.append(run_titles[entry["run"]])
        if "option" in entry:
            d, variant = entry["option"]
            if len(variants) > 1:
                parts.append(f"D={d}")
            if len(variants[d]) > 1:
                parts.append(variant)
        if matrix and group_conditions:
            titles[entry["label"]] = " · ".join(parts)
            labels[series] = suffix
        else:
            if suffix:
                parts.append(suffix)
            labels[series] = " · ".join(parts) or _condition_label(entry["option"])

    if not matrix:
        # 宽屏尽量排成一行，窄屏仍由公共组件按可用宽度折行。
        return {"legend_display_labels": labels, "legend_max_cols": len(items)}
    return {
        "legend_groups": list(groups.values()),
        "legend_group_titles": [titles[group] for group in groups],
        "legend_display_labels": labels,
    }


def _run_child_label(run, label, method):
    return label if label == run else label.removeprefix(f"{_method_label(method)} ")


def _series_color(c):
    method, comp, d = c["method"], c["compression"], c["distractors"]
    if method in ("lclm", "latentpress", "sdcc"):
        if method == "sdcc":
            hue = 0.08
            lightness = {
                "dynamic": 0.28, "ratio0.25": 0.38, "ratio0.125": 0.49, "ratio0.0625": 0.60,
            }.get(comp, 0.45)
        else:
            hue = (0.50 if method == "latentpress"
                   else _series_hue("lclm", "0.6b-4b-LCLM-16x", "cr16"))
            lightness = {"cr4": 0.33, "cr8": 0.47, "cr16": 0.60}.get(comp.partition("_w")[0], 0.45)
        lightness += {0: -0.10, 8: -0.04, "all": 0.0}[d]
        if c["variant"] == "text":
            lightness += 0.20
    else:
        hue = _series_hue(method, c["checkpoint"], comp)
        lightness = {0: 0.24, 8: 0.32, "all": 0.40}[d]
        if c["variant"] == "text":
            lightness += 0.26
    if c["source"] == "oracle":
        lightness += 0.04
    return _hex(hue, min(0.82, max(0.20, lightness)))


def _metric_spec(field, delta=False):
    short, title, help_desc = METRIC_SPECS[field]
    if delta:
        return f"Δ{short}", f"{title}差值", help_desc
    return short, title, help_desc


def _metric_columns(fields, delta=False, pct_fields=(), int_fields=(), text_fields=(),
                    contrast_label=None):
    columns = {}
    for field in fields:
        short, _, help_desc = _metric_spec(field, delta)
        if delta and contrast_label:
            help_desc = f"配对方向 {contrast_label} 下的差值（Δ 为展示标记）。{help_desc}"
        help_text = f"{help_desc} · {field}"
        if field in text_fields:
            columns[field] = st.column_config.TextColumn(short, help=help_text)
        else:
            fmt = "%d" if field in int_fields else "percent" if field in pct_fields else "%.4g"
            columns[field] = st.column_config.NumberColumn(short, format=fmt, help=help_text)
    return columns


def _render_caption(spec=None, read=None):
    lines = []
    if spec:
        lines.append(f"**定义**　{spec}")
    if read:
        lines.append(f"**解读**　{read}")
    if lines:
        st.caption("  \n".join(lines))


def _chart(entries, *fields, title=None, pct=False, reference=None, log=False, x="层号",
           bars=None, caption=None, read=None, delta=False, legend_labels=None):
    """默认绘制逐层曲线。柱状图由 bars 提供横轴各组对应的指标行。"""
    labels = {field: _metric_spec(field, delta)[0] for field in fields}
    heading = title or _metric_spec(fields[0], delta)[1]
    if len(fields) == 1:
        st.markdown(f"**{heading}（{labels[fields[0]]}）**")
    else:
        st.markdown(f"**{heading}**")
        st.caption(f"（{' / '.join(labels.values())}）")
    if log:
        observed = [row[key] for e in entries for row in e["layers"] for key in fields
                    if row[key] is not None]
        log = any(value > 0 for value in observed)
        if observed and not log:
            st.caption("当前范围没有正值，使用线性纵轴。")
        elif any(value <= 0 for value in observed):
            st.caption("对数纵轴仅显示正值。")
    points, colors, dashes, shapes, legend_items = [], {}, {}, {}, []
    order = {}
    multi_metric = bars is None and len(fields) > 1
    for entry in entries:
        c = entry["condition"]
        kind = "d0" if c["distractors"] == 0 else c["variant"]
        if bars is None:
            rows = {row["layer"]: row for row in entry["layers"]}
        else:
            rows = bars(entry)
            order.update(dict.fromkeys(rows))
        for index, (field, label) in enumerate(labels.items()):
            if multi_metric:
                suffix = legend_labels[index] if legend_labels is not None else label
                series = f"{entry['label']} · {suffix}"
            else:
                suffix = ""
                series = entry["label"]
            values = [{x: pos, "序列": series, "值": row[field]} for pos, row in rows.items()
                      if row is not None and row[field] is not None and (not log or row[field] > 0)]
            if not values:
                continue
            points.extend(values)
            colors[series] = _series_color(c)
            dashes[series] = (
                METRIC_DASHES[kind][index % len(METRIC_DASHES[kind])]
                if multi_metric else DASHES[kind]
            )
            if multi_metric:
                shapes[series] = METRIC_SHAPES[index % len(METRIC_SHAPES)]
            legend_items.append((series, entry, suffix))
    if not points:
        st.info(NO_POINTS)
        _render_caption(caption, read)
        return
    y = {"field": "值", "type": "quantitative", "title": None}
    fmt = ".4g"
    if pct:
        fmt = "+.1~%" if delta else ".1~%"
        y.update(scale={"zero": not delta}, axis={"format": fmt})
    elif bars is None:
        y["scale"] = {"type": "log"} if log else {"zero": False}
    tooltip = [
        {"field": "序列"}, {"field": x},
        {"field": "值", "type": "quantitative", "format": fmt},
    ]
    description = f"横轴为{x}，纵轴为{heading}（{' / '.join(labels.values())}）；字段：{'、'.join(fields)}"
    if log:
        description += "，对数刻度，仅显示正值"
    options = {
        "y": y, "colors": colors, "tooltip": tooltip, **_build_legend_text(legend_items, multi_metric),
        "y_references": () if reference is None else (reference,),
    }
    if bars is None:
        spec = interactive_line_chart_spec(
            x={"field": x, "type": "quantitative", "title": None, "scale": {"zero": False},
               "axis": {"format": "d", "tickMinStep": 1, "labelExpr": "'L' + datum.label"}},
            dashes=dashes, shapes=shapes if multi_metric else None, **options,
        )
        spec["description"] = description
    else:
        spec = interactive_bar_chart_spec(
            x={"field": x, "type": "nominal", "title": None, "sort": list(order),
               "axis": {"labelAngle": 0, "title": None}},
            description=description, **options,
        )
    render_vega_chart(points, spec)
    _render_caption(caption, read)


def _linked_region_grid(entries, metric, pct=False, reference=None):
    short, title, _ = REGION_METRICS[metric]
    panels = {r: f"{REGION_LABELS[r]}（{REGION_PREFIX[r]}_{short}）" for r in REGIONS}
    points = [
        {"区域": panels[r], "层号": row["layer"], "序列": entry["label"], "值": value}
        for r in REGIONS for entry in entries for row in entry["layers"]
        if (value := row[f"{REGION_PREFIX[r]}_{metric}"]) is not None
    ]
    if not points:
        st.info(NO_POINTS)
        return
    series = {point["序列"] for point in points}
    colors, dashes, legend_items = {}, {}, []
    for entry in entries:
        label = entry["label"]
        if label not in series:
            continue
        c = entry["condition"]
        colors[label] = _series_color(c)
        dashes[label] = DASHES["d0" if c["distractors"] == 0 else c["variant"]]
        legend_items.append((label, entry, ""))

    y = {"field": "值", "type": "quantitative", "title": None, "scale": {"zero": pct}}
    if pct:
        y["axis"] = {"format": ".1~%"}
    container_width = measure_container_width(f"exp7p-grid-{metric}")
    panel_width, panel_height = linked_grid_panel_size(container_width, columns=2)
    spec = interactive_linked_line_grid_spec(
        x={"field": "层号", "type": "quantitative", "title": None,
           "scale": {"zero": False, "nice": False},
           "axis": {"format": "d", "tickMinStep": 1, "labelExpr": "'L' + datum.label"}},
        y=y, colors=colors, dashes=dashes,
        **_build_legend_text(legend_items),
        panel_order=list(panels.values()),
        panel_width=panel_width, panel_height=panel_height,
        y_references=() if reference is None else (reference,),
        tooltip=[
            {"field": "区域"}, {"field": "序列"}, {"field": "层号"},
            {"field": "值", "type": "quantitative", "format": ".1~%" if pct else ".4g"},
        ],
        description=f"横轴为层号，纵轴为{title}；字段：{metric}",
    )
    # 较宽的纵轴标签会扩展 SVG 的留白，避免背景遮住卡片右边框。
    spec["background"] = "transparent"
    render_vega_chart(points, spec, width="content")


def _l0_regions(entry):
    return {REGION_LABELS[name]: entry["geometry"]["l0_hidden"][name] for name in REGIONS}


def _summary_table(entries):
    l0_fields = ("norm_ratio_vs_vocab", "subspace_cos_vs_vocab")
    table = []
    for entry in entries:
        peak = entry["max_ques_h_norm_ratio"]
        regions = _l0_regions(entry).values()
        table.append({
            "运行": entry["run_label"], "条件": _condition_label(entry["option"]),
            "题数": entry["samples"],
            "final_last_ln_h_erank_centered": entry["final_last_ln_h_erank_centered"],
            "final_last_ln_h_pair_cos": entry["final_last_ln_h_pair_cos"],
            "final_hidden_pairs": entry["final_hidden_pairs"],
            "max_ques_h_norm_ratio": f"L{peak['layer']} · {peak['value']:.4g}" if peak else "—",
            "vocab_baseline.mean_norm": entry["vocab_norm"],
            **{field: " / ".join(_fmt(r[field]) if r else "—" for r in regions)
               for field in l0_fields},
        })
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "运行": st.column_config.TextColumn(pinned=True),
        "条件": st.column_config.TextColumn(help="干扰会话数与输入变体 · condition"),
        "题数": st.column_config.NumberColumn(help="当前题群的题数 · samples"),
        **_metric_columns((
            "final_last_ln_h_erank_centered", "final_last_ln_h_pair_cos", "final_hidden_pairs",
            "max_ques_h_norm_ratio", "vocab_baseline.mean_norm", *l0_fields,
        ), text_fields=("max_ques_h_norm_ratio", *l0_fields), int_fields=("final_hidden_pairs",)),
    })


def _residual(entries):
    with dashboard_section("四区输入 H 几何"):
        with st.container(border=True):
            st.markdown("**与词表的比较**")
            st.caption("以词表等权嵌入为基准。")
            left, right = st.columns(2)
            with left:
                _chart(entries, "norm_ratio_vs_vocab", x="区域", bars=_l0_regions, reference=1.0)
            with right:
                _chart(
                    entries, "subspace_cos_vs_vocab", x="区域", bars=_l0_regions,
                    caption="中心化前 16 主成分子空间的主夹角余弦均值。",
                    read="`→ 1` 主子空间重合；`→ 0` 近似正交（无负值）。",
                )
        with st.container(border=True):
            st.markdown("**与 L0 输入 H 的比较**")
            st.caption("逐位置计算当前层输入 H 与 L0 输入 H 的余弦相似度，再对位置和题目取平均。")
            st.markdown(f"**{REGION_METRICS['h_cos_vs_l0'][1]}**")
            _linked_region_grid(entries, "h_cos_vs_l0", reference=0)
    with dashboard_section("问题区 H 演化"):
        with st.container(border=True):
            st.markdown("**与同题 D=0 full 的比较**")
            st.caption("同层对齐；模长比取两组平均模长之比，余弦相似度逐位置平均。"
                       "Attn 写入增量 ΔH_attn = H_mid − H_in，MLP 写入增量 ΔH_mlp = H_out − H_mid。")
            left, right = st.columns(2)
            with left:
                _chart(entries, "ques_h_norm_ratio_vs_d0", reference=1.0)
            with right:
                _chart(entries, "ques_h_cosine_vs_d0", reference=1.0)
            left, right = st.columns(2)
            with left:
                _chart(entries, "ques_h_attn_delta_norm_ratio_vs_d0", "ques_h_mlp_delta_norm_ratio_vs_d0",
                       title="Attn / MLP 写入 H 的模长比", reference=1.0, legend_labels=("Attn", "MLP"))
            with right:
                _chart(entries, "ques_h_attn_delta_cos_vs_d0", "ques_h_mlp_delta_cos_vs_d0",
                       title="Attn / MLP 写入 H 的余弦相似度", reference=1.0, legend_labels=("Attn", "MLP"))
        last_entries = []
        max_layer = 0
        for entry in entries:
            depth = len(entry["geometry"]["ques_last_ln_h_pair_cos"])
            max_layer = max(max_layer, depth - 1)
            layers = entry["layers"].copy()
            final_cos = entry["final_last_ln_h_pair_cos"]
            final_erank = entry["final_last_ln_h_erank_centered"]
            if (layers and layers[-1]["layer"] == depth - 1
                    and (final_cos is not None or final_erank is not None)):
                layers.append({
                    "layer": depth, "ques_last_ln_h_pair_cos": final_cos,
                    "ques_last_ln_h_erank_centered": final_erank,
                })
            last_entries.append({**entry, "layers": layers})
        with st.container(border=True):
            st.markdown("**不同题目的末位归一化输入 H**")
            st.caption(
                f"取问题区最后一个 token 处每层（L0–L{max_layer}）input_layernorm 后的残差流 H；"
                f"L{max_layer + 1} 表示最终 norm 后的输出"
                "（对应 final_last_ln_h_erank / final_last_ln_h_pair_cos）。"
            )
            left, right = st.columns(2)
            with left:
                _chart(
                    last_entries, "ques_last_ln_h_erank_centered",
                    caption="中心化协方差谱熵的指数，理论上限为有效题数 n − 1。",
                    read="`↑` 各题占用越多独立方向，区分度越高；`↓` 差异集中在少数方向，趋向低维坍缩。",
                )
            with right:
                _chart(last_entries, "ques_last_ln_h_pair_cos", reference=0)
        with st.container(border=True):
            log = st.checkbox("使用对数纵轴")
            _chart(entries, "ques_h_norm", log=log)


def _paired(data, runs, cohort, layer_range):
    pairs = [pair for pair in data["paired"] if cohort in pair["cohorts"]
             and str(Path(pair["target"]).parent) in runs]
    if not pairs:
        st.info("当前筛选下暂无同题配对记录。")
        return
    options = [key for key in CONTRASTS if any(p["contrast"] == key for p in pairs)]
    if "full_minus_text" not in options:
        st.info("当前运行没有 D=all 的 full − text 配对。")
    contrast = st.selectbox("配对方向", options, format_func=CONTRASTS.__getitem__)
    st.caption("逐题、逐层作差后取均值。")
    entries = []
    for pair in pairs:
        if pair["contrast"] != contrast:
            continue
        run = str(Path(pair["target"]).parent)
        stats = pair["cohorts"][cohort]
        entries.append({
            **stats, "run": run, "label": runs[run],
            "condition": data["conditions"][pair["target"]]["condition"],
            "layers": stats["layers"][layer_range[0]:layer_range[1] + 1],
        })
    run_order = {run: i for i, run in enumerate(runs)}
    entries.sort(key=lambda e: run_order[e["run"]])

    left, right = st.columns(2)
    with left:
        _chart(entries, "ev_eff", "di_eff", "ev_minus_di_eff",
               title="有效打分差值", delta=True, reference=0,
               legend_labels=("Δev", "Δdi", "Δ(ev−di)"))
    with right:
        _chart(entries, "ev_mass", "di_mass", title="注意力占比差值", delta=True, pct=True,
               reference=0, legend_labels=("Δev", "Δdi"))
    left, right = st.columns(2)
    with left:
        _chart(entries, "post_o_norm_all", delta=True, reference=0)
    with right:
        _chart(entries, "di_c10", title="干扰区 Top-10 注意力占比差值", delta=True, pct=True, reference=0)
    fields = [
        *(f"{REGION_PREFIX[r]}_{metric}" for metric in ("eff", "mass") for r in REGIONS),
        "ev_minus_di_eff", "post_o_norm_all", "di_c10",
    ]
    table = [
        {"运行": e["label"], "配对题数": e["samples"], "层段": name,
         **{field: row[field] for field in fields}}
        for e in entries for name in SLICE_NAMES if (row := e["slices"][name]) is not None
    ]
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "运行": st.column_config.TextColumn(pinned=True),
        "配对题数": st.column_config.NumberColumn(help="两条件下的同题配对数 · samples"),
        "层段": st.column_config.TextColumn(help="层段内各层等权平均 · slices"),
        **_metric_columns(fields, delta=True, contrast_label=CONTRASTS[contrast],
                          pct_fields=(*(f"{REGION_PREFIX[r]}_mass" for r in REGIONS), "di_c10")),
    })


def _keys(entries):
    with dashboard_section("四区 K 几何", caption="K 在 RoPE 前统计，合并当前题群全部 token 后计算。"):
        metric = st.radio("四区 K 指标", K_METRICS, format_func=lambda k: REGION_METRICS[k][1],
                          horizontal=True, label_visibility="collapsed")
        _linked_region_grid(entries, metric, pct=metric == "k_pre_rope_p_global")
        if metric == "k_pre_rope_p_global":
            _render_caption(
                "均值平方模长占 K 总平均平方模长的比例（跨 KV 头求和后相除）。",
                "`↑` 公共偏置主导，各位置趋同；`↓` 各位置分散，个体差异主导。",
            )
        elif metric == "k_pre_rope_erank_centered":
            _render_caption(
                "逐 KV 头去均值后求中心化协方差谱熵的指数，再对头平均（上限不超过单头维度）。",
                "`↑` 去偏后差异展开在越多独立方向；`↓` 差异集中在少数方向，趋向低维坍缩。",
            )
    with dashboard_section("干扰区 K 均值方向"):
        _chart(
            entries, "di_k_pre_rope_mean_cos_vs_text", reference=1.0,
            caption="同 D 下比较 full 与 text 干扰区 RoPE 前 K 均值方向，逐 KV 头平均。",
            read="`→ 1` 方向一致；`≈ 0` 近似正交；`< 0` 方向相反。",
        )
    with dashboard_section(
        "干扰区 K 偏置对打分的影响",
        caption="D=all 下用另一折估计的 K 均值重新旋转并打分；raw 为原始结果，bias 为仅保留 K 偏置的结果。",
    ):
        left, right = st.columns(2)
        with left:
            _chart(entries, "di_eff", "di_eff_bias_only", title="有效打分", legend_labels=("raw", "bias"))
        with right:
            _chart(entries, "di_mean_logit", "di_mean_logit_bias_only", title="平均 logit",
                   legend_labels=("raw", "bias"))


def _phase(entries, layer_range):
    choices = {}
    for entry in entries:
        phase = entry["geometry"]["distractor_phase_lift"]
        if phase["phase_period"] is None:
            continue
        layers = {
            int(i): row for i, row in phase["layers"].items()
            if layer_range[0] <= int(i) <= layer_range[1]
            and any(lift is not None for lift in row["phase_lift"])
        }
        if layers:
            choices[entry["label"]] = (entry, phase, layers)
    if not choices:
        st.info("当前选中条件无周期槽位相位数据。原生纯文本（full_context）、SDCC、LCLM full_context "
                "和整篇编码的 LatentPress 均无固定槽位周期。")
        return

    left, right = st.columns([2, 1])
    selected = left.selectbox("实验条件", list(choices))
    entry, phase, layers = choices[selected]
    peak, peak_layer, peak_slot = _phase_peak(layers)
    indices = sorted(layers)
    layer = right.selectbox("层号", indices, index=indices.index(peak_layer),
                            format_func=lambda i: f"L{i}")
    kind, period, lift, location = st.columns(4)
    kind.metric("相位类型", phase["phase_kind"])
    period.metric("周期长度", phase["phase_period"])
    lift.metric("所选范围最高富集倍数", f"{peak:.4g}")
    location.metric("峰值位置", f"L{peak_layer} · 槽位 {peak_slot}")

    row = layers[layer]
    slots = [
        {"phase_slot": slot, "phase_lift": value, "phase_mass": row["phase_mass"][slot],
         "phase_exposure": row["phase_exposure"][slot]}
        for slot, value in enumerate(row["phase_lift"]) if value is not None
    ]
    short, title, _ = METRIC_SPECS["phase_lift"]
    st.markdown(f"**L{layer} 各槽位{title}（{short}）**")
    render_vega_chart(slots, {
        "description": f"L{layer} 横轴为周期内槽位 phase_slot，纵轴为{title}（{short}），均匀分布基准为 1",
        "height": 260,
        "layer": [
            {"mark": {"type": "bar", "color": _series_color(entry["condition"])},
             "encoding": {
                 "x": {"field": "phase_slot", "type": "ordinal", "title": None,
                       "scale": {"domain": list(range(phase["phase_period"])), "paddingInner": 0.1},
                       "axis": {"labelAngle": 0, "labelOverlap": "greedy", "tickMinStep": 1}},
                 "y": {"field": "phase_lift", "type": "quantitative", "title": None},
                 "tooltip": [{"field": key, "type": "quantitative",
                              "format": "d" if key == "phase_slot" else ".4g"} for key in slots[0]],
             }},
            reference_rule_layer("y", 1.0),
        ],
        "config": {"view": {"stroke": None}, **GROUPED_BAR_CONFIG},
    })
    _render_caption(
        "累计注意力权重除以均匀分配下的累计期望权重。",
        "`> 1` 该相位被偏好聚集；`= 1` 均匀基准；`< 1` 被抑制。",
    )
    st.markdown(f"**L{layer} {title}最高的 10 个槽位**")
    table = sorted(slots, key=lambda s: s["phase_lift"], reverse=True)[:10]
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "phase_slot": st.column_config.NumberColumn(
            "槽位", pinned=True, help="周期内槽位编号 · phase_lift 数组下标",
        ),
        **_metric_columns(("phase_lift", "phase_mass", "phase_exposure")),
    })


def _attention(entries, layer_range):
    with dashboard_section("四区注意力分配"):
        metric = st.radio("四区注意力指标", ATTN_METRICS, format_func=lambda k: REGION_METRICS[k][1],
                          horizontal=True, label_visibility="collapsed")
        _linked_region_grid(
            entries, metric, pct=metric == "mass",
            reference=0 if metric in ("eff", "mean_logit", "jensen_gap") else None,
        )
        if metric == "eff":
            _render_caption("头均 LSE − ln(总位置数)，以区域总位置数归一化。")
        elif metric == "jensen_gap":
            _render_caption(
                "头均 LSE − ln(可见位置数) − 平均 logit，仅计入可见位置。",
                "`↑` 注意力越集中在少数高分位置；`≈ 0` 各位置 logit 越均匀。",
            )
    with dashboard_section("干扰区注意力集中度", caption="各头按分给干扰区的注意力占比加权。"):
        left, right = st.columns(2)
        with left:
            _chart(entries, "di_c10", pct=True, caption="分母为干扰区内部注意力总量。")
        with right:
            _chart(
                entries, "di_r_eff", pct=True,
                caption="exp(熵) / 可见位置数。",
                read="`↑` 注意力在干扰区内分布越均匀；`↓` 越集中在极少数位置。",
            )
    with dashboard_section(
        "干扰区 Top-10 位置分析",
        caption="各头分别取原始 logit 最高的 10 个可见位置；头间按干扰区注意力占比加权，头对按乘积加权。",
    ):
        left, right = st.columns(2)
        with left:
            _chart(entries, "di_top10_bias_lift", "di_top10_residual_lift",
                   title="logit 增量分解", reference=0,
                   caption="增量为 Top-10 均值减干扰区可见位置均值；残差项 = 总增量 − 偏置项。",
                   legend_labels=("bias", "res"))
        with right:
            _chart(entries, "di_top10_head_jaccard", pct=True)
        left, right = st.columns(2)
        with left:
            _chart(entries, "di_top10_session_boundary_rate", pct=True)
        with right:
            _chart(entries, "di_top10_mean_rel_distance", caption="从问题末位向前计算 T − j（单位：token）。")
    with dashboard_section("干扰区槽位相位分布"):
        _phase(entries, layer_range)


def _values_and_output(entries):
    with dashboard_section(
        "四区 V 偏置比",
        caption="四区展示原始 V 偏置比；逐 KV 头计算 V 均值向量模长与 V 平均模长之比。",
    ):
        _linked_region_grid(entries, "v_r_bias_raw", pct=True)
        _render_caption(read="`→ 1` 各位置 V 方向高度一致（公共偏置强）；`→ 0` 方向分散相互抵消。")
        _chart(entries, "di_v_r_bias_raw", "di_v_r_bias_debias_mean", title="干扰区 V 偏置比",
               pct=True,
               caption="D=all 下，debias 从本题 V 均值中移除沿另一折 V 均值方向的投影，分母沿用原始 V 平均模长。",
               read="`debias` 越低于 `raw`，说明跨题共享的 V 静态偏置越强。",
               legend_labels=("raw", "debias"))
    with dashboard_section(
        "四区与全序列的 O 投影模长",
        caption="四区共用全序列归一化注意力权重；全序列结果先将四区向量相加再投影。",
    ):
        _linked_region_grid(entries, "post_o_norm")
        log = st.checkbox("全序列图使用对数纵轴")
        _chart(entries, "post_o_norm_all", log=log)
    with dashboard_section("V 与 O 的分层汇总"):
        pct_fields = (
            *(f"{REGION_PREFIX[r]}_v_r_bias_raw" for r in REGIONS),
            "di_v_r_bias_debias_mean",
        )
        fields = [
            *pct_fields,
            *(f"{REGION_PREFIX[r]}_post_o_norm" for r in REGIONS),
            "post_o_norm_all",
        ]
        table = [
            {"运行": e["run_label"], "条件": _condition_label(e["option"]), "层段": name,
             **{field: row[field] for field in fields}}
            for e in entries for name in SLICE_NAMES if (row := e["slices"][name]) is not None
        ]
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "运行": st.column_config.TextColumn(pinned=True),
            "条件": st.column_config.TextColumn(help="干扰会话数与输入变体 · condition"),
            "层段": st.column_config.TextColumn(help="层段内各层等权平均 · slices"),
            **_metric_columns(fields, pct_fields=pct_fields),
        })


def main(argv=None):
    args = parse_args(argv)
    st.set_page_config(page_title="exp7p · 四区统一探针", layout="wide")
    st.title("exp7p · 四区统一探针")
    overview = sidebar_overview_card()
    data = load_dashboard_data(args.input_root)
    if not data["summary_exists"]:
        overview.caption("数据源 · summary.json（缺失）")
        if data["stale_runs"]:
            overview.info("待汇总的已完成运行\n\n" + "\n\n".join(f"`{run}`" for run in data["stale_runs"]))
        if data["incomplete_runs"]:
            overview.warning("未完成运行\n\n" + "\n\n".join(f"`{run}`" for run in data["incomplete_runs"]))
        st.info(f"未找到汇总文件 `{data['summary_path']}`。看板仅读取 `summary.json`，请先运行 `summarize` 生成汇总。")
        return

    overview.caption(
        "数据源 · summary.json  \n"
        f"{len(data['geometry'])} 个运行 · {len(data['conditions'])} 个条件"
    )
    if data["stale_runs"]:
        overview.warning(
            "以下运行与 summary.json 不同步，请运行 `summarize` 更新\n\n"
            + "\n\n".join(f"`{run}`" for run in data["stale_runs"])
        )
    if data["incomplete_runs"]:
        overview.warning("未完成运行\n\n" + "\n\n".join(f"`{run}`" for run in data["incomplete_runs"]))
    cohorts = [name for name in COHORTS if any(
        name in item["cohorts"] for item in data["conditions"].values()
    )]
    if not cohorts:
        st.info("当前汇总文件中暂无已完成的实验数据。")
        return

    view = sidebar_view_card(VIEWS, label="看板视图")
    cohort = sidebar_view_card(cohorts, label="题群", format_func=COHORTS.__getitem__)
    entries = _entries(data, cohort)
    run_methods = {e["run"]: e["condition"]["method"] for e in entries}
    available_runs = list(run_methods)
    run_labels = _run_labels(entries)
    runs = sidebar_grouped_selector(
        items=available_runs,
        title="运行",
        group_key_fn=run_methods.__getitem__,
        group_label_fn=_method_label,
        item_label_fn=run_labels.__getitem__,
        child_label_fn=lambda run: _run_child_label(run, run_labels[run], run_methods[run]),
        key_fn=lambda run: f"run:{run}",
        help_fn=lambda run: None if run_labels[run] == run else run,
        key_prefix="exp7p-run",
        footer_fn=lambda chosen: f"当前选中 · {len(chosen)} / {len(available_runs)} 个运行",
    )
    if not runs:
        st.info("请勾选至少一个运行。")
        return
    entries = [e for e in entries if e["run"] in runs]
    labels = _run_labels(entries)
    options = [option for option in CONDITIONS if any(e["option"] == option for e in entries)]
    selected = sidebar_checkbox_card("干扰与变体", options, "option", _condition_label, bulk_actions=True)
    entries = [e for e in entries if e["option"] in selected]
    if not entries:
        st.info("请勾选至少一个干扰与变体条件。")
        return
    last = max(e["layers"][-1]["layer"] for e in entries)
    layer_range = (0, 0)
    with st.sidebar.container(border=True):
        st.markdown("**层号范围**")
        if last > 0:
            layer_range = st.slider("层号范围", 0, last, (0, last), format="L%d", label_visibility="collapsed")
        else:
            st.caption("仅 L0")
    for entry in entries:
        label = _condition_label(entry["option"])
        entry["run_label"] = labels[entry["run"]]
        entry["label"] = f"{entry['run_label']} · {label}" if len(runs) > 1 else label
        entry["layers"] = entry["layers"][layer_range[0]:layer_range[1] + 1]

    with st.expander("实验摘要", expanded=False):
        st.caption("L0 指标按 sys / ev / di / ques 顺序排列。")
        _summary_table(entries)

    if view == VIEWS[0]:
        _residual(entries)
    elif view == VIEWS[1]:
        _keys(entries)
    elif view == VIEWS[2]:
        _attention(entries, layer_range)
    elif view == VIEWS[3]:
        _values_and_output(entries)
    else:
        with dashboard_section("同题配对比较"):
            _paired(data, labels, cohort, layer_range)


if __name__ == "__main__":
    main()
