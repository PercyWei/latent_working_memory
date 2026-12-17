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
from latent_working_memory.v3_3.exploration import REGIONS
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
    "总览与 H 残差流",
    "K 几何与注意力宏观分配",
    "注意力微观集中度与相位",
    "V / O 四区偏置与投影输出",
)
MACRO_METRICS = {
    "mass": ("mass", "注意力质量"),
    "eff": ("eff", "有效打分"),
    "mean_logit": ("mean_logit", "平均 logit"),
    "jensen_gap": ("jensen_gap", "Jensen 差距"),
    "k_pre_rope_p_global": ("k_p_global", "RoPE 前 K 均值能量占比"),
    "k_pre_rope_erank_centered": ("k_erank", "RoPE 前 K 中心有效秩"),
}
REGION_METRICS = {
    **MACRO_METRICS,
    "cos_to_l0": ("cos_to_l0", "各层 H 输入与 L0 余弦"),
    "v_r_bias_raw": ("v_bias_raw", "原始 V 偏置比"),
    "post_o_norm": ("o_norm", "O 投影模长"),
}
# 以汇总字段索引展示短名和中文含义，四区共用同一套指标。
METRIC_SPECS = {
    **{
        f"{REGION_PREFIX[r]}_{metric}": (f"{REGION_PREFIX[r]}_{short}", f"{REGION_LABELS[r]}{name}")
        for r in REGIONS for metric, (short, name) in REGION_METRICS.items()
    },
    "norm_ratio_vs_vocab": ("l0_norm_ratio_vs_vocab", "L0 相对词表模长比"),
    "subspace_cos_mean_vs_vocab": ("l0_subspace_cos_mean_vs_vocab", "L0 与词表子空间平均主夹角余弦"),
    "final_hidden_pair_cosine": ("final_h_last_pair_cos", "最终归一化后末位 H 的异题平均余弦"),
    "final_hidden_pairs": ("final_h_pairs", "排除零向量后的有效异题对数"),
    "max_ques_h_norm_ratio": ("max_ques_h_norm_ratio_vs_d0", "相对同题 D=0 的问题区 H 模长比峰值及层号"),
    "vocab_baseline.mean_norm": ("vocab_mean_norm", "词表嵌入向量的平均模长"),
    "ques_h_cosine_vs_d0": ("ques_h_cos_vs_d0", "问题区 H 方向余弦（相对 D=0）"),
    "ques_h_norm_ratio_vs_d0": ("ques_h_norm_ratio_vs_d0", "问题区 H 模长比（相对 D=0）"),
    "ques_h_attn_delta_cos_vs_d0": ("ques_h_attn_delta_cos_vs_d0", "问题区 Attn 写入方向余弦（相对 D=0）"),
    "ques_h_mlp_delta_cos_vs_d0": ("ques_h_mlp_delta_cos_vs_d0", "问题区 MLP 写入方向余弦（相对 D=0）"),
    "ques_h_attn_delta_norm_ratio_vs_d0": ("ques_h_attn_delta_norm_ratio_vs_d0", "问题区 Attn 写入模长比（相对 D=0）"),
    "ques_h_mlp_delta_norm_ratio_vs_d0": ("ques_h_mlp_delta_norm_ratio_vs_d0", "问题区 MLP 写入模长比（相对 D=0）"),
    "ques_h_last_pair_cosine": ("ques_h_last_pair_cos", "问题区末位 H 异题余弦"),
    "ques_h_norm": ("ques_h_norm", "问题区 H 平均模长"),
    "ev_minus_di_eff": ("ev_minus_di_eff", "证据区 − 干扰区有效打分"),
    "di_eff_bias_only": ("di_eff_bias", "干扰区仅偏置有效打分"),
    "di_mean_logit_bias_only": ("di_mean_logit_bias", "干扰区仅偏置平均 logit"),
    "di_k_pre_rope_mean_cos_vs_text": ("di_k_mean_cos_vs_text", "RoPE 前干扰区 K 均值与 text 余弦"),
    "di_c10": ("di_c10", "干扰区 Top-10 质量占比"),
    "di_r_eff": ("di_r_eff", "干扰区有效位置比例"),
    "di_top10_bias_lift": ("di_top10_bias_lift", "Top-10 偏置增量"),
    "di_top10_residual_lift": ("di_top10_res_lift", "Top-10 残差增量"),
    "di_top10_head_jaccard": ("di_top10_jaccard", "跨头 Top-10 Jaccard 重合度"),
    "di_top10_session_boundary_rate": ("di_top10_boundary_rate", "Top-10 会话边界命中率"),
    "di_top10_mean_rel_distance": ("di_top10_rel_dist", "Top-10 距末位距离"),
    "di_v_r_bias_debias_mean": ("di_v_bias_debias", "干扰区 V 经双折样本外去均值后的偏置比"),
    "post_o_norm_all": ("o_norm_all", "全序列 O 投影模长"),
    "phase_lift": ("phase_lift", "相位比值"),
    "phase_mass": ("phase_mass", "槽位累计注意力质量"),
    "phase_exposure": ("phase_exposure", "槽位累计可见曝光"),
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


def _compression_factor(compression):
    if compression.startswith("cr"):
        return int(compression.partition("_w")[0][2:])
    if compression.startswith("ratio"):
        return 1.0 / float(compression[5:])
    return None


def _run_order_key(run, condition):
    compression = condition["compression"]
    factor = _compression_factor(compression) or float("inf")
    return (condition["method"], factor, compression, condition["source"], run)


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
    return sorted(entries, key=lambda e: (_run_order_key(e["run"], e["condition"]), CONDITIONS.index(e["option"])))


def _run_labels(entries):
    """图例中省略重复的长路径，设置相同时保留运行标识。"""
    labels = {}
    for entry in entries:
        c = entry["condition"]
        if c["method"] == "full_context":
            labels[entry["run"]] = f"{c['model']} full_context · {c['source']}"
        else:
            comp = c["compression"]
            factor = _compression_factor(comp)
            suffix = f" ({factor:g}×)" if factor is not None else ""
            labels[entry["run"]] = f"{_method_label(c['method'])} {comp}{suffix} · {c['source']}"
    counts = Counter(labels.values())
    return {run: label if counts[label] == 1 else run for run, label in labels.items()}


def _method_label(method):
    return {"full_context": "Full-context", "latentpress": "LatentPress"}.get(method, method.upper())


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
    short, name = METRIC_SPECS[field]
    return (f"Δ{short}", f"{name}差值") if delta else (short, name)


def _metric_columns(fields, delta=False, pct_fields=(), int_fields=(), text_fields=()):
    columns = {}
    for field in fields:
        short, name = _metric_spec(field, delta)
        help_text = f"{name} · {field}"
        if field in text_fields:
            columns[field] = st.column_config.TextColumn(short, help=help_text)
        else:
            fmt = "%d" if field in int_fields else "percent" if field in pct_fields else "%.4g"
            columns[field] = st.column_config.NumberColumn(short, format=fmt, help=help_text)
    return columns


def _chart(entries, *fields, title=None, pct=False, reference=None, log=False, x="层号",
           bars=None, caption=None, delta=False, legend_labels=None):
    """默认绘制逐层曲线。柱状图由 bars 提供横轴各组对应的指标行。"""
    labels = {field: _metric_spec(field, delta)[0] for field in fields}
    title = f"{title or _metric_spec(fields[0], delta)[1]} {' / '.join(labels.values())}"
    st.markdown(f"**{title}**")
    if caption:
        st.caption(caption)
    if log:
        observed = [row[key] for e in entries for row in e["layers"] for key in fields
                    if row[key] is not None]
        log = any(value > 0 for value in observed)
        if observed and not log:
            st.caption("当前范围没有正值，使用线性纵轴。")
        elif any(value <= 0 for value in observed):
            st.caption("对数纵轴仅显示正值。")
    points, colors, dashes, shapes, groups = [], {}, {}, {}, {}
    order = {}
    group_conditions = len(fields) > 1 and len({e["run"] for e in entries}) == 1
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
            group = entry["label"] if group_conditions else entry["run"]
            groups.setdefault(group, []).append(series)
    if not points:
        st.info(NO_POINTS)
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
    description = f"横轴为{x}，纵轴为{title}（{'、'.join(fields)}）"
    if log:
        description += "，对数刻度，仅显示正值"
    options = {
        "y": y, "colors": colors, "tooltip": tooltip, "legend_groups": list(groups.values()),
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


def _linked_region_grid(entries, metric, pct=False, reference=None):
    short, title = REGION_METRICS[metric]
    panels = {r: f"{REGION_LABELS[r]} {REGION_PREFIX[r]}_{short}" for r in REGIONS}
    points = [
        {"区域": panels[r], "层号": row["layer"], "序列": entry["label"], "值": value}
        for r in REGIONS for entry in entries for row in entry["layers"]
        if (value := row[f"{REGION_PREFIX[r]}_{metric}"]) is not None
    ]
    if not points:
        st.info(NO_POINTS)
        return
    series = {point["序列"] for point in points}
    colors, dashes, groups = {}, {}, {}
    for entry in entries:
        label = entry["label"]
        if label not in series:
            continue
        c = entry["condition"]
        colors[label] = _series_color(c)
        dashes[label] = DASHES["d0" if c["distractors"] == 0 else c["variant"]]
        groups.setdefault(entry["run"], []).append(label)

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
        legend_groups=list(groups.values()),
        panel_order=list(panels.values()),
        panel_width=panel_width, panel_height=panel_height,
        y_references=() if reference is None else (reference,),
        tooltip=[
            {"field": "区域"}, {"field": "序列"}, {"field": "层号"},
            {"field": "值", "type": "quantitative", "format": ".1~%" if pct else ".4g"},
        ],
        description=f"横轴为层号，纵轴为{title}（{metric}），四区共用图例与层号高亮",
    )
    # 较宽的纵轴标签会扩展 SVG 的留白，避免背景遮住卡片右边框。
    spec["background"] = "transparent"
    render_vega_chart(points, spec, width="content")


def _l0_regions(entry):
    return {REGION_LABELS[name]: entry["geometry"]["l0_hidden"][name] for name in REGIONS}


def _overview(entries):
    with dashboard_section("实验摘要", caption="L0 四区顺序：sys / ev / di / ques；“—” 表示无有效观测。"):
        l0_fields = ("norm_ratio_vs_vocab", "subspace_cos_mean_vs_vocab")
        table = []
        for entry in entries:
            peak = entry["max_ques_h_norm_ratio"]
            regions = _l0_regions(entry).values()
            table.append({
                "运行": entry["run_label"], "条件": _condition_label(entry["option"]),
                "题数": entry["samples"],
                "final_hidden_pair_cosine": entry["final_hidden_pair_cosine"],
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
                "final_hidden_pair_cosine", "final_hidden_pairs", "max_ques_h_norm_ratio",
                "vocab_baseline.mean_norm", *l0_fields,
            ), text_fields=("max_ques_h_norm_ratio", *l0_fields), int_fields=("final_hidden_pairs",)),
        })
    with dashboard_section("四区 H 输入几何"):
        left, right = st.columns(2)
        with left:
            _chart(entries, "norm_ratio_vs_vocab", x="区域", bars=_l0_regions, reference=1.0)
        with right:
            _chart(entries, "subspace_cos_mean_vs_vocab", x="区域", bars=_l0_regions,
                   caption="前 16 维中心化主子空间平均主夹角余弦；0 = 正交，1 = 重合。")
        short, name = REGION_METRICS["cos_to_l0"]
        st.markdown(f"**{name} {short}**")
        _linked_region_grid(entries, "cos_to_l0", reference=0)
    with dashboard_section(
        "问题区 H 残差流动力学",
        caption="相对指标以同题 D=0 full 为基准，逐题计算后跨题平均。",
    ):
        left, right = st.columns(2)
        with left:
            _chart(entries, "ques_h_cosine_vs_d0", reference=1.0, caption="cos(H_in, H_in,0)")
        with right:
            _chart(entries, "ques_h_norm_ratio_vs_d0", reference=1.0, caption="‖H_in‖ / ‖H_in,0‖")
        left, right = st.columns(2)
        with left:
            _chart(entries, "ques_h_attn_delta_cos_vs_d0", "ques_h_mlp_delta_cos_vs_d0",
                   title="问题区 Attn / MLP 写入方向余弦（相对 D=0）",
                   reference=1.0, caption="cos(ΔH, ΔH_0)", legend_labels=("Attn", "MLP"))
        with right:
            _chart(entries, "ques_h_attn_delta_norm_ratio_vs_d0", "ques_h_mlp_delta_norm_ratio_vs_d0",
                   title="问题区 Attn / MLP 写入模长比（相对 D=0）",
                   reference=1.0, caption="‖ΔH‖ / ‖ΔH_0‖", legend_labels=("Attn", "MLP"))
        pair_entries = []
        max_layer = 0
        for entry in entries:
            depth = len(entry["geometry"]["ques_h_last_pair_cosine"])
            max_layer = max(max_layer, depth - 1)
            layers = entry["layers"].copy()
            final = entry["final_hidden_pair_cosine"]
            if layers and layers[-1]["layer"] == depth - 1 and final is not None:
                layers.append({"layer": depth, "ques_h_last_pair_cosine": final})
            pair_entries.append({**entry, "layers": layers})
        _chart(pair_entries, "ques_h_last_pair_cosine", reference=0,
               caption=f"L0–L{max_layer} 为各层 input_layernorm 后的末位 H。"
                       "末点为最终 norm 后输出（即汇总表 final_h_last_pair_cos）。")
        with st.expander("问题区 H 平均模长（绝对尺度参考）", expanded=False):
            log = st.checkbox("问题区 H 模长使用对数纵轴")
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
    st.caption("按所选运行和题群配对。逐题、逐层作差后取均值，任一侧无定义的指标留空。")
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
               legend_labels=("Δev_eff", "Δdi_eff", "Δ(ev−di)"))
    with right:
        _chart(entries, "ev_mass", "di_mass", title="注意力质量差值", delta=True, pct=True,
               reference=0, legend_labels=("Δev_mass", "Δdi_mass"))
    left, right = st.columns(2)
    with left:
        _chart(entries, "post_o_norm_all", delta=True, reference=0)
    with right:
        _chart(entries, "di_c10", delta=True, pct=True, reference=0)
    fields = [
        *(f"{REGION_PREFIX[r]}_{metric}" for metric in ("eff", "mass") for r in REGIONS),
        "ev_minus_di_eff", "post_o_norm_all", "di_c10",
    ]
    table = [
        {"运行": e["label"], "配对数": e["samples"], "层切片": name,
         **{field: row[field] for field in fields}}
        for e in entries for name in SLICE_NAMES if (row := e["slices"][name]) is not None
    ]
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "运行": st.column_config.TextColumn(pinned=True),
        "配对数": st.column_config.NumberColumn(help="两条件下的同题配对数 · samples"),
        "层切片": st.column_config.TextColumn(help="切片内各层等权平均 · slices"),
        **_metric_columns(fields, delta=True,
                          pct_fields=(*(f"{REGION_PREFIX[r]}_mass" for r in REGIONS), "di_c10")),
    })


def _macro(entries, data, runs, cohort, layer_range):
    with dashboard_section("四区注意力分配与 RoPE 前 K 几何"):
        metric = st.radio("四区指标", list(MACRO_METRICS), format_func=lambda k: MACRO_METRICS[k][1],
                          horizontal=True, label_visibility="collapsed")
        if metric in ("eff", "jensen_gap"):
            st.caption("有效打分以区域总位置数归一化，Jensen 差距仅计入可见位置。")
        _linked_region_grid(
            entries, metric, pct=metric in ("mass", "k_pre_rope_p_global"),
            reference=0 if metric in ("eff", "mean_logit", "jensen_gap") else None,
        )
    with dashboard_section("干扰区样本外偏置对照与 K 均值方向",
                           caption="两组打分均对比原始值与仅保留对侧折 K 均值的偏置估计。"):
        left, right = st.columns(2)
        with left:
            _chart(entries, "di_eff", "di_eff_bias_only", legend_labels=("raw", "bias"))
        with right:
            _chart(entries, "di_mean_logit", "di_mean_logit_bias_only", legend_labels=("raw", "bias"))
        _chart(entries, "di_k_pre_rope_mean_cos_vs_text", reference=1.0)
    with dashboard_section("同题配对差值"):
        _paired(data, runs, cohort, layer_range)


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
    selected = left.selectbox("相位条件", list(choices))
    entry, phase, layers = choices[selected]
    peak, peak_layer, peak_slot = _phase_peak(layers)
    indices = sorted(layers)
    layer = right.selectbox("相位层号", indices, index=indices.index(peak_layer),
                            format_func=lambda i: f"L{i}")
    kind, period, lift, location = st.columns(4)
    kind.metric("相位类型", phase["phase_kind"])
    period.metric("周期", phase["phase_period"])
    lift.metric("所选范围最高相位比值", f"{peak:.4g}")
    location.metric("峰值位置", f"L{peak_layer} · 槽位 {peak_slot}")

    row = layers[layer]
    slots = [
        {"phase_slot": slot, "phase_lift": value, "phase_mass": row["phase_mass"][slot],
         "phase_exposure": row["phase_exposure"][slot]}
        for slot, value in enumerate(row["phase_lift"]) if value is not None
    ]
    short, name = METRIC_SPECS["phase_lift"]
    st.markdown(f"**L{layer} 各槽位{name} {short}**")
    st.caption("累计注意力质量 / 可见曝光，均匀分布基准为 1。")
    render_vega_chart(slots, {
        "description": f"L{layer} 横轴为周期内槽位 phase_slot，纵轴为 phase_lift，均匀分布基准为 1",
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
    st.markdown(f"**L{layer} 相位比值最高的 10 个槽位**")
    table = sorted(slots, key=lambda s: s["phase_lift"], reverse=True)[:10]
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "phase_slot": st.column_config.NumberColumn(
            "槽位", pinned=True, help="周期内槽位编号 · phase_lift 数组下标",
        ),
        "phase_lift": st.column_config.NumberColumn(
            short, format="%.4g", help="相位比值（累计注意力质量 / 可见曝光） · phase_lift",
        ),
        **_metric_columns(("phase_mass", "phase_exposure")),
    })


def _micro(entries, layer_range):
    with dashboard_section("干扰区注意力集中度（按干扰区质量加权）"):
        left, right = st.columns(2)
        with left:
            _chart(entries, "di_c10", pct=True)
        with right:
            _chart(entries, "di_r_eff", pct=True, caption="exp(熵) / 可见位置数。")
    with dashboard_section("干扰区 Top-10 位置归因"):
        left, right = st.columns(2)
        with left:
            _chart(entries, "di_top10_bias_lift", "di_top10_residual_lift",
                   title="Top-10 偏置与残差增量", reference=0,
                   caption="Top-10 均值 − 干扰区可见位置均值。", legend_labels=("bias", "res"))
        with right:
            _chart(entries, "di_top10_head_jaccard", pct=True)
        left, right = st.columns(2)
        with left:
            _chart(entries, "di_top10_session_boundary_rate", pct=True)
        with right:
            _chart(entries, "di_top10_mean_rel_distance", caption="从问题区末位向前计算 T − j，单位为 token。")
    with dashboard_section("周期槽位相位分布"):
        _phase(entries, layer_range)


def _residual(entries):
    with dashboard_section("四区 V 原始偏置比"):
        _linked_region_grid(entries, "v_r_bias_raw", pct=True)
        _chart(entries, "di_v_r_bias_raw", "di_v_r_bias_debias_mean", title="干扰区 V 偏置比",
               pct=True, caption="对比原始值与双折样本外去均值后的偏置比。", legend_labels=("raw", "debias"))
    with dashboard_section("四区 O 投影输出", caption="四区共用全序列归一化权重。全序列模长由四区向量相加后投影得到。"):
        _linked_region_grid(entries, "post_o_norm")
        log = st.checkbox("全序列投影模长使用对数纵轴")
        _chart(entries, "post_o_norm_all", log=log)
    with dashboard_section("V / O 层切片汇总"):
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
            {"运行": e["run_label"], "条件": _condition_label(e["option"]), "层切片": name,
             **{field: row[field] for field in fields}}
            for e in entries for name in SLICE_NAMES if (row := e["slices"][name]) is not None
        ]
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "运行": st.column_config.TextColumn(pinned=True),
            "条件": st.column_config.TextColumn(help="干扰会话数与输入变体 · condition"),
            "层切片": st.column_config.TextColumn(help="切片内各层等权平均 · slices"),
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

    st.caption("图例支持悬停高亮和单击显隐，四区图联动高亮同一层。同一条件下各指标同色，以线型和点型区分。"
               "同一设置中 full 较深，text 较浅。"
               "层号范围控制逐层曲线和相位分析，固定切片和摘要表沿用完整汇总。")
    if view == VIEWS[0]:
        _overview(entries)
    elif view == VIEWS[1]:
        _macro(entries, data, labels, cohort, layer_range)
    elif view == VIEWS[2]:
        _micro(entries, layer_range)
    else:
        _residual(entries)


if __name__ == "__main__":
    main()
