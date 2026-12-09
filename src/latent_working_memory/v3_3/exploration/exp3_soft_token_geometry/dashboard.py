"""Soft token 几何与模态偏置的本地 Streamlit 看板。"""

import argparse
from collections import Counter
import json
from pathlib import Path

import streamlit as st

from latent_working_memory.dashboard_charts import (
    GROUPED_BAR_CONFIG,
    grouped_bar_x_encoding,
    grouped_bar_x_offset_encoding,
    interactive_line_chart_spec,
    render_vega_chart,
    zero_bar_indicator_layers,
)
from latent_working_memory.v3_3.exploration import REGIONS
from latent_working_memory.v3_3.exploration.exp1_collapse_mechanism.dashboard import (
    _hex,
    _series_hue,
    series_color,
)
from latent_working_memory.v3_3.exploration.exp2_shallow_norm_decomp.dashboard import (
    METRIC_HUES,
    REGION_LABELS,
)
from latent_working_memory.v3_3.exploration.exp3_soft_token_geometry import EXPERIMENT_ARTIFACT_ROOT
from latent_working_memory.v3_3.exploration.exp3_soft_token_geometry.summarize import (
    ABLATORS,
    SLICE_NAMES,
    SOFT_REGIONS,
    SPACES,
    artifact_paths,
    collect,
    region_value,
)


VIEWS = (
    "总览与多阶能量分解",
    "低秩谱、流形偏离与残差惯性",
    "K/V 静态偏置与 RoPE 打分拆解",
    "证据区与干扰区分度及逐题诊断",
)
MODE_LABELS = {
    "raw": "raw",
    "bias_only": "仅均值偏置",
    "debias_mean": "去均值",
    "debias_top4": "去均值 + Top-4",
    "debias_top8": "去均值 + Top-8",
}
V_MODE_LABELS = {
    "raw": "raw",
    "debias_mean": "移除均值方向",
    "debias_top4": "均值方向 + Top-4",
    "debias_top8": "均值方向 + Top-8",
}
MODE_HUES = dict(zip((*ABLATORS, "debias_top8", "bias_only"), (*METRIC_HUES, 0.50), strict=True))
LABEL_HUES = {label: MODE_HUES[key] for labels in (MODE_LABELS, V_MODE_LABELS)
              for key, label in labels.items()}
LABEL_ORDER = {label: index for index, mode in enumerate(MODE_HUES)
               for labels in (MODE_LABELS, V_MODE_LABELS) if (label := labels.get(mode)) is not None}
DASHES = {"full": [1, 0], "text": [6, 4], "d0": [8, 3, 2, 3]}
NO_POINTS = "当前筛选下暂无有效数据点。"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--input-root", type=Path, default=EXPERIMENT_ARTIFACT_ROOT,
                        help="实验产物目录或 summary.json 文件")
    return parser.parse_args(argv)


def _summary_path(root):
    return root if root.suffix == ".json" and not root.is_dir() else root / "report/summary.json"


def _dir_signature(root):
    paths = artifact_paths(root) or {_summary_path(root)}
    signature = []
    for path in sorted(paths):
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        signature.append((path, stat.st_size, stat.st_mtime_ns))
    return tuple(signature)


@st.cache_data(show_spinner="正在加载实验数据…", max_entries=4)
def _load_dashboard_cached(root, signature):
    paths = {path for path, _, _ in signature}
    report = _summary_path(root)
    if report in paths:
        return {"source": "summary", **json.loads(report.read_text(encoding="utf-8"))}
    return {"source": "records", **collect(root)}


def load_dashboard_data(input_root):
    root = Path(input_root).expanduser().resolve()
    return _load_dashboard_cached(root, _dir_signature(root))


def _model_label(condition):
    return (f"{condition['method'].upper()} · {condition['model']} · {condition['checkpoint']}"
            f" ({condition['compression']}) · {condition['source']}")


def _run_labels(entries):
    labels = {}
    for name, entry in entries.items():
        c = entry["condition"]
        checkpoint = c["checkpoint"] if len(c["checkpoint"]) <= 36 else c["model"]
        labels[str(Path(name).parent)] = (
            f"{c['method'].upper()} · {checkpoint} ({c['compression']}) · {c['source']}"
        )
    counts = Counter(labels.values())
    return {run: f"[{index}] {label} · {run}" if counts[label] > 1 else label
            for index, (run, label) in enumerate(labels.items(), start=1)}


def _condition_label(entry):
    c = entry["condition"]
    suffix = f"D={c['distractors']} · {c['variant']}"
    return f"{entry['run_label']} · {suffix}" if entry["run_label"] is not None else suffix


def _color(condition, hue=None):
    if hue is None:
        return series_color(condition["method"], condition["checkpoint"],
                            condition["compression"], condition["variant"])
    return _hex(hue, 0.66 if condition["variant"] == "text" else 0.40)


def _curves(title, entries, fields, space=None, pct=False, reference=None, domain=None):
    st.markdown(f"**{title}**")
    points, colors, dashes = [], {}, {}
    groups = {}
    for entry in entries:
        groups.setdefault(entry["run_label"], []).append(entry)
    for run_label, group in groups.items():
        for metric, (label, get_value) in enumerate(fields):
            for entry in group:
                c = entry["condition"]
                series = _condition_label(entry)
                series = f"{series} · {label}" if label else series
                data = entry["geometry"][space] if space else entry["layers"]
                values = [{"层": row["layer"], "序列": series, "值": value} for row in data
                          if (value := get_value(row)) is not None]
                if not values:
                    continue
                points.extend(values)
                if run_label is not None and len(fields) > 1:
                    hue = _series_hue(c["method"], c["checkpoint"], c["compression"])
                    lightness = 0.56 if c["variant"] == "text" else 0.30
                    colors[series] = _hex(hue, lightness + 0.055 * LABEL_ORDER.get(label, metric))
                else:
                    hue = LABEL_HUES.get(label, METRIC_HUES[metric]) if len(fields) > 1 else None
                    colors[series] = _color(c, hue)
                dashes[series] = DASHES["d0" if c["distractors"] == 0 else c["variant"]]
    if not points:
        st.info(NO_POINTS)
        return
    y = {"field": "值", "type": "quantitative", "title": title, "scale": {"zero": False}}
    if domain is not None or pct:
        y["scale"]["domain"] = list(domain) if domain is not None else [0, 1]
    if pct:
        y["axis"] = {"format": ".0%"}
    spec = interactive_line_chart_spec(
        x={"field": "层", "type": "quantitative", "title": "层号",
           "axis": {"format": "d", "tickMinStep": 1, "labelExpr": "'L' + datum.label"}},
        y=y, colors=colors, dashes=dashes,
        tooltip=[{"field": "序列"}, {"field": "层", "type": "quantitative"},
                 {"field": "值", "type": "quantitative", "format": ".1%" if pct else ".4g"}],
        y_references=() if reference is None else (reference,),
    )
    render_vega_chart(points, spec)


def _bars(title, rows, colors, x):
    st.markdown(f"**{title}**")
    if not rows:
        st.info(NO_POINTS)
        return
    domain = [name for name in colors if any(row["序列"] == name for row in rows)]
    x_enc = grouped_bar_x_encoding({
        "field": x, "type": "nominal", "sort": None,
        "axis": {"labelAngle": 0, "title": None},
    })
    x_offset = grouped_bar_x_offset_encoding({"field": "序列", "type": "nominal", "sort": domain})
    color = {
        "field": "序列", "type": "nominal",
        "legend": {"orient": "top", "title": None, "labelLimit": 0},
        "scale": {"domain": domain, "range": [colors[name] for name in domain]},
    }
    tooltip = [
        {"field": x}, {"field": "序列"},
        {"field": "值", "type": "quantitative", "format": ".3g"},
    ]
    render_vega_chart(rows, {
        "height": 260,
        "layer": [
            {"mark": "bar", "encoding": {
                "x": x_enc,
                "xOffset": x_offset,
                "y": {"field": "值", "type": "quantitative", "title": None, "axis": {"format": ".0%"}},
                "color": color,
                "tooltip": tooltip,
            }},
            *zero_bar_indicator_layers(x_enc, x_offset, "值", color, tooltip=tooltip),
        ],
        "resolve": {"legend": {"color": "independent"}},
        "config": GROUPED_BAR_CONFIG,
    })


def _fields(region, mapping):
    return [(label, lambda row, key=key: region_value(row, region, key))
            for key, label in mapping]


def _mode_fields(region, metric, modes=ABLATORS):
    labels = V_MODE_LABELS if metric == "v_r_bias" else MODE_LABELS
    return _fields(region, [(f"{metric}_{mode}", labels[mode]) for mode in modes])


def _layer(entry, index):
    return next((row for row in entry["layers"] if row["layer"] == index), None)


def _region(entries, label="分析区域", options=SOFT_REGIONS):
    options = [region for region in options if any(
        row["regions"].get(region) is not None for entry in entries for row in entry["layers"]
    )]
    return st.selectbox(label, options, index=options.index("distractor_soft")
                        if "distractor_soft" in options else 0,
                        format_func=REGION_LABELS.__getitem__)


def _select_run(entries):
    choices = _run_labels(entries)
    runs = st.sidebar.multiselect("模型与压缩设置", list(choices), default=list(choices),
                                  format_func=choices.__getitem__)
    if not runs:
        st.info("请选择至少一套模型与压缩设置。")
        return []
    selected = [
        dict(item, run_label=choices[run] if len(runs) > 1 else None)
        for name, item in entries.items() if (run := str(Path(name).parent)) in runs
    ]
    levels = sorted({item["condition"]["distractors"] for item in selected},
                    key=lambda count: -float("inf") if count == "all" else -count)
    preferred = [level for level in levels if level in ("all", 0)]
    levels = st.sidebar.multiselect("干扰会话数 D", levels, default=preferred or levels,
                                    format_func=lambda count: f"D={count}")
    variants = sorted({item["condition"]["variant"] for item in selected})
    variants = st.sidebar.multiselect("条件 (full / text)", variants, default=variants)
    selected = [item for item in selected if item["condition"]["distractors"] in levels
                and item["condition"]["variant"] in variants]
    if not selected:
        st.info("当前模型、干扰会话数和条件的组合暂无数据。")
    return sorted(selected, key=lambda item: (
        item["run_label"], levels.index(item["condition"]["distractors"]), item["condition"]["variant"],
    ))


def _overview(entries):
    left, middle, right = st.columns(3)
    space = left.selectbox("向量空间", SPACES)
    with middle:
        region = _region(entries)
    layer_slice = right.selectbox("总览层切片", SLICE_NAMES)
    table = []
    for entry in entries:
        c = entry["condition"]
        row = entry["geometry_slices"][space][layer_slice]
        table.append({
            "模型与压缩设置": _model_label(c), "干扰会话数 D": str(c["distractors"]), "条件": c["variant"],
            "题数": entry["samples"],
            **{label: region_value(row, region, key) for key, label in (
                ("p_global", "全局能量"), ("p_between", "会话间能量"),
                ("p_within", "会话内能量"), ("p_pos", "段内位置能量"),
                ("snr", "SNR"), ("effective_rank_centered", "中心有效秩"),
                ("fold_mean_cosine", "跨折均值余弦"),
                ("d0_vs_dall_mean_cosine", "D=0 与 D=all 均值余弦"),
            )},
        })
    st.dataframe(table, hide_index=True, width="stretch")
    left, right = st.columns(2)
    with left:
        _curves("三阶能量分解", entries, _fields(region, [
            ("p_global", "全局"), ("p_between", "会话间"), ("p_within", "会话内"),
        ]), space, pct=True)
    with right:
        _curves("内容信噪比 SNR", entries, _fields(region, [("snr", "")]), space)
    icae = [entry for entry in entries if entry["condition"]["method"] == "icae"]
    if icae:
        _curves("ICAE 四阶分解", icae, _fields(region, [
            ("p_global", "全局"), ("p_between", "会话间"),
            ("p_pos", "段内位置"), ("p_residual", "剩余"),
        ]), space, pct=True)
    st.caption("SNR 为会话间能量与全局能量之比。ICAE 的段内位置项从会话内能量中分解。")
    left, right = st.columns(2)
    with left:
        _curves("会话内与跨会话余弦", entries, _fields(region, [
            ("within_session_pairwise_cosine", "同会话 token 对"),
            ("cross_session_mean_cosine", "跨会话均值对"),
        ]), space, reference=0)
    with right:
        _curves("同会话相邻 token 余弦", entries, _fields(region, [
            ("adj_cosine_lag1", "间隔 1"), ("adj_cosine_lag4", "间隔 4"),
            ("adj_cosine_lag16", "间隔 16"),
        ]), space, reference=0)


def _spectrum(entries):
    space = st.selectbox("向量空间", SPACES)
    region = _region(entries)
    _curves("有效秩", entries, _fields(region, [
        ("effective_rank_raw", "原始"), ("effective_rank_centered", "中心化"),
    ]), space)
    top = 8 if space in ("k_pre_rope", "v") else 16
    for column, (key, label) in zip(st.columns(2), (("raw", "原始"), ("centered", "中心化")),
                                    strict=True):
        with column:
            _curves(f"{label}谱的累计方差占比", entries, _fields(region, [
                (f"top{count}_var_{key}", f"Top-{count}") for count in (1, 4, top)
            ]), space, pct=True)
    refs = (("text", "text"), ("vocab", "词表"))
    for column, (metric, title) in zip(st.columns(2), (
        ("subspace_cos_mean", "主夹角余弦均值"),
        ("subspace_cos_top1", "最小主夹角余弦"),
    ), strict=True):
        with column:
            _curves(title, entries, _fields(region, [
                (f"{metric}_vs_{ref}", label) for ref, label in refs
            ]), space, domain=(0, 1))
    _curves("平均主夹角（度）", entries, _fields(region, [
        (f"subspace_angle_mean_vs_{ref}", label) for ref, label in refs
    ]), space, domain=(0, 90))
    for column, (metric, title) in zip(st.columns(2), (
        ("mean_cosine", "均值方向余弦"),
        ("mean_norm_ratio", "均值向量模长比"),
    ), strict=True):
        with column:
            _curves(title, entries, _fields(region, [
                (f"{metric}_vs_{ref}", label) for ref, label in refs
            ]), space, reference=0 if metric == "mean_cosine" else 1)

    st.subheader("残差惯性")
    for column, (key, title) in zip(st.columns(3), (
        ("cos_to_l0", "相对 L0 的余弦"),
        ("rel_layer_delta", "相对单层更新比"),
        ("residual_norm", "残差模长"),
    ), strict=True):
        with column:
            _curves(title, entries, _fields(region, [(key, "")]), "hidden")


def _bias(entries):
    region = _region(entries, options=REGIONS)
    if region in SOFT_REGIONS:
        st.caption("V 移除对侧均值方向以及与主成分张成的嵌套子空间，"
                   "偏置比统一除以各头原始 V 的平均模长。K 去均值时减去对侧均值向量。")
        left, right = st.columns(2)
        with left:
            _curves("V 偏置比", entries, _mode_fields(
                region, "v_r_bias", (*ABLATORS, "debias_top8"),
            ), pct=True)
        with right:
            _curves("K 偏置比", entries, _mode_fields(region, "k_r_bias"))
    for column, (field, title) in zip(st.columns(3), (
        ("eff_per_token_logit", "逐 token 有效 logit"),
        ("lse", "区域 LSE"),
        ("mass", "注意力占比"),
    ), strict=True):
        with column:
            modes = ("raw", "bias_only", *ABLATORS[1:])
            _curves(title, entries, _mode_fields(region, field, modes), pct=field == "mass")
    if region not in SOFT_REGIONS:
        return

    st.subheader("RoPE 频带分解")
    left, right = st.columns(2)
    with left:
        layers = sorted({row["layer"] for entry in entries for row in entry["layers"]})
        layer = st.selectbox("频带层号", layers,
                             format_func=lambda value: f"L{value}")
        band_labels = ("Q1 高频", "Q2", "Q3", "Q4 低频")
        rows, colors = [], {}
        for entry in entries:
            series = _condition_label(entry)
            colors[series] = _color(entry["condition"])
            energy = region_value(_layer(entry, layer), region, "mu_k_rope_band_energy")
            if energy is not None:
                rows.extend({"频带": band, "序列": series, "值": val}
                            for band, val in zip(band_labels, energy, strict=True))
        _bars("均值方向在四个频带的能量占比", rows, colors, "频带")
    with right:
        _curves("高频与低频偏置 LSE", entries, _fields(region, [
            ("bias_lse_high_freq", "高频"), ("bias_lse_low_freq", "低频"),
        ]))


def _diagnostics(entries):
    left, right = st.columns(2)
    with left:
        _curves("证据区与干扰区均值方向余弦", entries, [
            (space, lambda row, space=space: row["ev_di_mean_cosine"].get(space))
            for space in SPACES
        ], reference=0)
    with right:
        _curves("证据区减干扰区的有效 logit（Δeff）", entries, [
            (MODE_LABELS[mode], lambda row, mode=mode: row.get(f"ev_minus_di_eff_{mode}"))
            for mode in ABLATORS
        ], reference=0)
    _curves("证据区注意力占比", entries, [
        (MODE_LABELS[mode], lambda row, mode=mode: row.get(f"ev_mass_{mode}")) for mode in ABLATORS
    ], pct=True)

    left, right = st.columns(2)
    with left:
        selected = st.selectbox("逐头条件", list(range(len(entries))),
                                format_func=lambda index: _condition_label(entries[index]))
        focus = entries[selected]
    with right:
        layer = st.selectbox("诊断层号", [row["layer"] for row in focus["layers"]],
                             format_func=lambda value: f"L{value}")
    region = _region([focus], "逐头区域")
    row = _layer(focus, layer)
    rows, colors = [], {}
    for mode in ABLATORS:
        label = V_MODE_LABELS[mode]
        colors[label] = _color(focus["condition"], MODE_HUES[mode])
        values = region_value(row, region, f"kv_head_v_r_bias_{mode}")
        if values is not None:
            rows.extend({"KV 头": str(head), "序列": label, "值": value}
                        for head, value in enumerate(values) if value is not None)
    _bars("逐 KV 头 V 偏置比（跨题均值）", rows, colors, "KV 头")

    st.subheader("逐题明细")
    table = []
    c = focus["condition"]
    for qid, layers in focus["questions"].items():
        row = next((item for item in layers if item["layer"] == layer), None)
        if row is None:
            continue
        table.append({
            "题目": qid, "干扰会话数 D": str(c["distractors"]), "条件": c["variant"], "层": row["layer"],
            "K 均值方向余弦": row["ev_di_mean_cosine"].get("k_pre_rope"),
            "V 均值方向余弦": row["ev_di_mean_cosine"].get("v"),
            **{f"Δeff · {MODE_LABELS[mode]}": row.get(f"ev_minus_di_eff_{mode}")
               for mode in ABLATORS},
            **{f"证据 mass · {MODE_LABELS[mode]}": row.get(f"ev_mass_{mode}")
               for mode in ABLATORS},
            **{f"{REGION_LABELS[region]} V 偏置比 · {V_MODE_LABELS[mode]}":
               region_value(row, region, f"v_r_bias_{mode}") for mode in ABLATORS},
        })
    st.dataframe(sorted(table, key=lambda row: row["题目"]), hide_index=True, width="stretch")


def main(argv=None):
    args = parse_args(argv)
    st.set_page_config(page_title="exp3 · Soft token 几何", layout="wide")
    st.title("exp3 · Soft token 几何与模态偏置")
    root = args.input_root.expanduser().resolve()
    if st.sidebar.button("刷新最新磁盘数据"):
        _load_dashboard_cached.clear()
    dashboard = load_dashboard_data(root)
    entries = {
        name: {**entry, "geometry": dashboard["geometry"][str(Path(name).parent)]["conditions"][
            Path(name).name
        ]}
        for name, entry in dashboard["conditions"].items()
    }
    source = "原始逐题记录" if dashboard["source"] == "records" else "汇总报告"
    st.sidebar.caption(
        f"产物路径：`{root}`  \n数据源：**{source}**  \n"
        f"已完成 **{len(dashboard['geometry'])}** 个运行、**{len(entries)}** 个条件  \n"
        f"未完成运行：**{len(dashboard['incomplete_runs'])}**"
    )
    if not entries:
        st.info("当前产物路径下暂无可展示的实验数据。")
        return

    view = st.sidebar.radio("看板视图", VIEWS)
    selected = _select_run(entries)
    if not selected:
        return
    st.caption("full 为深色实线，text 为同色系浅色虚线，D=0 为点划线。")
    if view == VIEWS[0]:
        _overview(selected)
    elif view == VIEWS[1]:
        _spectrum(selected)
    elif view == VIEWS[2]:
        _bias(selected)
    else:
        _diagnostics(selected)


if __name__ == "__main__":
    main()
