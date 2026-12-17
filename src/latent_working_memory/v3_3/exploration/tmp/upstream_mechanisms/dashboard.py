"""LongMemEval 上游表示机理与成因分析，仅读取本地 dashboard_data.json。"""

import argparse
import json
from operator import itemgetter
from pathlib import Path
from shlex import quote

import numpy as np
import streamlit as st

from latent_working_memory.dashboard_charts import (
    GROUPED_BAR_CONFIG,
    _interactive_legend_group,
    _series_opacity_expr,
    _visible_pin_transforms,
    dashboard_section,
    grouped_bar_x_encoding,
    grouped_bar_x_offset_encoding,
    interactive_bar_chart_spec,
    interactive_line_chart_spec,
    measure_container_width,
    reference_rule_layer,
    render_vega_chart,
    zero_bar_indicator_layers,
)
from latent_working_memory.dashboard_sidebar import (
    sidebar_grouped_selector,
    sidebar_overview_card,
    sidebar_view_card,
)
from latent_working_memory.v3_3.exploration.tmp.upstream_mechanisms import (
    DEFAULT_DASHBOARD_DATA_PATH,
    DEFAULT_FIGURES_DIR,
)
from latent_working_memory.v3_3.exploration.tmp.upstream_mechanisms.figures import (
    render_figure_bundle,
    write_figure_bundle,
)
from latent_working_memory.v3_3.exploration.tmp.upstream_mechanisms.spec import (
    ATTN_HIST_SCHEMES,
    COHORTS,
    COUNTERFACTUAL_SPECS,
    DIST_BIN_LABELS,
    GEOMETRY_REGION_FULL,
    GEOMETRY_REGIONS,
    OVERVIEW_SPECS,
    POS_BIN_COUNT,
    RETRIEVAL_LAYERS,
    SHALLOW_LAYERS,
    TOP_K,
)


VIEWS = (
    "浅层触发与双路径分叉（入口 · K · V · O）",
    "全层 RoPE 前 Key 分布几何",
    "同题反事实闭环（D=all full → D=all text）",
    "静态展示图预览（论文 / 报告用图）",
)
OVERVIEW_COLUMNS = {m["key"]: m["label"] for m in OVERVIEW_SPECS}
OVERVIEW_HELP = {m["key"]: m["help"] for m in OVERVIEW_SPECS}
_ATTRIBUTION_DESCRIPTION = (
    "横轴为 L0 干扰区 Top-10 偏置增量（di_top10_bias_lift），"
    "纵轴为 L0 干扰区 Top-10 残差增量（di_top10_res_lift）。"
    "气泡面积表示 L0 干扰区 Top-10 注意力占比 di_c10。"
)
NO_POINTS = "当前筛选下没有该指标的有效数据。"


@st.cache_data(show_spinner=False)
def _load_cached(path, size, mtime_ns):
    return json.loads(path.read_text(encoding="utf-8"))


def load_dashboard_data(input_path):
    path = Path(input_path).expanduser().resolve()
    if not path.is_file():
        return None
    stat = path.stat()
    return _load_cached(path, stat.st_size, stat.st_mtime_ns)


def _preparation_help(path):
    command = (
        ".venv/bin/python -m "
        "latent_working_memory.v3_3.exploration.tmp.upstream_mechanisms.prepare"
    )
    if path != DEFAULT_DASHBOARD_DATA_PATH:
        command += f" --output-path {quote(str(path))}"
    with dashboard_section("准备看板数据"):
        st.info(
            f"未找到 `{path}`。请在项目根目录用本地 exp7 汇总生成看板数据，"
            "然后点击侧边栏的「刷新数据」。"
        )
        st.code(command, language="bash")


def _sidebar_settings(available):
    selected = sidebar_grouped_selector(
        sorted(available, key=itemgetter("sidebar_order")),
        title="设置",
        group_key_fn=itemgetter("method"),
        group_label_fn=str.upper,
        item_label_fn=lambda s: (
            "Full-context" if s["method"] == "full_context" else s["short_label"]
        ),
        child_label_fn=itemgetter("compression"),
        help_fn=itemgetter("label"),
        key_fn=lambda s: f"setting:{s['key']}",
        key_prefix="setting",
        footer_fn=lambda chosen: f"当前选中 · {len(chosen)} / {len(available)} 个设置",
    )
    return {s["key"]: s for s in sorted(selected, key=itemgetter("spectrum_order"))}


def _palette(settings, points):
    present = {p["设置"] for p in points}
    colors, groups = {}, {}
    for s in sorted(settings.values(), key=itemgetter("sidebar_order")):
        label = s["short_label"]
        if label in present:
            colors[label] = s["color"]
            groups.setdefault(s["method"], []).append(label)
    return colors, list(groups.values())


def _render(points, spec, description, axis_titles=None):
    # 公共组件的参考线与零值短条也会参与 Vega-Lite 的轴标题合并。
    titles = axis_titles or {}
    for index, group in enumerate(spec["layer"]):
        for layer in group["layer"]:
            for axis in ("x", "y"):
                channel = layer["encoding"].get(axis)
                if channel is not None:
                    channel["title"] = titles.get(axis) if index == 0 else None
    spec["description"] = description
    render_vega_chart(points, spec)


def _bar_chart(group, settings, metrics, title, reference=None, log=False) -> bool:
    labels = [s["short_label"] for s in settings.values()]
    points = [
        {"设置": s["short_label"], "指标": label, "值": value}
        for key, s in settings.items()
        for metric, label in metrics.items()
        if (value := group["overview"][key][metric]) is not None and (not log or value > 0)
    ]
    if not points:
        st.info(NO_POINTS)
        return False
    x = {
        "field": "设置", "type": "nominal", "sort": labels,
        "axis": {"labelAngle": -35 if len(labels) > 4 else 0},
    }
    y = {"field": "值", "type": "quantitative", "scale": {"zero": True}}
    if log:
        # 对数轴没有零点，给最短的柱也留出正值基底。
        base = min(1.0, min(p["值"] for p in points)) * 0.5
        y["scale"] = {"type": "log", "zero": False, "domainMin": base}
    spec = interactive_bar_chart_spec(
        x=x, y=y, colors=dict(zip(metrics.values(), ("#3168a0", "#d88439"), strict=True)),
        series_field="指标", height=280,
        tooltip=[
            {"field": "设置"}, {"field": "指标"},
            {"field": "值", "type": "quantitative", "format": ".5g"},
        ],
        y_references=() if reference is None else (reference,),
    )
    layers = spec["layer"][0]["layer"]
    if reference is not None:
        layers[0]["data"] = {"values": [{}]}
    if log:
        # 已滤除非正值，无需绘制基线处的零值短条和标签。
        bar = next(layer for layer in layers if layer["mark"]["type"] == "bar")
        bar["encoding"]["y2"] = {"datum": base}
        layers[:] = [layer for layer in layers if layer["mark"]["type"] == "rule"] + [bar]
    _render(points, spec, f"横轴为设置，纵轴为{title}" + ("（对数刻度）" if log else ""))
    return True


def _point_chart(
    settings, points, layers, description, height, references=(), axis_titles=None,
):
    """气泡和哑铃的各标记共享同一组设置、可见性和锁定状态。"""
    colors, groups = _palette(settings, points)
    color = {
        "field": "设置", "type": "nominal", "legend": None,
        "scale": {"domain": list(colors), "range": list(colors.values())},
    }
    plot = []
    for axis in references:
        rule = reference_rule_layer(axis, 0)
        rule["data"] = {"values": [{}]}
        plot.append(rule)
    for layer in layers:
        layer["transform"] = [{"filter": {"not": {"param": "legend_hidden", "empty": False}}}]
        layer["encoding"].update(color=color, opacity=_series_opacity_expr("设置", 0.1))
        plot.append(layer)
    legend = _interactive_legend_group(
        list(colors), 4, "设置", {"color": color}, {"size": 64}, legend_groups=groups,
    )
    _render(points, {
        "height": height,
        "autosize": {"type": "fit-x", "contains": "padding", "resize": True},
        "resolve": {"scale": {"x": "independent", "y": "independent", "color": "shared"}},
        "layer": [{"transform": _visible_pin_transforms("设置"), "layer": plot}, legend],
        "config": {"view": {"stroke": None}},
    }, description, axis_titles=axis_titles)


def _spike_rank_chart(settings, spikes):
    single, cumulative = "单秩占比 p_k", "累计占比 C_k"
    points = [
        {"设置": settings[key]["short_label"], "排名": rank, single: share, cumulative: total}
        for key, spike in spikes.items()
        for rank, (share, total) in enumerate(
            zip(spike["rank_share"], spike["rank_cum_share"], strict=True), start=1,
        )
        if share is not None
    ]
    if not points:
        st.info(NO_POINTS)
        return
    mode = st.radio(
        "排名占比口径", [single, cumulative], horizontal=True,
        label_visibility="collapsed", key="l0_spike_rank_mode",
    )
    colors, groups = _palette(settings, points)
    spec = interactive_line_chart_spec(
        x={
            "field": "排名", "type": "quantitative",
            "scale": {"domain": [0.5, TOP_K + 0.5], "nice": False},
            "axis": {"tickMinStep": 1, "labelExpr": "'#' + datum.label"},
        },
        y={
            "field": mode, "type": "quantitative", "scale": {"zero": True},
            "axis": {"format": ".0%"},
        },
        series_field="设置", colors=colors, legend_groups=groups, height=280,
        tooltip=[
            {"field": "设置"}, {"field": "排名"},
            {"field": single, "type": "quantitative", "format": ".2%"},
            {"field": cumulative, "type": "quantitative", "format": ".2%"},
        ],
    )
    spec["layer"][0]["layer"][-1]["mark"]["point"] = {"size": 30}
    _render(points, spec, f"横轴为干扰区原始打分排名，纵轴为{mode}")
    st.caption(
        "按原始打分从高到低取干扰区前 10 个位置，统计各排名在干扰区内的归一化注意力占比"
        "（头间按干扰注意力质量加权，跨题平均）。单秩陡降说明注意力被极少数尖峰吸走，"
        "曲线贴近 0 且平缓说明分布更均匀。"
    )


def _spike_position_chart(settings, spikes):
    mode = st.radio(
        "位置分布坐标", ["相对位置（0%→100%）", "距问题末位距离（T−j）"], horizontal=True,
        label_visibility="collapsed", key="l0_spike_pos_mode",
    )
    relative = mode == "相对位置（0%→100%）"
    if relative:
        width = 100 // POS_BIN_COUNT
        interval = "区间"
        points = [
            {
                "设置": settings[key]["short_label"], "位置中心": (i + 0.5) * width,
                interval: f"{i * width}–{(i + 1) * width}%", "命中占比": share,
            }
            for key, spike in spikes.items()
            for i, share in enumerate(spike["pos_bins"])
        ]
        title = "干扰区相对位置（0% 最远 → 100% 最近）"
        x = {
            "field": "位置中心", "type": "quantitative",
            "scale": {"domain": [0, 100], "nice": False},
            "axis": {"labelExpr": "datum.value + '%'"},
        }
        caption = (
            "将干扰区按相对长度均分为 20 个 5% 区间（0% 为最远端，100% 为紧邻问题区的最近端），"
            "统计 Top-10 命中权重占比（头间按干扰注意力质量加权，跨题平均）。虚线为均匀分布基准 5%。"
        )
    else:
        interval = "距离区间"
        points = [
            {"设置": settings[key]["short_label"], interval: label, "命中占比": share}
            for key, spike in spikes.items()
            for label, share in zip(DIST_BIN_LABELS, spike["dist_bins"], strict=True)
        ]
        title = "距问题区末位距离（token）"
        x = {
            "field": interval, "type": "ordinal", "sort": list(DIST_BIN_LABELS),
            "axis": {"labelAngle": -35},
        }
        caption = (
            "按距问题区末位 T 的绝对距离 T−j（token）统计 Top-10 命中权重占比"
            "（头间按干扰注意力质量加权，跨题平均；各桶宽度不等，仅比较桶内命中占比）。"
            "可观察 SDCC 等设置是否锁定在特定 RoPE 距离带，而非聚集在 0–1k 最近端。"
        )
    colors, groups = _palette(settings, points)
    spec = interactive_line_chart_spec(
        x=x,
        y={
            "field": "命中占比", "type": "quantitative", "scale": {"zero": True},
            "axis": {"format": ".0%"},
        },
        series_field="设置", colors=colors, legend_groups=groups, height=300,
        tooltip=[
            {"field": "设置"}, {"field": interval},
            {"field": "命中占比", "type": "quantitative", "format": ".2%"},
        ],
        y_references=(1 / POS_BIN_COUNT,) if relative else (),
    )
    if relative:
        spec["layer"][0]["layer"][0]["data"] = {"values": [{}]}
    _render(points, spec, f"横轴为{title}，纵轴为 Top-10 命中占比", axis_titles={"x": title})
    st.caption(caption)


def _attribution(group, settings):
    metrics = {
        "di_top10_bias_lift": "L0 干扰区 Top-10 偏置增量",
        "di_top10_res_lift": "L0 干扰区 Top-10 残差增量",
        "di_c10": "L0 干扰区 Top-10 注意力占比",
    }
    points = []
    for key, s in settings.items():
        values = {field: group["overview"][key][f"l0_{field}"] for field in metrics}
        if None not in values.values():
            points.append({"设置": s["short_label"], **values})
    if not points:
        st.info(NO_POINTS)
        return
    bubble = {
        "mark": {"type": "circle", "fillOpacity": 0.8, "stroke": "white", "strokeWidth": 1},
        "encoding": {
            "x": {"field": "di_top10_bias_lift", "type": "quantitative"},
            "y": {"field": "di_top10_res_lift", "type": "quantitative"},
            "size": {
                "field": "di_c10", "type": "quantitative", "legend": None,
                "scale": {"range": [60, 1400], "zero": True},
            },
            "tooltip": [{"field": "设置"}] + [
                {"field": field, "title": f"{title} {field}", "type": "quantitative", "format": ".4f"}
                for field, title in metrics.items()
            ],
        },
    }
    _point_chart(
        settings, points, [bubble], _ATTRIBUTION_DESCRIPTION,
        320, references=("x", "y"),
        axis_titles={
            "x": "Top-10 偏置增量 di_top10_bias_lift",
            "y": "Top-10 残差增量 di_top10_res_lift",
        },
    )
    st.caption(
        _ATTRIBUTION_DESCRIPTION
        + "横轴高而纵轴接近 0 指向全局静态均值偏置驱动，纵轴高且气泡大指向少数局部或周期残差热点驱动。"
    )


def _attn_hist_datasets(hists, settings, focus, mode, y_mode, coarse):
    scheme = ATTN_HIST_SCHEMES[mode]
    groups = scheme["coarse_groups"]
    labels = [label for label, _ in groups] if coarse else list(scheme["fine_labels"])
    summary, points, focus_mean = [], [], []
    for key, hist in hists.items():
        # 先在每题内合并细桶，再跨题取分位数，保留所有零值。
        bins = np.asarray([hist[f"{mode}_counts"], hist[f"{mode}_masses"]], dtype=float)
        if coarse:
            bins = np.stack([bins[:, :, lo:hi].sum(axis=2) for _, (lo, hi) in groups], axis=2)
        counts, masses = bins
        values = counts
        if y_mode == "注意力贡献占比":
            values = masses
        elif y_mode == "token 占比":
            values = counts / np.maximum(hist["n_di"], 1)[:, None]

        means = values.mean(axis=0)
        mean_mass = masses.mean(axis=0)
        quantiles = np.percentile(values, [0, 10, 50, 90, 100], axis=0)
        nonzero = (values > 0).sum(axis=0)
        for i, label in enumerate(labels):
            low, p10, p50, p90, high = quantiles[:, i].tolist()
            summary.append({
                "设置": settings[key]["short_label"], "区间": label, "bin_idx": i,
                "mean": float(means[i]), "min": low, "p10": p10, "p50": p50, "p90": p90,
                "max": high, "nonzero": int(nonzero[i]), "mean_mass": float(mean_mass[i]),
                "非零题数": f"{nonzero[i]} / {len(values)}",
            })
            if key == focus:
                focus_mean.append({
                    "bin_idx": i, "区间": label, "mean": float(means[i]),
                    "left": i - 0.5, "right": i + 0.5,
                })
        if key == focus:
            for q_idx, qid in enumerate(hist["question_ids"]):
                jitter = ((q_idx * 0.61803398875) % 1.0 - 0.5) * 0.64
                for i, label in enumerate(labels):
                    points.append({
                        "question_id": qid, "区间": label, "bin_idx": i, "x": i + jitter,
                        "value": float(values[q_idx, i]), "mass": float(masses[q_idx, i]),
                    })
    return labels, {"summary": summary, "focus_points": points, "focus_mean": focus_mean}


def _attn_hist_spec(hists, settings, focus, mode, y_mode, coarse, plot_width=900):
    labels, datasets = _attn_hist_datasets(hists, settings, focus, mode, y_mode, coarse)
    colors, _ = _palette(settings, datasets["summary"])
    setting_labels = list(colors)
    focus_color = settings[focus]["color"]
    x_title = "干扰区注意力占比区间 p" if mode == "prob" else "相对均匀倍率区间 N_di · p"
    scale, fmt = {
        "token 数量": ({"type": "symlog", "constant": 0.1, "zero": True}, ".3g"),
        "注意力贡献占比": ({"zero": True}, ".2%"),
        "token 占比": ({"type": "symlog", "constant": 1e-4, "zero": True}, ".2~%"),
    }[y_mode]
    y = {
        "type": "quantitative", "scale": scale, "title": None,
        "axis": {"format": ".0%" if y_mode == "注意力贡献占比" else fmt},
    }
    params = [
        {
            "name": f"{prefix}_{action}", "views": [view],
            "select": {
                "type": "point", "fields": [field], "on": event, "clear": clear, "toggle": False,
            },
        }
        for prefix, field, view in (
            ("bin", "bin_idx", "hist_bars"), ("q", "question_id", "hist_points"),
        )
        for action, event, clear in (
            ("hover", "pointerover", "pointerout"), ("pin", "click", "dblclick"),
        )
    ]
    selected_q = {"or": [{"param": "q_pin", "empty": False}, {"param": "q_hover", "empty": False}]}
    selected_bin = {
        "or": [{"param": "bin_pin", "empty": False}, {"param": "bin_hover", "empty": False}],
    }
    point_tooltip = [
        {"field": "question_id", "type": "nominal"}, {"field": "区间", "type": "nominal"},
        {"field": "value", "title": "当前纵轴值", "type": "quantitative", "format": fmt},
        {"field": "mass", "title": "该题注意力贡献", "type": "quantitative", "format": ".2%"},
    ]
    selected_line = {
        "data": {"name": "focus_points"}, "transform": [{"filter": selected_q}],
        "mark": {"type": "line", "color": "#1f2937", "strokeWidth": 2.2, "point": True},
    }
    line_encoding = {
        "y": {**y, "field": "value"}, "detail": {"field": "question_id", "type": "nominal"},
        "order": {"field": "bin_idx", "type": "quantitative"}, "tooltip": point_tooltip,
    }

    # 桶占满整格，柱间距由 xOffset 控制，使上图的桶边界与下图的半整数对齐。
    x = grouped_bar_x_encoding({
        "field": "区间", "type": "nominal", "sort": labels, "title": None,
        "scale": {"type": "band", "paddingInner": 0, "paddingOuter": 0},
        "axis": {"labelAngle": -30, "gridDash": [3, 3], "grid": True},
    })
    offset = grouped_bar_x_offset_encoding({
        "field": "设置", "type": "nominal", "sort": setting_labels, "scale": {"paddingOuter": 0.25},
    })
    color = {
        "field": "设置", "type": "nominal", "legend": None,
        "scale": {"domain": setting_labels, "range": list(colors.values())},
    }
    bar_tooltip = [
        {"field": "设置", "type": "nominal"}, {"field": "区间", "type": "nominal"},
        {"field": "mean", "title": "均值", "type": "quantitative", "format": fmt},
        {"field": "p50", "type": "quantitative", "format": fmt},
        {"field": "p10–p90", "type": "nominal"}, {"field": "非零题数", "type": "nominal"},
        {"field": "mean_mass", "title": "平均注意力贡献", "type": "quantitative", "format": ".2%"},
    ]
    bar = {
        "name": "hist_bars", "mark": {"type": "bar"},
        "encoding": {
            "x": x, "xOffset": offset, "y": {**y, "field": "mean"},
            "color": color, "tooltip": bar_tooltip,
        },
    }
    upper = [bar]
    for zero in zero_bar_indicator_layers(x, offset, "mean", color, tooltip=bar_tooltip):
        zero["encoding"].update(x=x, y=bar["encoding"]["y"], color={**color, "legend": None})
        upper.append(zero)
    if len(hists) > 1:
        # 图例只改变上图各系列的可见性，不改变下图的聚焦设置。
        color["legend"] = {
            "orient": "top", "title": None, "direction": "horizontal", "gridAlign": "all",
            "columns": max(1, min(len(setting_labels), plot_width // 125)),
        }
        params.extend([
            {
                "name": "setting_hover", "views": ["hist_bars"], "bind": {"legend": "pointerover"},
                "select": {"type": "point", "fields": ["设置"], "toggle": False},
            },
            {
                "name": "setting_hidden", "views": ["hist_bars"], "bind": "legend",
                "select": {"type": "point", "fields": ["设置"], "toggle": "true", "clear": False},
            },
        ])
        for layer in upper:
            layer["transform"] = [
                *layer.get("transform", ()),
                {"filter": {"not": {"param": "setting_hidden", "empty": False}}},
            ]
            layer["encoding"]["opacity"] = {
                "condition": {"param": "setting_hover", "value": 1}, "value": 0.18,
            }
    else:
        upper.extend([
            {
                "mark": {"type": "rule", "color": "#475569", "strokeWidth": 1},
                "encoding": {
                    "x": x, "y": {**y, "field": "p10"}, "y2": {"field": "p90"},
                    "tooltip": bar_tooltip,
                },
            },
            {
                "mark": {"type": "tick", "orient": "horizontal", "color": "#1f2937", "size": 16},
                "encoding": {"x": x, "y": {**y, "field": "p50"}, "tooltip": bar_tooltip},
            },
        ])
    boundary = ATTN_HIST_SCHEMES[mode]["unit_boundary"]
    if boundary is not None:
        first_at_unit = int(boundary["coarse" if coarse else "fine"] + 0.5)
        upper.append({
            "data": {"name": "focus_mean"},
            "transform": [{"filter": {"field": "bin_idx", "equal": first_at_unit}}],
            "mark": {"type": "rule", "color": "#64748b", "strokeDash": [5, 3]},
            "encoding": {"x": {**x, "bandPosition": 0}},
        })
    upper.append({**selected_line, "encoding": {**line_encoding, "x": x}})

    scatter_x = {
        "field": "x", "type": "quantitative", "title": x_title,
        "scale": {"domain": [-0.5, len(labels) - 0.5], "nice": False},
        "axis": {
            "values": list(range(len(labels))), "labelAngle": -30, "grid": False,
            "labelExpr": f"{json.dumps(labels, ensure_ascii=False)}[datum.value]",
        },
    }
    positive = "datum.value > 0"
    lower = [
        {
            "data": {"name": "focus_mean"}, "transform": [{"filter": selected_bin}],
            "mark": {"type": "rect", "color": "#cbd5e1", "opacity": 0.35},
            "encoding": {"x": {**scatter_x, "field": "left"}, "x2": {"field": "right"}},
        },
        {
            "data": {"name": "focus_mean"},
            "mark": {"type": "line", "color": focus_color, "opacity": 0.25, "strokeDash": [4, 4]},
            "encoding": {"x": {**scatter_x, "field": "bin_idx"}, "y": {**y, "field": "mean"}},
        },
        {
            "name": "hist_points", "data": {"name": "focus_points"}, "mark": {"type": "circle"},
            "encoding": {
                "x": scatter_x, "y": {**y, "field": "value"}, "tooltip": point_tooltip,
                "color": {"condition": {"test": positive, "value": focus_color}, "value": "#b8c2cc"},
                "opacity": {"condition": {"test": positive, "value": 0.5}, "value": 0.3},
                "size": {"condition": {"test": positive, "value": 20}, "value": 12},
            },
        },
        {
            **selected_line,
            "mark": {**selected_line["mark"], "point": {"filled": True, "size": 48}},
            "encoding": {**line_encoding, "x": scatter_x},
        },
    ]
    return {
        "description": (
            f"横轴为{x_title}，纵轴为{y_mode}。上图为各设置均值，"
            f"下图为{settings[focus]['short_label']} 的逐题分布。"
        ),
        "datasets": datasets, "params": params, "background": "transparent",
        "vconcat": [
            {
                "width": plot_width, "height": 240, "data": {"name": "summary"}, "layer": upper,
                "transform": [{
                    "calculate": f"format(datum.p10, '{fmt}') + ' – ' + format(datum.p90, '{fmt}')",
                    "as": "p10–p90",
                }],
            },
            {"width": plot_width, "height": 240, "layer": lower},
        ],
        "resolve": {"scale": {"x": "independent", "y": "independent"}},
        "config": {"view": {"stroke": None}, **GROUPED_BAR_CONFIG},
    }


def _attn_hist_section(group, settings):
    hists = {
        k: v for k, v in group.get("attn_hist_l0", {}).items()
        if k in settings and v.get("question_ids")
    }
    if not hists:
        return
    with dashboard_section(
        "L0 干扰区全量 token 注意力分布",
        caption="上图展示跨设置、跨题的汇总分布；下图展示聚焦设置的逐题全量分布。"
                "悬停或单击上图某桶可高亮下图对应列；悬停或单击下图某点可串起该题完整分布"
                "并同步叠加到上图对比（单击锁定，双击空白取消）。",
    ):
        left, middle, right = st.columns([1.2, 1.8, 1.0])
        x_mode = left.radio(
            "横轴", ["绝对占比 p", "相对均匀倍率 N·p"], horizontal=True, key="l0_hist_x_mode",
        )
        y_mode = middle.radio(
            "纵轴", ["token 数量", "注意力贡献占比", "token 占比"],
            horizontal=True, key="l0_hist_y_mode",
        )
        granularity = right.radio(
            "粒度", ["粗桶", "细桶"], horizontal=True, key="l0_hist_granularity",
        )
        if len(hists) > 1:
            focus = st.selectbox(
                "下图聚焦设置", list(hists), format_func=lambda k: settings[k]["short_label"],
                key="l0_hist_focus",
            )
            guide = "悬停上图图例可突出对应设置，单击可切换显隐。"
        else:
            focus = next(iter(hists))
            guide = "上图细竖线表示 p10–p90，短横线表示中位数。"
        mode = "prob" if x_mode == "绝对占比 p" else "ratio"
        plot_width = max(480, measure_container_width("l0-attn-hist") - 80)
        spec = _attn_hist_spec(
            hists, settings, focus, mode, y_mode, granularity == "粗桶", plot_width=plot_width,
        )
        st.vega_lite_chart(spec, width="content")
        st.caption(
            f"{guide}下图淡虚线表示 {settings[focus]['short_label']} 的跨题均值。"
            "每题先在各头的干扰区内归一化得到 p，按 p 或 N_di · p 分箱，再按 32 个头的干扰注意力质量"
            "加权，因此 token 数量可以是小数。N_di 为该题可见干扰 token 数，1× 表示均匀分配。"
            "跨题统计包含零值。token 数量和 token 占比采用 symlog 对称对数轴，使 0 落在基线，"
            "高数量级保持对数间隔。值为 0 的题点以淡灰色显示在基线上。"
        )


def _line_chart(
    settings, points, metric, title, limits, windows=False, phase=False, axis_titles=None,
):
    if not points:
        st.info(NO_POINTS)
        return
    field = "槽位" if phase else "层号"
    start, end = limits
    axis = {"format": "d", "tickMinStep": 1}
    if not phase:
        axis["labelExpr"] = "'L' + datum.label"
    x = {
        "field": field, "type": "quantitative", "axis": axis,
        "scale": {"domain": [start - 0.5, end + 0.5], "nice": False},
    }
    y = {"field": metric, "type": "quantitative", "scale": {"zero": not windows}}
    colors, groups = _palette(settings, points)
    spec = interactive_line_chart_spec(
        x=x, y=y, series_field="设置", colors=colors, legend_groups=groups, height=300,
        tooltip=[
            {"field": "设置"}, {"field": field},
            {"field": metric, "title": title, "type": "quantitative", "format": ".5g"},
        ],
    )
    layers = spec["layer"][0]["layer"]
    layers[-1]["mark"]["point"] = {"size": 14 if phase else 24}
    if phase:
        rule = reference_rule_layer("y", 1)
        rule["data"] = {"values": [{}]}
        layers.insert(0, rule)
    if windows:
        for window, color in ((SHALLOW_LAYERS[1:], "#dfaa58"), (RETRIEVAL_LAYERS, "#558dcd")):
            left, right = max(start, window[0]), min(end, window[-1])
            if left <= right:
                layers.insert(-1, {
                    "data": {"values": [{}]},
                    "mark": {"type": "rect", "color": color, "opacity": 0.12},
                    "encoding": {
                        "x": {"datum": left - 0.5, "type": "quantitative"},
                        "x2": {"datum": right + 0.5},
                    },
                })
    _render(points, spec, f"横轴为{field}，纵轴为{title}", axis_titles=axis_titles)


def _layer_curve(group, settings, metric, title, limits, windows=False):
    points = [
        {"设置": s["short_label"], "层号": row["layer"], metric: row[metric]}
        for key, s in settings.items()
        for row in group["layers_full"][key]
        if limits[0] <= row["layer"] <= limits[1] and row[metric] is not None
    ]
    _line_chart(settings, points, metric, title, limits, windows=windows)


def _phase_curve(group, settings):
    phases = {
        key: phase for key, phase in group["phase_l0"].items()
        if key in settings and phase["l0_max_lift"] is not None
    }
    if not phases:
        return
    with st.container(border=True):
        periods = sorted({p["phase_period"] for p in phases.values()})
        period = periods[0]
        title = "L0 干扰区周期槽位相位比 di_phase_lift"
        st.markdown(f"**{title}**")
        if len(periods) > 1:
            period = st.selectbox(
                "相位周期", periods, index=periods.index(128) if 128 in periods else 0,
                format_func=lambda p: f"P={p}",
            )
        points = [
            {"设置": settings[key]["short_label"], "槽位": i, "di_phase_lift": lift}
            for key, phase in phases.items() if phase["phase_period"] == period
            for i, lift in enumerate(phase["di_phase_lift"]) if lift is not None
        ]
        _line_chart(
            settings, points, "di_phase_lift", title, (0, period - 1),
            phase=True, axis_titles={"x": "相位槽位"},
        )
        st.caption(
            f"按编码周期 P={period} 对齐干扰区槽位，统计各相位注意力质量相对可见曝光比例的倍率。"
            "虚线为均匀分布基准 1；峰值越高说明注意力越集中在少数固定周期槽位。"
        )


def _shallow(group, settings):
    with dashboard_section(
        "上游核心指标总览",
        caption="D=all full · 各设置按自身题群汇总，跨层均值仅计窗口内有记录的层。"
                "di=干扰区、ev=证据区、q=问题区。悬停列头可查看中英文全称。"
                "向右滚动可查看两个窗口的 Key 几何与证据区指标。",
    ):
        rows = [
            {
                "设置": s["short_label"],
                **{
                    label: group["overview"][key][field]
                    for field, label in OVERVIEW_COLUMNS.items()
                },
            }
            for key, s in settings.items()
        ]
        st.dataframe(
            rows, width="stretch", hide_index=True,
            column_config={
                "设置": st.column_config.TextColumn(pinned=True),
                **{
                    label: st.column_config.NumberColumn(help=OVERVIEW_HELP[field])
                    for field, label in OVERVIEW_COLUMNS.items()
                },
            },
        )
    with dashboard_section(
        "L0 输入模长与干扰区有效打分",
        caption="对照左右两图可见：L0 输入模长放大本身不决定退化（层前 RMSNorm 屏蔽了纯尺度），"
                "真正将健康组与漏检/退化区分开的是右侧干扰区有效打分的符号与构成。",
    ):
        left, right = st.columns(2, border=True)
        with left:
            title = "输入模长比（相对词表）"
            st.markdown(f"**{title}**")
            log = st.checkbox("对数纵轴", help="仅显示正值。")
            _bar_chart(
                group, settings,
                {"l0_di_norm_ratio": "干扰区 di_norm_ratio", "l0_ev_norm_ratio": "证据区 ev_norm_ratio"},
                f"L0 {title}", reference=1, log=log,
            )
            st.caption(
                "L0 输入处干扰区与证据区软压缩隐态平均 L2 模长相对词表 embedding 均值的倍数，"
                "虚线为词表基准 1×。"
            )
        with right:
            title = "干扰区有效打分 di_eff vs 干扰区仅偏置有效打分 di_beff"
            st.markdown(f"**{title}**")
            _bar_chart(
                group, settings, {"l0_di_eff": "di_eff", "l0_di_beff": "di_beff"}, f"L0 {title}", 0,
            )
            st.caption(
                "`di_eff` 为干扰区扣除长度项 ln(N_di) 后的单 token 等价有效 logit；"
                "`di_beff` 仅保留双折样本外估计的干扰区公共静态均值 Key（施加 RoPE 后打分）。"
                "虚线为 0 基准：\n"
                "- `di_eff` 高且 `di_beff` 几乎一样高（如 SDCC）：干扰区异常高分主要由全局公共静态均值偏置驱动；\n"
                "- `di_eff` 高但 `di_beff` 很低/为负（如 ICAE）：全局均值并不抢注意力，"
                "高分主要来自少数局部或周期固定槽位的去偏置残差热点；\n"
                "- 两者均为负（如原生基线与 LCLM）：单 token 竞争力低，浅层没有异常抢占注意力。"
            )
    with dashboard_section(
        "L0 干扰区尖峰分布与归因",
        caption="结合三张图依次看“有没有尖峰（排名占比）”“尖峰是偏置还是残差撑起来的（偏置/残差拆解）”"
                "以及“尖峰落在干扰区的哪里（位置与距离分布）”。",
    ):
        spikes = {key: row for key, row in group.get("spike_l0", {}).items() if key in settings}
        left, right = st.columns(2, border=True)
        with left:
            st.markdown("**Top-10 排名注意力占比分布**")
            _spike_rank_chart(settings, spikes)
        with right:
            st.markdown("**Top-10 偏置与残差贡献拆解**")
            mode = st.radio(
                "归因展示形式", ["柱状拆解", "二维象限"], horizontal=True,
                label_visibility="collapsed", key="l0_spike_attr_mode",
            )
            if mode == "二维象限":
                _attribution(group, settings)
            elif _bar_chart(
                group, settings,
                {
                    "l0_di_top10_bias_lift": "偏置增量 di_top10_bias_lift",
                    "l0_di_top10_res_lift": "残差增量 di_top10_res_lift",
                },
                "L0 干扰区 Top-10 偏置与残差贡献拆解", reference=0,
            ):
                st.caption(
                    "将干扰区原始 Top-10 相对全区平均 logit 的总高出量精确拆为两项之和："
                    "偏置增量（di_top10_bias_lift，公共均值 Key 与 RoPE 相位对齐贡献）"
                    "与残差增量（di_top10_res_lift，个体内容残差贡献）。"
                    "某项为负表示该项在 Top-10 位置上低于全区平均。"
                )
        if spikes:
            with st.container(border=True):
                st.markdown("**Top-10 命中位置分布**")
                _spike_position_chart(settings, spikes)
    _attn_hist_section(group, settings)
    with dashboard_section(
        "浅层干扰区 V 偏置、O 端注入与周期相位",
        caption="联合三图可对照两类浅层注入路径：SDCC 以持续偏高的 V 端静态偏置为主，"
                "ICAE 则表现为 L0 少数周期槽位热点并伴随 L4–L6 输出投影模长抬升。",
    ):
        left, right = st.columns(2, border=True)
        with left:
            title = "L0–L6 干扰区 V 偏置比 di_v_raw vs di_v_debias"
            st.markdown(f"**{title}**")
            _bar_chart(
                group, settings, {"l06_di_v_raw": "di_v_raw", "l06_di_v_debias": "di_v_debias"},
                title,
            )
            st.caption(
                "di_v_raw 为干扰区 Value 题内均值投影能量比，di_v_debias 为双折样本外估计全局公共方向"
                "扣除题内均值后的静态偏置能量比；两者均高说明干扰区获注意后主要注入公共常数偏置。"
            )
        with right:
            title = "L0–L7 干扰区输出投影模长 di_o_norm"
            st.markdown(f"**{title}**")
            _layer_curve(group, settings, "di_o_norm", title, (0, 7))
            st.caption(
                "末位问题区注意力输出经 W_O 投影后仅来自干扰区分量的 L2 模长，"
                "直接度量干扰区注入浅层残差流的实际幅度。"
            )
        _phase_curve(group, settings)


def _geometry(group, settings):
    last = max(
        (row["layer"] for key in settings for row in group["layers_full"][key]), default=0,
    )
    with dashboard_section(
        "Key 分布几何 · 区域与层号",
        caption="区域切换作用于有效秩与均值能量比两张图；层号范围作用于下方全部三张图。",
    ):
        left, right = st.columns(2)
        region = left.radio(
            "区域", list(GEOMETRY_REGIONS), horizontal=True,
            format_func=lambda r: f"{GEOMETRY_REGIONS[r]} ({GEOMETRY_REGION_FULL[r]} / {r})",
        )
        limits = right.slider("层号范围", 0, last, (0, last), format="L%d") if last else (0, 0)
    label = GEOMETRY_REGIONS[region]
    for metric, title, caption in (
        (
            f"{region}_k_erank", f"{label} RoPE 前 Key 有效秩 {region}_k_erank",
            "施加 RoPE 前区域中心化 Key 协方差奇异值谱的指数有效秩，"
            "衡量去均值后的内容维度多样性（数值越低说明维度坍缩越严重）。",
        ),
        (
            "di_k_cos", "干扰区 RoPE 前 Key 均值与 text 余弦 di_k_cos",
            "施加 RoPE 前干扰区均值 Key 与同题等长纯文本对照（D=all text）均值 Key 的余弦相似度，"
            "衡量压缩表示与文本流形的对齐程度（仅在干扰区定义，不随上方区域切换改变；原生基线无对照）。",
        ),
        (
            f"{region}_k_p_global", f"{label} RoPE 前 Key 均值能量比 {region}_k_p_global",
            "施加 RoPE 前区域公共均值方向所占 Key 总能量的比例；"
            "越接近 1 说明各位置 Key 越被单一公共方向主导、个体语义差异越小。",
        ),
    ):
        with dashboard_section(title):
            _layer_curve(group, settings, metric, title, limits, windows=True)
            st.caption(caption + "浅橙色带标示 L1–L6，浅蓝色带标示 L22–L29。")


def _dumbbell(settings, metric, points):
    if not points:
        st.info("当前设置没有该指标的 full / text 配对值。")
        return
    number = {"type": "quantitative", "scale": {"zero": False, "padding": 12}}
    encoding = {
        "y": {"field": "设置", "type": "nominal", "sort": [p["设置"] for p in points]},
        "tooltip": [{"field": "设置"}] + [
            {"field": field, "type": "quantitative", "format": metric["format"]}
            for field in ("full", "text", "差值")
        ],
    }
    full = {**encoding, "x": {**number, "field": "full"}}
    text = {**encoding, "x": {**number, "field": "text"}}
    layers = [
        {
            "mark": {"type": "rule", "strokeWidth": 2},
            "encoding": {**full, "x2": {"field": "text"}},
        },
        {"mark": {"type": "point", "filled": True, "size": 70}, "encoding": full},
        {
            "mark": {"type": "point", "filled": False, "size": 140, "strokeWidth": 2},
            "encoding": text,
        },
    ]
    _point_chart(
        settings, points, layers,
        f"横轴为{metric['title']}（实心 full、空心 text），纵轴为设置",
        max(145, 32 * len(points)),
    )


def _counterfactual(group, settings):
    rows = {}
    column_config = {
        "设置": st.column_config.TextColumn(pinned=True),
        "题数": st.column_config.NumberColumn(help=OVERVIEW_HELP["samples"]),
    }
    for key, s in settings.items():
        rows[key] = {"设置": s["short_label"], "题数": group["samples"][key]}
    with dashboard_section(
        VIEWS[2],
        caption="固定同题证据区，仅将干扰区替换为等长纯文本；实心圆为 full，空心圈为 text，"
                "仅绘制有配对的设置。对照上排上游与下排下游的同步回落，可验证异常由软压缩干扰表示触发。",
    ):
        for i, metric in enumerate(COUNTERFACTUAL_SPECS):
            if i % 2 == 0:
                columns = st.columns(2, border=True)
            field = metric["key"]
            label = metric["short_title"]
            for suffix in ("full", "text", "Δ"):
                column_config[f"{label} · {suffix}"] = st.column_config.NumberColumn(
                    help=f"{OVERVIEW_HELP[field]} · {suffix}",
                )
            points = []
            for key, row in rows.items():
                pair = group["counterfactual"][key][field]
                full, text = pair["full"], pair["text"]
                delta = None
                if full is not None and text is not None:
                    delta = text - full
                    points.append({"设置": row["设置"], "full": full, "text": text, "差值": delta})
                row[f"{label} · full"] = full
                row[f"{label} · text"] = text
                row[f"{label} · Δ"] = delta
            with columns[i % 2]:
                st.markdown(f"**{metric['group_role']} · {metric['title']}**")
                _dumbbell(settings, metric, points)
                if points:
                    st.caption(metric["caption"])
    with dashboard_section(
        "反事实前后数值对照表",
        caption="表中保留全部设置，Δ = text − full；缺失值留空。",
    ):
        st.dataframe(
            list(rows.values()), hide_index=True, width="stretch",
            column_config=column_config,
        )


@st.cache_data(show_spinner="正在渲染静态预览图…", max_entries=4)
def _render_preview_cached(data, cohort, setting_keys, dpi):
    return render_figure_bundle(data, cohort, setting_keys, dpi=dpi)


def _static_preview(data, cohort, settings):
    with dashboard_section(
        "静态展示图预览设置",
        caption="预览沿用侧边栏的题群与设置，仅在内存中渲染。导出会覆盖同名文件。",
    ):
        quality, export = st.columns([3, 2], vertical_alignment="center")
        resolutions = {"180 DPI（快速预览）": 180, "300 DPI（高清校验）": 300}
        dpi = resolutions[quality.radio("清晰度", list(resolutions), horizontal=True)]
        bundle = _render_preview_cached(data, cohort, tuple(settings), dpi)
        if export.button("导出 PNG + SVG 到 artifacts"):
            paths = write_figure_bundle(bundle, DEFAULT_FIGURES_DIR)
            st.success(f"已导出 {len(paths)} 个文件到 `{DEFAULT_FIGURES_DIR}`。")
    for item in bundle:
        with dashboard_section(item["title"]):
            st.image(item["png_bytes"], width="stretch")
            st.caption(item["caption"])
            st.caption(
                f"{item['width_px']} × {item['height_px']} px · {dpi} DPI · 同源矢量 SVG 可导出"
            )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--input-path", type=Path, default=DEFAULT_DASHBOARD_DATA_PATH)
    path = parser.parse_args(argv).input_path.expanduser()
    st.set_page_config(page_title="上游表示机理与成因分析", layout="wide")
    st.title("上游表示机理与成因分析")
    overview = sidebar_overview_card()
    data = load_dashboard_data(path)
    if data is None:
        overview.caption(f"数据源 · {path.name}（缺失）")
        _preparation_help(path)
        return
    view = sidebar_view_card(VIEWS)
    cohorts = [name for name in COHORTS if name in data["cohorts"]]
    cohort = sidebar_view_card(cohorts, label="题群", format_func=COHORTS.__getitem__)
    group = data["cohorts"][cohort]
    available = [s for s in data["settings"] if s["key"] in group["samples"]]
    counts = set(group["samples"].values())
    count = str(min(counts)) if len(counts) == 1 else f"{min(counts)}–{max(counts)}"
    overview.caption(
        f"数据源 · {path.name}  \n{COHORTS[cohort]} · {len(available)} 个设置 · 每设置 {count} 题"
    )
    settings = _sidebar_settings(available)
    if not settings:
        with dashboard_section():
            st.info("请勾选至少一个设置。")
        return
    if view == VIEWS[0]:
        _shallow(group, settings)
    elif view == VIEWS[1]:
        _geometry(group, settings)
    elif view == VIEWS[2]:
        _counterfactual(group, settings)
    else:
        _static_preview(data, cohort, settings)


if __name__ == "__main__":
    main()
