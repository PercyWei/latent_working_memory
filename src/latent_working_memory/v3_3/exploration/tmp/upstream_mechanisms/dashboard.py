"""LongMemEval 上游表示机理与成因分析，仅读取本地 dashboard_data.json。"""

import argparse
import json
import math
from operator import itemgetter
from pathlib import Path
from shlex import quote

import numpy as np
import streamlit as st

from latent_working_memory.dashboard_charts import (
    _interactive_legend_group,
    _series_opacity_expr,
    _visible_pin_transforms,
    dashboard_section,
    interactive_bar_chart_spec,
    interactive_line_chart_spec,
    reference_rule_layer,
    render_vega_chart,
)
from latent_working_memory.dashboard_sidebar import (
    sidebar_grouped_selector,
    sidebar_overview_card,
    sidebar_view_card,
)
from latent_working_memory.v3_3.exploration import REGIONS
from latent_working_memory.v3_3.exploration.exp7p_unified_xray_probe.summarize import (
    REGION_LABELS,
    REGION_PREFIX,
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
)


VIEWS = (
    "L0 输入残差流（H）",
    "浅层触发与双路径分叉（K · V · O）",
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


def _render_bars(points, spec, description, reference, log):
    layers = spec["layer"][0]["layer"]
    if reference is not None:
        layers[0]["data"] = {"values": [{}]}
    if log:
        # 对数轴没有零点，给最短的柱也留出正值基底。
        bar = next(layer for layer in layers if layer["mark"]["type"] == "bar")
        y = bar["encoding"]["y"]
        base = min(1.0, min(p[y["field"]] for p in points)) * 0.5
        y["scale"] = {"type": "log", "zero": False, "domainMin": base}
        bar["encoding"]["y2"] = {"datum": base}
        # 已滤除非正值，无需绘制基线处的零值短条和标签。
        layers[:] = [layer for layer in layers if layer["mark"]["type"] == "rule"] + [bar]
        description += "（对数刻度）"
    _render(points, spec, description)


def _bar_chart(group, settings, metrics, title, reference=None, log=False, values_by_key=None) -> bool:
    source = group["overview"] if values_by_key is None else values_by_key
    labels = [s["short_label"] for key, s in settings.items() if key in source]
    points = [
        {"设置": s["short_label"], "指标": label, "值": value}
        for key, s in settings.items() if key in source
        for metric, label in metrics.items()
        if (value := source[key][metric]) is not None and (not log or value > 0)
    ]
    if not points:
        st.info(NO_POINTS)
        return False
    x = {
        "field": "设置", "type": "nominal", "sort": labels,
        "axis": {"labelAngle": -35 if len(labels) > 4 else 0},
    }
    y = {"field": "值", "type": "quantitative", "scale": {"zero": True}}
    spec = interactive_bar_chart_spec(
        x=x, y=y, colors=dict(zip(metrics.values(), ("#3168a0", "#d88439"), strict=True)),
        series_field="指标", height=280,
        tooltip=[
            {"field": "设置"}, {"field": "指标"},
            {"field": "值", "type": "quantitative", "format": ".5g"},
        ],
        y_references=() if reference is None else (reference,),
    )
    _render_bars(points, spec, f"横轴为设置，纵轴为{title}", reference, log)
    return True


def _l0_entry_bar_chart(
    entries, settings, field, title, value_label, fmt, reference=None, log=False,
) -> bool:
    is_norm = field == "norm_ratio_vs_vocab"
    points = []
    for key, entry in entries.items():
        for region in REGIONS:
            row = entry["regions"][region]
            if row is None or row[field] is None or (log and row[field] <= 0):
                continue
            point = {
                "设置": settings[key]["short_label"], "区域": REGION_LABELS[region],
                value_label: row[field], "token 数": row["tokens"],
            }
            if is_norm:
                point["平均模长"] = row["mean_norm"]
                point["词表均值"] = entry["vocab_mean_norm"]
            points.append(point)
    if not points:
        st.info(NO_POINTS)
        return False
    labels = [REGION_LABELS[r] for r in REGIONS]
    colors, groups = _palette(settings, points)
    tooltip = [
        {"field": "设置"}, {"field": "区域"},
        {"field": value_label, "type": "quantitative", "format": fmt},
    ]
    if is_norm:
        tooltip.extend(
            {"field": label, "type": "quantitative", "format": ".4g"}
            for label in ("平均模长", "词表均值")
        )
    tooltip.append({"field": "token 数", "type": "quantitative", "format": ",d"})
    spec = interactive_bar_chart_spec(
        x={
            "field": "区域", "type": "nominal", "sort": labels,
            "scale": {"domain": labels}, "axis": {"labelAngle": 0},
        },
        y={"field": value_label, "type": "quantitative", "scale": {"zero": True}},
        colors=colors, series_field="设置", legend_groups=groups, height=300, tooltip=tooltip,
        y_references=() if reference is None else (reference,),
    )
    _render_bars(points, spec, f"横轴为区域，纵轴为{title}", reference, log)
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


def _attribution(group, settings, summary=None):
    if summary is None:
        scope = "Top-10 "
        x, y, size = "di_top10_bias_lift", "di_top10_res_lift", "di_c10"
        metrics = {
            x: "L0 干扰区 Top-10 偏置增量", y: "L0 干扰区 Top-10 残差增量",
            size: "L0 干扰区 Top-10 注意力占比",
        }
        summary = {
            key: {field: group["overview"][key][f"l0_{field}"] for field in metrics}
            for key in settings
        }
        description = _ATTRIBUTION_DESCRIPTION
        caption = "横轴高而纵轴接近 0 指向全局静态均值偏置驱动，纵轴高且气泡大指向少数局部或周期残差热点驱动。"
    else:
        scope = "全量"
        x, y, size = "di_all_bias_lift", "di_all_res_lift", "di_mass"
        metrics = {
            x: "L0 干扰区全量偏置增量", y: "L0 干扰区全量残差增量",
            "di_all_total_lift": "L0 干扰区全量总增量", size: "L0 干扰区注意力质量",
        }
        description = (
            "横轴为全量偏置增量（di_all_bias_lift），纵轴为全量残差增量（di_all_res_lift）。"
            "气泡面积表示 L0 干扰区注意力质量 di_mass。"
        )
        caption = (
            "偏置由对侧折的均值 Key 在各位置旋转后打分，残差为原始打分减去偏置。"
            "两轴之和为全部可见干扰 token 相对区内平均 logit 的增量，按注意力加权后再跨题平均。"
        )
    points = [
        {"设置": settings[key]["short_label"], **values}
        for key, values in summary.items() if None not in values.values()
    ]
    if not points:
        st.info(NO_POINTS)
        return
    bubble = {
        "mark": {"type": "circle", "fillOpacity": 0.8, "stroke": "white", "strokeWidth": 1},
        "encoding": {
            "x": {"field": x, "type": "quantitative"},
            "y": {"field": y, "type": "quantitative"},
            "size": {
                "field": size, "type": "quantitative", "legend": None,
                "scale": {"range": [60, 1400], "zero": True},
            },
            "tooltip": [{"field": "设置"}] + [
                {"field": field, "title": f"{title} {field}", "type": "quantitative", "format": ".4f"}
                for field, title in metrics.items()
            ],
        },
    }
    _point_chart(
        settings, points, [bubble], description, 320, references=("x", "y"),
        axis_titles={"x": f"{scope}偏置增量 {x}", "y": f"{scope}残差增量 {y}"},
    )
    st.caption(description + caption)


def _selected_l0(records, settings):
    return {key: records[key] for key in settings if key in records}


def _all_lifts(attr):
    return {
        f"di_{field}": float(np.mean(attr[field]))
        for field in ("all_bias_lift", "all_res_lift", "all_total_lift")
    }


def _all_attribution(group, settings):
    attrs = _selected_l0(group.get("attn_attr_l0", {}), settings)
    if not attrs:
        st.info("尚未补采全量偏置与残差拆解（l0_attn_attr.jsonl），运行 collect_l0_hist.py 并重跑 prepare.py 后自动展示。")
        return
    mode = st.radio(
        "全量归因展示形式", ["柱状拆解", "二维象限"], horizontal=True,
        label_visibility="collapsed", key="l0_all_attr_mode",
    )
    summary = {
        key: {**_all_lifts(attr), "di_mass": group["overview"][key]["l0_di_mass"]}
        for key, attr in attrs.items()
    }
    if mode == "二维象限":
        _attribution(group, settings, summary)
    elif _bar_chart(
        group, settings,
        {"di_all_bias_lift": "偏置增量 di_all_bias_lift", "di_all_res_lift": "残差增量 di_all_res_lift"},
        "L0 干扰区全量偏置与残差贡献拆解", reference=0, values_by_key=summary,
    ):
        st.caption(
            "各头对全部可见干扰 token 按注意力加权，计算相对区内平均 logit 的增量。"
            "头间按干扰注意力质量加权，跨题取均值。"
            "偏置增量（di_all_bias_lift）来自双折样本外估计的公共均值 Key 与 RoPE 相位对齐，"
            "残差增量（di_all_res_lift）来自各位置剩余的 Key 分量。两者之和为总增量（di_all_total_lift）。"
        )


def _attn_bins(records, mode, fields, coarse):
    # 分布和归因先按同一组边界在题内合并细桶，再分别计算跨题统计量。
    bins = np.asarray([records[f"{mode}_{field}"] for field in fields], dtype=float)
    if not coarse:
        return bins
    groups = ATTN_HIST_SCHEMES[mode]["coarse_groups"]
    return np.stack([bins[:, :, lo:hi].sum(axis=2) for _, (lo, hi) in groups], axis=2)


def _attn_hist_rows(hists, settings, labels, mode, y_mode, coarse):
    rows = []
    for key, hist in hists.items():
        counts, masses = _attn_bins(hist, mode, ("counts", "masses"), coarse)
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
            rows.append({
                "设置": settings[key]["short_label"], "区间": label,
                "mean": float(means[i]), "min": low, "p10": p10, "p50": p50, "p90": p90,
                "max": high, "nonzero": int(nonzero[i]), "mean_mass": float(mean_mass[i]),
                "非零题数": f"{nonzero[i]} / {len(values)}",
            })
    return rows


def _add_unit_rule(layers, mode, coarse, x):
    boundary = ATTN_HIST_SCHEMES[mode]["unit_boundary"]
    if boundary is not None:
        first_at_unit = int(boundary["coarse" if coarse else "fine"] + 0.5)
        layers.append({
            "data": {"values": [{"区间": x["sort"][first_at_unit]}]},
            "mark": {"type": "rule", "color": "#475569", "strokeWidth": 1.3, "strokeDash": [5, 3]},
            "encoding": {
                "x": {
                    "field": "区间", "type": "nominal", "sort": x["sort"],
                    "bandPosition": x["axis"]["bandPosition"],
                },
            },
        })


def _attn_hist_spec(labels, rows, settings, mode, y_mode, coarse):
    colors, groups = _palette(settings, rows)
    scale, fmt = {
        "token 数量": ({"type": "symlog", "constant": 0.1, "zero": True}, ".3g"),
        "注意力贡献占比": ({"zero": True}, ".2%"),
        "token 占比": ({"type": "symlog", "constant": 1e-4, "zero": True}, ".2~%"),
    }[y_mode]
    # 桶间距交给 xOffset，令分隔线和 1× 参考线共用合法的 bandPosition=0。
    x = {
        "field": "区间", "type": "nominal", "sort": labels, "axis": {"labelAngle": -30},
        "scale": {"paddingInner": 0, "paddingOuter": 0},
    }
    y = {
        "field": "mean", "type": "quantitative", "scale": scale,
        "axis": {"format": ".0%" if y_mode == "注意力贡献占比" else fmt},
    }
    tooltip = [
        {"field": "设置", "type": "nominal"}, {"field": "区间", "type": "nominal"},
        {"field": "mean", "title": "均值", "type": "quantitative", "format": fmt},
        {"field": "p50", "title": "中位数", "type": "quantitative", "format": fmt},
        {"field": "p10–p90", "type": "nominal"}, {"field": "min–max", "type": "nominal"},
        {"field": "非零题数", "type": "nominal"},
        {"field": "mean_mass", "title": "平均注意力贡献", "type": "quantitative", "format": ".2%"},
    ]
    spec = interactive_bar_chart_spec(
        x=x, y=y, colors=colors, series_field="设置", tooltip=tooltip, height=320, legend_groups=groups,
    )
    plot_group = spec["layer"][0]
    plot_group["transform"] = [
        *plot_group.get("transform", ()),
        {
            "calculate": f"format(datum.p10, '{fmt}') + ' – ' + format(datum.p90, '{fmt}')",
            "as": "p10–p90",
        },
        {
            "calculate": f"format(datum.min, '{fmt}') + ' – ' + format(datum.max, '{fmt}')",
            "as": "min–max",
        },
        {"calculate": "max(datum.mean, datum.p90)", "as": "label_y"},
    ]
    bar_layer = plot_group["layer"][0]
    bar_layer["mark"] = {"type": "bar", "fillOpacity": 0.72}
    x_enc = {k: v for k, v in bar_layer["encoding"]["x"].items() if k in ("field", "type", "sort")}
    plot_group["layer"].append({
        "transform": [
            {"filter": {"not": {"param": "legend_hidden", "empty": False}}},
            {"filter": "datum.p90 > datum.p10"},
        ],
        "mark": {"type": "rule", "color": "#1f2937", "strokeWidth": 1.3},
        "encoding": {
            "x": x_enc, "xOffset": bar_layer["encoding"]["xOffset"],
            "y": {"field": "p10", "type": "quantitative"}, "y2": {"field": "p90"},
            "opacity": _series_opacity_expr("设置", 0.12), "tooltip": tooltip,
        },
    })
    plot_group["layer"].append({
        "transform": [
            {"filter": {"not": {"param": "legend_hidden", "empty": False}}},
            {"filter": "datum.mean > 0"},
            {"filter": {"or": [
                {"param": "legend_hover", "empty": False},
                {"param": "legend_pin_hover", "empty": False},
            ]}},
        ],
        "mark": {
            "type": "text", "dy": -4, "fontSize": 9.5, "fontWeight": 500,
            "baseline": "bottom", "align": "center", "color": "#1f2937", "tooltip": None,
        },
        "encoding": {
            "x": x_enc, "xOffset": bar_layer["encoding"]["xOffset"],
            "y": {"field": "label_y", "type": "quantitative"},
            "text": {"field": "mean", "type": "quantitative", "format": fmt},
        },
    })
    _add_unit_rule(plot_group["layer"], mode, coarse, bar_layer["encoding"]["x"])
    return spec


def _attn_attr_rows(attrs, settings, labels, mode, coarse, part_mode):
    rows = []
    stacked = part_mode == "堆叠（偏置+残差）"
    for key in settings:
        if key not in attrs:
            continue
        masses, bias_num, total_num = _attn_bins(
            attrs[key], mode, ("masses", "bias_num", "total_num"), coarse,
        )
        for i, label in enumerate(labels):
            mass = float(masses[:, i].sum())
            if mass <= 0:
                continue
            # 分子与质量分别跨题求和。按各桶的平均质量加权后即可还原全量题均增量。
            bias = float(bias_num[:, i].sum()) / mass
            total = float(total_num[:, i].sum()) / mass
            res = total - bias
            base = {
                "设置": settings[key]["short_label"], "区间": label,
                "偏置增量": bias, "残差增量": res, "总增量": total,
                "mean_mass": mass / len(masses),
                "非零题数": f"{(masses[:, i] > 0).sum()} / {len(masses)}",
                "异号": bias * res < 0,
            }
            if stacked or part_mode == "仅偏置":
                rows.append({**base, "分量": "偏置增量", "增量": bias, "y0": 0.0, "y1": bias})
            if stacked or part_mode == "仅残差":
                ry0, ry1 = (bias, bias + res) if stacked and not base["异号"] else (0.0, res)
                rows.append({**base, "分量": "残差增量", "增量": res, "y0": ry0, "y1": ry1})

    lo = hi = 0.0
    for row in rows:
        lo = min(lo, row["y0"], row["y1"])
        hi = max(hi, row["y0"], row["y1"])
    pad = (hi - lo) * 0.06 if hi > lo else 1.0
    return rows, [lo - pad, hi + pad]


def _attn_attr_spec(labels, rows, settings, mode, coarse, part_mode, y_domain):
    colors, groups = _palette(settings, rows)
    x = {
        "field": "区间", "type": "nominal", "sort": labels, "axis": {"labelAngle": -30},
        "scale": {"domain": labels, "paddingInner": 0, "paddingOuter": 0},
    }
    y = {"field": "y1", "type": "quantitative", "scale": {"domain": y_domain, "nice": False}}
    tooltip = [
        {"field": "设置"}, {"field": "区间"},
        {"field": "偏置增量", "type": "quantitative", "format": "+.4g"},
        {"field": "残差增量", "type": "quantitative", "format": "+.4g"},
        {"field": "总增量", "type": "quantitative", "format": "+.4g"},
        {"field": "mean_mass", "title": "平均注意力贡献", "type": "quantitative", "format": ".3~%"},
        {"field": "非零题数"},
    ]
    spec = interactive_bar_chart_spec(
        x=x, y=y, colors=colors, series_field="设置", tooltip=tooltip, height=320,
        legend_groups=groups, y_references=(0,),
    )
    plot_group = spec["layer"][0]
    zero_rule, bar = plot_group["layer"][:2]
    zero_rule["data"] = {"values": [{}]}
    visible = bar["transform"][0]
    bar_enc = {**bar["encoding"], "y": {**y, "field": "y0"}, "y2": {"field": "y1"}}
    bar_x = bar_enc["x"]
    x_enc = {k: bar_x[k] for k in ("field", "type", "sort")}
    layers = [zero_rule]
    if part_mode != "仅残差":
        layers.append({
            "transform": [visible, {"filter": "datum['分量'] === '偏置增量'"}],
            "mark": {"type": "bar", "fillOpacity": 0.88},
            "encoding": bar_enc,
        })
    if part_mode != "仅偏置":
        layers.append({
            "transform": [visible, {"filter": "datum['分量'] === '残差增量'"}],
            "mark": {
                "type": "bar", "fillOpacity": 0.25 if part_mode == "堆叠（偏置+残差）" else 0.35,
                "strokeWidth": 1.0,
            },
            "encoding": {
                **bar_enc, "x": bar_x if part_mode == "仅残差" else x_enc, "stroke": bar_enc["color"],
            },
        })
    if part_mode == "堆叠（偏置+残差）":
        layers.append({
            "transform": [visible, {"filter": "datum['分量'] === '偏置增量' && datum['异号']"}],
            "mark": {"type": "circle", "color": "#1f2937", "size": 22},
            "encoding": {
                "x": x_enc, "xOffset": bar_enc["xOffset"], "y": {**y, "field": "总增量"},
                "opacity": bar_enc["opacity"], "tooltip": tooltip,
            },
        })
    _add_unit_rule(layers, mode, coarse, bar_x)
    plot_group["layer"] = layers
    return spec


def _attn_attr_section(attrs, settings, labels, mode, coarse, x_title):
    with st.container(border=True):
        st.markdown("**偏置与残差增量拆解**")
        if not attrs:
            st.info("尚未补采偏置与残差增量拆解（l0_attn_attr.jsonl），运行 collect_l0_hist.py 并重跑 prepare.py 后自动展示。")
            return
        part_mode = st.radio(
            "拆解显示", ["堆叠（偏置+残差）", "仅偏置", "仅残差"], horizontal=True,
            label_visibility="collapsed", key="l0_attr_part_mode",
        )
        rows, y_domain = _attn_attr_rows(attrs, settings, labels, mode, coarse, part_mode)
        spec = _attn_attr_spec(labels, rows, settings, mode, coarse, part_mode, y_domain)
        _render(
            rows, spec, f"偏置与残差增量拆解（{part_mode}）。横轴为{x_title}，纵轴为增量（logit）。",
            axis_titles={"x": x_title, "y": "增量（logit）"},
        )
        st.caption(
            "按设置配色并在各桶内并排分组。同色深色实心段为偏置增量，浅色带框段为残差增量；"
            "同号沿同侧堆叠，异号从 0 双向展开并以深色圆点标出两者净和（总增量）。各桶按注意力质量跨题加权，"
            "再按桶的平均注意力质量加权求和，即为上方全量注意力加权拆解的结果。"
        )


def _attn_hist_section(group, settings):
    hists = _selected_l0(group.get("attn_hist_l0", {}), settings)
    attrs = _selected_l0(group.get("attn_attr_l0", {}), settings)
    if not hists and not attrs:
        return
    with dashboard_section(
        "L0 干扰区全量 token 分桶分布与归因",
        caption="两张图共用上方横轴分桶与粗细粒度：先看各区间的 token 数量与注意力占比分布，"
                "再看对应区间的偏置与残差 logit 增量拆解。",
    ):
        left, right = st.columns([1.4, 1.0])
        x_mode = left.radio(
            "横轴", ["绝对占比 p", "相对均匀倍率 N·p"], horizontal=True, key="l0_hist_x_mode",
        )
        granularity = right.radio(
            "粒度", ["粗桶", "细桶"], horizontal=True, key="l0_hist_granularity",
        )
        mode = "prob" if x_mode == "绝对占比 p" else "ratio"
        coarse = granularity == "粗桶"
        scheme = ATTN_HIST_SCHEMES[mode]
        labels = (
            [label for label, _ in scheme["coarse_groups"]] if coarse else list(scheme["fine_labels"])
        )
        x_title = "干扰区注意力占比区间 p" if mode == "prob" else "相对均匀倍率区间 N_di · p"
        if hists:
            with st.container(border=True):
                st.markdown("**注意力分布**")
                y_mode = st.radio(
                    "纵轴", ["token 数量", "注意力贡献占比", "token 占比"],
                    horizontal=True, key="l0_hist_y_mode",
                )
                rows = _attn_hist_rows(hists, settings, labels, mode, y_mode, coarse)
                spec = _attn_hist_spec(labels, rows, settings, mode, y_mode, coarse)
                _render(
                    rows, spec,
                    f"横轴为{x_title}，纵轴为{y_mode}。柱高为各设置跨题均值，误差线为 p10–p90 区间。",
                    axis_titles={"x": x_title},
                )
                st.caption(
                    "柱高为跨题均值，无端帽细竖线表示跨题 p10–p90 区间（悬停可查看中位数、min–max 与非零题数）。"
                    "每题先在各头的干扰区内归一化得到 p，按 p 或 N_di · p 分箱，再按 32 个头的干扰注意力质量"
                    "加权，因此 token 数量可以是小数。N_di 为该题可见干扰 token 数，相对均匀倍率模式下虚线 1× "
                    "表示均匀分配。跨题统计包含零值；token 数量和 token 占比采用 symlog 对称对数轴，使 0 落在基线，"
                    "高数量级保持对数间隔。"
                )
        _attn_attr_section(attrs, settings, labels, mode, coarse, x_title)


def _dist_profile_rows(profiles, settings, merge, x_max_k, mass_mode, part, weighted):
    mass_rows, score_rows = [], []
    ratio = mass_mode == "相对均匀倍率"
    weight = "masses_sum" if weighted else "counts_sum"
    suffix = "attn_sum" if weighted else "sum"
    for key, profile in profiles.items():
        questions = profile["questions"]
        size = profile["bin_size"]
        stride = 1000 // size if merge else 1
        step_k = stride * size / 1000
        coverage = profile["coverage"]
        min_coverage = math.ceil(questions / 2)
        for m, start in enumerate(range(0, len(coverage), stride)):
            center = (m + 0.5) * step_k
            if center > x_max_k:
                break
            sl = slice(start, start + stride)
            cov = max(coverage[sl])
            if cov < min_coverage:
                continue
            interval = (
                f"{m}–{m + 1}k" if step_k == 1
                else f"{start * size / 1000}–{(start + stride) * size / 1000}k"
            )
            base = {
                "设置": settings[key]["short_label"], "距离k": center, "距离区间": interval,
                "覆盖题数": f"{cov} / {questions}",
            }
            counts = sum(profile["counts_sum"][sl])
            mass = sum(profile["masses_sum"][sl])
            if not ratio or counts > 0:
                value = mass / questions
                if ratio:
                    value = (mass / counts) * (profile["total_distractor_tokens"] / questions)
                mass_rows.append({
                    **base, mass_mode: value, "平均暴露 token": counts / questions,
                    "最远距离中位数": f"{profile['max_dist_median'] / 1000:.1f}k",
                })

            # 先合并分子、分母。残差两项只使用能估计对侧折均值的同一批题。
            denom = mass if weighted else counts
            bias_denom = sum(profile[f"bias_{weight}"][sl])
            total = bias = residual = None
            if denom > 0 and math.isfinite(denom):
                total = sum(profile[f"total_{suffix}"][sl]) / denom
            if bias_denom > 0 and math.isfinite(bias_denom):
                bias_sum = sum(profile[f"bias_{suffix}"][sl])
                bias = bias_sum / bias_denom
                residual = (sum(profile[f"bias_total_{suffix}"][sl]) - bias_sum) / bias_denom
            scores = {"偏置": bias, "总打分": total, "残差": residual}
            if scores[part] is not None and math.isfinite(scores[part]):
                score_rows.append({**base, **scores})
    return mass_rows, score_rows


def _dist_profile_chart(settings, rows, metric, x_max_k, cutoffs, reference, tooltip):
    if not rows:
        st.info(NO_POINTS)
        return
    colors, groups = _palette(settings, rows)
    x = {
        "field": "距离k", "type": "quantitative", "axis": {"labelExpr": "datum.value + 'k'"},
        "scale": {"domain": [0, x_max_k], "nice": False},
    }
    y = {"field": metric, "type": "quantitative", "scale": {"zero": True}}
    if metric == "桶内注意力占比":
        y["axis"] = {"format": ".1%"}
    spec = interactive_line_chart_spec(
        x=x, y=y, series_field="设置", colors=colors, legend_groups=groups, height=300,
        tooltip=[{"field": "设置"}, {"field": "距离区间"}, *tooltip],
        y_references=() if reference is None else (reference,),
    )
    layers = spec["layer"][0]["layer"]
    line = layers[-1]
    line["mark"].update(clip=True, point={"size": 8})
    if reference is not None:
        layers[0]["data"] = {"values": [{}]}
    cutoffs = [row for row in cutoffs if row["设置"] in colors]
    if any(row["距离k"] <= x_max_k for row in cutoffs):
        # 先让所有曲线参与图钉联动，再裁掉视窗外的截断线。
        layers.insert(-1, {
            "data": {"values": cutoffs},
            "transform": [
                *_visible_pin_transforms("设置"), *line["transform"],
                {"filter": {"field": "距离k", "lte": x_max_k}},
            ],
            "mark": {"type": "rule", "strokeDash": [4, 3], "strokeOpacity": 0.4},
            "encoding": {
                "x": x, "color": line["encoding"]["color"],
                "opacity": _series_opacity_expr("设置", 0.12),
            },
        })
    _render(
        rows, spec, f"横轴为距问题末位的距离 T−j（千 token），纵轴为{metric}。",
        axis_titles={"x": "距问题区末位距离 T−j（token）"},
    )


def _dist_profile_section(group, settings):
    profiles = _selected_l0(group.get("dist_profile_l0", {}), settings)
    if not profiles:
        return
    with dashboard_section(
        "L0 干扰区全量 token 相对距离剖面",
        caption="横轴为干扰位置 j 距问题末位 T 的距离 T−j。仅展示至少半数有效题覆盖的桶，"
                "合并时取子桶覆盖题数的最大值。同色竖虚线标出各设置最远可见干扰距离的中位数。",
    ):
        left, middle, right = st.columns([1.6, 1, 1], vertical_alignment="bottom")
        span = left.radio(
            "距离范围", ["0–60k", "0–30k", "全范围"], horizontal=True, key="l0_dist_x_range",
        )
        width = middle.radio("桶宽", ["1k", "0.5k"], horizontal=True, key="l0_dist_bin_width")
        show_cutoff = right.checkbox("显示截断线", value=True, key="l0_dist_show_cutoff")
        merge = width == "1k" and all(1000 % p["bin_size"] == 0 for p in profiles.values())
        if span == "全范围":
            farthest = max(p["max_dist_max"] for p in profiles.values())
            x_max_k = max(1, math.ceil(farthest / 5000) * 5)
        else:
            x_max_k = 60 if span == "0–60k" else 30
        cutoffs = [
            {"设置": settings[key]["short_label"], "距离k": p["max_dist_median"] / 1000}
            for key, p in profiles.items() if show_cutoff
        ]

        mass_card = st.container(border=True)
        mass_card.markdown("**注意力占比剖面**")
        mode = mass_card.radio(
            "注意力口径", ["桶内注意力占比", "相对均匀倍率"], horizontal=True,
            label_visibility="collapsed", key="l0_dist_mass_mode",
        )
        score_card = st.container(border=True)
        score_card.markdown("**打分波形剖面**")
        left, right = score_card.columns(2)
        parts = {"偏置 b(Δ)": "偏置", "总打分 s(Δ)": "总打分", "残差 r(Δ)": "残差"}
        part = parts[left.radio("分量", list(parts), horizontal=True, key="l0_dist_score_part")]
        weight = right.radio(
            "桶内口径", ["桶内均匀均值", "桶内注意力加权"], horizontal=True, key="l0_dist_score_weight",
        )
        mass_rows, score_rows = _dist_profile_rows(
            profiles, settings, merge, x_max_k, mode, part, weight == "桶内注意力加权",
        )
        with mass_card:
            ratio = mode == "相对均匀倍率"
            _dist_profile_chart(settings, mass_rows, mode, x_max_k, cutoffs, 1 if ratio else None, [
                {"field": mode, "type": "quantitative", "format": ".4g" if ratio else ".3%"},
                {"field": "平均暴露 token", "type": "quantitative", "format": ".2f"},
                {"field": "覆盖题数"}, {"field": "最远距离中位数"},
            ])
            if mass_rows:
                st.caption(
                    "占比为桶内注意力占干扰区注意力的比例，按题取均值。相对均匀倍率为桶内单 token "
                    "平均占比乘以题均可见干扰 token 数，水平虚线表示 1 倍。"
                )
        with score_card:
            tooltip = [
                {"field": field, "type": "quantitative", "format": "+.5g"}
                for field in dict.fromkeys((part, "偏置", "总打分", "残差"))
                if any(row[field] is not None for row in score_rows)
            ]
            _dist_profile_chart(
                settings, score_rows, part, x_max_k, cutoffs, 0, [*tooltip, {"field": "覆盖题数"}],
            )
            if score_rows:
                st.caption(
                    "使用原始未中心化 logit，按物理距离直接对齐不同长度设置的 RoPE 波形。"
                    "总打分使用全部有效题，偏置和残差仅使用有对侧折均值的题。"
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


def _render_caption(spec=None, read=None):
    lines = []
    if spec:
        lines.append(f"**定义**　{spec}")
    if read:
        lines.append(f"**解读**　{read}")
    if lines:
        st.caption("  \n".join(lines))


def _l0_entry(group, settings):
    with dashboard_section(
        "L0 输入残差流（H）",
        caption="本节展示 exp7p 在 D=all full 下的四区 L0 输入 H，按 sys / ev / di / ques 排列。",
    ):
        entries = _selected_l0(group.get("l0_entry", {}), settings)
        if not entries:
            st.info(
                "当前选中设置尚未接入 exp7p 的 L0 输入残差流（H）数据（l0_h_norm_ratio_vs_vocab / "
                "l0_h_subspace_cos_vs_vocab）；运行 exp7p 并重跑 prepare.py 后自动展示，不与 exp7 旧指标混算。"
            )
            return
        left, right = st.columns(2, border=True)
        with left:
            title = "L0 输入 H 的模长比（l0_h_norm_ratio_vs_vocab）"
            st.markdown(f"**{title}**")
            log = st.checkbox("对数纵轴", key="l0_entry_norm_log", help="仅显示正值。")
            if _l0_entry_bar_chart(
                entries, settings, "norm_ratio_vs_vocab", title, "模长比", ".4g", reference=1.0, log=log,
            ):
                _render_caption(
                    "各区 L0 输入 H 平均 L2 模长除以等权词表嵌入平均模长。",
                    "`= 1`（虚线）与词表嵌入平均模长一致；`> 1` 高于词表基准；`< 1` 低于词表基准。",
                )
        with right:
            title = "L0 输入 H 的子空间主夹角余弦（l0_h_subspace_cos_vs_vocab）"
            st.markdown(f"**{title}**")
            if _l0_entry_bar_chart(
                entries, settings, "subspace_cos_vs_vocab", title, "主夹角余弦", ".4f",
            ):
                _render_caption(
                    "分别对各区输入 H 与等权词表嵌入中心化，取前 16 主成分子空间的主夹角余弦均值。",
                    "`→ 1` 主子空间重合；`→ 0` 近似正交（无负值）。",
                )
        with st.container(border=True):
            st.markdown("**四区明细（sys / ev / di / ques）**")
            rows = {
                key: {
                    "设置": s["short_label"],
                    "词表均值": entries[key]["vocab_mean_norm"] if key in entries else None,
                }
                for key, s in settings.items()
            }
            column_config = {
                "设置": st.column_config.TextColumn(pinned=True),
                "词表均值": st.column_config.NumberColumn(help="等权词表嵌入平均 L2 模长 · vocab_baseline.mean_norm"),
            }
            for field, suffix, metric in (
                ("norm_ratio_vs_vocab", "模长比", "输入 H 平均 L2 模长与词表均值之比"),
                ("subspace_cos_vs_vocab", "余弦", "输入 H 与词表嵌入前 16 主成分子空间的主夹角余弦均值"),
            ):
                for region in REGIONS:
                    label = f"{REGION_PREFIX[region]} {suffix}"
                    column_config[label] = st.column_config.NumberColumn(
                        help=f"{REGION_LABELS[region]} L0 {metric} · l0_h_{field}",
                    )
                    for key, row in rows.items():
                        data = entries[key]["regions"][region] if key in entries else None
                        row[label] = data[field] if data is not None else None
            st.dataframe(list(rows.values()), hide_index=True, width="stretch", column_config=column_config)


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
        "L0 干扰区有效打分",
        caption="比较各设置在 L0 层的干扰区有效打分与仅偏置有效打分。",
    ):
        title = "干扰区有效打分 di_eff vs 干扰区仅偏置有效打分 di_beff"
        st.markdown(f"**{title}**")
        if _bar_chart(
            group, settings, {"l0_di_eff": "di_eff", "l0_di_beff": "di_beff"}, f"L0 {title}", 0,
        ):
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
        "L0 干扰区归因与命中位置",
        caption="先对照全量注意力加权与 Top-10 两种口径下的偏置与残差贡献，再看 Top-10 命中位置分布。",
    ):
        spikes = {key: row for key, row in group.get("spike_l0", {}).items() if key in settings}
        left, right = st.columns(2, border=True)
        with left:
            st.markdown("**全量偏置与残差贡献拆解（注意力加权）**")
            _all_attribution(group, settings)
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
    _dist_profile_section(group, settings)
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
        VIEWS[3],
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
        caption=(
            "按第三章的 4 个小节展示 5 张复合图，其中浅层触发机制分为 K 端打分和 V/O 端注入两张。"
            "预览沿用侧边栏的题群与设置，仅在内存中渲染。导出会覆盖同名文件。"
        ),
    ):
        quality, export = st.columns([3, 2], vertical_alignment="center")
        resolutions = {"180 DPI（快速预览）": 180, "300 DPI（高清校验）": 300}
        dpi = resolutions[quality.radio("清晰度", list(resolutions), horizontal=True)]
        bundle = _render_preview_cached(data, cohort, tuple(settings), dpi)
        if export.button("导出 PNG + SVG 到 artifacts"):
            paths = write_figure_bundle(bundle, DEFAULT_FIGURES_DIR)
            st.success(f"已导出 {len(paths)} 个文件到 `{DEFAULT_FIGURES_DIR}`。")
    section = None
    for item in bundle:
        if item["section"] != section:
            section = item["section"]
            st.markdown(f"### {section}")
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
        _l0_entry(group, settings)
    elif view == VIEWS[1]:
        _shallow(group, settings)
    elif view == VIEWS[2]:
        _geometry(group, settings)
    elif view == VIEWS[3]:
        _counterfactual(group, settings)
    else:
        _static_preview(data, cohort, settings)


if __name__ == "__main__":
    main()
