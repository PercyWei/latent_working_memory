"""LongMemEval 上游表示机理与成因分析，仅读取本地 dashboard_data.json。"""

import argparse
import json
import math
from contextlib import contextmanager
from contextvars import ContextVar
from operator import itemgetter
from pathlib import Path
from shlex import quote
from types import SimpleNamespace

import numpy as np
import streamlit as st

from latent_working_memory.dashboard_charts import (
    _interactive_legend_group,
    _series_opacity_expr,
    _visible_pin_transforms,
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
    sidebar_grouped_selector,
    sidebar_nav_card,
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
    GEOMETRY_REGION_FULL,
    GEOMETRY_REGIONS,
    RETRIEVAL_LAYERS,
    SHALLOW_LAYERS,
)
from latent_working_memory.v3_3.exploration.tmp.upstream_mechanisms.vector_decomp_view import (
    render_vector_kv,
    render_vector_l0,
    render_vector_mlp,
    render_vector_slots,
)


VIEWS = (
    "L0 输入残差流（H）",
    "浅层触发与双路径分叉（K · V · O）",
    "全层 RoPE 前 Key 分布几何",
    "同题反事实闭环（D=all full → D=all text）",
    "静态展示图预览（论文 / 报告用图）",
)
NO_POINTS = "当前筛选下没有该指标的有效数据。"
_ACTIVE_SECTIONS: ContextVar[list[tuple[str, str]] | None] = ContextVar(
    "active_sections", default=None,
)


@contextmanager
def _section(title=None, *, caption=None):
    sections = _ACTIVE_SECTIONS.get()
    anchor = None
    if title and sections is not None:
        anchor = f"section-{len(sections) + 1}"
        sections.append((title, anchor))
    with dashboard_section(title, caption=caption, anchor=anchor):
        yield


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
                # 分组图例标题用固定像素坐标，Vega-Lite 的 value 编码不接受 title。
                if channel is not None and "value" not in channel:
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


def _attribution(settings, summary):
    x, y, size = "di_all_bias_lift", "di_all_res_lift", "di_mass"
    metrics = {
        x: "L0 干扰区全量偏置增量", y: "L0 干扰区全量残差增量",
        "di_all_total_lift": "L0 干扰区全量总增量", size: "L0 干扰区注意力质量",
    }
    description = (
        "横轴为全量偏置增量（di_all_bias_lift），纵轴为全量残差增量（di_all_res_lift）。"
        "气泡面积表示 L0 干扰区注意力质量 di_mass。"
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
        axis_titles={"x": f"全量偏置增量 {x}", "y": f"全量残差增量 {y}"},
    )
    _render_caption(
        description + "偏置为对侧折均值 Key 在各位置旋转后的打分，残差为原始打分减去偏置。",
        "越向右偏置增量越大，越向上残差增量越大。两轴之和为注意力加权打分相对区内平均 logit 的增量。",
    )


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
        _attribution(settings, summary)
    elif _bar_chart(
        group, settings,
        {"di_all_bias_lift": "偏置增量 di_all_bias_lift", "di_all_res_lift": "残差增量 di_all_res_lift"},
        "L0 干扰区全量偏置与残差贡献拆解", reference=0, values_by_key=summary,
    ):
        _render_caption(
            "各头对全部可见干扰 token 按注意力加权，计算相对区内平均 logit 的增量。"
            "头间按干扰注意力质量加权，跨题取均值。偏置增量（di_all_bias_lift）使用双折样本外"
            "估计的公共均值 Key 旋转打分，残差增量（di_all_res_lift）使用剩余的 Key 分量。",
            "正值高于区内均值，负值低于区内均值。两者之和为总增量（di_all_total_lift）。",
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
        _render_caption(
            "各桶的偏置与残差增量按注意力质量跨题加权。再按各桶的平均注意力质量加权求和，"
            "可得到全量注意力加权增量。",
            "同色深色实心段为偏置增量，浅色带框段为残差增量。堆叠模式下同号沿同侧堆叠，"
            "异号从 0 双向展开，深色圆点标出两者净和（总增量）。",
        )


def _attn_hist_section(group, settings):
    hists = _selected_l0(group.get("attn_hist_l0", {}), settings)
    attrs = _selected_l0(group.get("attn_attr_l0", {}), settings)
    if not hists and not attrs:
        return
    with _section(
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
                _render_caption(
                    "每题先在各头的干扰区内归一化得到 p，按 p 或 N_di · p 分箱，再按 32 个头的干扰注意力质量"
                    "加权，因此 token 数量可以是小数。N_di 为该题可见干扰 token 数。跨题统计包含零值。",
                    "柱高为跨题均值，无端帽细竖线表示跨题 p10–p90 区间（悬停可查看中位数、min–max 与非零题数）。"
                    "相对均匀倍率模式下虚线 1× 表示均匀分配。token 数量和 token 占比采用 symlog 对称对数轴，"
                    "0 落在基线，高数量级保持对数间隔。",
                )
        _attn_attr_section(attrs, settings, labels, mode, coarse, x_title)


def _dist_profile_rows(profiles, settings, merge, x_max_k, mass_mode):
    mass_rows, score_rows = [], []
    ratio = mass_mode == "相对均匀倍率"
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

            # 对侧折均值可用的题才计入偏置的分子和分母。
            bias_counts = sum(profile["bias_counts_sum"][sl])
            if bias_counts > 0:
                score_rows.append({**base, "偏置": sum(profile["bias_sum"][sl]) / bias_counts})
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
    with st.container(border=True):
        st.markdown("**L0 干扰区全量 token 相对距离剖面**")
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

        with st.container(border=True):
            st.markdown("**注意力占比剖面**")
            mode = st.radio(
                "注意力口径", ["桶内注意力占比", "相对均匀倍率"], horizontal=True,
                label_visibility="collapsed", key="l0_dist_mass_mode",
            )
            mass_rows, score_rows = _dist_profile_rows(profiles, settings, merge, x_max_k, mode)
            ratio = mode == "相对均匀倍率"
            _dist_profile_chart(settings, mass_rows, mode, x_max_k, cutoffs, 1 if ratio else None, [
                {"field": mode, "type": "quantitative", "format": ".4g" if ratio else ".3%"},
                {"field": "平均暴露 token", "type": "quantitative", "format": ".2f"},
                {"field": "覆盖题数"}, {"field": "最远距离中位数"},
            ])
            if mass_rows:
                _render_caption(
                    "横轴为干扰位置 j 距问题末位 T 的距离 T−j；仅展示至少半数有效题覆盖的桶，"
                    "合并时取子桶覆盖题数的最大值，同色竖虚线为各设置最远可见干扰距离中位数。"
                    "占比为桶内注意力占干扰区总注意力的比例（跨题均值）；"
                    "相对均匀倍率为桶内单 token 平均占比乘以题均可见干扰 token 数。",
                    "`↑` 注意力更集中在该距离区间；相对均匀倍率 `> 1` 高于均匀分配，"
                    "`< 1` 低于均匀分配（水平虚线为 1）。",
                )
        with st.container(border=True):
            st.markdown("**打分波形剖面（偏置 b(Δ)，桶内均匀均值）**")
            _dist_profile_chart(settings, score_rows, "偏置", x_max_k, cutoffs, 0, [
                {"field": "偏置", "type": "quantitative", "format": "+.5g"},
                {"field": "覆盖题数"},
            ])
            if score_rows:
                _render_caption(
                    "使用原始未中心化 logit，将双折样本外估计的公共均值 Key 在各位置旋转打分后，"
                    "在每个距离桶内按可见 token 数均匀求平均（仅计有对侧折均值的题）。",
                    "`↑` 该距离段相位对齐更强，`↓` 对齐更弱；水平虚线为 0。",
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
        key: phase for key, phase in group.get("exp7p_phase_l0", {}).items()
        if key in settings and phase["l0_max_lift"] is not None
    }
    if not phases:
        return
    with st.container(border=True):
        periods = sorted({p["phase_period"] for p in phases.values()})
        period = periods[0]
        title = "L0 干扰区周期槽位相位比"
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
        _render_caption(
            f"按编码周期 P={period} 对齐干扰区槽位，计算各相位累计注意力质量与可见曝光比例之比（虚线为 1）。",
            "`= 1` 与均匀曝光一致；`> 1` 该槽位获得的注意力高于其曝光比例；`< 1` 低于曝光比例。",
        )


def _render_caption(spec=None, read=None):
    lines = []
    if spec:
        lines.append(f"**定义**　{spec}")
    if read:
        lines.append(f"**解读**　{read}")
    if lines:
        st.caption("  \n".join(lines))


def _vector_ui():
    return SimpleNamespace(
        section=_section, caption=_render_caption, palette=_palette, render=_render,
        render_bars=_render_bars, layer_x=_layer_x, layer_chart=_exp7p_layer_chart,
        selected=_selected_l0,
    )


def _l0_entry(group, settings):
    with _section(
        "词表基准对比",
        caption="本节展示 exp7p 在 D=all full 下的四区 L0 输入 H，按 sys / ev / di / ques 排列。",
    ):
        entries = _selected_l0(group.get("l0_entry", {}), settings)
        if not entries:
            st.info(
                "当前选中设置尚未接入 exp7p 的 L0 输入残差流（H）数据；"
                "运行 exp7p 并重跑 prepare.py 后自动展示，不与 exp7 旧指标混算。"
            )
        else:
            left, right = st.columns(2, border=True)
            with left:
                title = "L0 输入 H 的模长比"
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
                title = "L0 输入 H 的子空间主夹角余弦"
                st.markdown(f"**{title}**")
                if _l0_entry_bar_chart(
                    entries, settings, "subspace_cos_vs_vocab", title, "主夹角余弦", ".4f",
                ):
                    _render_caption(
                        "分别对各区输入 H 与等权词表嵌入中心化，取前 16 主成分子空间的主夹角余弦均值。",
                        "`→ 1` 主子空间重合；`→ 0` 近似正交（无负值）。",
                    )
            with st.expander("四区明细（sys / ev / di / ques）", expanded=False):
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

    render_vector_l0(group, settings, _vector_ui())


def _layer_x():
    return {
        "field": "层号", "type": "quantitative", "title": None,
        "scale": {"zero": False, "nice": False},
        "axis": {"format": "d", "tickMinStep": 1, "labelExpr": "'L' + datum.label"},
    }


def _region_grid(
    layers, settings, field_fn, grid_key, description, definition, read,
    *, reference=None, zero=False, log=False,
):
    panels = {r: REGION_LABELS[r] for r in REGIONS}
    points = [
        {"区域": panels[r], "设置": settings[key]["short_label"], "层号": row["layer"], "值": value}
        for r in REGIONS for key, rows in layers.items() for row in rows
        if (value := field_fn(row, r)) is not None
    ]
    if not points:
        st.info(NO_POINTS)
        return
    if log:
        positive = [p for p in points if p["值"] > 0]
        if not positive:
            log = False
            st.caption("当前范围没有正值，使用线性纵轴。")
        elif len(positive) < len(points):
            points = positive
            st.caption("对数纵轴仅显示正值。")
    colors, groups = _palette(settings, points)
    width = measure_container_width(grid_key)
    panel_width, panel_height = linked_grid_panel_size(width, columns=2)
    spec = interactive_linked_line_grid_spec(
        x=_layer_x(),
        y={"field": "值", "type": "quantitative", "title": None,
           "scale": {"type": "log"} if log else {"zero": zero}},
        series_field="设置", colors=colors, legend_groups=groups,
        y_references=() if reference is None else (reference,),
        panel_order=list(panels.values()), panel_width=panel_width, panel_height=panel_height,
        tooltip=[
            {"field": "区域"}, {"field": "设置"}, {"field": "层号"},
            {"field": "值", "type": "quantitative", "format": ".4g"},
        ],
        description=description,
    )
    spec["background"] = "transparent"
    render_vega_chart(points, spec, width="content")
    _render_caption(definition, read)


def _h_cos_grid(layers, settings):
    _region_grid(
        layers, settings, lambda row, r: row[f"{REGION_PREFIX[r]}_h_cos_vs_l0"],
        "upstream-grid-h-cos-vs-l0",
        "横轴为层号，纵轴为各区输入 H 与 L0 输入 H 的余弦相似度。",
        "逐位置计算当前层输入 H 与 L0 输入 H 的余弦相似度（不去均值），再对位置和题目取平均。",
        "`→ 1` 与 L0 输入方向一致；`≈ 0` 近似正交；`< 0` 方向相反。",
        reference=0,
    )


def _h_norm_grid(layers, settings, log=False):
    _region_grid(
        layers, settings, lambda row, r: row["h_norm"][r],
        "upstream-grid-h-norm",
        "横轴为层号，纵轴为各区输入 H 的平均 L2 模长（layers[i].h_norm.<region>）。",
        "各层输入残差流 H_in 在区域内各位置的平均 L2 模长，按区域内全部 token 等权累计。",
        "`↑` 该区输入残差流整体幅值更大；`↓` 整体幅值更小。",
        log=log,
    )


def _exp7p_layer_chart(
    layers, settings, title, metrics, zero=False, pct=False, reference=None, log=False,
) -> bool:
    paired = len(metrics) == 2
    series_field = "序列" if paired else "设置"
    points = []
    colors, dashes, shapes, labels, groups = {}, {}, {}, {}, {}
    for key, rows in layers.items():
        label = settings[key]["short_label"]
        for index, (field, suffix) in enumerate(metrics.items()):
            series = f"{label} · {suffix}" if paired else label
            values = [
                {series_field: series, "层号": row["layer"], "值": value}
                for row in rows if (value := row[field]) is not None
            ]
            if not values:
                continue
            points.extend(values)
            if paired:
                colors[series] = settings[key]["color"]
                dashes[series] = ([], [6, 4])[index]
                shapes[series] = ("circle", "triangle-up")[index]
                labels[series] = suffix
                groups.setdefault(label, []).append(series)
    if not points:
        st.info(NO_POINTS)
        return False
    if log:
        positive = [p for p in points if p["值"] > 0]
        if not positive:
            log = False
            st.caption("当前范围没有正值，使用线性纵轴。")
        elif len(positive) < len(points):
            points = positive
            st.caption("对数纵轴仅显示正值。")
    if paired:
        legend = {
            "dashes": dashes, "shapes": shapes, "legend_groups": list(groups.values()),
            "legend_group_titles": list(groups), "legend_display_labels": labels,
        }
    else:
        colors, legend_groups = _palette(settings, points)
        legend = {"legend_groups": legend_groups}
    y = {"field": "值", "type": "quantitative", "scale": {"type": "log"} if log else {"zero": zero}}
    if pct:
        y["axis"] = {"format": ".1~%"}
    spec = interactive_line_chart_spec(
        x=_layer_x(), y=y, series_field=series_field, colors=colors, **legend, height=300,
        tooltip=[
            {"field": series_field}, {"field": "层号"},
            {"field": "值", "type": "quantitative", "format": ".1~%" if pct else ".4g"},
        ],
        y_references=() if reference is None else (reference,),
    )
    if reference is not None:
        spec["layer"][0]["layer"][0]["data"] = {"values": [{}]}
    _render(points, spec, f"横轴为层号，纵轴为{title}")
    return True


def _shallow(group, settings):
    exp7p_layers = _selected_l0(group.get("exp7p_layers", {}), settings)
    vector_layers = {
        key: entry["layers"]
        for key, entry in _selected_l0(group.get("vector_decomp", {}), settings).items()
    }
    missing = "当前选中设置尚未接入 exp7p 的逐层数据；运行 exp7p 并重跑 prepare.py 后自动展示。"
    with _section(
        "层残差流（H）演化",
        caption="本节展示 D=all full 下的全层残差流 H 演化（方向来自 exp7p，四区模长来自 vector_decomp）。",
    ):
        if not exp7p_layers and not vector_layers:
            st.info(missing)
        else:
            if exp7p_layers:
                with st.container(border=True):
                    st.markdown("**各层输入 H 的余弦相似度**")
                    _h_cos_grid(exp7p_layers, settings)
            with st.container(border=True):
                st.markdown("**各层输入 H 的平均模长**")
                if not vector_layers:
                    st.info(
                        "当前选中设置尚未接入包含四区 h_norm 的 vector_decomp.json；"
                        "重跑 collect_vector_decomp.py 与 prepare.py 后自动展示。"
                    )
                else:
                    log = st.checkbox("对数纵轴", key="shallow_h_norm_log", help="仅显示正值。")
                    _h_norm_grid(vector_layers, settings, log=log)

    with _section(
        "L0 干扰区打分与注意力分布",
        caption="本节展示 D=all full 下 L0 层干扰区的有效打分、全量偏置与残差拆解、相对距离剖面及周期槽位相位比。",
    ):
        left, right = st.columns(2, border=True)
        with left:
            st.markdown("**L0 干扰区有效打分**")
            l0_scores = {
                key: {"di_eff": row["di_eff"], "di_eff_bias_only": row["di_eff_bias_only"]}
                for key, rows in exp7p_layers.items() for row in rows if row["layer"] == 0
            }
            if not l0_scores:
                st.info("当前选中设置尚未接入 exp7p 的 L0 逐层数据；运行 exp7p 并重跑 prepare.py 后自动展示。")
            else:
                mode = st.radio(
                    "L0 有效打分口径", ["原始有效打分（logit）", "相对 di_eff(text) 倍率"],
                    horizontal=True, label_visibility="collapsed", key="l0_eff_mode",
                )
                metrics = {"di_eff": "di_eff", "di_eff_bias_only": "di_eff_bias_only"}
                if mode == "相对 di_eff(text) 倍率":
                    log = st.checkbox("对数纵轴", key="l0_eff_ratio_log", help="仅显示正值。")
                    text_base = group.get("exp7p_l0_text_di_eff", {})
                    ratios = {
                        key: {
                            field: math.exp(row[field] - base) if row[field] is not None else None
                            for field in metrics
                        }
                        for key, row in l0_scores.items()
                        if (base := text_base.get(key)) is not None
                    }
                    if not ratios:
                        st.info("当前选中设置没有对应的 exp7p `D=all text` 对照，无法计算相对 `di_eff(text)` 倍率。")
                    elif _bar_chart(
                        group, settings, metrics, "L0 干扰区相对 di_eff(text) 倍率",
                        reference=1.0, log=log, values_by_key=ratios,
                    ):
                        _render_caption(
                            "计算 `exp(di_eff − di_eff_text)` 与 `exp(di_eff_bias_only − di_eff_text)`，"
                            "其中 `di_eff_text` 为同设置同题在 `D=all text`（等长同位纯文本干扰）下的 `L0` 有效打分。"
                            "仅展示有 `D=all text` 对照的设置；虚线为 `1`。",
                            "表示相对等长纯文本干扰的单 token 注意力倍率（跨头跨题几何平均）。"
                            "`= 1` 与纯文本一致；`> 1` 高于纯文本；`< 1` 低于纯文本。",
                        )
                elif _bar_chart(group, settings, metrics, "L0 干扰区有效打分", reference=0, values_by_key=l0_scores):
                    _render_caption(
                        "`di_eff` 为干扰区头均 LSE 减去区域总位置数的自然对数 `ln(N_di)`；"
                        "`di_eff_bias_only` 仅保留双折样本外估计的 RoPE 前干扰区均值 Key，按各位置旋转后计算。虚线为 0。",
                        "`↑` 扣除长度后的单 token 等效打分越高；两者越接近，打分越贴近公共均值 Key；"
                        "差值越大，个体残差贡献越大。",
                    )
        with right:
            st.markdown("**全量偏置与残差增量拆解（注意力加权）**")
            _all_attribution(group, settings)
        _dist_profile_section(group, settings)
        _phase_curve(group, settings)

    render_vector_slots(group, settings, _vector_ui())
    _attn_hist_section(group, settings)

    with _section(
        "L0–L7 V / O 注入与问题区写入",
        caption="本节展示 exp7p 在 D=all full 下 L0–L7 的干扰区 V 偏置比、O 投影模长，"
                "以及问题区相对同题 D=0 full 的 Attn / MLP 写入增量。",
    ):
        if not exp7p_layers:
            st.info(missing)
        else:
            shallow = {
                key: [row for row in rows if 0 <= row["layer"] <= 7]
                for key, rows in exp7p_layers.items()
            }
            left, right = st.columns(2, border=True)
            with left:
                title = "干扰区 V 偏置比"
                st.markdown(f"**{title}**")
                if _exp7p_layer_chart(
                    shallow, settings, title, {"di_v_r_bias_raw": "raw", "di_v_r_bias_debias_mean": "debias"},
                    zero=True, pct=True,
                ):
                    _render_caption(
                        "逐 KV 头在干扰区全部位置计算 V 均值向量模长与 V 平均模长之比再跨头平均（raw）；"
                        "debias 从本题 V 均值中扣除沿对侧折 V 均值方向的投影，分母沿用原始平均模长。",
                        "`raw` `→ 1` 各位置 V 方向高度一致，`→ 0` 方向分散；"
                        "`debias` 越低于 `raw`，跨题共享的 V 静态偏置越强。",
                    )
            with right:
                title = "干扰区 O 投影模长"
                st.markdown(f"**{title}**")
                if _exp7p_layer_chart(shallow, settings, title, {"di_post_o_norm": ""}, zero=True):
                    _render_caption(
                        "使用全序列归一化注意力权重汇总干扰区 V，拼接各头并经无偏置 o_proj 投影后取 L2 模长。",
                        "`↑` 干扰区经注意力输出投影写入问题区末位的幅值越大；`↓` 幅值越小。",
                    )
            left, right = st.columns(2, border=True)
            with left:
                title = "问题区 Attn / MLP 写入方向余弦（相对 D=0）"
                st.markdown(f"**{title}**")
                if _exp7p_layer_chart(
                    shallow, settings, title,
                    {"ques_h_attn_delta_cos_vs_d0": "Attn", "ques_h_mlp_delta_cos_vs_d0": "MLP"},
                    reference=1.0,
                ):
                    _render_caption(
                        "以同题同层 D=0 full 为基准，逐位置计算 ΔH_attn = H_mid − H_in 与 ΔH_mlp = H_out − H_mid "
                        "的方向余弦（截断到 [−1, 1]）后取平均。虚线为 1。",
                        "`→ 1` 写入方向与无干扰基准一致；`≈ 0` 近似正交；`< 0` 方向相反。",
                    )
            with right:
                title = "问题区 Attn / MLP 写入模长比（相对 D=0）"
                st.markdown(f"**{title}**")
                if _exp7p_layer_chart(
                    shallow, settings, title,
                    {"ques_h_attn_delta_norm_ratio_vs_d0": "Attn", "ques_h_mlp_delta_norm_ratio_vs_d0": "MLP"},
                    reference=1.0,
                ):
                    _render_caption(
                        "当前条件与同题同层 D=0 full 各自的 ΔH_attn、ΔH_mlp 逐位置平均 L2 模长之比。虚线为 1。",
                        "`= 1` 写入幅值与无干扰基准一致；`> 1` 写入幅值放大；`< 1` 写入幅值缩小。",
                    )

    render_vector_mlp(group, settings, _vector_ui())


def _geometry(group, settings):
    last = max(
        (row["layer"] for key in settings for row in group["layers_full"][key]), default=0,
    )
    with _section(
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
            f"{region}_k_erank", f"{label} RoPE 前 Key 有效秩",
            "施加 RoPE 前区域中心化 Key 协方差奇异值谱的指数有效秩，"
            "衡量去均值后的内容维度多样性（数值越低说明维度坍缩越严重）。",
        ),
        (
            "di_k_cos", "干扰区 RoPE 前 Key 均值与 text 余弦",
            "施加 RoPE 前干扰区均值 Key 与同题等长纯文本对照（D=all text）均值 Key 的余弦相似度，"
            "衡量压缩表示与文本流形的对齐程度（仅在干扰区定义，不随上方区域切换改变；原生基线无对照）。",
        ),
        (
            f"{region}_k_p_global", f"{label} RoPE 前 Key 均值能量比",
            "施加 RoPE 前区域公共均值方向所占 Key 总能量的比例；"
            "越接近 1 说明各位置 Key 越被单一公共方向主导、个体语义差异越小。",
        ),
    ):
        with _section(title):
            _layer_curve(group, settings, metric, title, limits, windows=True)
            st.caption(caption + "浅橙色带标示 L1–L6，浅蓝色带标示 L22–L29。")

    render_vector_kv(group, settings, _vector_ui())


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


_CF_TITLES = {
    "l0_di_eff": "L0 干扰区有效打分",
    "l06_di_v_raw": "L0–L6 干扰区 V 偏置比（原始）",
    "l1_q_cos": "L1 问题区方向余弦",
    "l7_q_norm_ratio": "L7 问题区模长比",
}


def _counterfactual(group, settings):
    rows = {}
    column_config = {
        "设置": st.column_config.TextColumn(pinned=True),
        "题数": st.column_config.NumberColumn(help="题数 · samples"),
    }
    for key, s in settings.items():
        rows[key] = {"设置": s["short_label"], "题数": group["samples"][key]}
    with _section(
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
                    help=f"{metric['title']} · {metric['full_name']} · {suffix}",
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
                st.markdown(f"**{metric['group_role']} · {_CF_TITLES[field]}**")
                _dumbbell(settings, metric, points)
                if points:
                    st.caption(metric["caption"])
    with _section(
        "反事实前后数值对照表",
        caption="表中保留全部设置，Δ = text − full；缺失值留空。",
    ):
        with st.expander("数值对照表", expanded=False):
            st.dataframe(
                list(rows.values()), hide_index=True, width="stretch",
                column_config=column_config,
            )


@st.cache_data(show_spinner="正在渲染静态预览图…", max_entries=4)
def _render_preview_cached(data, cohort, setting_keys, dpi):
    return render_figure_bundle(data, cohort, setting_keys, dpi=dpi)


def _static_preview(data, cohort, settings):
    with _section(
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
        with _section(item["title"]):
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
    view, render_outline = sidebar_nav_card(VIEWS)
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
    sections = []
    token = _ACTIVE_SECTIONS.set(sections)
    try:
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
    finally:
        _ACTIVE_SECTIONS.reset(token)
    render_outline(sections)


if __name__ == "__main__":
    main()
