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
    GROUPED_BAR_CONFIG,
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
    COHORTS,
    COUNTERFACTUAL_SPECS,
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
    "L0 输入 H",
    "浅层触发与双路径分叉（K · V · O）",
    "全层 RoPE 前 K 分布几何",
    "同题反事实闭环（di=orig → di=text）",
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


def _l0_eff_score_chart(l0_scores, text_base, settings, *, log=False, container_width=None) -> bool:
    points = []
    left_labels, right_labels = [], []
    for key, row in l0_scores.items():
        score, bias = row["di_eff"], row["di_eff_bias_only"]
        if score is None and bias is None:
            continue
        label = settings[key]["short_label"]
        left_labels.append(label)
        points.extend(
            {
                "面板": "left", "设置": label, "分量": field, "值": value,
                "di_eff": score, "di_eff_bias_only": bias,
            }
            for field, value in row.items() if value is not None
        )
        base = text_base.get(key)
        if base is None:
            continue
        right_labels.append(label)
        ratios = {
            field: math.exp(value - base) if value is not None else None
            for field, value in row.items()
        }
        points.extend(
            {
                "面板": "right", "设置": label, "分量": field, "值": ratio,
                "di_eff 相对倍率": ratios["di_eff"],
                "di_eff_bias_only 相对倍率": ratios["di_eff_bias_only"],
            }
            for field, ratio in ratios.items() if ratio is not None
        )
    if not left_labels:
        st.info(NO_POINTS)
        return False

    colors, groups = _palette(settings, points)
    domain = list(colors)
    color_enc = {
        "field": "设置", "type": "nominal", "legend": None,
        "scale": {"domain": domain, "range": list(colors.values())},
    }
    width = (
        measure_container_width("upstream-l0-eff-score")
        if container_width is None else container_width
    )
    columns = 2 if right_labels else 1
    spacing = 24 if columns == 2 else 0
    avail = max(320, int(width) - 24)
    panel_width = max(140, (avail - (columns - 1) * spacing - columns * 44) // columns)
    panel_height = 280
    legend_width = columns * (panel_width + 44) + (columns - 1) * spacing
    legend = _interactive_legend_group(
        domain, 4, "设置", {"color": color_enc}, {"shape": "square", "size": 70},
        legend_groups=groups, linked_width=legend_width,
    )

    def _bullet_panel(panel_id, title, labels, ref_value, y_scale, y2_datum, tooltip):
        encoding = {
            "x": {
                "field": "设置", "type": "nominal", "sort": labels,
                "scale": {"domain": labels, "paddingInner": 0.28, "paddingOuter": 0.2},
                "axis": {"title": None, "labelAngle": -25 if len(labels) > 4 or panel_width < 260 else 0},
            },
            "y": {"field": "值", "type": "quantitative", "title": None, "scale": y_scale},
            "y2": {"datum": y2_datum}, "color": color_enc,
            "opacity": _series_opacity_expr("设置", 0.12), "tooltip": tooltip,
        }
        visible = [
            {"filter": f"datum['面板'] === '{panel_id}'"},
            {"filter": {"not": {"param": "legend_hidden", "empty": False}}},
        ]
        return {
            "title": {"text": title, "fontSize": 13, "fontWeight": "bold", "anchor": "middle", "offset": 8},
            "width": panel_width, "height": panel_height,
            # 先在全部设置中判断锁定状态，确保缺少 text 对照的设置也能联动两图。
            "transform": _visible_pin_transforms("设置"),
            "layer": [
                {**reference_rule_layer("y", ref_value), "data": {"values": [{}]}},
                {
                    "transform": [*visible, {"filter": "datum['分量'] === 'di_eff'"}],
                    "mark": {
                        "type": "bar", "width": {"band": 0.78}, "fillOpacity": 0.24, "strokeWidth": 1.6,
                    },
                    "encoding": {**encoding, "stroke": color_enc},
                },
                {
                    "transform": [*visible, {"filter": "datum['分量'] === 'di_eff_bias_only'"}],
                    "mark": {"type": "bar", "width": {"band": 0.40}, "fillOpacity": 0.88},
                    "encoding": encoding,
                },
            ],
        }

    left_panel = _bullet_panel(
        "left", "原始有效打分（logit）", left_labels, 0, {"zero": True}, 0,
        [
            {"field": "设置", "type": "nominal"},
            {"field": "di_eff", "type": "quantitative", "format": ".4g"},
            {"field": "di_eff_bias_only", "type": "quantitative", "format": ".4g"},
        ],
    )
    if right_labels:
        right_panel = _bullet_panel(
            "right", "相对 di=text 倍率", right_labels, 1.0,
            {"type": "log", "zero": False, "nice": True} if log else {"zero": True},
            1.0 if log else 0,
            [
                {"field": "设置", "type": "nominal"},
                {"field": "di_eff 相对倍率", "type": "quantitative", "format": ".4g"},
                {"field": "di_eff_bias_only 相对倍率", "type": "quantitative", "format": ".4g"},
            ],
        )
        body = {
            "hconcat": [left_panel, right_panel], "spacing": spacing,
            "resolve": {"scale": {"x": "independent", "y": "independent"}},
        }
    else:
        body = left_panel
    spec = {
        "vconcat": [legend, body],
        "params": [{"name": "width", "value": legend_width}],
        "spacing": 12, "autosize": {"type": "pad", "contains": "padding"},
        "resolve": {"scale": {"color": "shared"}},
        "config": {"view": {"stroke": None}, **GROUPED_BAR_CONFIG},
        "background": "transparent",
        "description": "横轴为设置，纵轴为 L0 干扰区原始有效打分（logit）" + ("及相对 di=text 倍率" if right_labels else ""),
    }
    render_vega_chart(points, spec, width="content")
    if not right_labels:
        st.caption("当前选中设置没有对应的 exp7p di=text 对照，右侧相对 di=text 倍率暂不展示。")
    return True


def _l0_entry_bar_chart(
    entries, settings, field, title, value_label, fmt, reference=None, log=False,
) -> bool:
    points = []
    for key, entry in entries.items():
        for region in REGIONS:
            row = entry["regions"][region]
            if row is None or row[field] is None or (log and row[field] <= 0):
                continue
            points.append({
                "设置": settings[key]["short_label"], "区域": REGION_LABELS[region],
                value_label: row[field],
            })
    if not points:
        st.info(NO_POINTS)
        return False
    labels = [REGION_LABELS[r] for r in REGIONS]
    colors, groups = _palette(settings, points)
    tooltip = [
        {"field": "设置"}, {"field": "区域"},
        {"field": value_label, "type": "quantitative", "format": fmt},
    ]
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


def _selected_l0(records, settings):
    return {key: records[key] for key in settings if key in records}


def _beeswarm_offsets(values, max_offset, dy_thresh=0.032):
    # 横向以 dx_step 为单位计算椭圆距离，避免相邻列因浮点误差被判为碰撞。
    dx_step = max_offset / 4.0
    candidates = (0, 1, -1, 2, -2, 3, -3, 4, -4)
    offsets = [0.0] * len(values)
    placed = []
    for h in sorted(range(len(values)), key=values.__getitem__):
        y = float(values[h])
        neighbors = [
            (px, ((y - py) / dy_thresh) ** 2) for px, py in placed if y - py < dy_thresh
        ]
        scores = {}
        for dx in candidates:
            nearest = min(((dx - px) ** 2 + dy2 for px, dy2 in neighbors), default=math.inf)
            if nearest >= 1.0:
                break
            # 极密时优先最大化最近距离，等距时选重叠头数更少的位置。
            scores[dx] = (nearest, -placed.count((dx, y)))
        else:
            dx = max(scores, key=scores.get)
        placed.append((dx, y))
        offsets[h] = dx * dx_step
    return offsets


def _l0_head_mass_summary_chart(head_masses, settings):
    if not head_masses:
        st.info(
            "当前选中设置尚未接入 exp7p 的 L0 逐头注意力分布；运行 exp7p 并重跑 prepare.py 后自动展示。"
        )
        return

    count = len(head_masses)
    slot_width = 0.36 if count == 1 else 0.76 / count
    max_jitter = min(0.30 * slot_width, 0.068)
    tick_half = min(0.36 * slot_width, 0.085)
    points = []
    for idx, (key, entry) in enumerate(head_masses.items()):
        di_mass, top10 = entry["di_mass"], entry["top10_full"]
        metrics = (("干扰区总占比", di_mass), ("干扰区 Top-10 占比", top10))
        for g, (label, values) in enumerate(metrics):
            slot_center = float(g) if count == 1 else g - 0.38 + (idx + 0.5) * slot_width
            base = {"设置": settings[key]["short_label"], "指标": label}
            vals = np.asarray(values, dtype=float)
            offsets = _beeswarm_offsets(vals, max_jitter)
            for h, dx in enumerate(offsets):
                points.append({
                    **base, "类型": "head", "x": slot_center + dx, "值": float(vals[h]),
                    "原始头号": f"H{h}（KV{h // 4}）",
                })
            points.append({
                **base, "类型": "median", "x": slot_center,
                "x0": slot_center - tick_half, "x1": slot_center + tick_half,
                "p50": float(np.median(vals)), "max_y": float(vals.max()),
            })

    colors, groups = _palette(settings, points)
    color = {
        "field": "设置", "type": "nominal", "legend": None,
        "scale": {"domain": list(colors), "range": list(colors.values())},
    }
    opacity = _series_opacity_expr("设置", 0.1)
    visible = {"filter": {"not": {"param": "legend_hidden", "empty": False}}}
    medians = [visible, {"filter": "datum['类型'] === 'median'"}]
    active = {"or": [
        {"param": name, "empty": False}
        for name in ("legend_hover", "legend_pin_hover", "legend_pinned")
    ]}
    x_axis = {
        "values": [0, 1], "ticks": False, "domain": False, "grid": False,
        "labelAngle": 0, "labelFontSize": 12,
        "labelExpr": "datum.value === 0 ? '干扰区总占比' : '干扰区 Top-10 占比'",
    }
    x = {
        "field": "x", "type": "quantitative", "axis": x_axis,
        "scale": {"domain": [-0.5, 1.5], "nice": False},
    }
    y = {
        "field": "值", "type": "quantitative", "scale": {"domain": [0, 1]},
        "axis": {"format": ".0%"},
    }
    tick = {
        "x": {**x, "field": "x0"}, "x2": {"field": "x1"},
        "y": {**y, "field": "p50"}, "opacity": opacity,
    }
    head_tooltip = [
        {"field": "设置"}, {"field": "指标"}, {"field": "原始头号"},
        {"field": "值", "title": "占比", "type": "quantitative", "format": ".1%"},
    ]
    median_tooltip = [
        {"field": "设置"}, {"field": "指标"},
        {"field": "p50", "title": "中位数", "type": "quantitative", "format": ".1%"},
    ]
    plot = [
        {
            "data": {"values": [{}]},
            "mark": {"type": "rule", "strokeDash": [4, 4], "color": "#cbd5e1", "strokeWidth": 1},
            "encoding": {"x": {"datum": 0.5, "type": "quantitative"}},
        },
        {
            "transform": [visible, {"filter": "datum['类型'] === 'head'"}],
            "mark": {
                "type": "circle", "size": 28 if count <= 5 else 18,
                "fillOpacity": 0.58, "stroke": "white", "strokeWidth": 0.5,
            },
            "encoding": {
                "x": x, "y": y, "color": color, "opacity": opacity, "tooltip": head_tooltip,
            },
        },
        {
            "transform": medians,
            "mark": {"type": "rule", "stroke": "white", "strokeWidth": 4.6, "tooltip": None},
            "encoding": tick,
        },
        {
            "transform": medians,
            "mark": {"type": "rule", "strokeWidth": 2.6},
            "encoding": {**tick, "color": color, "tooltip": median_tooltip},
        },
        {
            "transform": [
                *medians, {"filter": active},
                {"calculate": "min(0.97, datum.max_y)", "as": "label_y"},
            ],
            "mark": {
                "type": "text", "dy": -6, "fontSize": 9.5, "fontWeight": 600,
                "baseline": "bottom", "align": "center", "color": "#1f2937", "tooltip": None,
            },
            "encoding": {
                "x": x, "y": {**y, "field": "label_y"},
                "text": {"field": "p50", "type": "quantitative", "format": ".1%"},
            },
        },
    ]
    legend = _interactive_legend_group(
        list(colors), 4, "设置", {"color": color}, {"size": 64}, legend_groups=groups,
    )
    _render(points, {
        "height": 280,
        "autosize": {"type": "fit-x", "contains": "padding", "resize": True},
        "resolve": {"scale": {"x": "independent", "y": "independent", "color": "shared"}},
        "layer": [{"transform": _visible_pin_transforms("设置"), "layer": plot}, legend],
        "config": {"view": {"stroke": None}},
    }, (
        "横轴为指标（干扰区总占比 / 干扰区 Top-10 占比），纵轴为 L0 各头全序列注意力占比"
        "（32 头窄蜂群散点与中位数横线，exp7p_l0_head_mass.di_mass / top10_full）。"
    ))
    _render_caption(
        "逐头计算 L0 干扰区全部可见位置及该头干扰区前 10 个位置占全序列注意力的比例（跨题平均）。"
        "每个圆点对应 1 个注意力头（共 32 头，在所属设置列内窄幅横向错开防重叠），粗横线为 32 头中位数。",
        "点云整体越高，说明越多头把全序列注意力投向干扰区（或集中于前 10 个干扰位置）；"
        "点云贴底而上方仅有少数孤立点，表示仅个别头偏高。",
    )


def _l0_head_mass_detail(head_masses, settings):
    order = st.radio(
        "头排序方式", ["按 Top-10 占比", "按干扰区总占比", "按原始头号（H0–H31）"],
        horizontal=True, key="l0_head_mass_sort",
    )
    for index, (key, entry) in enumerate(head_masses.items()):
        setting = settings[key]
        color = setting["color"]
        di_mass, top10 = entry["di_mass"], entry["top10_full"]
        heads = list(range(len(di_mass)))
        if order == "按 Top-10 占比":
            heads.sort(key=top10.__getitem__, reverse=True)
        elif order == "按干扰区总占比":
            heads.sort(key=di_mass.__getitem__, reverse=True)
        labels = [f"H{i}" for i in heads]
        rows = []
        for i in heads:
            total = max(di_mass[i], top10[i])
            base = {
                "头": f"H{i}", "原始头号": f"H{i}（KV{i // 4}）",
                "干扰区总占比": di_mass[i], "Top-10 占比": top10[i],
                "其余干扰占比": total - top10[i],
            }
            rows.append({**base, "分段": "Top-10 干扰 token", "y0": 0.0, "y1": top10[i]})
            rows.append({**base, "分段": "其余干扰 token", "y0": top10[i], "y1": total})

        spec = {
            "height": 220, "background": "transparent",
            "description": "横轴为 L0 注意力头，纵轴为干扰区注意力占比（exp7p_l0_head_mass.di_mass / top10_full）。",
            "config": {"view": {"stroke": None}},
            "encoding": {
                "x": {
                    "field": "头", "type": "nominal", "sort": labels, "title": None,
                    "scale": {"domain": labels}, "axis": {"labelAngle": -90, "labelFontSize": 10},
                },
                "y": {
                    "field": "y0", "type": "quantitative", "title": None,
                    "scale": {"domain": [0, 1]}, "axis": {"format": ".0%"},
                },
                "y2": {"field": "y1"},
                "tooltip": [
                    {"field": "原始头号"}, {"field": "分段"},
                    *(
                        {"field": field, "type": "quantitative", "format": ".1%"}
                        for field in ("干扰区总占比", "Top-10 占比", "其余干扰占比")
                    ),
                ],
            },
            "layer": [
                {
                    "transform": [{"filter": {"field": "分段", "equal": "Top-10 干扰 token"}}],
                    "mark": {"type": "bar", "color": color, "fillOpacity": 0.88},
                },
                {
                    "transform": [{"filter": {"field": "分段", "equal": "其余干扰 token"}}],
                    "mark": {
                        "type": "bar", "color": color, "fillOpacity": 0.28,
                        "stroke": color, "strokeWidth": 0.6,
                    },
                },
            ],
        }
        if index % 2 == 0:
            cols = st.columns(2)
        with cols[index % 2], st.container(border=True):
            st.markdown(f"**{setting['short_label']}**")
            render_vega_chart(rows, spec)
    _render_caption(
        "每根柱对应 1 个注意力头（共 32 头），深色底段为该头干扰区 Top-10 位置占全序列注意力的比例，"
        "同色浅色顶段为其余干扰位置占比，柱总高等于该头干扰区总占比。",
        "深色段高说明该头注意力高度集中于前 10 个干扰位置；柱总高大而深色段低说明该头将注意力分散投向大量干扰位置。"
        "按原始头号排列时每 4 个相邻头共享 1 个 KV 头。",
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
    layers[-1]["encoding"]["size"]["value"] = 14 if phase else 24
    if phase:
        rule = reference_rule_layer("y", 1)
        rule["data"] = {"values": [{}]}
        layers.insert(0, rule)
    if windows:
        for window, color in ((SHALLOW_LAYERS[1:], "#dfaa58"), (RETRIEVAL_LAYERS, "#558dcd")):
            left, right = max(start, window[0]), min(end, window[-1])
            if left <= right:
                layers.insert(0, {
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
        caption="本节展示 exp7p 在 D=all、di=orig 下的四区 L0 输入 H，按 sys / ev / di / ques 排列。",
    ):
        entries = _selected_l0(group.get("l0_entry", {}), settings)
        if not entries:
            st.info(
                "当前选中设置尚未接入 exp7p 的 L0 输入 H 数据；"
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
        "各层输入 H 在区域内各位置的平均 L2 模长，按区域内全部 token 等权累计。",
        "`↑` 该区输入 H 整体幅值更大；`↓` 整体幅值更小。",
        log=log,
    )


def _exp7p_layer_chart(
    layers, settings, title, metrics, zero=False, pct=False, reference=None, log=False,
    limits=None,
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
    x = _layer_x()
    if limits is not None:
        lo, hi = limits
        x["scale"]["domain"] = [lo - 0.5, hi + 0.5] if lo == hi else [lo, hi]
    y = {"field": "值", "type": "quantitative", "scale": {"type": "log"} if log else {"zero": zero}}
    if pct:
        y["axis"] = {"format": ".1~%"}
    spec = interactive_line_chart_spec(
        x=x, y=y, series_field=series_field, colors=colors, **legend, height=300,
        tooltip=[
            {"field": series_field}, {"field": "层号"},
            {"field": "值", "type": "quantitative", "format": ".1~%" if pct else ".4g"},
        ],
        y_references=() if reference is None else (reference,),
    )
    if reference is not None:
        spec["layer"][0]["layer"][0]["data"] = {"values": [{}]}
    fields = " / ".join(metrics)
    _render(points, spec, f"横轴为层号，纵轴为{title}（exp7p_layers.{fields}）")
    return True


def _shallow(group, settings):
    exp7p_layers = _selected_l0(group.get("exp7p_layers", {}), settings)
    vector_layers = {
        key: entry["layers"]
        for key, entry in _selected_l0(group.get("vector_decomp", {}), settings).items()
    }
    missing = "当前选中设置尚未接入 exp7p 的逐层数据；运行 exp7p 并重跑 prepare.py 后自动展示。"
    with _section(
        "各层 H 演化",
        caption="本节展示 D=all、di=orig 下的全层 H 演化（方向来自 exp7p，四区模长来自 vector_decomp）。",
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
        caption="本节展示 D=all、di=orig 下 L0 层干扰区的有效打分与各头全序列注意力占比分布。",
    ):
        l0_scores = {
            key: {"di_eff": row["di_eff"], "di_eff_bias_only": row["di_eff_bias_only"]}
            for key, rows in exp7p_layers.items() for row in rows if row["layer"] == 0
        }
        text_base = group.get("exp7p_l0_text_di_eff", {})
        head_masses = _selected_l0(group.get("exp7p_l0_head_mass", {}), settings)
        section_width = measure_container_width("upstream-l0-score-layout")
        half_card = (section_width - 16) // 2
        left_panels = 2 if any(key in text_base for key in l0_scores) else 1
        left_slot_px = (
            (half_card - 24 - (left_panels - 1) * 24 - left_panels * 44)
            / left_panels / max(1, len(l0_scores))
        )
        right_slot_px = (half_card - 72) / 2 / max(1, len(head_masses))
        side_by_side = (
            bool(l0_scores)
            and bool(head_masses)
            and left_slot_px >= 36
            and right_slot_px >= 36
        )

        def _render_scores(card_width):
            st.markdown("**L0 干扰区有效打分**")
            if not l0_scores:
                st.info("当前选中设置尚未接入 exp7p 的 L0 逐层数据；运行 exp7p 并重跑 prepare.py 后自动展示。")
            else:
                log = False
                if any(key in text_base for key in l0_scores):
                    log = st.checkbox(
                        "右图对数纵轴", key="l0_eff_ratio_log", help="仅作用于右侧相对 di=text 倍率面板。",
                    )
                if _l0_eff_score_chart(
                    l0_scores, text_base, settings, log=log, container_width=card_width,
                ):
                    _render_caption(
                        "浅色带框宽柱为 di_eff，同色深色实心窄柱为 di_eff_bias_only。"
                        "左图：di_eff 为干扰区头均 LSE 减去区域总位置数的自然对数 ln(N_di)，"
                        "di_eff_bias_only 仅保留双折样本外估计的 RoPE 前干扰区均值 K 旋转打分（虚线为 0）。"
                        "右图：相对同设置同题 di=text 的倍率 exp(di_eff − di_eff_text) 与 "
                        "exp(di_eff_bias_only − di_eff_text)（虚线为 1；对数纵轴以 1 为基线双向展开）。",
                        "左图数值越高，扣除长度后的单 token 等效打分越高；右图 > 1 高于等长纯文本干扰、< 1 低于纯文本。"
                        "宽外柱与深窄内柱越齐平，打分越贴近公共均值 K；两者差值越大，个体残差贡献越大。",
                    )

        def _render_head_mass():
            st.markdown("**L0 干扰区注意力占比**")
            _l0_head_mass_summary_chart(head_masses, settings)

        if side_by_side:
            left, right = st.columns(2, border=True)
            with left:
                _render_scores(half_card)
            with right:
                _render_head_mass()
        else:
            with st.container(border=True):
                _render_scores(section_width)
            with st.container(border=True):
                _render_head_mass()
        if head_masses:
            with st.expander("各设置 32 头注意力占比堆叠明细", expanded=False):
                _l0_head_mass_detail(head_masses, settings)

    render_vector_slots(group, settings, _vector_ui())

    with _section(
        "干扰区 V / O 注入与问题区 Attn / MLP 写入",
        caption="本节展示 D=all、di=orig 下的干扰区 V 偏置比、O 写入模长，"
                "以及问题区 Attn / MLP 相对同题 D=0 对 H 的写入变化（默认展示 L0–L7，可通过下方滑块调整层号范围）。",
    ):
        if not exp7p_layers:
            st.info(missing)
        else:
            last = max(
                (row["layer"] for rows in exp7p_layers.values() for row in rows), default=0,
            )
            lo, hi = (
                st.slider(
                    "层号范围", 0, last, (0, min(7, last)), format="L%d",
                    key="vo_write_layer_range",
                )
                if last else (0, 0)
            )
            scoped = {
                key: [row for row in rows if lo <= row["layer"] <= hi]
                for key, rows in exp7p_layers.items()
            }
            left, right = st.columns(2, border=True)
            with left:
                title = "干扰区 V 偏置比"
                st.markdown(f"**{title}**")
                if _exp7p_layer_chart(
                    scoped, settings, title,
                    {"di_v_r_bias_raw": "原始", "di_v_r_bias_debias_mean": "去偏"},
                    zero=True, pct=True, limits=(lo, hi),
                ):
                    _render_caption(
                        "实线（原始）逐 KV 头计算干扰区 V 均值向量模长与平均模长之比再跨头平均（||E[V]|| / E[||V||]）；"
                        "虚线（去偏）先从本题 V 均值中扣除沿对侧折跨题 V 均值方向的投影，分母沿用原始平均模长。",
                        "实线越接近 100%，干扰区各位置 V 方向越一致（注意力加权后不易相互抵消）；越接近 0%，方向越分散。"
                        "虚线越低于实线，说明该一致方向越属于跨题共享的静态 V 偏置，而非仅在单题内成立。",
                    )
            with right:
                title = "干扰区 O 写入模长"
                st.markdown(f"**{title}**")
                if _exp7p_layer_chart(
                    scoped, settings, title, {"di_post_o_norm": ""},
                    zero=True, limits=(lo, hi),
                ):
                    _render_caption(
                        "用问题区末位对全序列归一化后的注意力权重汇总干扰区 V，"
                        "拼接各头并经无偏置注意力输出映射得到 O 后取 L2 模长，再跨题平均。",
                        "数值越大，干扰区经注意力实际写入问题区末位 H 的幅值越强"
                        "（同时受注意力占比、V 方向一致性与 V 模长影响）；数值越小，干扰区对该层问题区的注入越弱。",
                    )
            left, right = st.columns(2, border=True)
            with left:
                title = "问题区 Attn / MLP 写入方向余弦（相对 D=0）"
                st.markdown(f"**{title}**")
                if _exp7p_layer_chart(
                    scoped, settings, title,
                    {"ques_h_attn_delta_cos_vs_d0": "Attn", "ques_h_mlp_delta_cos_vs_d0": "MLP"},
                    reference=1.0, limits=(lo, hi),
                ):
                    _render_caption(
                        "以同题同层 D=0 为基准，逐位置计算问题区 Attn 写入（实线）"
                        "与 MLP 写入（虚线）的方向余弦后取平均（水平虚线为 1）。",
                        "接近 1 表示存在干扰时该子层写入方向基本未偏离无干扰轨迹；"
                        "跌向 0 表示近似正交，为负表示方向相反。曲线越早下跌，说明问题区 H 越早偏航。",
                    )
            with right:
                title = "问题区 Attn / MLP 写入模长比（相对 D=0）"
                st.markdown(f"**{title}**")
                if _exp7p_layer_chart(
                    scoped, settings, title,
                    {"ques_h_attn_delta_norm_ratio_vs_d0": "Attn", "ques_h_mlp_delta_norm_ratio_vs_d0": "MLP"},
                    reference=1.0, limits=(lo, hi),
                ):
                    _render_caption(
                        "将当前条件与同题同层 D=0 下问题区 Attn 写入（实线）、MLP 写入（虚线）"
                        "的逐位置平均 L2 模长相除（水平虚线为 1）。",
                        "接近 1 表示写入幅值与无干扰基准一致；显著大于 1 表示异常放大，小于 1 表示幅值被压低。"
                        "对比实线与虚线可直接区分异常增幅主要由 Attn 还是 MLP 触发。",
                    )

    render_vector_mlp(group, settings, _vector_ui())


def _geometry(group, settings):
    last = max(
        (row["layer"] for key in settings for row in group["layers_full"][key]), default=0,
    )
    with _section(
        "K 分布几何 · 区域与层号",
        caption="区域切换作用于有效秩与均值能量比两张图；层号范围作用于下方全部三张图。",
    ):
        left, right = st.columns(2)
        region = left.radio(
            "区域", list(GEOMETRY_REGIONS), horizontal=True,
            format_func=lambda r: f"{GEOMETRY_REGIONS[r]}（{r}）",
        )
        limits = right.slider("层号范围", 0, last, (0, last), format="L%d") if last else (0, 0)
    label = GEOMETRY_REGIONS[region]
    for metric, title, caption in (
        (
            f"{region}_k_erank", f"{label} RoPE 前 K 有效秩",
            "施加 RoPE 前区域中心化 K 协方差奇异值谱的指数有效秩，"
            "衡量去均值后的内容维度多样性（数值越低说明维度坍缩越严重）。",
        ),
        (
            "di_k_cos", "干扰区 RoPE 前 K 均值与 di=text 余弦",
            "施加 RoPE 前干扰区均值 K 与同题等长纯文本对照（di=text）均值 K 的余弦相似度，"
            "衡量压缩表示与文本流形的对齐程度（仅在干扰区定义，不随上方区域切换改变；原生基线无对照）。",
        ),
        (
            f"{region}_k_p_global", f"{label} RoPE 前 K 均值能量比",
            "施加 RoPE 前区域公共均值方向所占 K 总能量的比例；"
            "越接近 1 说明各位置 K 越被单一公共方向主导、个体语义差异越小。",
        ),
    ):
        with _section(title):
            _layer_curve(group, settings, metric, title, limits, windows=True)
            st.caption(caption + "浅橙色带标示 L1–L6，浅蓝色带标示 L22–L29。")

    render_vector_kv(group, settings, _vector_ui())


def _dumbbell(settings, metric, points):
    if not points:
        st.info("当前设置没有该指标的 di=orig / di=text 配对值。")
        return
    number = {"type": "quantitative", "scale": {"zero": False, "padding": 12}}
    encoding = {
        "y": {"field": "设置", "type": "nominal", "sort": [p["设置"] for p in points]},
        "tooltip": [
            {"field": "设置"},
            {"field": "full", "title": "di=orig", "type": "quantitative", "format": metric["format"]},
            {"field": "text", "title": "di=text", "type": "quantitative", "format": metric["format"]},
            {"field": "差值", "type": "quantitative", "format": metric["format"]},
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
        f"横轴为{metric['title']}（实心 di=orig、空心 di=text），纵轴为设置",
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
        caption="固定同题证据区，仅将干扰区替换为等长纯文本；实心圆为 di=orig，空心圈为 di=text，"
                "仅绘制有配对的设置。对照上排上游与下排下游的同步回落，可验证异常由软压缩干扰表示触发。",
    ):
        for i, metric in enumerate(COUNTERFACTUAL_SPECS):
            if i % 2 == 0:
                columns = st.columns(2, border=True)
            field = metric["key"]
            label = metric["short_title"]
            for suffix in ("di=orig", "di=text", "Δ"):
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
                row[f"{label} · di=orig"] = full
                row[f"{label} · di=text"] = text
                row[f"{label} · Δ"] = delta
            with columns[i % 2]:
                st.markdown(f"**{metric['group_role']} · {_CF_TITLES[field]}**")
                _dumbbell(settings, metric, points)
                if points:
                    st.caption(metric["caption"])
    with _section(
        "反事实前后数值对照表",
        caption="表中保留全部设置，Δ = (di=text) − (di=orig)；缺失值留空。",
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


def _toggle_glossary():
    st.session_state["sidebar-glossary-expanded"] = not st.session_state.get(
        "sidebar-glossary-expanded", True,
    )


def _sidebar_glossary():
    expanded = st.session_state.setdefault("sidebar-glossary-expanded", True)
    with st.sidebar.container(border=True, gap="xxsmall"):
        with st.container(
            horizontal=True, horizontal_alignment="distribute",
            vertical_alignment="center", gap="xsmall",
        ):
            st.markdown("**符号说明**", width="content")
            st.button(
                "▾" if expanded else "▸", key="sidebar-glossary-toggle",
                type="tertiary", width="content",
                help="收起符号说明" if expanded else "展开符号说明",
                on_click=_toggle_glossary,
            )
        if expanded:
            st.caption(
                "`向量`：`H` 残差流 · `K` Attn 键 · `V` Attn 值 · `O` Attn 输出  \n"
                "`区域`：`sys` 系统 · `ev` 证据 · `di` 干扰 · `ques` 问题  \n"
                "`干扰量`：`D=all` 全干扰 · `D=0` 无干扰  \n"
                "`干扰表示`：`di=orig` 原干扰 · `di=text` 干扰换文本"
            )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--input-path", type=Path, default=DEFAULT_DASHBOARD_DATA_PATH)
    path = parser.parse_args(argv).input_path.expanduser()
    st.set_page_config(page_title="上游表示机理与成因分析", layout="wide")
    st.title("上游表示机理与成因分析")
    _sidebar_glossary()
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
