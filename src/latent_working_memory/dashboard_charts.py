"""Streamlit 看板共用的 Vega-Lite 图表与交互图例。"""

from collections.abc import Sequence
from contextlib import contextmanager
import hashlib
import json
import unicodedata

import streamlit as st


LINE_HEIGHT = 14
ROW_PAD_Y = 4
ROW_GAP = 2
GROUP_GAP = 6
LEGEND_GAP = 10
ITEM_OVERHEAD_PX = 34.0
LEGEND_TIERS = ((0, 330.0), (530, 458.0), (710, 638.0), (870, 808.0))
GROUPED_BAR_CONFIG = {"bar": {"discreteBandSize": {"band": 1}}}


def stamp_vega_spec(data, spec) -> dict:
    """用数据内容命名数据集，使 Streamlit 能区分同形状的数据。"""
    digest = hashlib.sha256(
        json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]
    ds_name = f"ds_{digest}"
    return {
        **spec,
        "data": {"name": ds_name},
        "datasets": {**spec.get("datasets", {}), ds_name: data},
        "usermeta": {**spec.get("usermeta", {}), "data_hash": digest},
    }


def render_vega_chart(data, spec) -> None:
    """以容器宽度渲染 Vega-Lite 图表。"""
    st.vega_lite_chart(stamp_vega_spec(data, spec), width="stretch")


@contextmanager
def dashboard_section(title: str | None = None, *, caption: str | None = None):
    """为看板功能板块提供统一的带边框容器与可选标题、说明。"""
    with st.container(border=True):
        if title:
            st.subheader(title)
        if caption:
            st.caption(caption)
        yield


def reference_rule_layer(
    axis: str,
    value: float | int,
    *,
    color: str = "#888888",
    stroke_dash: Sequence[int] = (4, 4),
) -> dict:
    """在指定轴的数值位置绘制参考线。"""
    return {
        "mark": {"type": "rule", "strokeDash": list(stroke_dash), "color": color},
        "encoding": {axis: {"datum": value, "type": "quantitative"}},
    }


def _est_text_px(text: str) -> float:
    return sum(
        11.0 if unicodedata.east_asian_width(ch) in ("W", "F") else 4.95 for ch in text
    )


def _wrap_label(label: str, max_px: float) -> list[str]:
    if _est_text_px(label) <= max_px:
        return [label]

    lines = []
    while label:
        width = 0.0
        boundary = 0
        for end, char in enumerate(label):
            width += _est_text_px(char)
            if width > max_px:
                break
            if char in " ·-_/":
                boundary = end + 1
        else:
            lines.append(label)
            break

        cut = boundary or max(1, end)
        line = label[:cut]
        if line.strip(" "):
            lines.append(line)
        label = label[cut:].lstrip(" ")
    return lines


def _pack_rows(domain: list[str], budget_px: float, max_cols: int) -> list[list[str]]:
    rows: list[list[str]] = []
    index = 0
    total = len(domain)
    while index < total:
        limit = min(max_cols, total - index)
        chosen = 1
        for k in range(limit, 1, -1):
            # 剩余四项时优先尝试两行各两项，避免 3+1 的布局。
            if k == 3 and total - index == 4:
                continue
            chunk = domain[index : index + k]
            if all(_est_text_px(label) + ITEM_OVERHEAD_PX <= budget_px / k for label in chunk):
                chosen = k
                break
        rows.append(domain[index : index + chosen])
        index += chosen
    return rows


def _legend_layout(
    domain: list[str],
    max_cols: int,
    series_field: str,
    legend_groups: Sequence[Sequence[str]] | None = None,
    min_cols: int = 1,
) -> tuple[int, list[dict]]:
    max_cols = max(1, max_cols)
    groups = [domain]
    if legend_groups is not None:
        groups = [list(group) for group in legend_groups if group]
        if [label for group in groups for label in group] != domain:
            raise ValueError("legend_groups must partition colors in order")
    if not domain:
        return LEGEND_GAP - ROW_GAP, []

    per_tier_infos = {label: [] for label in domain}
    max_y_extent = 0
    for _, budget_px in LEGEND_TIERS:
        if len(groups) > 1 or min_cols > 1:
            cap = min(max_cols, max(len(group) for group in groups))
            floor = min(cap, max(1, min_cols))
            uniform_cols = next(
                (
                    cols for cols in range(cap, floor, -1)
                    if all(
                        _est_text_px(label) + ITEM_OVERHEAD_PX <= budget_px / cols
                        for label in domain
                    )
                ),
                floor,
            )
            rows = [
                (group[start : start + uniform_cols], uniform_cols, ROW_GAP if start else GROUP_GAP)
                for group in groups
                for start in range(0, len(group), uniform_cols)
            ]
        else:
            packed = _pack_rows(domain, budget_px, max_cols)
            rows = []
            for row_idx, row in enumerate(packed):
                slot_cols = len(row)
                if row_idx == len(packed) - 1 and len(packed) > 1:
                    prev_cols = len(packed[-2])
                    if len(row) < prev_cols and all(
                        _est_text_px(label) + ITEM_OVERHEAD_PX <= budget_px / prev_cols
                        for label in row
                    ):
                        slot_cols = prev_cols
                rows.append((row, slot_cols, ROW_GAP))

        cursor = 0
        for row_idx, (row, slot_cols, gap) in enumerate(rows):
            if row_idx:
                cursor += gap
            max_text_px = max(budget_px / slot_cols - ITEM_OVERHEAD_PX, 80.0)
            row_lines = [_wrap_label(label, max_text_px) for label in row]
            max_lines = max(len(lines) for lines in row_lines)
            box_h = max(20, max_lines * LINE_HEIGHT + 2 * ROW_PAD_Y)
            y0, y1 = cursor, cursor + box_h
            ys = y0 + ROW_PAD_Y + LINE_HEIGHT / 2
            for col, (label, lines) in enumerate(zip(row, row_lines, strict=True)):
                per_tier_infos[label].append(
                    {
                        "lines": lines,
                        "x0": col / slot_cols,
                        "x1": (col + 1) / slot_cols,
                        "y0": y0,
                        "y1": y1,
                        "ys": ys,
                    }
                )
            cursor = y1

        shift = cursor + LEGEND_GAP
        max_y_extent = max(max_y_extent, shift)
        for infos in per_tier_infos.values():
            item = infos[-1]
            item["y0"] -= shift
            item["y1"] -= shift
            item["ys"] -= shift

    legend_rows = [
        {series_field: label, "_legend_tiers": infos} for label, infos in per_tier_infos.items()
    ]
    return max_y_extent, legend_rows


def _hidden_opacity(dim: float) -> dict:
    return {"condition": {"param": "legend_hidden", "empty": False, "value": dim}, "value": 1.0}


def _interactive_legend_group(
    domain: list[str],
    max_cols: int,
    series_field: str,
    series_enc: dict,
    point_style: dict,
    rule_mark: dict | None = None,
    legend_groups: Sequence[Sequence[str]] | None = None,
    legend_min_cols: int = 1,
) -> dict:
    max_y_extent, legend_rows = _legend_layout(domain, max_cols, series_field, legend_groups, legend_min_cols)
    x_legend = {
        "field": "_legend_x0",
        "type": "quantitative",
        "axis": None,
        "scale": {"domain": [0, 1], "nice": False},
    }
    y_scale = {
        "domain": [-max_y_extent, 0],
        "range": [-max_y_extent, 0],
        "nice": False,
    }
    y_top = {"field": "_legend_y0", "type": "quantitative", "axis": None, "scale": y_scale}
    y_swatch = {**y_top, "field": "_legend_ys"}
    legend_cell = {
        "x": x_legend,
        "x2": {"field": "_legend_x1"},
        "y": y_top,
        "y2": {"field": "_legend_y1"},
    }
    tier_expr = "0"
    for index, (threshold, _) in enumerate(LEGEND_TIERS[1:], start=1):
        fallback = f"({tier_expr})" if index > 1 else tier_expr
        tier_expr = f"datum._legend_cw >= {threshold} ? {index} : {fallback}"
    rule_layers = []
    if rule_mark is not None:
        rule_layers.append(
            {
                "mark": rule_mark,
                "encoding": {
                    "x": x_legend,
                    "x2": {"field": "_legend_x0"},
                    "y": y_swatch,
                    **series_enc,
                    "opacity": _hidden_opacity(0.25),
                },
            }
        )
    return {
        # 图例使用内联数据，保留绘图数据为 Streamlit 的首个命名数据集。
        "data": {"values": legend_rows},
        "transform": [
            {
                "calculate": (
                    "width >= 0 && isValid(containerSize()[0]) && containerSize()[0] > 0"
                    " ? containerSize()[0] : width"
                ),
                "as": "_legend_cw",
            },
            {"calculate": f"datum._legend_tiers[{tier_expr}]", "as": "_legend_active"},
            {"calculate": "datum._legend_active.lines", "as": "_legend_lines"},
            {"calculate": "datum._legend_active.x0", "as": "_legend_x0"},
            {"calculate": "datum._legend_active.x1", "as": "_legend_x1"},
            {"calculate": "datum._legend_active.y0", "as": "_legend_y0"},
            {"calculate": "datum._legend_active.y1", "as": "_legend_y1"},
            {"calculate": "datum._legend_active.ys", "as": "_legend_ys"},
        ],
        "layer": [
            {
                "mark": {"type": "rect", "cornerRadius": 4, "fill": "#888888", "tooltip": None},
                "encoding": {
                    **legend_cell,
                    "fillOpacity": {
                        "condition": {"param": "legend_hover", "empty": False, "value": 0.12},
                        "value": 0,
                    },
                },
            },
            *rule_layers,
            {
                "mark": {
                    "type": "point",
                    "xOffset": 14,
                    "filled": True,
                    **point_style,
                    "tooltip": None,
                },
                "encoding": {
                    "x": x_legend,
                    "y": y_swatch,
                    "color": series_enc["color"],
                    "opacity": _hidden_opacity(0.25),
                },
            },
            {
                "mark": {
                    "type": "text",
                    "xOffset": 30,
                    "dy": 5,
                    "align": "left",
                    "baseline": "top",
                    "fontSize": 11,
                    "lineHeight": LINE_HEIGHT,
                    "limit": {
                        "expr": "max((datum._legend_x1 - datum._legend_x0) * width - 34, 40)"
                    },
                    "tooltip": None,
                },
                "encoding": {
                    "x": x_legend,
                    "y": y_top,
                    "text": {"field": "_legend_lines", "type": "nominal"},
                    "opacity": _hidden_opacity(0.35),
                },
            },
            {
                # 透明矩形置顶，以便整格图例都能接收指针事件。
                "params": [
                    {
                        "name": "legend_hover",
                        "select": {
                            "type": "point",
                            "fields": [series_field],
                            "on": "pointerover",
                            "clear": "pointerout",
                            "toggle": False,
                        },
                    },
                    {
                        "name": "legend_hidden",
                        "select": {
                            "type": "point",
                            "fields": [series_field],
                            "on": "click",
                            "toggle": "true",
                            "clear": False,
                        },
                    },
                ],
                "mark": {
                    "type": "rect",
                    "fill": "transparent",
                    "cursor": "pointer",
                    "tooltip": None,
                },
                "encoding": legend_cell,
            },
        ],
    }


def _hover_opacity_expr(series_field: str, dim_opacity: float) -> dict:
    field_json = json.dumps(series_field, ensure_ascii=False)
    hover_expr = (
        f"!isDefined(legend_hover) || !isDefined(legend_hover[{field_json}])"
        f" || length(legend_hover[{field_json}]) == 0"
        f" || (isDefined(legend_hidden) && isDefined(legend_hidden[{field_json}])"
        f" && indexof(legend_hidden[{field_json}], legend_hover[{field_json}][0]) >= 0)"
        f" || indexof(legend_hover[{field_json}], datum[{field_json}]) >= 0"
    )
    return {"condition": {"test": hover_expr, "value": 1.0}, "value": dim_opacity}


def interactive_line_chart_spec(
    *,
    x: dict,
    y: dict,
    colors: dict[str, str],
    series_field: str = "序列",
    dashes: dict[str, Sequence[int]] | None = None,
    tooltip: list[dict] | None = None,
    height: int = 245,
    stroke_width: float = 2.4,
    dim_opacity: float = 0.12,
    x_references: Sequence[float | int] = (),
    y_references: Sequence[float | int] = (),
    y_reference_rows: Sequence[dict] = (),
    legend_max_cols: int = 4,
    legend_min_cols: int = 1,
    legend_groups: Sequence[Sequence[str]] | None = None,
) -> dict:
    """生成带响应式图例的折线图，悬停突出序列，单击切换可见性。"""
    if not colors:
        raise ValueError("colors must be non-empty")

    domain = list(colors)
    color_enc = {
        "field": series_field,
        "type": "nominal",
        "scale": {"domain": domain, "range": list(colors.values())},
        "legend": None,
    }
    series_enc = {"color": color_enc}
    scale_resolve = {"x": "independent", "y": "independent", "color": "shared"}
    if dashes is not None:
        series_enc["strokeDash"] = {
            "field": series_field,
            "type": "nominal",
            "scale": {"domain": domain, "range": [list(dashes[label]) for label in domain]},
            "legend": None,
        }
        scale_resolve["strokeDash"] = "shared"

    legend_group = _interactive_legend_group(
        domain,
        legend_max_cols,
        series_field,
        series_enc,
        {"size": 30},
        {
            "type": "rule",
            "xOffset": 4,
            "x2Offset": 24,
            "strokeWidth": stroke_width,
            "tooltip": None,
        },
        legend_groups=legend_groups,
        legend_min_cols=legend_min_cols,
    )
    line_encoding = {
        "x": x,
        "y": y,
        **series_enc,
        "opacity": _hover_opacity_expr(series_field, dim_opacity),
    }
    if tooltip is not None:
        line_encoding["tooltip"] = tooltip
    line_layer = {
        "transform": [{"filter": {"not": {"param": "legend_hidden", "empty": False}}}],
        "mark": {"type": "line", "point": True, "strokeWidth": stroke_width},
        "encoding": line_encoding,
    }
    plot_layers = (
        [reference_rule_layer("y", value) for value in y_references]
        + [reference_rule_layer("x", value) for value in x_references]
        + [line_layer]
    )
    if y_reference_rows:
        # 无横坐标的基线与折线共用颜色、悬停和图例显隐。
        rule_encoding = {k: v for k, v in line_encoding.items() if k != "x"}
        if tooltip is not None:
            rule_encoding["tooltip"] = [t for t in tooltip if t.get("field") != x.get("field")]
        plot_layers.insert(-1, {
            "data": {"values": list(y_reference_rows)},
            "transform": line_layer["transform"],
            "mark": {"type": "rule", "strokeDash": [4, 4], "strokeWidth": 2},
            "encoding": rule_encoding,
        })
    plot_group = {"layer": plot_layers}
    return {
        "height": height,
        # fit-x 将坐标轴计入 Streamlit 注入的容器宽度。
        "autosize": {"type": "fit-x", "contains": "padding", "resize": True},
        "resolve": {"scale": scale_resolve},
        "layer": [plot_group, legend_group],
        "config": {"view": {"stroke": None}},
    }


def grouped_bar_x_encoding(x: dict) -> dict:
    """为离散指标的柱组添加间距和分隔线。"""
    if x.get("type") not in ("nominal", "ordinal"):
        return dict(x)
    scale = {"paddingInner": 0.2, "paddingOuter": 0.1, **x.get("scale", {})}
    padding_inner = scale.get("paddingInner", 0.2)
    # 将分隔线放在当前柱组左侧间隙的中点。
    band_position = -(padding_inner / 2) / (1 - padding_inner)
    return {
        **x,
        "scale": scale,
        "axis": {
            "grid": True,
            "bandPosition": band_position,
            "tickExtra": False,
            "ticks": False,
            "gridDash": [4, 4],
            "gridColor": "#cbd5e1",
            "gridOpacity": {
                "condition": {"test": "datum.index === 0", "value": 0},
                "value": 1,
            },
            **x.get("axis", {}),
        },
    }


def grouped_bar_x_offset_encoding(x_offset: dict) -> dict:
    """在子柱比例尺内留出间距，避免 Streamlit 主题的 bar discreteBandSize 使分组柱与文本偏移。"""
    return {
        **x_offset,
        "scale": {"paddingInner": 0.15, "paddingOuter": 0.075, **x_offset.get("scale", {})},
    }


def zero_bar_indicator_layers(
    x: dict,
    x_offset: dict,
    y_field: str,
    color: dict,
    *,
    show_label: bool = True,
    opacity: dict | None = None,
    tooltip: list[dict] | None = None,
    extra_transforms: Sequence[dict] = (),
) -> list[dict]:
    """在零值柱的位置绘制彩色短条，可选择附加数值标签。"""
    x_offset = grouped_bar_x_offset_encoding(x_offset)
    transform = [*extra_transforms, {"filter": f"datum[{json.dumps(y_field, ensure_ascii=False)}] === 0"}]
    encoding = {
        "x": {key: value for key, value in x.items() if key in ("field", "type", "sort")},
        "xOffset": x_offset,
        "y": {"field": y_field, "type": "quantitative"},
        "color": {**color, "legend": None},
    }
    if opacity is not None:
        encoding["opacity"] = opacity
    if tooltip is not None:
        encoding["tooltip"] = tooltip

    layers = [
        {
            "transform": transform,
            "mark": {"type": "bar", "yOffset": -3, "y2Offset": 0},
            "encoding": {**encoding, "y2": {"datum": 0}},
        }
    ]
    if show_label:
        layers.append(
            {
                "transform": transform,
                "mark": {
                    "type": "text", "text": "0", "dy": -5, "fontSize": 9,
                    "baseline": "bottom", "align": "center",
                },
                "encoding": encoding,
            }
        )
    return layers


def interactive_bar_chart_spec(
    *,
    x: dict,
    y: dict,
    colors: dict[str, str],
    series_field: str = "序列",
    tooltip: list[dict] | None = None,
    height: int = 260,
    dim_opacity: float = 0.12,
    y_references: Sequence[float | int] = (),
    legend_max_cols: int = 4,
    legend_min_cols: int = 1,
    description: str | None = None,
    legend_groups: Sequence[Sequence[str]] | None = None,
) -> dict:
    """生成带响应式图例的分组柱状图，悬停突出序列，单击切换可见性。"""
    if not colors:
        raise ValueError("colors must be non-empty")

    domain = list(colors)
    color_enc = {
        "field": series_field,
        "type": "nominal",
        "scale": {"domain": domain, "range": list(colors.values())},
        "legend": None,
    }
    legend_group = _interactive_legend_group(
        domain,
        legend_max_cols,
        series_field,
        {"color": color_enc},
        {"shape": "square", "size": 70},
        legend_groups=legend_groups,
        legend_min_cols=legend_min_cols,
    )
    x_offset = grouped_bar_x_offset_encoding({"field": series_field, "type": "nominal", "sort": domain})
    opacity = _hover_opacity_expr(series_field, dim_opacity)
    visible_series = [{"filter": {"not": {"param": "legend_hidden", "empty": False}}}]
    bar_encoding = {
        "x": grouped_bar_x_encoding(x),
        "xOffset": x_offset,
        "y": y,
        "color": color_enc,
        "opacity": opacity,
    }
    if tooltip is not None:
        bar_encoding["tooltip"] = tooltip
    bar_layer = {
        "transform": visible_series,
        "mark": {"type": "bar"},
        "encoding": bar_encoding,
    }
    plot_layers = [*(reference_rule_layer("y", value) for value in y_references), bar_layer]
    if (y_field := y.get("field")) is not None:
        plot_layers.extend(
            zero_bar_indicator_layers(
                x, x_offset, y_field, color_enc,
                opacity=opacity, tooltip=tooltip, extra_transforms=visible_series,
            )
        )
    spec = {
        "height": height,
        "autosize": {"type": "fit-x", "contains": "padding", "resize": True},
        "resolve": {"scale": {"x": "independent", "y": "independent", "color": "shared"}},
        "layer": [{"layer": plot_layers}, legend_group],
        "config": {"view": {"stroke": None}, **GROUPED_BAR_CONFIG},
    }
    if description is not None:
        spec["description"] = description
    return spec
