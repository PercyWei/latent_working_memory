"""Streamlit 看板共用的 Vega-Lite 图表与交互图例。"""

from collections.abc import Sequence
import hashlib
import json

import streamlit as st


LINE_HEIGHT = 14
ROW_PAD_Y = 4
ROW_GAP = 2
LEGEND_GAP = 10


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


def _display_width(text: str) -> float:
    return sum(1.8 if ord(ch) > 127 else 1.0 for ch in text)


def _wrap_label(label: str, max_width: float = 50.0) -> list[str]:
    if _display_width(label) <= max_width:
        return [label]

    lines = []
    while label:
        width = 0.0
        boundary = 0
        for end, char in enumerate(label):
            width += _display_width(char)
            if width > max_width:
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


def _legend_layout(
    domain: list[str], max_cols: int, series_field: str
) -> tuple[int, int, list[dict]]:
    if len(domain) <= 1:
        ncols = 1
    elif max(_display_width(label) for label in domain) <= 22.0:
        ncols = min(max_cols, len(domain))
    else:
        ncols = 1

    legend_rows = []
    cursor = 0
    for start in range(0, len(domain), ncols):
        row = domain[start : start + ncols]
        row_lines = [_wrap_label(label) if ncols == 1 else [label] for label in row]
        max_lines = max(len(lines) for lines in row_lines)
        box_h = max(20, max_lines * LINE_HEIGHT + 2 * ROW_PAD_Y)
        y0, y1 = cursor, cursor + box_h
        ys = y0 + ROW_PAD_Y + LINE_HEIGHT / 2
        for col, (label, lines) in enumerate(zip(row, row_lines, strict=True)):
            legend_rows.append(
                {
                    series_field: label,
                    "_legend_lines": lines,
                    "_legend_col": col,
                    "_legend_col_end": col + 1,
                    "_legend_y0": y0,
                    "_legend_y1": y1,
                    "_legend_ys": ys,
                }
            )
        cursor = y1 + ROW_GAP
    return ncols, cursor - ROW_GAP, legend_rows


def _hidden_opacity(dim: float) -> dict:
    return {"condition": {"param": "legend_hidden", "empty": False, "value": dim}, "value": 1.0}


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
    legend_max_cols: int = 2,
) -> dict:
    """生成折线图，悬停图例突出对应序列，单击切换序列可见性。"""
    if not colors:
        raise ValueError("colors must be non-empty")

    domain = list(colors)
    ncols, total_h, legend_rows = _legend_layout(domain, legend_max_cols, series_field)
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

    x_legend = {
        "field": "_legend_col",
        "type": "quantitative",
        "axis": None,
        "scale": {"domain": [0, ncols], "nice": False},
    }
    y_scale = {
        "domain": [0, total_h],
        "range": [-(total_h + LEGEND_GAP), -LEGEND_GAP],
        "nice": False,
    }
    y_top = {"field": "_legend_y0", "type": "quantitative", "axis": None, "scale": y_scale}
    y_swatch = {**y_top, "field": "_legend_ys"}
    legend_cell = {
        "x": x_legend,
        "x2": {"field": "_legend_col_end"},
        "y": y_top,
        "y2": {"field": "_legend_y1"},
    }
    legend_group = {
        # 图例使用内联数据，保留折线数据为 Streamlit 的首个命名数据集。
        "data": {"values": legend_rows},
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
            {
                "mark": {
                    "type": "rule",
                    "xOffset": 4,
                    "x2Offset": 24,
                    "strokeWidth": stroke_width,
                    "tooltip": None,
                },
                "encoding": {
                    "x": x_legend,
                    "x2": {"field": "_legend_col"},
                    "y": y_swatch,
                    **series_enc,
                    "opacity": _hidden_opacity(0.25),
                },
            },
            {
                "mark": {
                    "type": "point",
                    "xOffset": 14,
                    "filled": True,
                    "size": 30,
                    "tooltip": None,
                },
                "encoding": {
                    "x": x_legend,
                    "y": y_swatch,
                    "color": color_enc,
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
                    "limit": {"expr": f"max(width / {ncols} - 34, 40)"},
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

    field_json = json.dumps(series_field, ensure_ascii=False)
    hover_expr = (
        f"!isDefined(legend_hover) || !isDefined(legend_hover[{field_json}])"
        f" || length(legend_hover[{field_json}]) == 0"
        f" || (isDefined(legend_hidden) && isDefined(legend_hidden[{field_json}])"
        f" && indexof(legend_hidden[{field_json}], legend_hover[{field_json}][0]) >= 0)"
        f" || indexof(legend_hover[{field_json}], datum[{field_json}]) >= 0"
    )
    line_encoding = {
        "x": x,
        "y": y,
        **series_enc,
        "opacity": {"condition": {"test": hover_expr, "value": 1.0}, "value": dim_opacity},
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
    plot_group = {"layer": plot_layers}
    return {
        "height": height,
        # fit-x 将坐标轴计入 Streamlit 注入的容器宽度。
        "autosize": {"type": "fit-x", "contains": "padding"},
        "resolve": {"scale": scale_resolve},
        "layer": [plot_group, legend_group],
        "config": {"view": {"stroke": None}},
    }
