"""Streamlit 看板共用的 Vega-Lite 图表与交互图例。"""

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
import unicodedata

import streamlit as st


LINE_HEIGHT = 14
ROW_PAD_Y = 4
ROW_GAP = 2
GROUP_GAP = 6
GROUP_TITLE_GAP_PX = 14.0
LEGEND_GAP = 10
ITEM_OVERHEAD_PX = 34.0
LEGEND_CELL_PAD_PX = 24.0
PIN_ICON_PATH = (
    "M -0.45,-0.80 L 0.45,-0.80 L 0.35,-0.55 L 0.35,-0.10 L 0.65,0.20 L 0.65,0.32 "
    "L 0.12,0.32 L 0.0,0.88 L -0.12,0.32 L -0.65,0.32 L -0.65,0.20 "
    "L -0.35,-0.10 L -0.35,-0.55 Z"
)
LEGEND_TIERS = ((0, 330.0), (530, 458.0), (710, 638.0), (870, 808.0), (1120, 1058.0))
GROUPED_BAR_CONFIG = {"bar": {"discreteBandSize": {"band": 1}}}

_CONTAINER_WIDTH_JS = """
export default function(component) {
    const { parentElement, setStateValue, data } = component;
    const host = parentElement.host || parentElement;
    const state = (host.__lwmWidthState ||= { last: null, timer: null, ro: null });
    if (state.last === null && typeof data?.width === "number") {
        state.last = data.width;
    }

    function emit() {
        const raw = Math.floor(host.getBoundingClientRect().width);
        if (!(raw >= 240)) return;
        const snapped = Math.floor(raw / 16) * 16;
        // 忽略滚动条显隐引起的小幅宽度变化，避免反复触发重跑。
        if (state.last !== null && Math.abs(snapped - state.last) < 24) return;
        state.last = snapped;
        setStateValue("width", snapped);
    }

    clearTimeout(state.timer);
    state.ro?.disconnect();
    state.ro = new ResizeObserver(() => {
        clearTimeout(state.timer);
        state.timer = setTimeout(emit, 120);
    });
    state.ro.observe(host);
    emit();
    return () => {
        clearTimeout(state.timer);
        state.ro?.disconnect();
        delete host.__lwmWidthState;
    };
}
"""


@lru_cache(maxsize=1)
def _container_width_probe():
    return st.components.v2.component(
        "lwm_container_width_probe",
        html="",
        css=":host { display: block; width: 100%; height: 0; overflow: hidden; }",
        js=_CONTAINER_WIDTH_JS,
    )


def _noop():
    pass


def measure_container_width(key: str, *, default: int = 1200) -> int:
    """测量当前容器的可用宽度，首次渲染时沿用会话内的上次测量值。"""
    cache_key = f"_lwm_container_width:{key}"
    fallback = max(320, int(st.session_state.get(cache_key, default)))
    result = _container_width_probe()(
        key=key,
        data={"width": fallback},
        width="stretch",
        height="content",
        default={"width": fallback},
        on_width_change=_noop,
    )
    measured = getattr(result, "width", None)
    width = (
        max(320, int(measured))
        if isinstance(measured, (int, float)) and measured >= 240 else fallback
    )
    st.session_state[cache_key] = width
    return width


def linked_grid_panel_size(container_width: int, *, columns: int = 2) -> tuple[int, int]:
    """为卡片边距、列间距和各列纵轴预留空间后计算单个分面的尺寸。"""
    columns = max(1, columns)
    panel_width = max(280, (int(container_width) - 24 - (columns - 1) * 24 - columns * 48) // columns)
    panel_height = max(250, min(320, round(panel_width * 0.38)))
    return panel_width, panel_height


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


def render_vega_chart(data, spec, *, width: str = "stretch") -> None:
    """渲染 Vega-Lite 图表，默认填满容器宽度。"""
    st.vega_lite_chart(stamp_vega_spec(data, spec), width=width)


@contextmanager
def dashboard_section(
    title: str | None = None, *, caption: str | None = None, anchor: str | bool | None = None,
):
    """为看板功能板块提供统一的带边框容器与可选标题、说明。"""
    with st.container(border=True):
        if title:
            st.subheader(title, anchor=anchor)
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


def _visual_text_px(text: str) -> float:
    return sum(
        11.2 if unicodedata.east_asian_width(ch) in ("W", "F")
        else 7.4 if ch.isupper()
        else 6.0
        for ch in text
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


def _pack_rows(
    domain: list[str], budget_px: float, max_cols: int, item_widths: Mapping[str, float]
) -> list[list[str]]:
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
            if all(item_widths[label] <= budget_px / k for label in chunk):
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
    item_overhead_px: float = ITEM_OVERHEAD_PX,
    positive_y: bool = False,
    tiers: Sequence[tuple[int, float]] = LEGEND_TIERS,
) -> tuple[int, list[dict]]:
    extent, rows, _ = _compute_legend_layout(
        domain, max_cols, series_field, legend_groups, min_cols, item_overhead_px, positive_y, tiers,
    )
    return extent, rows


def _compute_legend_layout(
    domain: list[str],
    max_cols: int,
    series_field: str,
    legend_groups: Sequence[Sequence[str]] | None,
    min_cols: int,
    item_overhead_px: float,
    positive_y: bool,
    tiers: Sequence[tuple[int, float]],
    legend_group_titles: Sequence[str] | None = None,
    legend_display_labels: Mapping[str, str] | None = None,
) -> tuple[int, list[dict], list[dict]]:
    if legend_group_titles is not None and (
        legend_groups is None or len(legend_group_titles) != len(legend_groups)
    ):
        raise ValueError("legend_group_titles must match legend_groups")
    max_cols = max(1, max_cols)
    groups = [domain]
    titles = []
    if legend_groups is not None:
        groups = []
        for index, group in enumerate(legend_groups):
            if group:
                groups.append(list(group))
                if legend_group_titles is not None:
                    titles.append(legend_group_titles[index])
        if [label for group in groups for label in group] != domain:
            raise ValueError("legend_groups must partition colors in order")
    if not domain:
        return LEGEND_GAP - ROW_GAP, [], []

    labels = legend_display_labels or {}
    display = {label: labels.get(label, label) for label in domain}
    item_widths = {label: _est_text_px(text) + item_overhead_px for label, text in display.items()}
    max_group_size = max(map(len, groups))
    balance_four = max_group_size == 4 and (
        legend_group_titles is not None or legend_display_labels is not None
    )
    title_width = (
        max(_est_text_px(t) * 1.08 for t in titles) + GROUP_TITLE_GAP_PX if titles else 0.0
    )
    per_tier_infos = {label: [] for label in domain}
    header_infos = [[] for _ in titles]
    max_y_extent = 0
    for _, budget_px in tiers:
        header_px = min(title_width, budget_px * 0.34)
        header_frac = header_px / budget_px if titles else 0.0
        items_budget = max(budget_px - header_px, 80.0) if titles else budget_px
        if titles or len(groups) > 1 or min_cols > 1:
            cap = min(max_cols, max_group_size)
            floor = min(cap, max(1, min_cols))
            uniform_cols = next(
                (
                    cols for cols in range(cap, floor, -1)
                    if not (balance_four and cols == 3)
                    and all(width <= items_budget / cols for width in item_widths.values())
                ),
                floor,
            )
            rows = [
                (group[start : start + uniform_cols], uniform_cols, index if start == 0 else None)
                for index, group in enumerate(groups)
                for start in range(0, len(group), uniform_cols)
            ]
        else:
            packed = _pack_rows(domain, items_budget, max_cols, item_widths)
            rows = []
            for row_idx, row in enumerate(packed):
                slot_cols = len(row)
                if row_idx == len(packed) - 1 and len(packed) > 1:
                    prev_cols = len(packed[-2])
                    if len(row) < prev_cols and all(
                        item_widths[label] <= items_budget / prev_cols for label in row
                    ):
                        slot_cols = prev_cols
                rows.append((row, slot_cols, None))

        wrapped_rows = []
        cap_by_cols: dict[int, float] = {}
        for row, slot_cols, group_start in rows:
            max_text_px = max(items_budget / slot_cols - item_overhead_px, 80.0)
            row_lines = [_wrap_label(display[label], max_text_px) for label in row]
            wrapped_rows.append((row, slot_cols, group_start, row_lines))
            row_cap = (
                max((_visual_text_px(line) for lines in row_lines for line in lines), default=0.0)
                + item_overhead_px
                + LEGEND_CELL_PAD_PX
            )
            cap_by_cols[slot_cols] = max(cap_by_cols.get(slot_cols, 0.0), row_cap)

        cursor = 0
        for row_idx, (row, slot_cols, group_start, row_lines) in enumerate(wrapped_rows):
            if row_idx:
                cursor += GROUP_GAP if group_start is not None else ROW_GAP
            slot_frac = min((1 - header_frac) / slot_cols, cap_by_cols[slot_cols] / budget_px)
            max_lines = max(len(lines) for lines in row_lines)
            if titles and group_start is not None:
                header_lines = _wrap_label(
                    titles[group_start], max(header_px - GROUP_TITLE_GAP_PX, 40.0)
                )
                max_lines = max(max_lines, len(header_lines))
            box_h = max(20, max_lines * LINE_HEIGHT + 2 * ROW_PAD_Y)
            y0, y1 = cursor, cursor + box_h
            ys = y0 + ROW_PAD_Y + LINE_HEIGHT / 2
            if titles and group_start is not None:
                header_infos[group_start].append(
                    {"lines": header_lines, "x1": header_frac, "y0": y0, "y1": y1, "ys": ys}
                )
            for col, (label, lines) in enumerate(zip(row, row_lines, strict=True)):
                per_tier_infos[label].append(
                    {
                        "lines": lines,
                        "x0": header_frac + col * slot_frac,
                        "x1": header_frac + (col + 1) * slot_frac,
                        "y0": y0,
                        "y1": y1,
                        "ys": ys,
                    }
                )
            cursor = y1

        shift = cursor + LEGEND_GAP
        max_y_extent = max(max_y_extent, shift)
        if positive_y:
            continue
        for infos in (*per_tier_infos.values(), *header_infos):
            item = infos[-1]
            item["y0"] -= shift
            item["y1"] -= shift
            item["ys"] -= shift

    legend_rows = [
        {series_field: label, "_legend_tiers": infos} for label, infos in per_tier_infos.items()
    ]
    return max_y_extent, legend_rows, [{"_legend_tiers": infos} for infos in header_infos]


def _hidden_opacity(dim: float) -> dict:
    return {"condition": {"param": "legend_hidden", "empty": False, "value": dim}, "value": 1.0}


def _selection_contains(param: str, field_json: str, value: str) -> str:
    values = f"{param}[{field_json}]"
    return f"(isDefined({param}) && isDefined({values}) && indexof({values}, {value}) >= 0)"


def _linked_pinned_test(series_field: str) -> str:
    field = json.dumps(series_field, ensure_ascii=False)
    pinned = _selection_contains("legend_pinned", field, f"datum[{field}]")
    hidden = _selection_contains("legend_hidden", field, f"datum[{field}]")
    return f"{pinned} && !{hidden}"


def _visible_pin_transforms(series_field: str) -> list[dict]:
    return [
        {"calculate": f"{_linked_pinned_test(series_field)} ? 1 : 0", "as": "_visible_pin"},
        {"joinaggregate": [{"op": "max", "field": "_visible_pin", "as": "_has_visible_pin"}]},
    ]


def _visible_hover_test(param: str, field_json: str) -> str:
    values = f"{param}[{field_json}]"
    hidden = _selection_contains("legend_hidden", field_json, f"{values}[0]")
    return f"(isDefined({param}) && isDefined({values}) && length({values}) > 0 && !{hidden})"


def _series_opacity_expr(series_field: str, dim_opacity: float) -> dict:
    field = json.dumps(series_field, ensure_ascii=False)
    main = _visible_hover_test("legend_hover", field)
    pin = _visible_hover_test("legend_pin_hover", field)
    test = (
        f"(!{main} && !{pin} && !datum._has_visible_pin)"
        f" || ({main} && indexof(legend_hover[{field}], datum[{field}]) >= 0)"
        f" || ({pin} && indexof(legend_pin_hover[{field}], datum[{field}]) >= 0)"
        f" || (datum._has_visible_pin && indexof(legend_pinned[{field}], datum[{field}]) >= 0)"
    )
    return {"condition": {"test": test, "value": 1.0}, "value": dim_opacity}


_linked_series_opacity_expr = _series_opacity_expr


def _legend_hitbox(series_field, encoding, hover, toggle, name, **offsets):
    # 同一 layer 组共享事件作用域，双热区用各自的 mark 名限定事件来源。
    source = f"@{name}_marks:"
    selection = {"type": "point", "fields": [series_field]}
    return {
        "name": name,
        "params": [
            {
                "name": hover,
                "select": {
                    **selection, "on": f"{source}pointerover", "clear": "pointerout", "toggle": False,
                },
            },
            {
                "name": toggle,
                "select": {**selection, "on": f"{source}click", "toggle": "true", "clear": False},
            },
        ],
        "mark": {
            "type": "rect", "fill": "transparent", "cursor": "pointer", "tooltip": None, **offsets,
        },
        "encoding": encoding,
    }


def _legend_pin_controls(series_field, color, cell, y_swatch):
    field = json.dumps(series_field, ensure_ascii=False)
    datum = f"datum[{field}]"
    visible = f"!{_selection_contains('legend_hidden', field, datum)}"
    pinned = _linked_pinned_test(series_field)
    main_hover = _selection_contains("legend_hover", field, datum)
    pin_hover = _selection_contains("legend_pin_hover", field, datum)
    hover = f"({main_hover} || {pin_hover})"
    right = {**cell["x"], "field": "_legend_x1"}
    pin_cell = {**cell, "x": right}
    background = {
        "condition": [{"test": pinned, "value": 0.16}, {"test": hover, "value": 0.10}],
        "value": 0,
    }
    controls = [
        {
            "mark": {
                "type": "point", "shape": PIN_ICON_PATH, "size": 110, "xOffset": -11,
                "strokeWidth": 1.3, "opacity": 1, "tooltip": None,
            },
            "encoding": {
                "x": right,
                "y": y_swatch,
                "fill": color,
                "fillOpacity": {
                    "condition": [
                        {"test": pinned, "value": 0.95},
                        {"test": f"{visible} && {pin_hover}", "value": 0.24},
                        {"test": f"{visible} && {main_hover}", "value": 0.14},
                    ],
                    "value": 0,
                },
                "stroke": {"condition": {"test": pinned, **color}, "value": "#64748b"},
                "strokeOpacity": {
                    "condition": [
                        {"test": pinned, "value": 1.0},
                        {"test": f"{visible} && {hover}", "value": 0.9},
                    ],
                    "value": 0,
                },
            },
        },
        _legend_hitbox(
            series_field, cell, "legend_hover", "legend_hidden", "series_hit", x2Offset=-22,
        ),
        _legend_hitbox(
            series_field, {**pin_cell, "tooltip": {"value": "单击锁定 / 取消凸显"}},
            "legend_pin_hover", "legend_pinned", "pin_hit", xOffset=-20, x2Offset=-2,
        ),
    ]
    return background, controls


def _interactive_legend_group(
    domain: list[str],
    max_cols: int,
    series_field: str,
    series_enc: dict,
    point_style: dict,
    rule_mark: dict | None = None,
    legend_groups: Sequence[Sequence[str]] | None = None,
    legend_min_cols: int = 1,
    linked_width: int | None = None,
    legend_group_titles: Sequence[str] | None = None,
    legend_display_labels: Mapping[str, str] | None = None,
) -> dict:
    linked = linked_width is not None
    overhead = ITEM_OVERHEAD_PX + 18.0
    tiers = list(LEGEND_TIERS)
    if linked:
        active_tier = max(
            (index for index, (threshold, _) in enumerate(tiers) if linked_width >= threshold),
            default=0,
        )
        # 870px 起，分面图按实测宽度排版，避免中间档位浪费可用空间。
        threshold, _ = tiers[active_tier]
        if threshold >= 870:
            tiers[active_tier] = (threshold, linked_width - 16)
    max_y_extent, legend_rows, header_rows = _compute_legend_layout(
        domain, max_cols, series_field, legend_groups, legend_min_cols,
        item_overhead_px=overhead, positive_y=linked, tiers=tiers,
        legend_group_titles=legend_group_titles, legend_display_labels=legend_display_labels,
    )
    x_legend = {
        "field": "_legend_x0",
        "type": "quantitative",
        "axis": None,
        "scale": {"domain": [0, 1], "nice": False},
    }
    if linked:
        active_y_max = max(
            (row["_legend_tiers"][active_tier]["y1"] for row in legend_rows), default=20
        )
        legend_height = max(24, active_y_max + 4)
    else:
        legend_height = max(24, max_y_extent - LEGEND_GAP + 4)
    bounds = [0, legend_height] if linked else [-max_y_extent, 0]
    y_scale = {"domain": bounds, "range": bounds, "nice": False}
    y_top = {"field": "_legend_y0", "type": "quantitative", "axis": None, "scale": y_scale}
    y_swatch = {**y_top, "field": "_legend_ys"}
    legend_cell = {
        "x": x_legend,
        "x2": {"field": "_legend_x1"},
        "y": y_top,
        "y2": {"field": "_legend_y1"},
    }
    background, controls = _legend_pin_controls(
        series_field, series_enc["color"], legend_cell, y_swatch,
    )
    tier_expr = "0"
    for index, (threshold, _) in enumerate(LEGEND_TIERS[1:], start=1):
        fallback = f"({tier_expr})" if index > 1 else tier_expr
        tier_expr = f"datum._legend_cw >= {threshold} ? {index} : {fallback}"
    tier_transforms = [
        {
            "calculate": str(linked_width) if linked else (
                "width >= 0 && isValid(containerSize()[0]) && containerSize()[0] > 0"
                " ? containerSize()[0] : width"
            ),
            "as": "_legend_cw",
        },
        {"calculate": f"datum._legend_tiers[{tier_expr}]", "as": "_legend_active"},
    ]
    header_layers = []
    if header_rows:
        header_layers.append({
            "data": {"values": header_rows},
            "transform": [
                *tier_transforms,
                {"calculate": "datum._legend_active.lines", "as": "_header_lines"},
                {"calculate": "datum._legend_active.y0", "as": "_header_y0"},
            ],
            "mark": {
                "type": "text", "fontSize": 11, "fontWeight": "bold",
                "align": "left", "baseline": "top", "xOffset": 2, "dy": 5,
                "lineHeight": LINE_HEIGHT, "tooltip": None,
                "limit": {"expr": "max(datum._legend_active.x1 * width - 8, 24)"},
            },
            "encoding": {
                "x": {"value": 0},
                "y": {**y_top, "field": "_header_y0"},
                "text": {"field": "_header_lines", "type": "nominal"},
            },
        })
    rule_enc = {k: v for k, v in series_enc.items() if k != "shape"}
    rule_layers = []
    if rule_mark is not None:
        rule_layers.append(
            {
                "mark": rule_mark,
                "encoding": {
                    "x": x_legend,
                    "x2": {"field": "_legend_x0"},
                    "y": y_swatch,
                    **rule_enc,
                    "opacity": _hidden_opacity(0.25),
                },
            }
        )
    return {
        **({"width": linked_width, "height": legend_height} if linked else {}),
        # 图例使用内联数据，保留绘图数据为 Streamlit 的首个命名数据集。
        "data": {"values": legend_rows},
        "transform": [
            *tier_transforms,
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
                "encoding": {**legend_cell, "fillOpacity": background},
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
                    **({"shape": series_enc["shape"]} if "shape" in series_enc else {}),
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
                        "expr": f"max((datum._legend_x1 - datum._legend_x0) * width - {overhead:g}, 40)"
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
            *header_layers,
            *controls,
        ],
    }


def _x_hover_band(
    x: dict, *, band_name: str, point_name: str, param_name: str,
) -> tuple[dict, dict, str]:
    """让高亮带和同列数据点共用悬停状态，限定事件来源以隔离图例和其他子图。"""
    x_field = x["field"]
    xf = json.dumps(x_field, ensure_ascii=False)
    x_type = x.get("type", "quantitative")
    hover_param = {
        "name": param_name,
        "select": {
            "type": "point",
            "fields": [x_field],
            "on": f"@{band_name}_marks:pointerover, @{point_name}_marks:pointerover",
            "clear": "pointerout",
            "toggle": False,
        },
    }
    hover_test = _selection_contains(param_name, xf, f"datum[{xf}]")
    opacity = {"condition": {"test": hover_test, "value": 0.14}, "value": 0}
    transform = [{"aggregate": [], "groupby": [x_field]}]
    x_out = x
    if x_type in ("ordinal", "nominal"):
        mark = {"type": "rect", "fill": "#64748b", "tooltip": None}
        encoding = {"x": x_out, "fillOpacity": opacity}
    elif x_type == "quantitative" and x.get("axis", {}).get("tickMinStep") == 1:
        x_out = {**x, "scale": {**x.get("scale", {}), "nice": False}}
        transform.extend([
            {"calculate": f"datum[{xf}] - 0.5", "as": "_hx0"},
            {"calculate": f"datum[{xf}] + 0.5", "as": "_hx1"},
        ])
        mark = {"type": "rect", "fill": "#64748b", "clip": True, "tooltip": None}
        encoding = {
            "x": {**x_out, "field": "_hx0"},
            "x2": {"field": "_hx1"},
            "fillOpacity": opacity,
        }
    else:
        mark = {"type": "rule", "stroke": "#64748b", "strokeWidth": 18, "tooltip": None}
        encoding = {"x": x_out, "opacity": opacity}
    band = {
        "name": band_name,
        "transform": transform,
        "params": [hover_param],
        "mark": mark,
        "encoding": encoding,
    }
    return x_out, band, hover_test


def interactive_line_chart_spec(
    *,
    x: dict,
    y: dict,
    colors: dict[str, str],
    series_field: str = "序列",
    dashes: dict[str, Sequence[int]] | None = None,
    shapes: dict[str, str] | None = None,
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
    legend_group_titles: Sequence[str] | None = None,
    legend_display_labels: Mapping[str, str] | None = None,
) -> dict:
    """生成带响应式图例的折线图，支持悬停凸显、单击显隐与图钉锁定。"""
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
    if shapes is not None:
        series_enc["shape"] = {
            "field": series_field,
            "type": "nominal",
            "scale": {"domain": domain, "range": [shapes[label] for label in domain]},
            "legend": None,
        }
        scale_resolve["shape"] = "shared"

    legend_group = _interactive_legend_group(
        domain,
        legend_max_cols,
        series_field,
        series_enc,
        {"size": 38 if shapes is not None else 30},
        {
            "type": "rule",
            "xOffset": 4,
            "x2Offset": 24,
            "strokeWidth": stroke_width,
            "tooltip": None,
        },
        legend_groups=legend_groups,
        legend_min_cols=legend_min_cols,
        legend_group_titles=legend_group_titles,
        legend_display_labels=legend_display_labels,
    )
    x_enc, hover_band, hover_test = _x_hover_band(
        x, band_name="x_hover_band", point_name="x_hover_point", param_name="x_hover",
    )
    visible = [{"filter": {"not": {"param": "legend_hidden", "empty": False}}}]
    opacity = _series_opacity_expr(series_field, dim_opacity)
    line_encoding = {"y": y, "color": color_enc, "opacity": opacity}
    if dashes is not None:
        line_encoding["strokeDash"] = series_enc["strokeDash"]
    line_layer = {
        "transform": visible,
        "mark": {"type": "line", "tooltip": None},
        "encoding": {
            "x": x_enc,
            **line_encoding,
            "strokeWidth": {
                "condition": {
                    "test": _linked_pinned_test(series_field),
                    "value": stroke_width + 0.8,
                },
                "value": stroke_width,
            },
        },
    }
    point_layer = {
        "name": "x_hover_point",
        "transform": visible,
        "mark": {"type": "point", "filled": True},
        "encoding": {
            "x": x_enc,
            "y": y,
            "color": color_enc,
            "opacity": opacity,
            "size": {
                "condition": {"test": hover_test, "value": 64 if shapes is None else 80},
                "value": 24 if shapes is None else 42,
            },
        },
    }
    if shapes is not None:
        point_layer["encoding"]["shape"] = series_enc["shape"]
    if tooltip is not None:
        point_layer["encoding"]["tooltip"] = tooltip

    baseline_layers = []
    if y_reference_rows:
        # 无横坐标的基线与折线共用颜色、悬停和图例显隐。
        rule_encoding = dict(line_encoding)
        if tooltip is not None:
            rule_encoding["tooltip"] = [t for t in tooltip if t.get("field") != x["field"]]
        baseline_layers.append({
            "data": {"values": list(y_reference_rows)},
            "transform": [*_visible_pin_transforms(series_field), *visible],
            "mark": {"type": "rule", "strokeDash": [4, 4], "strokeWidth": 2},
            "encoding": rule_encoding,
        })
    plot_layers = [
        *(reference_rule_layer("y", value) for value in y_references),
        *(reference_rule_layer("x", value) for value in x_references),
        *baseline_layers,
        hover_band,
        line_layer,
        point_layer,
    ]
    plot_group = {"transform": _visible_pin_transforms(series_field), "layer": plot_layers}
    return {
        "height": height,
        # fit-x 将坐标轴计入 Streamlit 注入的容器宽度。
        "autosize": {"type": "fit-x", "contains": "padding", "resize": True},
        "resolve": {"scale": scale_resolve},
        "layer": [plot_group, legend_group],
        "config": {"view": {"stroke": None}},
    }


def interactive_linked_line_grid_spec(
    x: dict,
    y: dict,
    colors: dict[str, str],
    panel_field: str = "区域",
    panel_order: Sequence[str] = (),
    series_field: str = "序列",
    dashes: dict[str, Sequence[int]] | None = None,
    tooltip: list[dict] | None = None,
    columns: int = 2,
    panel_width: int = 540,
    panel_height: int = 260,
    stroke_width: float = 2.4,
    dim_opacity: float = 0.12,
    y_references: Sequence[float | int] = (),
    legend_max_cols: int = 4,
    legend_min_cols: int = 1,
    legend_groups: Sequence[Sequence[str]] | None = None,
    description: str | None = None,
    legend_group_titles: Sequence[str] | None = None,
    legend_display_labels: Mapping[str, str] | None = None,
) -> dict:
    """生成共享可锁定图例、按整数横坐标联动高亮的分面折线图。"""
    if not colors:
        raise ValueError("colors must be non-empty")

    domain = list(colors)
    color = {
        "field": series_field, "type": "nominal", "legend": None,
        "scale": {"domain": domain, "range": list(colors.values())},
    }
    series_enc = {"color": color}
    scales = {"color": "shared"}
    rule_mark = None
    if dashes is not None:
        series_enc["strokeDash"] = {
            **color, "scale": {"domain": domain, "range": [list(dashes[s]) for s in domain]},
        }
        scales["strokeDash"] = "shared"
        rule_mark = {
            "type": "rule", "xOffset": 4, "x2Offset": 24,
            "strokeWidth": stroke_width, "tooltip": None,
        }
    legend_width = columns * (panel_width + 44) + (columns - 1) * 24
    legend = _interactive_legend_group(
        domain, legend_max_cols, series_field, series_enc, {"size": 30}, rule_mark,
        legend_groups, legend_min_cols, linked_width=legend_width,
        legend_group_titles=legend_group_titles, legend_display_labels=legend_display_labels,
    )

    x_field = x["field"]
    xf = json.dumps(x_field, ensure_ascii=False)
    x = {**x, "scale": {**x.get("scale", {}), "nice": False}}
    hover = {
        "type": "point", "fields": [x_field], "on": "pointerover",
        "clear": "pointerout", "toggle": False, "resolve": "global",
    }
    layer_test = " || ".join(
        _selection_contains(param, xf, f"datum[{xf}]") for param in ("band_hover", "point_hover")
    )
    band = {
        "transform": [
            {"aggregate": [], "groupby": [x_field]},
            {"calculate": f"datum[{xf}] - 0.5", "as": "_lx0"},
            {"calculate": f"datum[{xf}] + 0.5", "as": "_lx1"},
        ],
        "params": [{"name": "band_hover", "select": hover}],
        "mark": {"type": "rect", "fill": "#64748b", "tooltip": None},
        "encoding": {
            "x": {**x, "field": "_lx0"},
            "x2": {"field": "_lx1"},
            "fillOpacity": {"condition": {"test": layer_test, "value": 0.14}, "value": 0},
        },
    }
    pinned = _linked_pinned_test(series_field)
    visible = [{"filter": {"not": {"param": "legend_hidden", "empty": False}}}]
    encoding = {
        "x": x, "y": y, "color": color,
        "opacity": _series_opacity_expr(series_field, dim_opacity),
    }
    line = {
        "transform": visible,
        "mark": {"type": "line"},
        "encoding": {
            **encoding,
            **series_enc,
            "strokeWidth": {
                "condition": {"test": pinned, "value": stroke_width + 0.8}, "value": stroke_width,
            },
        },
    }
    point = {
        "transform": visible,
        "params": [{"name": "point_hover", "select": hover}],
        "mark": {"type": "point", "filled": True},
        "encoding": {
            **encoding,
            "size": {"condition": {"test": layer_test, "value": 64}, "value": 24},
        },
    }
    if tooltip is not None:
        point["encoding"]["tooltip"] = tooltip

    facet = {
        "field": panel_field, "type": "nominal",
        "header": {"title": None, "labelFontSize": 13, "labelFontWeight": "bold", "labelPadding": 6},
    }
    if panel_order:
        facet["sort"] = list(panel_order)
    grid = {
        # 分面前在全部序列中判断是否还有可见的锁定项，避免全部隐藏后其余曲线仍变淡。
        "transform": _visible_pin_transforms(series_field),
        "facet": facet,
        "columns": columns,
        "spacing": {"row": 18, "column": 24},
        "resolve": {"scale": {"y": "independent", "x": "shared"}},
        "spec": {
            "width": panel_width, "height": panel_height,
            "layer": [band, *(reference_rule_layer("y", value) for value in y_references), line, point],
        },
    }
    spec = {
        "vconcat": [legend, grid],
        # vconcat 的子图宽度有各自的信号，图例文本的 limit 表达式使用全局 width。
        "params": [{"name": "width", "value": legend_width}],
        "spacing": 12,
        "autosize": {"type": "pad", "contains": "padding"},
        "resolve": {"scale": scales},
        "config": {"view": {"stroke": None}},
    }
    if description is not None:
        spec["description"] = description
    return spec


def interactive_layer_drilldown_spec(
    *,
    overview_x: dict,
    overview_y: dict,
    colors: dict[str, str],
    details: Sequence[dict],
    select_field: str,
    default_select: int | float,
    series_field: str = "序列",
    overview_title: str | None = None,
    overview_tooltip: list[dict] | None = None,
    panel_width: int = 540,
    panel_height: int = 260,
    overview_height: int = 240,
    stroke_width: float = 2.4,
    dim_opacity: float = 0.12,
    legend_max_cols: int = 4,
    legend_min_cols: int = 1,
    legend_groups: Sequence[Sequence[str]] | None = None,
    legend_group_titles: Sequence[str] | None = None,
    legend_display_labels: Mapping[str, str] | None = None,
    description: str | None = None,
) -> dict:
    """单击全层折线图选定层号，在共享图例下联动各单层分布。"""
    if not colors:
        raise ValueError("colors must be non-empty")
    if not details:
        raise ValueError("details must be non-empty")

    domain = list(colors)
    color = {
        "field": series_field, "type": "nominal", "legend": None,
        "scale": {"domain": domain, "range": list(colors.values())},
    }
    series_enc = {"color": color}
    columns = len(details)
    legend_width = columns * (panel_width + 44) + (columns - 1) * 24
    overview_width = max(280, legend_width - 44)
    legend = _interactive_legend_group(
        domain, legend_max_cols, series_field, series_enc, {"size": 30},
        legend_groups=legend_groups, legend_min_cols=legend_min_cols, linked_width=legend_width,
        legend_group_titles=legend_group_titles, legend_display_labels=legend_display_labels,
    )

    sf = json.dumps(select_field, ensure_ascii=False)
    ox = {**overview_x, "scale": {**overview_x.get("scale", {}), "nice": False}}
    selected_test = _selection_contains("selected_layer", sf, f"datum[{sf}]")
    hover_test = _selection_contains("layer_hover", sf, f"datum[{sf}]")
    pinned = _linked_pinned_test(series_field)
    visible = [{"filter": {"not": {"param": "legend_hidden", "empty": False}}}]
    opacity = _series_opacity_expr(series_field, dim_opacity)
    title_style = {"anchor": "start", "fontSize": 13, "fontWeight": "bold"}

    def series_layers(x, y, tooltip):
        encoding = {"x": x, "y": y, **series_enc, "opacity": opacity}
        line = {
            "transform": visible,
            "mark": {"type": "line", "tooltip": None},
            "encoding": {
                **encoding,
                "strokeWidth": {
                    "condition": {"test": pinned, "value": stroke_width + 0.8},
                    "value": stroke_width,
                },
            },
        }
        point = {
            "transform": visible,
            "mark": {"type": "point", "filled": True},
            "encoding": encoding,
        }
        if tooltip is not None:
            point["encoding"]["tooltip"] = tooltip
        return line, point

    # 只接受总览色带和数据点上的事件，图例和下方分布的单击不改变层号。
    band = {
        "name": "overview_band",
        "transform": [
            {"aggregate": [], "groupby": [select_field]},
            {"calculate": f"datum[{sf}] - 0.5", "as": "_lx0"},
            {"calculate": f"datum[{sf}] + 0.5", "as": "_lx1"},
        ],
        "params": [
            {
                "name": "selected_layer",
                "value": [{select_field: default_select}],
                "select": {
                    "type": "point", "fields": [select_field],
                    "on": "@overview_band_marks:click, @overview_point_marks:click",
                    "clear": False, "toggle": False,
                },
            },
            {
                "name": "layer_hover",
                "select": {
                    "type": "point", "fields": [select_field],
                    "on": "@overview_band_marks:pointerover, @overview_point_marks:pointerover",
                    "clear": "pointerout", "toggle": False,
                },
            },
        ],
        "mark": {"type": "rect", "fill": "#64748b", "cursor": "pointer", "tooltip": None},
        "encoding": {
            "x": {**ox, "field": "_lx0"},
            "x2": {"field": "_lx1"},
            "fillOpacity": {
                "condition": [
                    {"test": selected_test, "value": 0.18},
                    {"test": hover_test, "value": 0.14},
                ],
                "value": 0,
            },
        },
    }
    guide = {
        "transform": [
            {"filter": {"param": "selected_layer"}},
            {"aggregate": [], "groupby": [select_field]},
        ],
        "mark": {
            "type": "rule", "strokeDash": [4, 4], "strokeWidth": 1.3,
            "color": "#475569", "tooltip": None,
        },
        "encoding": {"x": ox},
    }
    line, point = series_layers(ox, overview_y, overview_tooltip)
    line["name"] = "overview_line"
    point["name"] = "overview_point"
    point["mark"]["cursor"] = "pointer"
    point["encoding"]["size"] = {
        "condition": [
            {"test": selected_test, "value": 72},
            {"test": hover_test, "value": 64},
        ],
        "value": 24,
    }
    overview_view = {
        "width": overview_width, "height": overview_height,
        "transform": _visible_pin_transforms(series_field),
        "layer": [band, guide, line, point],
    }
    if overview_title is not None:
        overview_view["title"] = {"text": overview_title, **title_style}

    datasets = {}
    detail_views = []
    for idx, detail in enumerate(details):
        datasets[detail["dataset"]] = detail["values"]
        detail_x, detail_band, detail_hover_test = _x_hover_band(
            detail["x"], band_name=f"detail_band_{idx}", point_name=f"detail_point_{idx}",
            param_name=f"detail_hover_{idx}",
        )
        detail_line, detail_point = series_layers(detail_x, detail["y"], detail.get("tooltip"))
        detail_point["name"] = f"detail_point_{idx}"
        detail_point["encoding"]["size"] = {
            "condition": {"test": detail_hover_test, "value": 64}, "value": 24,
        }
        detail_view = {
            "data": {"name": detail["dataset"]},
            "width": panel_width, "height": panel_height,
            "transform": [
                {"filter": {"param": "selected_layer"}},
                *_visible_pin_transforms(series_field),
            ],
            "layer": [detail_band, detail_line, detail_point],
        }
        if detail.get("title_expr"):
            detail_view["title"] = {"text": {"expr": detail["title_expr"]}, **title_style}
        elif detail.get("title"):
            detail_view["title"] = {"text": detail["title"], **title_style}
        detail_views.append(detail_view)

    detail_row = {
        "hconcat": detail_views,
        "spacing": 24,
        "resolve": {"scale": {"x": "independent", "y": "independent"}},
    } if len(detail_views) > 1 else detail_views[0]
    spec = {
        "datasets": datasets,
        "vconcat": [legend, overview_view, detail_row],
        "params": [{"name": "width", "value": legend_width}],
        "spacing": 14,
        "autosize": {"type": "pad", "contains": "padding"},
        "resolve": {"scale": {"color": "shared"}},
        "config": {"view": {"stroke": None}},
    }
    if description is not None:
        spec["description"] = description
    return spec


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
    stacked: bool = False,
    legend_groups: Sequence[Sequence[str]] | None = None,
    legend_group_titles: Sequence[str] | None = None,
    legend_display_labels: Mapping[str, str] | None = None,
) -> dict:
    """生成带响应式图例的分组或堆叠柱状图，支持悬停凸显、单击显隐与图钉锁定。"""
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
        legend_group_titles=legend_group_titles,
        legend_display_labels=legend_display_labels,
    )
    x_offset = grouped_bar_x_offset_encoding({"field": series_field, "type": "nominal", "sort": domain})
    opacity = _series_opacity_expr(series_field, dim_opacity)
    visible_series = [{"filter": {"not": {"param": "legend_hidden", "empty": False}}}]
    bar_encoding = {
        "x": x if stacked else grouped_bar_x_encoding(x),
        "y": {**y, "stack": "zero"} if stacked else y,
        "color": color_enc,
        "opacity": opacity,
    }
    if stacked:
        bar_encoding["order"] = {"field": series_field, "type": "nominal", "sort": "ascending"}
    else:
        bar_encoding["xOffset"] = x_offset
    if tooltip is not None:
        bar_encoding["tooltip"] = tooltip
    bar_layer = {
        "transform": visible_series,
        "mark": {"type": "bar"},
        "encoding": bar_encoding,
    }
    plot_layers = [*(reference_rule_layer("y", value) for value in y_references), bar_layer]
    if not stacked and (y_field := y.get("field")) is not None:
        plot_layers.extend(
            zero_bar_indicator_layers(
                x, x_offset, y_field, color_enc,
                opacity=opacity, tooltip=tooltip, extra_transforms=visible_series,
            )
        )
    plot_group = {"transform": _visible_pin_transforms(series_field), "layer": plot_layers}
    spec = {
        "height": height,
        "autosize": {"type": "fit-x", "contains": "padding", "resize": True},
        "resolve": {"scale": {"x": "independent", "y": "independent", "color": "shared"}},
        "layer": [plot_group, legend_group],
        "config": {"view": {"stroke": None}, **GROUPED_BAR_CONFIG},
    }
    if description is not None:
        spec["description"] = description
    return spec
