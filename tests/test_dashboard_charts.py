"""验证共享图表的 Vega-Lite 规范、数据标识与交互图例。"""

import json
from copy import deepcopy
from importlib.resources import files

import jsonschema
import pytest
from streamlit.testing.v1 import AppTest

from latent_working_memory.dashboard_charts import (
    GROUP_GAP,
    GROUPED_BAR_CONFIG,
    LEGEND_TIERS,
    PIN_ICON_PATH,
    ROW_GAP,
    _est_text_px,
    _legend_layout,
    _visible_pin_transforms,
    _visual_text_px,
    _wrap_label,
    dashboard_section,
    grouped_bar_x_encoding,
    grouped_bar_x_offset_encoding,
    interactive_bar_chart_spec,
    interactive_layer_drilldown_spec,
    interactive_line_chart_spec,
    interactive_linked_line_grid_spec,
    linked_grid_panel_size,
    render_vega_chart,
    stamp_vega_spec,
    zero_bar_indicator_layers,
)


X = {"field": "step", "type": "quantitative"}
Y = {"field": "score", "type": "quantitative"}


@pytest.fixture(scope="module")
def vega_lite_schema():
    resource = files("altair.vegalite.v6.schema").joinpath("vega-lite-schema.json")
    return json.loads(resource.read_text(encoding="utf-8"))


def test_stamp_vega_spec_is_deterministic_and_preserves_metadata():
    spec = {"mark": "line", "datasets": {"reference": []}, "usermeta": {"source": "test"}}
    data = [{"序列": "甲", "score": 1}]
    stamped = stamp_vega_spec(data, spec)
    assert stamp_vega_spec([{"score": 1, "序列": "甲"}], spec) == stamped

    changed = stamp_vega_spec([{"序列": "甲", "score": 2}], spec)
    assert changed["data"]["name"] != stamped["data"]["name"]
    assert changed["usermeta"]["data_hash"] != stamped["usermeta"]["data_hash"]

    digest = stamped["usermeta"]["data_hash"]
    assert stamped["data"] == {"name": f"ds_{digest}"}
    assert stamped["datasets"] == {"reference": [], f"ds_{digest}": data}
    assert stamped["usermeta"] == {"source": "test", "data_hash": digest}
    assert stamped["mark"] == "line"
    assert spec == {"mark": "line", "datasets": {"reference": []}, "usermeta": {"source": "test"}}


def test_render_vega_chart_forwards_width(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "streamlit.vega_lite_chart", lambda chart, *, width: calls.append((chart, width))
    )
    data, spec = [{"step": 0, "score": 1}], {"mark": "line"}
    render_vega_chart(data, spec)
    render_vega_chart(data, spec, width="content")
    stamped = stamp_vega_spec(data, spec)
    assert calls == [(stamped, "stretch"), (stamped, "content")]


def _assert_legend_columns(cells, cols):
    w = cells[0]["x1"] - cells[0]["x0"]
    assert 0 < w <= 1 / cols
    for i, cell in enumerate(cells):
        col = i % cols
        assert (cell["x0"], cell["x1"]) == pytest.approx((col * w, (col + 1) * w))
    return w


def test_interactive_line_chart_legend_layout(vega_lite_schema):
    colors = {"A": "#228833", "B": "#4477AA"}
    spec = interactive_line_chart_spec(x=X, y=Y, colors=colors)
    jsonschema.validate(spec, vega_lite_schema)

    assert "vconcat" not in spec
    assert spec["autosize"] == {"type": "fit-x", "contains": "padding", "resize": True}
    plot, legend = spec["layer"]
    assert all("width" not in view for view in (spec, plot, legend))
    assert spec["height"] == 245
    assert spec["resolve"]["scale"] == {"x": "independent", "y": "independent", "color": "shared"}
    rows = legend["data"]["values"]
    assert [row["序列"] for row in rows] == list(colors)
    cap_px = 7.4 + 52 + 24
    for col, row in enumerate(rows):
        for cell, (_, budget_px) in zip(row["_legend_tiers"], LEGEND_TIERS, strict=True):
            w = min(0.5, cap_px / budget_px)
            assert cell == {
                "lines": [row["序列"]],
                "x0": pytest.approx(col * w), "x1": pytest.approx((col + 1) * w),
                "y0": -32, "y1": -10, "ys": -21,
            }
    assert rows[0]["_legend_tiers"][4]["x1"] < 0.5
    hitbox = legend["layer"][-2]["encoding"]
    assert hitbox["x"]["scale"]["domain"] == [0, 1]
    assert hitbox["y"]["scale"] == {"domain": [-32, 0], "range": [-32, 0], "nice": False}
    assert [hitbox[channel]["field"] for channel in ("x", "x2", "y", "y2")] == [
        "_legend_x0",
        "_legend_x1",
        "_legend_y0",
        "_legend_y1",
    ]
    tier_index = (
        "datum._legend_cw >= 1120 ? 4 : (datum._legend_cw >= 870 ? 3 : "
        "(datum._legend_cw >= 710 ? 2 : (datum._legend_cw >= 530 ? 1 : 0)))"
    )
    assert legend["transform"] == [
        {
            "calculate": (
                "width >= 0 && isValid(containerSize()[0]) && containerSize()[0] > 0"
                " ? containerSize()[0] : width"
            ),
            "as": "_legend_cw",
        },
        {"calculate": f"datum._legend_tiers[{tier_index}]", "as": "_legend_active"},
        *[
            {"calculate": f"datum._legend_active.{field}", "as": f"_legend_{field}"}
            for field in ("lines", "x0", "x1", "y0", "y1", "ys")
        ],
    ]
    text = legend["layer"][3]
    assert text["mark"]["baseline"] == "top"
    assert text["mark"]["limit"] == {
        "expr": "max((datum._legend_x1 - datum._legend_x0) * width - 52, 40)"
    }
    assert text["encoding"]["text"]["field"] == "_legend_lines"
    assert "strokeDash" not in legend["layer"][1]["encoding"]
    assert "strokeDash" not in plot["layer"][-2]["encoding"]
    assert "strokeDash" not in spec["resolve"]["scale"]


def test_wide_legend_packs_six_outcomes_in_one_row(vega_lite_schema):
    labels = ("答对", "错答", "拒答", "复读", "空串", "参考基线")
    spec = interactive_line_chart_spec(
        x=X, y=Y, colors=dict.fromkeys(labels, "#4477AA"), series_field="结局", legend_max_cols=6,
    )
    jsonschema.validate(spec, vega_lite_schema)
    assert LEGEND_TIERS[-1] == (1120, 1058.0)
    rows = spec["layer"][1]["data"]["values"]
    wide = [row["_legend_tiers"][4] for row in rows]
    assert [cell["lines"] for cell in wide] == [[label] for label in labels]
    assert len({cell["y0"] for cell in wide}) == 1
    w = _assert_legend_columns(wide, 6)
    assert w < 1 / 6


def test_interactive_line_chart_selection_and_references(vega_lite_schema):
    series_field = 'series "name"'
    colors = {"A": "#228833", "B": "#4477AA"}
    tooltip = [{"field": series_field, "type": "nominal"}, X, Y]
    spec = interactive_line_chart_spec(
        x=X,
        y=Y,
        colors=colors,
        series_field=series_field,
        dashes={"B": (3, 2), "A": (1, 0)},
        tooltip=tooltip,
        x_references=(2,),
        y_references=(0,),
        y_reference_rows=[{series_field: "B", "score": 0.5}],
    )
    jsonschema.validate(spec, vega_lite_schema)

    plot, legend = spec["layer"]
    assert [row[series_field] for row in legend["data"]["values"]] == list(colors)
    assert [layer["mark"]["type"] for layer in legend["layer"]] == [
        "rect",
        "rule",
        "point",
        "text",
        "point",
        "rect",
        "rect",
    ]
    _assert_pin_controls(legend, series_field)

    y_rule, x_rule, baseline, hover_band, line, point = plot["layer"]
    assert y_rule["encoding"] == {"y": {"datum": 0, "type": "quantitative"}}
    assert x_rule["encoding"] == {"x": {"datum": 2, "type": "quantitative"}}
    assert hover_band["name"] == "x_hover_band"
    assert line["transform"] == [{"filter": {"not": {"param": "legend_hidden", "empty": False}}}]
    assert point["transform"] == line["transform"]
    encoding = line["encoding"]
    assert baseline["data"]["values"] == [{series_field: "B", "score": 0.5}]
    assert baseline["transform"] == [*plot["transform"], *line["transform"]]
    assert "x" not in baseline["encoding"]
    assert baseline["encoding"]["tooltip"] == [tooltip[0], Y]
    for key in ("y", "color", "opacity", "strokeDash"):
        assert baseline["encoding"][key] == encoding[key]
    assert encoding["color"]["legend"] is None
    assert line["mark"] == {"type": "line", "tooltip": None}
    assert "tooltip" not in encoding
    assert point["encoding"]["tooltip"] == tooltip
    assert "strokeDash" not in point["encoding"]
    for key in ("x", "y", "color", "opacity"):
        assert point["encoding"][key] == encoding[key]
    assert encoding["strokeDash"] == legend["layer"][1]["encoding"]["strokeDash"]
    assert encoding["strokeDash"]["scale"] == {"domain": list(colors), "range": [[1, 0], [3, 2]]}
    assert spec["resolve"]["scale"]["strokeDash"] == "shared"

    expr = encoding["opacity"]["condition"]["test"]
    field = json.dumps(series_field)
    for hover in ("legend_hover", "legend_pin_hover"):
        assert f"isDefined({hover})" in expr
        assert f"isDefined({hover}[{field}])" in expr
        assert f"length({hover}[{field}]) > 0" in expr
        assert f"indexof(legend_hidden[{field}], {hover}[{field}][0]) >= 0" in expr
        assert f"indexof({hover}[{field}], datum[{field}]) >= 0" in expr
    assert "!datum._has_visible_pin" in expr
    assert f"datum._has_visible_pin && indexof(legend_pinned[{field}], datum[{field}]) >= 0" in expr
    width = encoding["strokeWidth"]
    assert width["value"] == 2.4 and width["condition"]["value"] == 3.2
    pinned = width["condition"]["test"]
    assert f"indexof(legend_pinned[{field}], datum[{field}]) >= 0" in pinned
    assert f"indexof(legend_hidden[{field}], datum[{field}]) >= 0" in pinned
    assert "&& !" in pinned
    assert plot["transform"] == [
        {"calculate": f"{pinned} ? 1 : 0", "as": "_visible_pin"},
        {"joinaggregate": [{"op": "max", "field": "_visible_pin", "as": "_has_visible_pin"}]},
    ]


def test_interactive_line_chart_preserves_ordinal_and_log_axes(vega_lite_schema):
    x = {**X, "type": "ordinal", "sort": ["all", "8"]}
    y = {**Y, "scale": {"type": "log"}}
    spec = interactive_line_chart_spec(x=x, y=y, colors={"A": "#228833"})
    jsonschema.validate(spec, vega_lite_schema)
    band, line, point = spec["layer"][0]["layer"]
    assert band["mark"]["type"] == "rect" and band["encoding"]["x"] == x
    for layer in (line, point):
        assert layer["encoding"]["x"] == x and layer["encoding"]["y"] == y


def test_interactive_line_chart_hover_band_modes(vega_lite_schema):
    colors = {"A": "#228833", "B": "#4477AA"}
    discrete = {"field": "组别", "type": "nominal", "sort": ["甲", "乙"]}
    integer = {
        "field": "层号", "type": "quantitative", "axis": {"tickMinStep": 1},
        "scale": {"domain": [1, 6], "nice": True},
    }
    continuous = {**X, "scale": {"type": "log"}}
    shapes = {"A": "circle", "B": "diamond"}
    for x, symbols in ((discrete, None), (integer, None), (continuous, shapes)):
        spec = interactive_line_chart_spec(x=x, y=Y, colors=colors, shapes=symbols)
        jsonschema.validate(spec, vega_lite_schema)
        plot, legend = spec["layer"]
        band, line, point = plot["layer"]
        assert band["name"] == "x_hover_band" and point["name"] == "x_hover_point"
        assert band["params"] == [{
            "name": "x_hover",
            "select": {
                "type": "point", "fields": [x["field"]],
                "on": "@x_hover_band_marks:pointerover, @x_hover_point_marks:pointerover",
                "clear": "pointerout", "toggle": False,
            },
        }]
        assert "params" not in line and "params" not in point
        _assert_pin_controls(legend, "序列")
        aggregate = {"aggregate": [], "groupby": [x["field"]]}
        if x == integer:
            x_out = {**integer, "scale": {"domain": [1, 6], "nice": False}}
            assert band["transform"] == [
                aggregate,
                {"calculate": 'datum["层号"] - 0.5', "as": "_hx0"},
                {"calculate": 'datum["层号"] + 0.5', "as": "_hx1"},
            ]
            assert band["mark"]["clip"] is True
            assert band["encoding"]["x"] == {**x_out, "field": "_hx0"}
            assert band["encoding"]["x2"] == {"field": "_hx1"}
        else:
            x_out = x
            assert band["transform"] == [aggregate]
            assert band["encoding"]["x"] == x
            assert "x2" not in band["encoding"]
        assert line["encoding"]["x"] == point["encoding"]["x"] == x_out
        assert band["mark"]["tooltip"] is None
        if x == continuous:
            assert band["mark"]["type"] == "rule" and band["mark"]["strokeWidth"] == 18
            assert band["mark"]["stroke"] == "#64748b"
            opacity = band["encoding"]["opacity"]
        else:
            assert band["mark"]["type"] == "rect" and band["mark"]["fill"] == "#64748b"
            opacity = band["encoding"]["fillOpacity"]
        assert opacity["value"] == 0 and opacity["condition"]["value"] == 0.14
        test = opacity["condition"]["test"]
        field = json.dumps(x["field"], ensure_ascii=False)
        assert f"indexof(x_hover[{field}], datum[{field}]) >= 0" in test
        assert point["mark"] == {"type": "point", "filled": True}
        assert point["encoding"]["size"] == {
            "condition": {"test": test, "value": 80 if symbols else 64},
            "value": 42 if symbols else 24,
        }
        if symbols:
            assert point["encoding"]["shape"]["scale"]["range"] == ["circle", "diamond"]
            assert "shape" not in line["encoding"]


@pytest.mark.parametrize("container_width", [800, 1200, 1600, 2032, 2400])
def test_linked_grid_panel_size(container_width):
    pw, ph = linked_grid_panel_size(container_width, columns=2)
    assert 2 * (pw + 44) + 24 <= container_width
    assert pw >= 280
    assert 250 <= ph <= 320
    if container_width == 2032:
        assert (pw, ph) == (944, 320)


@pytest.mark.parametrize("cached_width, expected", [(None, 1200), (2032, 2032)])
def test_measure_container_width_reuses_session_state(cached_width, expected):
    app = AppTest.from_string(
        "import streamlit as st\n"
        "from latent_working_memory.dashboard_charts import measure_container_width\n"
        "st.text(str(measure_container_width('test-grid')))\n"
    )
    cache_key = "_lwm_container_width:test-grid"
    if cached_width is not None:
        app.session_state[cache_key] = cached_width
    for _ in range(2):
        app.run()
        assert not app.exception
        assert app.text[0].value == str(expected)
        assert app.session_state[cache_key] == expected


def test_linked_line_grid_legend_and_hitboxes(vega_lite_schema):
    colors = {"A": "#228833", "B": "#4477AA"}
    spec = interactive_linked_line_grid_spec(x=X, y=Y, colors=colors)
    jsonschema.validate(spec, vega_lite_schema)
    assert spec["autosize"] == {"type": "pad", "contains": "padding"}
    assert spec["spacing"] == 12
    assert spec["resolve"]["scale"] == {"color": "shared"}
    assert spec["config"]["view"]["stroke"] is None
    legend, grid = spec["vconcat"]
    assert "sort" not in grid["facet"]
    assert (grid["spec"]["width"], grid["spec"]["height"]) == (540, 260)
    assert legend["width"] == 2 * (grid["spec"]["width"] + 44) + 24
    rows = legend["data"]["values"]
    assert [row["序列"] for row in rows] == list(colors)
    active_cells = [row["_legend_tiers"][-1] for row in rows]
    assert min(cell["y0"] for cell in active_cells) == 0
    assert max(cell["y1"] for cell in active_cells) + 4 == legend["height"]

    background, swatch, label, _, _, _ = legend["layer"]
    assert background["mark"]["type"] == "rect" and swatch["mark"]["type"] == "point"
    assert label["mark"]["limit"] == {
        "expr": "max((datum._legend_x1 - datum._legend_x0) * width - 52, 40)"
    }
    _assert_pin_controls(legend, "序列")


def _assert_pin_controls(legend, series_field):
    swatch, _, icon, main, pin = legend["layer"][-5:]
    assert PIN_ICON_PATH.startswith("M") and PIN_ICON_PATH.count("Z") == 1
    assert icon["mark"]["type"] == "point" and icon["mark"]["shape"] == PIN_ICON_PATH
    assert icon["mark"]["size"] == 110 and icon["mark"]["strokeWidth"] == 1.3
    assert icon["mark"]["xOffset"] == -11 and icon["mark"]["tooltip"] is None
    enc = icon["encoding"]
    assert enc["x"]["field"] == "_legend_x1" and enc["y"]["field"] == "_legend_ys"
    assert enc["fill"] == swatch["encoding"]["color"]
    locked, pin_hover, main_hover = enc["fillOpacity"]["condition"]
    assert locked["value"] == 0.95 and "legend_pinned" in locked["test"]
    assert pin_hover["value"] == 0.24 and "legend_pin_hover" in pin_hover["test"]
    assert main_hover["value"] == 0.14 and "legend_hover" in main_hover["test"]
    assert all("legend_hidden" in c["test"] for c in (locked, pin_hover, main_hover))
    assert enc["stroke"] == {
        "condition": {"test": locked["test"], **enc["fill"]}, "value": "#64748b",
    }
    stroke, hover = enc["strokeOpacity"]["condition"]
    assert stroke == {**locked, "value": 1.0}
    assert hover["value"] == 0.9
    assert all(p in hover["test"] for p in ("legend_hidden", "legend_hover", "legend_pin_hover"))
    assert enc["fillOpacity"]["value"] == enc["strokeOpacity"]["value"] == 0
    background = legend["layer"][0]["encoding"]["fillOpacity"]
    assert [c["value"] for c in background["condition"]] == [0.16, 0.10]
    assert background["value"] == 0
    assert main["encoding"]["x"]["field"] == "_legend_x0"
    assert main["encoding"]["x2"]["field"] == pin["encoding"]["x"]["field"] == "_legend_x1"
    assert main["mark"]["x2Offset"] == -22 and pin["mark"]["xOffset"] == -20
    assert pin["mark"]["x2Offset"] == -2 and pin["encoding"]["x2"]["field"] == "_legend_x1"
    assert pin["encoding"]["tooltip"] == {"value": "单击锁定 / 取消凸显"}
    assert (main["name"], pin["name"]) == ("series_hit", "pin_hit")
    for hitbox, hover, toggle in (
        (main, "legend_hover", "legend_hidden"),
        (pin, "legend_pin_hover", "legend_pinned"),
    ):
        assert hitbox["mark"]["fill"] == "transparent" and hitbox["mark"]["cursor"] == "pointer"
        hover_param, toggle_param = hitbox["params"]
        source = f"@{hitbox['name']}_marks:"
        selection = {"type": "point", "fields": [series_field]}
        assert hover_param == {
            "name": hover,
            "select": {
                **selection, "on": f"{source}pointerover", "clear": "pointerout", "toggle": False,
            },
        }
        assert toggle_param == {
            "name": toggle,
            "select": {**selection, "on": f"{source}click", "clear": False, "toggle": "true"},
        }
        assert hover_param["select"]["toggle"] is False
        assert type(toggle_param["select"]["toggle"]) is str
        assert toggle_param["select"]["clear"] is False


def test_linked_line_grid_layer_hover_and_pinning(vega_lite_schema):
    series = '设置 "name"'
    panels = ["系统区", "证据区", "干扰区", "问题区"]
    tooltip = [{"field": series, "type": "nominal"}, X, Y]
    spec = interactive_linked_line_grid_spec(
        x={**X, "scale": {"zero": False, "nice": False}},
        y=Y,
        colors={"A": "#228833", "B": "#4477AA"},
        series_field=series,
        panel_field="分区",
        panel_order=panels,
        dashes={"B": (3, 2), "A": (1, 0)},
        tooltip=tooltip,
        y_references=(0,),
        stroke_width=2,
        dim_opacity=0.2,
        description="四区有效打分",
    )
    jsonschema.validate(spec, vega_lite_schema)
    assert spec["description"] == "四区有效打分"
    assert spec["resolve"]["scale"] == {"color": "shared", "strokeDash": "shared"}
    legend, grid = spec["vconcat"]
    assert grid["columns"] == 2 and grid["spacing"] == {"row": 18, "column": 24}
    assert grid["facet"]["field"] == "分区" and grid["facet"]["sort"] == panels
    assert grid["resolve"]["scale"] == {"x": "shared", "y": "independent"}
    band, rule, line, point = grid["spec"]["layer"]
    assert [layer["mark"]["type"] for layer in (band, rule, line, point)] == [
        "rect", "rule", "line", "point",
    ]
    assert rule["encoding"]["y"]["datum"] == 0
    aggregate, left, right = band["transform"]
    assert "aggregate" in aggregate and aggregate["groupby"] == ["step"]
    assert left == {"calculate": 'datum["step"] - 0.5', "as": "_lx0"}
    assert right == {"calculate": 'datum["step"] + 0.5', "as": "_lx1"}
    for layer, name, channel, active, idle in (
        (band, "band_hover", "fillOpacity", 0.14, 0),
        (point, "point_hover", "size", 64, 24),
    ):
        assert layer["params"] == [{
            "name": name,
            "select": {
                "type": "point", "fields": ["step"], "resolve": "global",
                "on": "pointerover", "clear": "pointerout", "toggle": False,
            },
        }]
        highlight = layer["encoding"][channel]
        assert highlight["condition"]["value"] == active and highlight["value"] == idle
        test = json.dumps(highlight["condition"]["test"])
        assert "band_hover" in test and "point_hover" in test

    enc = line["encoding"]
    assert enc["x"]["scale"] == {"zero": False, "nice": False}
    assert enc["strokeDash"] == legend["layer"][1]["encoding"]["strokeDash"]
    assert point["encoding"]["tooltip"] == tooltip
    field = json.dumps(series, ensure_ascii=False)
    visible = {"not": {"param": "legend_hidden", "empty": False}}
    for layer in (line, point):
        assert layer["transform"] == [{"filter": visible}]
        opacity = layer["encoding"]["opacity"]
        assert opacity["value"] == 0.2 and opacity["condition"]["value"] == 1.0
        expr = opacity["condition"]["test"]
        assert f"legend_hidden[{field}]" in expr
        for param in ("legend_hover", "legend_pin_hover", "legend_pinned"):
            assert f"indexof({param}[{field}], datum[{field}])" in expr
    width = enc["strokeWidth"]
    assert width["value"] == 2 and width["condition"]["value"] == 2.8
    assert f"legend_pinned[{field}]" in width["condition"]["test"]


def test_layer_drilldown_spec_schema_and_bindings(vega_lite_schema):
    colors = {"A": "#228833", "B": "#4477AA"}
    points = [
        {"设置": series, "层号": layer, "写入能量": layer + i}
        for i, series in enumerate(colors, start=1) for layer in (0, 6)
    ]
    details = [
        {
            "dataset": name,
            "values": [
                {"设置": p["设置"], "层号": p["层号"], x: rank, y: p["写入能量"] / rank}
                for p in points for rank in (1, 2)
            ],
            "x": {"field": x, "type": "quantitative"},
            "y": {"field": y, "type": "quantitative"},
            "title_expr": f"'{title}（L' + selected_layer['层号'][0] + '）'",
        }
        for name, x, y, title in (
            ("mlp_q_energy_rank", "题序", "写入能量", "跨题写入能量排序"),
            ("mlp_t_norm_rank", "位次", "写入模长", "题内 token 模长排序"),
        )
    ]
    spec = interactive_layer_drilldown_spec(
        overview_x={"field": "层号", "type": "quantitative", "scale": {"domain": [-0.5, 6.5]}},
        overview_y={"field": "写入能量", "type": "quantitative"},
        colors=colors, details=details, select_field="层号", default_select=6,
        series_field="设置", legend_groups=[["A"], ["B"]],
    )
    spec = stamp_vega_spec(points, spec)
    jsonschema.validate(spec, vega_lite_schema)
    legend, overview, detail_row = spec["vconcat"]
    assert spec["resolve"]["scale"] == {"color": "shared"}
    assert detail_row["resolve"]["scale"] == {"x": "independent", "y": "independent"}
    assert len(detail_row["hconcat"]) == 2
    _assert_pin_controls(legend, "设置")
    cells = [row["_legend_tiers"][-1] for row in legend["data"]["values"]]
    assert cells[1]["y0"] - cells[0]["y1"] == GROUP_GAP
    assert _assert_legend_columns(cells, 1) * legend["width"] < 160

    assert "data" not in overview and spec["datasets"][spec["data"]["name"]] == points
    band, guide, line, point = overview["layer"]
    assert band["name"] == "overview_band" and point["name"] == "overview_point"
    selected, hover = band["params"]
    assert selected["name"] == "selected_layer" and selected["value"] == [{"层号": 6}]
    assert selected["select"]["on"] == "@overview_band_marks:click, @overview_point_marks:click"
    assert selected["select"]["clear"] is False
    assert hover["name"] == "layer_hover"
    assert hover["select"]["on"] == (
        "@overview_band_marks:pointerover, @overview_point_marks:pointerover"
    )
    assert hover["select"]["clear"] == "pointerout"
    selected_fill, hover_fill = band["encoding"]["fillOpacity"]["condition"]
    assert selected_fill["value"] == 0.18 and hover_fill["value"] == 0.14
    assert point["encoding"]["size"]["condition"] == [
        {"test": selected_fill["test"], "value": 72},
        {"test": hover_fill["test"], "value": 64},
    ]
    for param in (selected, hover):
        assert param["select"]["type"] == "point" and param["select"]["fields"] == ["层号"]
        assert param["select"]["toggle"] is False
    layer_filter = {"filter": {"param": "selected_layer"}}
    assert guide["mark"]["type"] == "rule" and guide["mark"]["strokeDash"] == [4, 4]
    assert guide["encoding"]["x"]["field"] == "层号"
    assert guide["transform"] == [layer_filter, {"aggregate": [], "groupby": ["层号"]}]

    pins = _visible_pin_transforms("设置")
    assert overview["transform"] == pins
    assert line["transform"] == [{"filter": {"not": {"param": "legend_hidden", "empty": False}}}]
    for idx, (view, detail) in enumerate(zip(detail_row["hconcat"], details, strict=True)):
        assert view["transform"] == [layer_filter, *pins]
        assert view["data"] == {"name": detail["dataset"]}
        assert spec["datasets"][detail["dataset"]] == detail["values"]
        assert view["title"]["text"] == {"expr": detail["title_expr"]}
        detail_band, detail_line, detail_point = view["layer"]
        assert [layer["mark"]["type"] for layer in view["layer"]] == ["rule", "line", "point"]
        assert detail_band["name"] == f"detail_band_{idx}"
        assert detail_point["name"] == f"detail_point_{idx}"
        (param,) = detail_band["params"]
        assert param["name"] == f"detail_hover_{idx}"
        assert param["select"]["fields"] == [detail["x"]["field"]]
        assert param["select"]["on"] == (
            f"@detail_band_{idx}_marks:pointerover, @detail_point_{idx}_marks:pointerover"
        )
        highlight = detail_band["encoding"]["opacity"]["condition"]
        assert highlight["value"] == 0.14 and param["name"] in highlight["test"]
        assert detail_point["encoding"]["size"] == {
            "condition": {"test": highlight["test"], "value": 64}, "value": 24,
        }
        for mark in (detail_line, detail_point):
            assert mark["transform"] == line["transform"]
            assert mark["encoding"]["color"] == line["encoding"]["color"]
            assert mark["encoding"]["opacity"] == line["encoding"]["opacity"]


@pytest.mark.parametrize("panel_width, tier", [(460, 3), (540, 4)])
def test_linked_line_grid_wide_legend_packs_three_columns_without_dead_gap(
    vega_lite_schema, panel_width, tier
):
    runs = [
        ("Qwen3-4B-Instruct-2507 full_context · s", ("D=0 · full", "D=all · full")),
        ("ICAE cr4 · s", ("D=0 · full", "D=all · full", "D=all · text")),
        ("LATENTPRESS cr4 · s", ("D=0 · full", "D=all · full", "D=all · text")),
        ("LATENTPRESS cr8 · s", ("D=0 · full", "D=all · full", "D=all · text")),
        ("LATENTPRESS cr16 · s", ("D=0 · full", "D=all · full", "D=all · text")),
        ("LCLM cr4 · s", ("D=0 · full", "D=all · full", "D=all · text")),
        ("LCLM cr8 · s", ("D=0 · full", "D=all · full", "D=all · text")),
        ("LCLM cr16 · s", ("D=0 · full", "D=all · full", "D=all · text")),
        ("SDCC dynamic · s", ("D=0 · full", "D=all · full", "D=all · text")),
    ]
    groups = [[f"{run} · {cond}" for cond in conds] for run, conds in runs]
    colors = {label: "#4477AA" for group in groups for label in group}
    spec = interactive_linked_line_grid_spec(
        x=X, y=Y, colors=colors, legend_groups=groups, panel_width=panel_width,
    )
    jsonschema.validate(spec, vega_lite_schema)

    legend = spec["vconcat"][0]
    rows = legend["data"]["values"]
    wide_cells = [row["_legend_tiers"][tier] for row in rows]
    narrow_cells = [row["_legend_tiers"][0] for row in rows]
    assert [cell["x1"] - cell["x0"] for cell in wide_cells] == pytest.approx([1 / 3] * len(rows))
    offset = 0
    for group in groups:
        group_cells = wide_cells[offset : offset + len(group)]
        assert len({cell["y0"] for cell in group_cells}) == 1
        offset += len(group)
    assert legend["height"] == max(cell["y1"] for cell in wide_cells) + 4
    assert max(cell["y1"] for cell in narrow_cells) - legend["height"] >= 200


def test_wide_legend_caps_short_cell_width_by_text(vega_lite_schema):
    groups = (["原生基线"], ["LCLM 4×", "LCLM 8×", "LCLM 16×"], ["SDCC 4×"], ["ICAE 4×"])
    colors = {label: "#4477AA" for group in groups for label in group}
    for panel_width in (540, 900):
        spec = interactive_linked_line_grid_spec(
            x=X, y=Y, colors=colors, legend_groups=groups, panel_width=panel_width,
        )
        jsonschema.validate(spec, vega_lite_schema)
        legend = spec["vconcat"][0]
        cells = [row["_legend_tiers"][4] for row in legend["data"]["values"]]
        w = cells[0]["x1"] - cells[0]["x0"]
        for cell in cells:
            width = cell["x1"] - cell["x0"]
            assert width == pytest.approx(w)
            cell_px = width * legend["width"]
            assert cell_px < 160
            assert cell_px - 52 >= _visual_text_px("LCLM 16×")

    titles = ["原生基线", "LCLM 4×"]
    groups = [[f"{title} · {label}" for label in ("题内均值", "末位")] for title in titles]
    colors = {key: "#4477AA" for group in groups for key in group}
    spec = interactive_linked_line_grid_spec(
        x=X, y=Y, colors=colors, panel_width=540, legend_groups=groups, legend_group_titles=titles,
        legend_display_labels={key: key.rsplit(" · ", 1)[1] for key in colors},
    )
    jsonschema.validate(spec, vega_lite_schema)
    legend = spec["vconcat"][0]
    cells = [row["_legend_tiers"][4] for row in legend["data"]["values"]]
    headers = legend["layer"][-4]["data"]["values"]
    assert [cell["x0"] for cell in cells[::2]] == [head["_legend_tiers"][4]["x1"] for head in headers]
    w = cells[0]["x1"] - cells[0]["x0"]
    assert [cell["x1"] - cell["x0"] for cell in cells] == pytest.approx([w] * len(cells))
    assert 0 < w * legend["width"] < 150

    spec = interactive_line_chart_spec(x=X, y=Y, colors={"原生基线": "#111111", "LCLM 4×": "#222222"})
    jsonschema.validate(spec, vega_lite_schema)
    cells = [row["_legend_tiers"][4] for row in spec["layer"][1]["data"]["values"]]
    w = _assert_legend_columns(cells, 2)
    assert w < 0.2


def test_interactive_bar_chart_grouping_and_legend(vega_lite_schema):
    x = {**X, "type": "ordinal", "sort": ["all", "8"]}
    series_field = 'series "name"'
    colors = {"B": "#4477AA", "A": "#228833"}
    tooltip = [{"field": series_field, "type": "nominal"}]
    spec = interactive_bar_chart_spec(
        x=x,
        y=Y,
        colors=colors,
        series_field=series_field,
        tooltip=tooltip,
        y_references=(0, 0.5),
        dim_opacity=0.2,
    )
    jsonschema.validate(spec, vega_lite_schema)

    line_spec = interactive_line_chart_spec(
        x=x, y=Y, colors=colors, series_field=series_field, dim_opacity=0.2
    )
    assert spec["height"] == 260
    assert "description" not in spec
    for key in ("autosize", "resolve"):
        assert spec[key] == line_spec[key]
    assert spec["config"] == {**line_spec["config"], **GROUPED_BAR_CONFIG}

    plot, legend = spec["layer"]
    line_plot, line_legend = line_spec["layer"]
    background, swatch, label, icon, main, pin = legend["layer"]
    assert [row[series_field] for row in legend["data"]["values"]] == list(colors)
    assert background == line_legend["layer"][0]
    assert swatch["mark"] == {
        "type": "point",
        "shape": "square",
        "xOffset": 14,
        "filled": True,
        "size": 70,
        "tooltip": None,
    }
    assert swatch["encoding"] == line_legend["layer"][2]["encoding"]
    assert label == line_legend["layer"][3]
    assert label["mark"]["xOffset"] == 30
    assert [icon, main, pin] == line_legend["layer"][-3:]
    assert plot["transform"] == line_plot["transform"]

    zero, half, bar, cap, zero_label = plot["layer"]
    for rule, value in ((zero, 0), (half, 0.5)):
        assert rule["mark"]["type"] == "rule"
        assert rule["encoding"] == {"y": {"datum": value, "type": "quantitative"}}
    assert bar["mark"] == {"type": "bar"}
    assert bar["transform"] == [{"filter": {"not": {"param": "legend_hidden", "empty": False}}}]
    encoding = bar["encoding"]
    assert encoding["x"] == grouped_bar_x_encoding(x)
    axis = encoding["x"]["axis"]
    assert axis["bandPosition"] == -0.125
    assert axis["tickExtra"] is False
    assert axis["grid"] is True
    assert axis["gridDash"] == [4, 4]
    assert axis["gridOpacity"] == {
        "condition": {"test": "datum.index === 0", "value": 0},
        "value": 1,
    }
    assert encoding["y"] == Y
    assert encoding["xOffset"] == grouped_bar_x_offset_encoding(
        {"field": series_field, "type": "nominal", "sort": list(colors)}
    )
    assert encoding["color"] == {
        "field": series_field,
        "type": "nominal",
        "scale": {"domain": list(colors), "range": list(colors.values())},
        "legend": None,
    }
    assert encoding["opacity"] == line_plot["layer"][-2]["encoding"]["opacity"]
    assert encoding["opacity"]["value"] == 0.2
    assert encoding["tooltip"] == tooltip
    assert cap["mark"] == {"type": "bar", "yOffset": -3, "y2Offset": 0}
    assert cap["encoding"]["y2"] == {"datum": 0}
    assert zero_label["mark"]["type"] == "text"
    assert zero_label["mark"]["text"] == "0"
    for layer in (cap, zero_label):
        assert layer["transform"] == [*bar["transform"], {"filter": 'datum["score"] === 0'}]
        assert layer["encoding"]["x"] == x
        for channel in ("xOffset", "y", "color", "opacity", "tooltip"):
            assert layer["encoding"][channel] == encoding[channel]
        assert layer["encoding"]["color"]["legend"] is None
        assert "legend_hover" in layer["encoding"]["opacity"]["condition"]["test"]


def test_interactive_bar_chart_preserves_description_and_supports_constant_y(vega_lite_schema):
    description = "分组柱状图"
    spec = interactive_bar_chart_spec(
        x={**X, "type": "nominal"},
        y={"datum": 1},
        colors={"A": "#228833"},
        description=description,
    )
    jsonschema.validate(spec, vega_lite_schema)
    assert spec["description"] == description
    assert [layer["mark"] for layer in spec["layer"][0]["layer"]] == [{"type": "bar"}]


@pytest.mark.parametrize("axis_type", ["nominal", "ordinal"])
def test_grouped_bar_x_encoding_preserves_overrides(axis_type, vega_lite_schema):
    x = {
        "field": "metric",
        "type": axis_type,
        "sort": ["first", "second"],
        "axis": {"title": None, "labelAngle": 0, "gridColor": "#888888"},
        "scale": {"paddingInner": 0.3},
    }
    original = deepcopy(x)
    encoding = grouped_bar_x_encoding(x)
    jsonschema.validate(
        {"data": {"values": []}, "mark": "bar", "encoding": {"x": encoding, "y": Y}},
        vega_lite_schema,
    )
    assert x == original
    assert encoding["field"] == x["field"]
    assert encoding["type"] == axis_type
    assert encoding["sort"] == x["sort"]
    assert encoding["scale"] == {"paddingInner": 0.3, "paddingOuter": 0.1}
    assert encoding["axis"] == {
        "grid": True,
        "bandPosition": pytest.approx(-3 / 14),
        "tickExtra": False,
        "ticks": False,
        "gridDash": [4, 4],
        "gridColor": "#888888",
        "gridOpacity": {
            "condition": {"test": "datum.index === 0", "value": 0},
            "value": 1,
        },
        "title": None,
        "labelAngle": 0,
    }


def test_grouped_bar_x_encoding_leaves_quantitative_axis_intact(vega_lite_schema):
    x = {**X, "axis": {"grid": False}}
    encoding = grouped_bar_x_encoding(x)
    jsonschema.validate(
        {"data": {"values": []}, "mark": "bar", "encoding": {"x": encoding, "y": Y}},
        vega_lite_schema,
    )
    assert encoding == x
    assert encoding is not x


def test_grouped_bar_x_offset_encoding_preserves_overrides(vega_lite_schema):
    x_offset = {
        "field": "series", "type": "nominal", "sort": ["B", "A"],
        "scale": {"paddingInner": 0.25},
    }
    original = deepcopy(x_offset)
    encoding = grouped_bar_x_offset_encoding(x_offset)
    assert x_offset == original
    assert encoding == {**original, "scale": {"paddingInner": 0.25, "paddingOuter": 0.075}}
    jsonschema.validate(
        {
            "data": {"values": []},
            "mark": "bar",
            "encoding": {"x": {"field": "metric", "type": "nominal"}, "xOffset": encoding, "y": Y},
            "config": GROUPED_BAR_CONFIG,
        },
        vega_lite_schema,
    )


@pytest.mark.parametrize("show_label", [True, False])
def test_zero_bar_indicator_layers(show_label, vega_lite_schema):
    x = {"field": "metric", "type": "nominal", "sort": ["first"], "axis": {"title": None}}
    x_offset = {"field": "series", "type": "nominal"}
    y_field = '值 "raw"'
    color = {**x_offset, "scale": {"domain": ["A"], "range": ["#228833"]}, "legend": {"title": None}}
    options = (
        {"opacity": {"value": 0.3}, "tooltip": [{"field": y_field, "type": "quantitative"}]}
        if show_label else {}
    )
    extra = [{"filter": "datum.visible"}] if show_label else []
    layers = zero_bar_indicator_layers(
        x, x_offset, y_field, color, show_label=show_label, extra_transforms=extra, **options
    )
    jsonschema.validate({"layer": layers}, vega_lite_schema)
    assert len(layers) == 1 + show_label
    assert x["axis"] == {"title": None}
    assert color["legend"] == {"title": None}
    expected_encoding = {
        "x": {"field": "metric", "type": "nominal", "sort": ["first"]},
        "xOffset": grouped_bar_x_offset_encoding(x_offset),
        "y": {"field": y_field, "type": "quantitative"},
        "color": {**color, "legend": None},
        **options,
    }
    assert layers[0]["mark"] == {"type": "bar", "yOffset": -3, "y2Offset": 0}
    assert layers[0]["encoding"] == {**expected_encoding, "y2": {"datum": 0}}
    if show_label:
        assert layers[1]["mark"] == {
            "type": "text", "text": "0", "dy": -5, "fontSize": 9,
            "baseline": "bottom", "align": "center",
        }
        assert layers[1]["encoding"] == expected_encoding
    for layer in layers:
        assert layer["transform"] == [*extra, {"filter": 'datum["值 \\"raw\\""] === 0'}]


@pytest.mark.parametrize(
    "label, limit, expected",
    [
        ("short", 26.0, ["short"]),
        ("abc-def_ghi/jkl·mno", 27.0, ["abc-", "def_", "ghi/", "jkl·", "mno"]),
        ("abcdefghi", 26.0, ["abcde", "fghi"]),
        ("证据切片剥离", 23.0, ["证据", "切片", "剥离"]),
    ],
)
def test_wrap_label_prefers_boundaries_and_splits_unbroken_segments(label, limit, expected):
    assert _wrap_label(label, max_px=limit) == expected


def test_wrap_label_avoids_empty_continuation_lines():
    lines = _wrap_label("alpha   beta     gamma", max_px=30.5)
    assert [line.rstrip() for line in lines] == ["alpha", "beta", "gamma"]
    assert all(_est_text_px(line) <= 30.5 for line in lines)
    assert _est_text_px("a·中") == pytest.approx(20.9)


@pytest.mark.parametrize("count", [9, 10])
def test_partial_last_legend_row_keeps_column_width(count):
    _, rows = _legend_layout([f"R{i}" for i in range(count)], max_cols=4, series_field="run")
    for tier in range(len(rows[0]["_legend_tiers"])):
        cells = [row["_legend_tiers"][tier] for row in rows]
        assert [cell["y0"] for cell in cells] == [-80] * 4 + [-56] * 4 + [-32] * (count - 8)
        _assert_legend_columns(cells, 4)


def test_partial_last_legend_row_expands_for_long_label():
    long_label = "一段很长的中文标签" * 5
    _, rows = _legend_layout(["A", "B", "C", "D", long_label], max_cols=4, series_field="run")
    for tier in range(len(rows[0]["_legend_tiers"])):
        cells = [row["_legend_tiers"][tier] for row in rows]
        w = _assert_legend_columns(cells[:4], 4)
        assert cells[4]["x0"] == 0
        assert w < cells[4]["x1"] <= 1.0
        if len(cells[4]["lines"]) > 1:
            assert cells[4]["x1"] == 1.0
    assert len(rows[-1]["_legend_tiers"][0]["lines"]) > 1
    assert rows[-1]["_legend_tiers"][-1]["lines"] == [long_label]


@pytest.mark.parametrize("chart_spec", [interactive_line_chart_spec, interactive_bar_chart_spec])
def test_interactive_chart_reflows_overview_labels_by_width(chart_spec, vega_lite_schema):
    checkpoint = (
        "ctxcomp-semi-dynamic-mean_pooling-doclen=1200to64-ratios=0.5_0.03125-"
        "enc=Qwen3-4B-Instruct-2507-lora-dec=Qwen3-4B-Instruct-2507-lora"
    )
    colors = {
        "ICAE · mistral_7b_ft_icae (cr4) · full": "#228833",
        "ICAE · mistral_7b_ft_icae (cr4) · text": "#66AA55",
        "ICAE · qwen3-4b-instruct-2507_finetune-e2_mem128-cr4 (cr4) · full": "#4477AA",
        "ICAE · qwen3-4b-instruct-2507_finetune-e2_mem128-cr4 (cr4) · text": "#77AADD",
        f"SDCC · {checkpoint} (dynamic) · full": "#CC6677",
        f"SDCC · {checkpoint} (dynamic) · text": "#EE99AA",
    }
    spec = chart_spec(x={**X, "type": "ordinal"}, y=Y, colors=colors)
    jsonschema.validate(spec, vega_lite_schema)

    _, legend = spec["layer"]
    rows = legend["data"]["values"]
    assert [row["序列"] for row in rows] == list(colors)
    narrow = [row["_legend_tiers"][0] for row in rows]
    medium = [row["_legend_tiers"][3] for row in rows]
    wide = [row["_legend_tiers"][4] for row in rows]
    assert narrow[-1]["y1"] == medium[-1]["y1"] == wide[-1]["y1"] == -10
    for row, cell, mid_cell in zip(rows[4:], narrow[4:], medium[4:], strict=True):
        lines = cell["lines"]
        assert len(lines) > 1
        assert all(0 < _est_text_px(line) <= 330 - 52 for line in lines)
        assert " ".join("".join(lines).split()) == " ".join(row["序列"].split())
        assert cell["y1"] - cell["y0"] == len(lines) * 14 + 8
        prefix, suffix = row["序列"].rsplit(" ", 1)
        assert mid_cell["lines"] == [prefix + " ", suffix]
        assert all(0 < _est_text_px(line) <= 808 - 52 for line in mid_cell["lines"])
        assert (mid_cell["x0"], mid_cell["x1"]) == (0, 1)
    assert [cell["lines"] for cell in wide] == [[label] for label in colors]
    assert all(
        cell["y1"] + 2 == next_cell["y0"]
        for cell, next_cell in zip(narrow[:-1], narrow[1:], strict=True)
    )
    assert [(cell["x0"], cell["x1"]) for cell in medium] == [
        (0, 0.5), (0.5, 1), (0, 0.5), (0.5, 1), (0, 1), (0, 1),
    ]
    w = _assert_legend_columns(wide[:4], 2)
    single_width = _assert_legend_columns(wide[4:], 1)
    assert single_width > w
    assert (medium[0]["y0"], wide[0]["y0"]) == (-132, -104)
    assert medium[0]["y0"] - narrow[0]["y0"] >= 100
    y_scale = legend["layer"][-1]["encoding"]["y"]["scale"]
    assert y_scale["domain"] == y_scale["range"] == [narrow[0]["y0"], 0]


def test_interactive_line_chart_balances_stage_one_rows(vega_lite_schema):
    colors = {
        "加权模长 · full": "#228833",
        "加权模长 · text": "#4477AA",
        "无权模长 · full": "#CC6677",
        "无权模长 · text": "#AA3377",
    }
    spec = interactive_line_chart_spec(x=X, y=Y, colors=colors)
    jsonschema.validate(spec, vega_lite_schema)
    rows = spec["layer"][1]["data"]["values"]
    narrow = [row["_legend_tiers"][0] for row in rows]
    _assert_legend_columns(narrow, 2)
    assert [cell["y0"] for cell in narrow] == [-56, -56, -32, -32]
    for tier in (3, 4):
        wide = [row["_legend_tiers"][tier] for row in rows]
        w = _assert_legend_columns(wide, 4)
        if tier == 4:
            assert w < 0.25
        assert all(cell["y0"] == -32 for cell in wide)


def test_interactive_line_chart_packs_three_medium_labels_in_a_wide_row(vega_lite_schema):
    colors = {
        "ICAE · Mistral-7B-Instruct-v0.2 (cr4)": "#228833",
        "ICAE · Qwen3-4B-Instruct-2507 (cr8)": "#4477AA",
        "ICAE · Qwen3-8B-Instruct-2507 (cr8)": "#CC6677",
    }
    spec = interactive_line_chart_spec(x=X, y=Y, colors=colors)
    jsonschema.validate(spec, vega_lite_schema)
    rows = spec["layer"][1]["data"]["values"]
    for tier in (3, 4):
        wide = [row["_legend_tiers"][tier] for row in rows]
        w = _assert_legend_columns(wide, 3)
        if tier == 3:
            assert w == pytest.approx(1 / 3)
        else:
            assert w < 1 / 3
        assert [cell["lines"] for cell in wide] == [[label] for label in colors]
        assert all(cell["y0"] == -32 for cell in wide)


@pytest.mark.parametrize("chart_spec", [interactive_line_chart_spec, interactive_bar_chart_spec])
def test_interactive_chart_legend_groups_share_column_width(chart_spec, vega_lite_schema):
    short_labels = [f"d0-80-20 · condition{i}" for i in range(10)]
    long_labels = [f"dall-80-20 · condition_name{i}" for i in range(9)]
    colors = dict.fromkeys([*short_labels, *long_labels], "#228833")
    spec = chart_spec(
        x={**X, "type": "ordinal"},
        y=Y,
        colors=colors,
        legend_groups=(short_labels, (), long_labels),
    )
    jsonschema.validate(spec, vega_lite_schema)

    rows = spec["layer"][1]["data"]["values"]
    assert [row["序列"] for row in rows] == list(colors)
    tiers = zip(*(row["_legend_tiers"] for row in rows), strict=True)
    for cols, cells in zip((1, 2, 3, 4, 4), tiers, strict=True):
        first = cells[: len(short_labels)]
        second = cells[len(short_labels) :]
        assert min(cell["y0"] for cell in second) - max(cell["y1"] for cell in first) == GROUP_GAP
        assert max(cell["y1"] for cell in cells) == -10
        w = cells[0]["x1"] - cells[0]["x0"]
        assert 0 < w <= 1 / cols
        assert [cell["x1"] - cell["x0"] for cell in cells] == pytest.approx([w] * len(cells))
        for group in (first, second):
            for i, cell in enumerate(group):
                assert cell["x0"] == pytest.approx((i % cols) * w)
            for start in range(0, len(group), cols):
                row = group[start : start + cols]
                assert all(cell["y0"] == row[0]["y0"] for cell in row)
                if start:
                    assert row[0]["y0"] - group[start - 1]["y1"] == ROW_GAP


@pytest.mark.parametrize(
    "chart_spec",
    [interactive_line_chart_spec, interactive_bar_chart_spec, interactive_linked_line_grid_spec],
)
def test_legend_group_titles_and_short_labels(chart_spec, vega_lite_schema):
    titles = ["ICAE 4× · checkpoint-001", "LCLM 8×"]
    labels = ["D=0", "D=1", "D=2", "D=3"]
    groups = [[f"{title} · sample · {label}" for label in labels] for title in titles]
    colors = {key: "#4477AA" for group in groups for key in group}
    spec = chart_spec(
        x=X, y=Y, colors=colors, series_field="run",
        legend_groups=[groups[0], [], groups[1]],
        legend_group_titles=[titles[0], "empty", titles[1]],
        legend_display_labels={key: key.rsplit(" · ", 1)[1] for key in colors},
    )
    jsonschema.validate(spec, vega_lite_schema)
    legend = spec["vconcat"][0] if "vconcat" in spec else spec["layer"][1]
    rows = legend["data"]["values"]
    assert [row["run"] for row in rows] == list(colors)
    assert legend["layer"][-5]["encoding"]["text"]["field"] == "_legend_lines"
    header = legend["layer"][-4]
    assert header["mark"]["type"] == "text" and header["mark"]["fontWeight"] == "bold"
    assert "params" not in header and header["mark"]["tooltip"] is None
    assert header["encoding"]["text"]["field"] == "_header_lines"
    headers = header["data"]["values"]
    # 窄档可容纳三列，四项组应平分成两行。
    for tier, cols in ((0, 2), (-1, 4)):
        cells = [row["_legend_tiers"][tier] for row in rows]
        heads = [row["_legend_tiers"][tier] for row in headers]
        assert [cell["lines"] for cell in cells] == [[label] for label in labels * 2]
        assert ["".join(head["lines"]) for head in heads] == titles
        assert [head["y0"] for head in heads] == [cell["y0"] for cell in cells[::4]]
        if tier == 0:
            assert len(heads[0]["lines"]) == 2
            assert heads[0]["y1"] - heads[0]["y0"] == 2 * 14 + 8
            assert heads[0]["y1"] == cells[0]["y1"] < cells[2]["y0"]
        assert all(cell["x0"] > 0 for cell in cells)
        assert len({cell["x0"] for cell in cells}) == cols
        assert len({cell["y0"] for cell in cells}) == len(cells) // cols
        assert [cell["x0"] for cell in cells[:4]] == [cell["x0"] for cell in cells[4:]]


@pytest.mark.parametrize("groups", [None, (("A",), ())])
def test_legend_group_titles_require_matching_groups(groups):
    with pytest.raises(ValueError, match="^legend_group_titles must match legend_groups$"):
        interactive_line_chart_spec(
            x=X, y=Y, colors={"A": "#228833"}, legend_groups=groups, legend_group_titles=["run"],
        )


@pytest.mark.parametrize("chart_spec", [interactive_line_chart_spec, interactive_bar_chart_spec])
@pytest.mark.parametrize("legend_groups", [(("A",),), (("B",), ("A",))], ids=["missing", "reordered"])
def test_interactive_chart_rejects_invalid_legend_groups(chart_spec, legend_groups):
    with pytest.raises(ValueError, match="^legend_groups must partition colors in order$"):
        chart_spec(x=X, y=Y, colors={"A": "#228833", "B": "#4477AA"}, legend_groups=legend_groups)


@pytest.mark.parametrize("chart_spec", [interactive_line_chart_spec, interactive_bar_chart_spec])
def test_interactive_chart_requires_colors(chart_spec):
    with pytest.raises(ValueError, match="^colors must be non-empty$"):
        chart_spec(x=X, y=Y, colors={})


def test_dashboard_section_renders_bordered_container():
    assert callable(dashboard_section)
    app = AppTest.from_string(
        "import streamlit as st\n"
        "from latent_working_memory.dashboard_charts import dashboard_section\n"
        "with dashboard_section('板块标题', caption='板块说明'):\n"
        "    st.write('内容')\n"
    ).run()
    assert not app.exception
    containers = [
        element for element in app
        if element.type == "flex_container" and element.proto.flex_container.border is True
    ]
    assert len(containers) == 1
    assert [h.value for h in app.subheader] == ["板块标题"]
    assert [c.value for c in app.caption] == ["板块说明"]
