"""验证共享图表的 Vega-Lite 规范、数据标识与交互图例。"""

import json
from importlib.resources import files

import jsonschema
import pytest

from latent_working_memory.dashboard_charts import (
    _display_width,
    _wrap_label,
    interactive_line_chart_spec,
    stamp_vega_spec,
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


@pytest.mark.parametrize(
    "labels, ncols, legend_height",
    [
        (("A",), 1, 22),
        (("A", "B"), 2, 22),
        (("A", "B", "C", "D"), 2, 46),
        (("ckpt-1000 · 证据切片剥离", "ckpt-2000 · 证据切片剥离"), 1, 46),
    ],
)
def test_interactive_line_chart_legend_layout(vega_lite_schema, labels, ncols, legend_height):
    palette = ("#228833", "#4477AA", "#CC6677", "#AA3377")
    colors = dict(zip(labels, palette[: len(labels)], strict=True))
    spec = interactive_line_chart_spec(x=X, y=Y, colors=colors)
    jsonschema.validate(spec, vega_lite_schema)

    assert "vconcat" not in spec
    assert spec["autosize"] == {"type": "fit-x", "contains": "padding"}
    plot, legend = spec["layer"]
    assert all("width" not in view for view in (spec, plot, legend))
    assert spec["height"] == 245
    assert spec["resolve"]["scale"] == {"x": "independent", "y": "independent", "color": "shared"}
    rows = legend["data"]["values"]
    assert [row["序列"] for row in rows] == list(labels)
    assert [row["_legend_col"] for row in rows] == [i % ncols for i in range(len(labels))]
    assert [row["_legend_y0"] for row in rows] == [i // ncols * 24 for i in range(len(labels))]
    hitbox = legend["layer"][-1]["encoding"]
    assert hitbox["x"]["scale"]["domain"] == [0, ncols]
    assert hitbox["y"]["scale"] == {
        "domain": [0, legend_height],
        "range": [-(legend_height + 10), -10],
        "nice": False,
    }
    text = legend["layer"][3]
    assert text["mark"]["baseline"] == "top"
    assert text["mark"]["limit"] == {"expr": f"max(width / {ncols} - 34, 40)"}
    assert text["encoding"]["text"]["field"] == "_legend_lines"
    assert "strokeDash" not in legend["layer"][1]["encoding"]
    assert "strokeDash" not in plot["layer"][-1]["encoding"]
    assert "strokeDash" not in spec["resolve"]["scale"]


def test_interactive_line_chart_selection_and_references(vega_lite_schema):
    series_field = 'series "name"'
    colors = {"A": "#228833", "B": "#4477AA"}
    tooltip = [{"field": series_field, "type": "nominal"}]
    spec = interactive_line_chart_spec(
        x=X,
        y=Y,
        colors=colors,
        series_field=series_field,
        dashes={"B": (3, 2), "A": (1, 0)},
        tooltip=tooltip,
        x_references=(2,),
        y_references=(0,),
    )
    jsonschema.validate(spec, vega_lite_schema)

    plot, legend = spec["layer"]
    assert [row[series_field] for row in legend["data"]["values"]] == list(colors)
    assert [layer["mark"]["type"] for layer in legend["layer"]] == [
        "rect",
        "rule",
        "point",
        "text",
        "rect",
    ]
    hitbox = legend["layer"][-1]
    assert hitbox["mark"]["fill"] == "transparent"
    hover, hidden = hitbox["params"]
    assert hover == {
        "name": "legend_hover",
        "select": {
            "type": "point",
            "fields": [series_field],
            "on": "pointerover",
            "clear": "pointerout",
            "toggle": False,
        },
    }
    assert hover["select"]["toggle"] is False
    assert hidden == {
        "name": "legend_hidden",
        "select": {
            "type": "point",
            "fields": [series_field],
            "on": "click",
            "clear": False,
            "toggle": "true",
        },
    }
    assert type(hidden["select"]["toggle"]) is str
    assert hidden["select"]["clear"] is False

    y_rule, x_rule, line = plot["layer"]
    assert y_rule["encoding"] == {"y": {"datum": 0, "type": "quantitative"}}
    assert x_rule["encoding"] == {"x": {"datum": 2, "type": "quantitative"}}
    assert line["transform"] == [{"filter": {"not": {"param": "legend_hidden", "empty": False}}}]
    encoding = line["encoding"]
    assert encoding["color"]["legend"] is None
    assert encoding["tooltip"] == tooltip
    assert encoding["strokeDash"] == legend["layer"][1]["encoding"]["strokeDash"]
    assert encoding["strokeDash"]["scale"] == {"domain": list(colors), "range": [[1, 0], [3, 2]]}
    assert spec["resolve"]["scale"]["strokeDash"] == "shared"

    expr = encoding["opacity"]["condition"]["test"]
    field = json.dumps(series_field)
    assert "!isDefined(legend_hover)" in expr
    assert f"!isDefined(legend_hover[{field}])" in expr
    assert f"length(legend_hover[{field}]) == 0" in expr
    assert f"indexof(legend_hidden[{field}], legend_hover[{field}][0]) >= 0" in expr
    assert f"indexof(legend_hover[{field}], datum[{field}]) >= 0" in expr


def test_interactive_line_chart_preserves_ordinal_and_log_axes(vega_lite_schema):
    x = {**X, "type": "ordinal", "sort": ["all", "8"]}
    y = {**Y, "scale": {"type": "log"}}
    spec = interactive_line_chart_spec(x=x, y=y, colors={"A": "#228833"})
    jsonschema.validate(spec, vega_lite_schema)
    encoding = spec["layer"][0]["layer"][-1]["encoding"]
    assert encoding["x"] == x and encoding["y"] == y


@pytest.mark.parametrize(
    "label, limit, expected",
    [
        ("short", 5.0, ["short"]),
        ("abc-def_ghi/jkl·mno", 5.0, ["abc-", "def_", "ghi/", "jkl·", "mno"]),
        ("abcdefghi", 5.0, ["abcde", "fghi"]),
        ("证据切片剥离", 5.0, ["证据", "切片", "剥离"]),
    ],
)
def test_wrap_label_prefers_boundaries_and_splits_unbroken_segments(label, limit, expected):
    assert _wrap_label(label, max_width=limit) == expected


def test_wrap_label_avoids_empty_continuation_lines():
    lines = _wrap_label("alpha   beta     gamma", max_width=6.0)
    assert [line.rstrip() for line in lines] == ["alpha", "beta", "gamma"]
    assert all(_display_width(line) <= 6.0 for line in lines)


def test_interactive_line_chart_wraps_long_labels_without_overlapping_rows(vega_lite_schema):
    label = (
        "SDCC · ctxcomp-semi-dynamic-mean_pooling-doclen=1200to64-ratios=0.5_0.03125-"
        "enc=Qwen3-4B-Instruct-2507-lora-dec=Qwen3-4B-Instruct-2507-lora (dynamic)"
    )
    spec = interactive_line_chart_spec(x=X, y=Y, colors={label: "#228833", "ICAE": "#4477AA"})
    jsonschema.validate(spec, vega_lite_schema)

    _, legend = spec["layer"]
    wrapped, short = legend["data"]["values"]
    lines = wrapped["_legend_lines"]
    assert wrapped["序列"] == label
    assert len(lines) > 1
    assert all(0 < _display_width(line) <= 50 for line in lines)
    assert "".join(lines) == label
    assert short["_legend_lines"] == ["ICAE"]

    assert wrapped["_legend_y0"] < wrapped["_legend_ys"] < wrapped["_legend_y1"]
    assert wrapped["_legend_y1"] < short["_legend_y0"] < short["_legend_y1"]
    assert wrapped["_legend_y1"] - wrapped["_legend_y0"] == len(lines) * 14 + 8
    assert short["_legend_y0"] - wrapped["_legend_y1"] == 2
    y_scale = legend["layer"][-1]["encoding"]["y"]["scale"]
    assert y_scale["range"][0] == -(short["_legend_y1"] + 10) < -56


def test_interactive_line_chart_requires_colors():
    with pytest.raises(ValueError, match="^colors must be non-empty$"):
        interactive_line_chart_spec(x=X, y=Y, colors={})
