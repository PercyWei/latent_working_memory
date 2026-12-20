"""LongMemEval 下游动力学演化看板，仅读取离线合并的 dashboard_data.json。"""

import argparse
import json
from operator import itemgetter
from pathlib import Path
from shlex import quote

import streamlit as st

from latent_working_memory.dashboard_charts import (
    _interactive_legend_group,
    _linked_pinned_test,
    _series_opacity_expr,
    _visible_hover_test,
    _visible_pin_transforms,
    dashboard_section,
    interactive_line_chart_spec,
    reference_rule_layer,
    render_vega_chart,
)
from latent_working_memory.dashboard_sidebar import (
    sidebar_grouped_selector,
    sidebar_overview_card,
    sidebar_view_card,
)
from latent_working_memory.v3_3.exploration.tmp.downstream_dynamics import (
    DEFAULT_DASHBOARD_DATA_PATH,
    DEFAULT_EXTRACT_PATH,
    DEFAULT_FIGURES_DIR,
)
from latent_working_memory.v3_3.exploration.tmp.downstream_dynamics.figures import (
    render_figure_bundle,
    save_figures,
)
from latent_working_memory.v3_3.exploration.tmp.downstream_dynamics.spec import (
    COHORTS,
    DEEP_LAYERS,
    DEEP_VIEW_KEYS,
    OUTCOME_COLORS,
    OUTCOME_LABELS,
    OUTCOME_ORDER,
)


VIEWS = (
    "三阶段关键特征分布（L1 → L7 → 深层 ΔQ）",
    "跨层证据检索演进（中位数与分位带）",
    "深层检索分布与作答结局（L22–L29 / L24）",
    "静态展示图预览（论文 / 报告用图）",
)
METRICS = {"E": "e", "E/H": "eh"}
METRIC_NOTE = (
    "E 为证据区注意力质量，H 为证据区与干扰区的质量之和。"
    "E/H 仅在 H > 0 时定义，跨层取逐题有效层的均值。"
)
DISTRIBUTION_NOTE = (
    "列顶胶囊为整体中位数 (p50)，白菱形为均值，灰箱 p25–p75，竖须 p10–p90。"
    "悬停列顶胶囊或列内空白看整体统计，悬停或钉住单个图例结局查看该结局题数、中位数与全距。"
)
BOX_TOOLTIP = [
    {"field": "设置", "type": "nominal"}, {"field": "题数", "type": "quantitative"},
    {"field": "中位数", "title": "中位数 (p50)", "type": "nominal"},
    {"field": "均值", "type": "nominal"},
    {"field": "IQR", "title": "IQR (p25–p75)", "type": "nominal"},
    {"field": "分位", "title": "p10–p90", "type": "nominal"},
    {"field": "全距", "title": "全距 (min–max)", "type": "nominal"},
]
NO_POINTS = "当前筛选下暂无有效数据点。"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--input-path", type=Path, default=DEFAULT_DASHBOARD_DATA_PATH)
    return parser.parse_args(argv)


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
        "latent_working_memory.v3_3.exploration.tmp.downstream_dynamics.prepare"
    )
    with dashboard_section("准备看板数据"):
        st.info(
            f"未找到 `{path}`。请在项目根目录依次完成服务端 extract 和本地 merge。"
        )
        st.markdown("1. 在保存 exp7 探针记录的服务器上提取逐题指标。")
        st.code(f"{command} extract", language="bash")
        st.markdown(
            f"2. 将 `{DEFAULT_EXTRACT_PATH}` 复制到本地仓库的同一相对路径。"
            "在本地合并作答记录，完成后点击侧边栏的「刷新数据」。"
        )
        st.code(f"{command} merge --output-path {quote(str(path))}", language="bash")


def _sidebar_settings(settings):
    ordered = sorted(settings, key=itemgetter("sidebar_order"))
    selected = sidebar_grouped_selector(
        ordered,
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
        footer_fn=lambda chosen: f"当前选中 · {len(chosen)} / {len(ordered)} 个设置",
    )
    return {s["key"]: s for s in sorted(selected, key=itemgetter("spectrum_order"))}


def _summary_row(stats, metric):
    def fmt(value):
        if metric == "l1_cos":
            return f"{value:.3f}"
        if metric == "l7_norm":
            return f"{value:.2f}×"
        if metric == "deep_dq":
            return f"{value:+.1%}"
        return f"{value:.2%}" if value < 0.01 else f"{value:.1%}"

    return {
        **stats, "题数": stats["n"], "中位数": fmt(stats["p50"]), "均值": fmt(stats["mean"]),
        "分位": f"[{fmt(stats['p10'])}, {fmt(stats['p90'])}]",
        "全距": f"[{fmt(stats['min'])}, {fmt(stats['max'])}]",
        "IQR": f"[{fmt(stats['p25'])}, {fmt(stats['p75'])}]",
    }


def _distribution_rows(group, positions, settings, metric, view, log):
    boxes, outcome_rows = [], []
    for key, i in positions.items():
        stats = (
            group["stage_summaries"][key][metric] if view is None
            else group["deep_box_summaries"][view][metric][key]
        )
        if not stats["n"] or (log and stats["max"] <= 0):
            continue
        column = {
            "x_pos": i, "设置": settings[key]["label"], "col_left": i - 0.46, "col_right": i + 0.46,
        }
        box = _summary_row(stats, metric)
        boxes.append({
            **column, "left": i - 0.30, "right": i + 0.30, **box,
            "短标注": f"中位 {box['中位数']}",
        })
        for idx, outcome in enumerate(OUTCOME_ORDER):
            summary = group["outcome_summaries"][key][outcome]
            values = summary["stages"][metric] if view is None else summary["deep"][view][metric]
            if not values["n"] or (log and values["max"] <= 0):
                continue
            row = _summary_row(values, metric)
            outcome_rows.append({
                **column, "left": i - 0.16, "right": i + 0.16, **row,
                "结局": OUTCOME_LABELS[outcome], "_outcome_idx": idx, "占比": summary["share"],
                "短标注": f"n={row['题数']} · 中位 {row['中位数']}",
            })
    return boxes, outcome_rows


def _box_layers(labels, boxes, scale, metric):
    x = {
        "field": "x_pos", "type": "quantitative", "title": None,
        "scale": {"domain": [-0.5, len(labels) - 0.5], "nice": False},
        "axis": {
            "values": list(range(len(labels))), "grid": False,
            "labelExpr": f"{json.dumps(labels, ensure_ascii=False)}[datum.value]",
            "labelAngle": -25 if len(labels) > 5 else 0,
        },
    }
    # 数据区从摘要带下方开始，列顶标注始终使用像素坐标。
    y = {
        "field": "值", "type": "quantitative", "title": None,
        "scale": {**scale, "range": [{"expr": "height"}, 36]},
    }
    if metric in ("e", "eh", "deep_dq"):
        y["axis"] = {"format": ".2~%"}
    layers = [{
        "data": {"values": boxes},
        "params": [{
            "name": "col_hover",
            "select": {
                "type": "point", "fields": ["设置"], "on": "pointerover",
                "clear": "pointerout", "toggle": False,
            },
        }],
        "mark": {"type": "rect", "fill": "#64748b"},
        "encoding": {
            "x": {**x, "field": "col_left"}, "x2": {"field": "col_right"},
            "y": {"value": 0}, "y2": {"value": {"expr": "height"}},
            "fillOpacity": {
                "condition": {"param": "col_hover", "empty": False, "value": 0.06},
                "value": 0,
            },
            "tooltip": BOX_TOOLTIP,
        },
    }]
    references = [("x", i - 0.5) for i in range(1, len(labels))]
    if metric in ("l1_cos", "l7_norm", "deep_dq"):
        references.append(("y", 0 if metric == "deep_dq" else 1))
    for axis, value in references:
        divider = reference_rule_layer(axis, value, color="#cbd5df")
        divider["data"] = {"values": [{}]}
        divider["encoding"][axis]["title"] = None
        layers.append(divider)

    span = {"x": {**x, "field": "left"}, "x2": {"field": "right"}}
    diamond = {
        "type": "point", "shape": "diamond", "size": 56, "fill": "#ffffff",
        "stroke": "#1e293b", "strokeWidth": 1.6, "opacity": 1,
    }
    for mark, horizontal, lower, upper in (
        ({"type": "rule", "color": "#85929f"}, {"x": x}, "p10", "p90"),
        ({"type": "rect", "color": "#cbd2da", "opacity": 0.48}, span, "p25", "p75"),
        ({"type": "rule", "color": "#414c59", "strokeWidth": 2.8}, span, "p50", None),
        (diamond, {"x": x}, "mean", None),
    ):
        encoding = {**horizontal, "y": {**y, "field": lower}, "tooltip": BOX_TOOLTIP}
        if upper:
            encoding["y2"] = {"field": upper}
        rows = boxes if scale.get("type") != "log" else [b for b in boxes if b[lower] > 0]
        layers.append({"data": {"values": rows}, "mark": mark, "encoding": encoding})
    return layers, x, y


def _annotation_layers(boxes, outcome_rows, x, y, color):
    main = _visible_hover_test("legend_hover", '"结局"')
    pin = _visible_hover_test("legend_pin_hover", '"结局"')
    single = "(isValid(datum._min_pin) && datum._min_pin === datum._max_pin)"
    active_single_expr = (
        f'{main} ? datum["结局"] === legend_hover["结局"][0] : '
        f'{pin} ? datum["结局"] === legend_pin_hover["结局"][0] : '
        f'{single} && datum._outcome_idx === datum._min_pin'
    )
    capsule = {"type": "rect", "cornerRadius": 4}
    bounds = {
        "x": {**x, "field": "col_left"}, "x2": {"field": "col_right"},
        "y": {"value": 2}, "y2": {"value": 26},
    }
    label = {
        "type": "text", "baseline": "middle", "fontSize": 10, "fontWeight": 600,
        "limit": {"expr": f"width * 0.92 / {len(x['axis']['values'])} - 4"},
    }
    text = {"x": x, "y": {"value": 14}, "text": {"field": "短标注", "type": "nominal"}}
    top = {
        "transform": [
            {"filter": f"!({main} || {pin} || {single})"},
            {"filter": "!isValid(datum._outcome_idx)"},
        ],
        "encoding": {"tooltip": BOX_TOOLTIP},
        "layer": [
            {"mark": {**capsule, "fill": "#f1f5f9"}, "encoding": bounds},
            {"mark": {**label, "color": "#334155"}, "encoding": text},
        ],
    }
    active_transforms = [{"filter": active_single_expr}]
    if y["scale"].get("type") == "log":
        active_transforms.append({"filter": "datum.min > 0"})
    tooltip = [
        {"field": "结局", "type": "nominal"}, {"field": "设置", "type": "nominal"},
        {"field": "题数", "type": "quantitative"},
        {"field": "占比", "type": "quantitative", "format": ".1%"},
        {"field": "中位数", "title": "中位数 (p50)", "type": "nominal"},
        {"field": "均值", "type": "nominal"},
        {"field": "分位", "title": "p10–p90", "type": "nominal"},
        {"field": "全距", "title": "全距 (min–max)", "type": "nominal"},
    ]
    active = {
        "transform": active_transforms,
        "encoding": {"color": color, "tooltip": tooltip},
        "layer": [
            {
                "mark": {"type": "rule", "strokeWidth": 2.2},
                "encoding": {"x": x, "y": {**y, "field": "min"}, "y2": {"field": "max"}},
            },
            {
                "mark": {"type": "rule", "strokeWidth": 3},
                "encoding": {
                    "x": {**x, "field": "left"}, "x2": {"field": "right"},
                    "y": {**y, "field": "p50"},
                },
            },
            {
                "mark": {**capsule, "fillOpacity": 0.14, "strokeWidth": 1},
                "encoding": {**bounds, "stroke": color},
            },
            {"mark": label, "encoding": text},
        ],
    }
    return {
        # 全图共用可见锁定项，整体统计每列仅一行，无需按结局复制再去重。
        "data": {"values": [*boxes, *outcome_rows]},
        "transform": [
            {
                "calculate": f"{_linked_pinned_test('结局')} ? datum._outcome_idx : null",
                "as": "_is_vis_pin",
            },
            {"joinaggregate": [
                {"op": "min", "field": "_is_vis_pin", "as": "_min_pin"},
                {"op": "max", "field": "_is_vis_pin", "as": "_max_pin"},
            ]},
        ],
        "layer": [top, active],
    }


def _distribution(group, settings, metric, title, scale, view=None):
    """箱线固定为离线题群统计，悬停或单项锁定时叠加对应结局的范围。"""
    positions = {key: i for i, key in enumerate(settings)}
    points = []
    log = scale.get("type") == "log"
    for q in group["questions"]:
        key = q["setting_key"]
        if key not in settings:
            continue
        value = q[metric] if view is None else q["deep"].get(view, {}).get(metric)
        if value is None or (log and value <= 0):
            continue
        points.append({
            "x_pos": positions[key] + q["jitter"],
            "题号": q["question_id"], "设置": settings[key]["label"], "值": value,
            "结局": OUTCOME_LABELS[q["outcome"]],
            "参考答案": q["reference_preview"], "模型回答": q["hypothesis_preview"],
        })
    if not points:
        st.info(NO_POINTS)
        return

    labels = [s["short_label"] for s in settings.values()]
    boxes, outcome_rows = _distribution_rows(group, positions, settings, metric, view, log)
    percent = view is not None or metric == "deep_dq"
    layers, x, y = _box_layers(labels, boxes, scale, metric)
    present = {p["结局"] for p in points}
    colors = {
        OUTCOME_LABELS[o]: OUTCOME_COLORS[o] for o in OUTCOME_ORDER if OUTCOME_LABELS[o] in present
    }
    color = {
        "field": "结局", "type": "nominal", "legend": None,
        "scale": {"domain": list(colors), "range": list(colors.values())},
    }
    legend = _interactive_legend_group(list(colors), 6, "结局", {"color": color}, {"size": 60})
    # 让均值菱形位于散点之上，密集区域仍可命中其统计提示。
    layers.insert(-1, {
        "transform": [{"filter": {"not": {"param": "legend_hidden", "empty": False}}}],
        "mark": {"type": "point", "filled": True, "size": 32, "fillOpacity": 0.72},
        "encoding": {
            "x": x, "y": y, "color": color, "opacity": _series_opacity_expr("结局", 0.08),
            "tooltip": [
                {"field": "题号"}, {"field": "设置"}, {"field": "结局"},
                {"field": "值", "title": title, "type": "quantitative",
                 "format": ".4%" if percent else ".5g"},
                {"field": "参考答案"}, {"field": "模型回答"},
            ],
        },
    })
    layers.append(_annotation_layers(boxes, outcome_rows, x, y, color))
    plot_group = {"transform": _visible_pin_transforms("结局"), "layer": layers}
    render_vega_chart(points, {
        "description": f"横轴为按退化谱系排列的设置，纵轴为{title}",
        "height": 340,
        "autosize": {"type": "fit-x", "contains": "padding", "resize": True},
        "resolve": {"scale": {"x": "independent", "y": "independent", "color": "shared"}},
        "layer": [plot_group, legend],
        "config": {"view": {"stroke": None}},
    })


def _stages(group, settings):
    with dashboard_section(
        "三阶段总览",
        caption="各设置使用各自的题池。表中三项指标均为中位数，作答结局按题计数。",
    ):
        rows = []
        for key, setting in settings.items():
            stats = group["stage_summaries"][key]
            rows.append({
                "设置": setting["short_label"], "题数": stats["samples"],
                "L1 余弦": stats["l1_cos"]["p50"], "L7 模长比": stats["l7_norm"]["p50"],
                "深层 ΔQ": stats["deep_dq"]["p50"],
                **{OUTCOME_LABELS[o]: stats["outcome_counts"][o] for o in OUTCOME_ORDER},
            })
        st.dataframe(rows, hide_index=True, width="stretch")
    with dashboard_section("阶段 1 · L1 问题区方向余弦", caption=DISTRIBUTION_NOTE):
        _distribution(group, settings, "l1_cos", "L1 问题区方向余弦", {"zero": False})
    with dashboard_section("阶段 2 · L7 问题区模长比", caption=DISTRIBUTION_NOTE):
        log = st.checkbox("对数纵轴", help="仅显示正值。")
        scale = {"type": "log"} if log else {"zero": True}
        _distribution(group, settings, "l7_norm", "L7 问题区模长比", scale)
    with dashboard_section(
        "阶段 3 · 滞留 · 深层 L22–35 问题区注意力漂移 (ΔQ)",
        caption=(
            f"{DISTRIBUTION_NOTE} ΔQ 为同题问题区注意力质量差（D=all − D=0）的跨层均值，"
            "缺少 D=0 时留空。"
        ),
    ):
        _distribution(group, settings, "deep_dq", "L22–35 问题区注意力漂移 (ΔQ)", {"zero": True})


def _line_spec(settings, points, x, y, tooltip, description):
    """按方法分行排列图例，跨图维持同一设置的颜色与顺序。"""
    present = {p["设置"] for p in points}
    colors, groups = {}, {}
    for s in sorted(settings.values(), key=itemgetter("sidebar_order")):
        label = s["short_label"]
        if label in present:
            colors[label] = s["color"]
            groups.setdefault(s["method"], []).append(label)
    spec = interactive_line_chart_spec(
        x=x, y=y, colors=colors, series_field="设置", height=320,
        tooltip=[{"field": "设置"}, *tooltip], legend_groups=list(groups.values()),
    )
    spec["description"] = description
    return spec


def _layer_curve(group, settings, label, limits, mean, band):
    metric = METRICS[label]
    start, end = limits
    points = [
        {
            "设置": setting["short_label"], "层号": row["layer"],
            "中位数": row[f"{metric}_p50"], "均值": row[f"{metric}_mean"],
            "p10": row[f"{metric}_p10"], "p90": row[f"{metric}_p90"],
        }
        for key, setting in settings.items()
        for row in group["layer_quantiles"][key][start:end + 1]
        if row[f"{metric}_p50"] is not None
    ]
    if not points:
        st.info(NO_POINTS)
        return
    x = {
        "field": "层号", "type": "quantitative", "title": None,
        "scale": {"domain": [start - 0.5, end + 0.5], "nice": False},
        "axis": {"format": "d", "tickMinStep": 1, "labelExpr": "'L' + datum.label"},
    }
    y = {
        "field": "中位数", "type": "quantitative", "title": None,
        "axis": {"format": ".2~%"}, "scale": {"zero": True},
    }
    tooltip = [{"field": "层号"}] + [
        {"field": field, "type": "quantitative", "format": ".4%"}
        for field in ("中位数", "均值", "p10", "p90")
    ]
    spec = _line_spec(settings, points, x, y, tooltip, f"横轴为层号，纵轴为逐题 {label} 的分布")
    layers = spec["layer"][0]["layer"]
    line = layers[-2]
    point = layers[-1]
    point["encoding"]["size"]["value"] = 18
    # 分位带和均值线沿用图例的显隐、凸显编码，保留各自的线宽与填充透明度。
    enc = {k: v for k, v in line["encoding"].items() if k != "strokeWidth"}
    if mean:
        layers.insert(0, {
            **line, "mark": {"type": "line", "strokeWidth": 1.6, "strokeDash": [6, 4]},
            "encoding": {**enc, "y": {**y, "field": "均值"}},
        })
    if band:
        layers.insert(0, {
            **line, "mark": {"type": "area", "fillOpacity": 0.12},
            "encoding": {
                **enc, "y": {**y, "field": "p10", "stack": None}, "y2": {"field": "p90"},
            },
        })
    left, right = max(start, DEEP_LAYERS[0]), min(end, DEEP_LAYERS[-1])
    if left <= right:
        layers.insert(0, {
            "data": {"values": [{}]},
            "mark": {"type": "rect", "color": "#7898be", "opacity": 0.10},
            "encoding": {
                "x": {"datum": left - 0.5, "type": "quantitative", "title": None},
                "x2": {"datum": right + 0.5},
            },
        })
    render_vega_chart(points, spec)


def _retrieval(group, settings):
    last = max(len(group["layer_quantiles"][k]) for k in settings) - 1
    with dashboard_section("跨层检索设置", caption=METRIC_NOTE):
        metric_col, range_col, overlays = st.columns([1, 2, 1])
        label = metric_col.radio("指标", list(METRICS), horizontal=True)
        limits = (0, 0)
        if last:
            limits = range_col.slider("层号范围", 0, last, (0, last), format="L%d")
        mean = overlays.checkbox("叠加均值虚线")
        band = overlays.checkbox("显示 [p10, p90] 分位带", value=True)
    with dashboard_section(
        f"跨层证据检索 · {label}",
        caption="实线为中位数，浅蓝背景标出 L22–L29 检索窗。层号范围仅控制此图。",
    ):
        _layer_curve(group, settings, label, limits, mean, band)
    with dashboard_section(f"L22–L29 / L24 均值与中位数对照 · {label}"):
        rows = []
        for key, setting in settings.items():
            row = {"设置": setting["short_label"]}
            for view in DEEP_VIEW_KEYS[:2]:
                stats = group["deep_box_summaries"].get(view, {}).get(METRICS[label], {}).get(key)
                row[f"{view} 均值"] = stats["mean"] if stats else None
                row[f"{view} 中位数"] = stats["p50"] if stats else None
            rows.append(row)
        st.dataframe(rows, hide_index=True, width="stretch")


def _coverage(group, settings, view, label):
    curves = group["ccdf"][view][METRICS[label]]
    points = [
        {"设置": setting["short_label"], "阈值": t, "覆盖率": survival}
        for key, setting in settings.items() for t, survival in curves.get(key, [])
    ]
    if not points:
        st.info(NO_POINTS)
        return
    spec = _line_spec(
        settings, points,
        {"field": "阈值", "type": "quantitative", "title": None, "axis": {"format": ".2~%"}},
        {"field": "覆盖率", "type": "quantitative", "title": None,
         "axis": {"format": ".0%"}, "scale": {"domain": [0, 1]}},
        [{"field": field, "type": "quantitative", "format": ".4%"} for field in ("阈值", "覆盖率")],
        f"横轴为 {view} {label} 阈值，纵轴为严格超过阈值的题目占比",
    )
    layers = spec["layer"][0]["layer"]
    layers[-2]["mark"]["interpolate"] = "step-after"
    layers[-1]["encoding"]["size"]["value"] = 12
    render_vega_chart(points, spec)


def _outcome_tables(group, settings, view):
    with dashboard_section(f"分结局汇总 · {view}", caption="占比以各设置当前题群的总题数为分母。"):
        rows = []
        for key, setting in settings.items():
            for outcome in OUTCOME_ORDER:
                stats = group["outcome_summaries"][key][outcome]
                if not stats["count"]:
                    continue
                deep = stats["deep"][view]
                rows.append({
                    "设置": setting["short_label"], "结局": OUTCOME_LABELS[outcome],
                    "题数": stats["count"], "占比": stats["share"],
                    "E 均值": deep["e_mean"], "E 中位数": deep["e_p50"],
                    "E/H 均值": deep["eh_mean"], "E/H 中位数": deep["eh_p50"],
                })
        st.dataframe(rows, hide_index=True, width="stretch")
    with dashboard_section(
        "答对与非答对的区分度 · AUC",
        caption="按指标原值计算，答对为正类，同值计半。排除无标签或缺失值，"
                "缺少任一类别时留空。深层指标固定为 L22–L29 均值。",
    ):
        rows = []
        for key, setting in settings.items():
            scores = group["setting_auc"][key]
            rows.append({
                "设置": setting["short_label"], "L22–L29 E": scores["e"],
                "L22–L29 E/H": scores["eh"], "L1 余弦": scores["l1_cos"],
                "L7 模长比": scores["l7_norm"],
            })
        st.dataframe(rows, hide_index=True, width="stretch")


def _question_table(group, settings, view):
    with dashboard_section(f"逐题明细对照 · {view}"):
        left, right = st.columns(2)
        names = {"all": "全部", **{k: s["short_label"] for k, s in settings.items()}}
        chosen = left.selectbox("设置", list(names), format_func=names.__getitem__)
        keys = settings if chosen == "all" else [chosen]
        outcomes = {"all": "全部"}
        for o in OUTCOME_ORDER:
            if any(group["stage_summaries"][k]["outcome_counts"][o] for k in keys):
                outcomes[o] = OUTCOME_LABELS[o]
        outcome = right.selectbox("结局", list(outcomes), format_func=outcomes.__getitem__)
        rows = [
            {
                "题号": q["question_id"], "设置": names[q["setting_key"]],
                "题群": COHORTS[q["cohort"]], "结局": OUTCOME_LABELS[q["outcome"]],
                "E": q["deep"][view]["e"], "E/H": q["deep"][view]["eh"],
                "L1 余弦": q["l1_cos"], "L7 模长比": q["l7_norm"], "深层 ΔQ": q["deep_dq"],
                "历史 token 数": q["history_tokens"],
                "参考答案": q["reference_preview"], "模型回答": q["hypothesis_preview"],
            }
            for q in group["questions"]
            if q["setting_key"] in keys and (outcome == "all" or q["outcome"] == outcome)
        ]
        st.dataframe(sorted(rows, key=itemgetter("题号")), hide_index=True, width="stretch")


def _deep(group, settings):
    boxes = group["deep_box_summaries"]
    views = [v for v in DEEP_VIEW_KEYS if v in boxes and settings.keys() & boxes[v]["e"].keys()]
    if not views:
        st.info("当前设置没有 L22–L29 的层记录。")
        return
    with dashboard_section("深层检索设置", caption=METRIC_NOTE):
        left, right = st.columns(2)
        view = left.selectbox("层视角", views)
        label = right.radio("指标", list(METRICS), horizontal=True)
    metric = METRICS[label]
    settings = {k: s for k, s in settings.items() if k in boxes[view][metric]}
    with dashboard_section(
        f"深层逐题分布 · {view} {label}",
        caption=DISTRIBUTION_NOTE,
    ):
        sqrt = st.checkbox("纵轴低值放大（平方根刻度）")
        scale = {"type": "sqrt" if sqrt else "linear", "zero": True}
        _distribution(group, settings, metric, f"{view} {label}", scale, view)
    with dashboard_section(
        "阈值–覆盖率曲线（1 − ECDF）",
        caption=f"横轴为 {view} {label} 阈值，纵轴为有效题中指标严格超过阈值的比例。",
    ):
        _coverage(group, settings, view, label)
    _outcome_tables(group, settings, view)
    _question_table(group, settings, view)


@st.cache_data(show_spinner="正在渲染静态预览图…", max_entries=8)
def _render_preview_cached(
    path_key, size, mtime_ns, cohort, setting_keys, dpi, include_supplement,
    fallback_data_json=None,
):
    data = (
        json.loads(fallback_data_json) if fallback_data_json is not None
        else _load_cached(Path(path_key), size, mtime_ns)
    )
    return render_figure_bundle(
        data, cohort, setting_keys, dpi=dpi, include_supplement=include_supplement,
    )


def _static_preview(path, data, cohort, settings):
    with dashboard_section(
        "静态展示图预览设置",
        caption="预览沿用侧边栏的题群与设置，仅在内存中渲染。点击导出后按所选清晰度保存。",
    ):
        quality, supplement, export = st.columns([4, 3, 2.5], vertical_alignment="center")
        resolutions = {"180 DPI（快速预览）": 180, "300 DPI（高清校验）": 300}
        dpi = resolutions[quality.radio("清晰度", list(resolutions), horizontal=True)]
        include_supplement = supplement.checkbox("显示补充图 S1（代表设置跨层检索窗）", value=True)
        setting_keys = tuple(settings)
        if export.button("导出 PNG + SVG 到 artifacts"):
            paths = save_figures(
                data, output_dir=DEFAULT_FIGURES_DIR, cohort=cohort, setting_keys=setting_keys,
                dpi=dpi, include_supplement=include_supplement,
            )
            st.success(f"已导出 {len(paths)} 个文件到 `{DEFAULT_FIGURES_DIR}`。")

    path = Path(path).expanduser().resolve() if path is not None else None
    stat = path.stat() if path and path.is_file() else None
    bundle = _render_preview_cached(
        str(path), stat.st_size if stat else 0, stat.st_mtime_ns if stat else 0,
        cohort, setting_keys, dpi, include_supplement,
        fallback_data_json=None if stat else json.dumps(data, ensure_ascii=False),
    )
    for item in bundle:
        with dashboard_section(item["title"], caption=item["caption"]):
            st.image(item["png_bytes"], width="stretch")
            st.caption(
                f"图像尺寸：{item['width_px']} × {item['height_px']} px · "
                f"{dpi} DPI · 同源矢量 SVG 可导出"
            )


def main(argv=None):
    path = parse_args(argv).input_path.expanduser()
    st.set_page_config(page_title="下游动力学演化", layout="wide")
    st.title("下游动力学演化")
    overview = sidebar_overview_card()
    data = load_dashboard_data(path)
    if data is None:
        overview.caption(f"数据源 · {path.name}（缺失）")
        _preparation_help(path)
        return
    cohorts = [name for name in COHORTS if name in data["cohorts"]]
    counts = " · ".join(f"{COHORTS[k]} {data['cohorts'][k]['samples']}" for k in cohorts)
    overview.caption(
        f"数据源 · {path.name}  \n{len(data['settings'])} 个设置 · 按设置计样本  \n"
        f"{counts}  \n生成时间 · {data['generated_at']}"
    )
    view = sidebar_view_card(VIEWS)
    cohort = sidebar_view_card(cohorts, label="题群", format_func=COHORTS.__getitem__)
    group = data["cohorts"][cohort]
    available = [s for s in data["settings"] if s["key"] in group["stage_summaries"]]
    settings = _sidebar_settings(available)
    if not settings:
        st.info("请勾选至少一个设置。")
        return
    if view == VIEWS[0]:
        _stages(group, settings)
    elif view == VIEWS[1]:
        _retrieval(group, settings)
    elif view == VIEWS[2]:
        _deep(group, settings)
    else:
        _static_preview(path, data, cohort, settings)


if __name__ == "__main__":
    main()
