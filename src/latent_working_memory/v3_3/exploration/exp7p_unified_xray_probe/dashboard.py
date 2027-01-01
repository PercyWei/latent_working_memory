"""LongMemEval 上游表示机理与成因分析，从 exp7p 的 summary.json 读取指标。"""

import argparse
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
import json
import math
from operator import itemgetter
from pathlib import Path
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
from latent_working_memory.v3_3.exploration import REGIONS, compression_factor, run_order_key
from latent_working_memory.v3_3.exploration.dashboard_pools import (
    disambiguate_pool_labels,
    select_pool_conditions,
)
from latent_working_memory.v3_3.exploration.exp1_collapse_mechanism.dashboard import (
    _hex,
    _series_hue,
)
from latent_working_memory.v3_3.exploration.exp7p_unified_xray_probe import EXPERIMENT_ARTIFACT_ROOT
from latent_working_memory.v3_3.exploration.exp7p_unified_xray_probe.summarize import (
    COHORTS,
    REGION_LABELS,
    REGION_PREFIX,
)
from latent_working_memory.v3_3.exploration.exp7p_unified_xray_probe.vector_decomp_view import (
    render_vector_kv,
    render_vector_l0,
    render_vector_mlp,
    render_vector_slots,
)


VIEWS = (
    "入口表示 · L0 输入 H",
    "浅层触发 · Attn 注入与 MLP 写入",
    "全层演化 · K / V 几何与对齐",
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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--input-root", type=Path, default=EXPERIMENT_ARTIFACT_ROOT,
                        help="实验产物目录或 summary.json 文件")
    return parser.parse_args(argv)


def _scan_runs(root):
    report = root / "report"
    directories = sorted({
        path.parent for name in ("plan.json", "done.json")
        for path in root.rglob(name)
        if not path.is_relative_to(report) and path.is_file()
    })
    complete, incomplete = {}, []
    for directory in directories:
        run = str(directory.relative_to(root))
        meta = [directory / name for name in ("plan.json", "done.json", "geometry.json")]
        if not all(path.is_file() for path in meta):
            incomplete.append(run)
            continue
        plan = json.loads(meta[0].read_text(encoding="utf-8"))
        files = [
            directory / name / file
            for name in plan["conditions"] for file in ("condition.json", "records.jsonl")
        ]
        if not all(path.is_file() for path in files):
            incomplete.append(run)
            continue
        complete[run] = max(path.stat().st_mtime_ns for path in (*meta, *files))
    return complete, incomplete


@st.cache_data(show_spinner="正在加载汇总数据…", max_entries=4)
def _load_summary_cached(report_path, size, mtime_ns):
    return json.loads(Path(report_path).read_text(encoding="utf-8"))


def load_dashboard_data(input_root):
    root = Path(input_root).expanduser().resolve()
    report = root if root.suffix == ".json" and not root.is_dir() else root / "report/summary.json"
    complete, incomplete = _scan_runs(root) if root.is_dir() else ({}, [])
    if not report.is_file():
        return {
            "summary_exists": False,
            "summary_path": str(report),
            "conditions": {},
            "geometry": {},
            "incomplete_runs": incomplete,
            "stale_runs": sorted(complete),
        }
    stat = report.stat()
    data = _load_summary_cached(str(report), stat.st_size, stat.st_mtime_ns)
    stale_runs = []
    if complete or incomplete:
        summarized = set(data["geometry"])
        stale_runs = sorted(
            (set(complete) ^ summarized)
            | {run for run, mtime in complete.items() if mtime > stat.st_mtime_ns}
        )
        data["incomplete_runs"] = incomplete
    return {**data, "summary_exists": True, "summary_path": str(report), "stale_runs": stale_runs}


def _entries(data, cohort):
    entries = []
    for key, item in data["conditions"].items():
        if cohort not in item["cohorts"]:
            continue
        path = Path(key)
        run = str(path.parent)
        geometry = data["geometry"][run]
        c = item["condition"]
        option = (c["distractors"], c["variant"])
        entries.append({
            **item["cohorts"][cohort], "run": run, "condition": c, "option": option,
            "geometry": geometry["conditions"][path.name][cohort],
            "vocab_norm": geometry["vocab_baseline"]["mean_norm"],
        })
    return sorted(entries, key=lambda e: (run_order_key(e["run"], e["condition"]), e["option"]))


def _run_labels(entries):
    """图例中省略重复的长路径，设置相同时保留运行标识。"""
    conditions = {entry["run"]: entry["condition"] for entry in entries}
    labels = {}
    for run, c in conditions.items():
        if c["method"] == "full_context":
            labels[run] = f"{c['model']} full_context · {c['source']}"
        else:
            comp = c["compression"]
            factor = compression_factor(comp)
            suffix = f" ({factor:g}×)" if factor is not None else ""
            labels[run] = f"{_method_label(c['method'])} {comp}{suffix} · {c['source']}"
    return disambiguate_pool_labels(labels, conditions)


def _method_label(method):
    return {"full_context": "Full-context", "latentpress": "LatentPress"}.get(method, method.upper())


def _legend_run_titles(entries):
    """只在当前图的运行之间消歧，保留完整运行名供表格和 tooltip 使用。"""
    conditions = {entry["run"]: entry["condition"] for entry in entries}
    models = {c["model"] for c in conditions.values() if c.get("model")}
    sources = {c["source"] for c in conditions.values() if c.get("source")}
    titles = {}
    compressions = defaultdict(set)
    for run, c in conditions.items():
        method = c["method"]
        if method == "full_context":
            titles[run] = "Full-context" if len(models) <= 1 else f"{c['model']} full_context"
        else:
            comp = c["compression"]
            factor = compression_factor(comp)
            compression = f"{factor:g}×" if factor is not None else comp
            titles[run] = f"{_method_label(method)} {compression}"
            compressions[titles[run]].add(comp)

    for run, c in conditions.items():
        if len(compressions[titles[run]]) > 1:
            titles[run] = f"{_method_label(c['method'])} {c['compression']}"
        if len(sources) > 1 and c.get("source"):
            titles[run] += f" · {c['source']}"
    return disambiguate_pool_labels(titles, conditions)


def _run_child_label(run, label, method):
    return label if label == run else label.removeprefix(f"{_method_label(method)} ")


def _series_color(c):
    method, comp, d = c["method"], c["compression"], c["distractors"]
    if method in ("lclm", "latentpress", "sdcc", "gmsa", "cocom", "pisco", "icae"):
        if method == "sdcc":
            hue = 0.08
            lightness = {
                "dynamic": 0.28, "ratio0.25": 0.38, "ratio0.125": 0.49, "ratio0.0625": 0.60,
            }.get(comp, 0.45)
        elif method == "icae":
            hue = 0.62 if "mistral" in c["checkpoint"].lower() else 0.83
            lightness = {"cr4": 0.35, "cr8": 0.48, "cr16": 0.60}.get(comp.partition("_w")[0], 0.45)
        elif method == "gmsa":
            hue = 0.72
            lightness = {
                "cr4": 0.30, "cr8": 0.40, "cr16": 0.50, "cr32": 0.60,
            }.get(comp.partition("_w")[0], 0.45)
        elif method == "cocom":
            hue = 0.28
            lightness = {
                "cr4": 0.30, "cr8": 0.40, "cr16": 0.50, "cr128": 0.60,
            }.get(comp.partition("_w")[0], 0.45)
        else:
            if method == "lclm":
                hue = _series_hue("lclm", "0.6b-4b-LCLM-16x", "cr16")
            else:
                hue = {"latentpress": 0.50, "pisco": 0.92}[method]
            lightness = {"cr4": 0.33, "cr8": 0.47, "cr16": 0.60}.get(comp.partition("_w")[0], 0.45)
        lightness += {0: -0.10, 8: -0.04, "all": 0.0}[d]
        if c["variant"] == "text":
            lightness += 0.20
    else:
        hue = _series_hue(method, c["checkpoint"], comp)
        lightness = {0: 0.24, 8: 0.32, "all": 0.40}[d]
        if c["variant"] == "text":
            lightness += 0.26
    if c["source"] == "oracle":
        lightness += 0.04
    return _hex(hue, min(0.82, max(0.20, lightness)))


def _cohort_view_data(data, cohort, selected_runs):
    """按运行配对同题群的 full 与 text，原始汇总保持只读。"""
    selected = set(selected_runs)
    entries = [e for e in _entries(data, cohort) if e["run"] in selected]
    full = [e for e in entries if e["option"] == ("all", "full")]
    controls = {e["run"]: e for e in entries if e["option"] == ("all", "text")}
    labels = _run_labels(full)
    titles = _legend_run_titles(full)
    settings = {}
    group = {
        "samples": {}, "l0_entry": {}, "exp7p_layers": {}, "exp7p_layers_text": {},
        "exp7p_l0_scores": {}, "exp7p_l0_text_di_eff": {}, "exp7p_l0_head_mass": {},
        "exp7p_phase_l0": {}, "vector_decomp": {},
    }
    fields = ("tokens", "mean_norm", "norm_ratio_vs_vocab", "subspace_cos_vs_vocab")
    for order, entry in enumerate(full):
        key, condition = entry["run"], entry["condition"]
        settings[key] = {
            "key": key, "short_label": titles[key], "label": labels[key],
            "method": condition["method"], "color": _series_color(condition),
            "sidebar_order": order, "spectrum_order": order,
        }
        geometry = entry["geometry"]
        raw = geometry["l0_hidden"]["raw"]
        group["samples"][key] = entry["samples"]
        group["l0_entry"][key] = {
            "vocab_mean_norm": entry["vocab_norm"],
            "regions": {
                r: {field: raw[r][field] for field in fields} if raw[r] is not None else None
                for r in REGIONS
            },
        }
        group["exp7p_layers"][key] = entry["layers"]
        group["exp7p_l0_scores"][key] = {
            "di_eff": entry["l0_di_eff"], "di_eff_bias_only": entry["l0_di_eff_bias_only"],
        }
        if entry["l0_head_mass"] is not None:
            group["exp7p_l0_head_mass"][key] = entry["l0_head_mass"]
        if geometry["phase_period"] is not None and geometry["phase_attn_share"]:
            group["exp7p_phase_l0"][key] = {
                "phase_kind": geometry["phase_kind"], "phase_period": geometry["phase_period"],
                "layers_attn_share": geometry["phase_attn_share"],
            }

        text = controls.get(key)
        layers = [{**row, "h_norm_text": None} for row in geometry["layers"]]
        if text is not None:
            group["exp7p_layers_text"][key] = text["layers"]
            if text["l0_di_eff"] is not None:
                group["exp7p_l0_text_di_eff"][key] = text["l0_di_eff"]
            for row, ref in zip(layers, text["geometry"]["layers"], strict=True):
                row["h_norm_text"] = ref["h_norm"]
                for proj in ("k", "v"):
                    row[f"{proj}_text"] = {
                        r: {field: ref[proj][r][field] for field in ("p_global", "erank_centered")}
                        for r in REGIONS
                    }
        group["vector_decomp"][key] = {**geometry, "has_text": text is not None, "layers": layers}
    return settings, group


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
        st.info("缺少 L0 逐头注意力分布，请重跑 exp7p 与 summarize.py。")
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
                    "原始头号": f"H{h}（KV{h // 4}）" if len(di_mass) == 32 else f"H{h}",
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
                "头": f"H{i}",
                "原始头号": f"H{i}（KV{i // 4}）" if len(di_mass) == 32 else f"H{i}",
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
            st.info("缺少 L0 输入 H 数据，请重跑 exp7p 与 summarize.py。")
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
                            help=f"{REGION_LABELS[region]} L0 {metric} · l0_hidden.raw.{region}.{field}",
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


def _linked_grid(
    layers, settings, panels, field_fn, grid_key, description, definition, read,
    *, panel_field="区域", reference=None, zero=False, log=False,
    text_layers=None, text_field_fn=None, limits=None, shared_y=False,
):
    series_field = "序列" if text_layers else "设置"
    if text_layers:
        points, styles = [], {}
        for key, rows in layers.items():
            label = settings[key]["short_label"]
            color = settings[key]["color"]
            sources = [("di=orig", rows, field_fn, [])]
            if key in text_layers:
                sources.append(("di=text", text_layers[key], text_field_fn or field_fn, [6, 4]))
            for suffix, source, get_value, dash in sources:
                series = f"{label} · {suffix}"
                points.extend(
                    {panel_field: title, series_field: series, "层号": row["layer"], "值": value}
                    for panel, title in panels.items() for row in source
                    if (value := get_value(row, panel)) is not None
                )
                styles[series] = (label, color, dash, suffix)
    else:
        points = [
            {panel_field: title, "设置": settings[key]["short_label"], "层号": row["layer"], "值": value}
            for panel, title in panels.items() for key, rows in layers.items() for row in rows
            if (value := field_fn(row, panel)) is not None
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
    if text_layers:
        present = {p[series_field] for p in points}
        colors, dashes, legend_display_labels, groups = {}, {}, {}, {}
        for series, (label, color, dash, suffix) in styles.items():
            if series not in present:
                continue
            colors[series] = color
            dashes[series] = dash
            legend_display_labels[series] = suffix
            groups.setdefault(label, []).append(series)
        legend_groups = list(groups.values())
        legend_group_titles = list(groups)
    else:
        colors, legend_groups = _palette(settings, points)
        dashes = legend_group_titles = legend_display_labels = None
    width = measure_container_width(grid_key)
    panel_width, panel_height = linked_grid_panel_size(width, columns=2)
    x = _layer_x()
    if limits is not None:
        lo, hi = limits
        x["scale"]["domain"] = [lo - 0.5, hi + 0.5]
    spec = interactive_linked_line_grid_spec(
        x=x,
        y={"field": "值", "type": "quantitative", "title": None,
           "scale": {"type": "log"} if log else {"zero": zero}},
        series_field=series_field, colors=colors, dashes=dashes, legend_groups=legend_groups,
        legend_group_titles=legend_group_titles, legend_display_labels=legend_display_labels,
        y_references=() if reference is None else (reference,),
        panel_field=panel_field, panel_order=list(panels.values()),
        panel_width=panel_width, panel_height=panel_height,
        tooltip=[
            {"field": panel_field}, {"field": series_field}, {"field": "层号"},
            {"field": "值", "type": "quantitative", "format": ".4g"},
        ],
        description=description,
    )
    if shared_y:
        spec["vconcat"][1]["resolve"]["scale"]["y"] = "shared"
    spec["background"] = "transparent"
    render_vega_chart(points, spec, width="content")
    _render_caption(definition, read)


def _region_grid(
    layers, settings, field_fn, grid_key, description, definition, read,
    *, reference=None, zero=False, log=False, text_layers=None, text_field_fn=None,
):
    _linked_grid(
        layers, settings, {r: REGION_LABELS[r] for r in REGIONS}, field_fn,
        grid_key, description, definition, read,
        reference=reference, zero=zero, log=log,
        text_layers=text_layers, text_field_fn=text_field_fn,
    )


def _h_cos_grid(layers, settings, text_layers=None):
    _region_grid(
        layers, settings, lambda row, r: row[f"{REGION_PREFIX[r]}_h_cos_vs_l0"],
        "upstream-grid-h-cos-vs-l0",
        "横轴为层号，纵轴为各区输入 H 与 L0 输入 H 的余弦相似度。",
        "逐位置计算当前层输入 H 与 L0 输入 H 的余弦相似度（不去均值），再对位置和题目取平均。",
        "`→ 1` 与 L0 输入方向一致；`≈ 0` 近似正交；`< 0` 方向相反。",
        reference=0, text_layers=text_layers,
    )


def _h_norm_grid(layers, settings, log=False, text_layers=None):
    _region_grid(
        layers, settings, lambda row, r: row["h_norm"][r],
        "upstream-grid-h-norm",
        "横轴为层号，纵轴为各区输入 H 的平均 L2 模长（layers[i].h_norm.<region>）。",
        "各层输入 H 在区域内各位置的平均 L2 模长，按区域内全部 token 等权累计。",
        "`↑` 该区输入 H 整体幅值更大；`↓` 整体幅值更小。",
        log=log, text_layers=text_layers,
        text_field_fn=lambda row, r: row["h_norm_text"][r] if row["h_norm_text"] is not None else None,
    )


def _merge_exp7p_text(scoped, text_layers, field):
    if not text_layers:
        return scoped, {field: ""}
    text_field = f"{field}_text"
    merged = {}
    for key, rows in scoped.items():
        text_vals = {row["layer"]: row[field] for row in text_layers.get(key, [])}
        merged[key] = [{**row, text_field: text_vals.get(row["layer"])} for row in rows]
    return merged, {field: "di=orig", text_field: "di=text"}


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
    _render(points, spec, f"横轴为层号，纵轴为{title}")
    return True


def _shallow(group, settings):
    exp7p_layers = _selected_l0(group.get("exp7p_layers", {}), settings)
    exp7p_layers_text = _selected_l0(group.get("exp7p_layers_text", {}), settings)
    vector_entries = _selected_l0(group.get("vector_decomp", {}), settings)
    vector_layers = {k: e["layers"] for k, e in vector_entries.items()}
    vector_layers_text = {k: e["layers"] for k, e in vector_entries.items() if e["has_text"]}
    missing = "缺少逐层数据，请重跑 exp7p 与 summarize.py。"
    with _section(
        "各层 H 演化",
        caption="本节展示 D=all 下的全层 H 演化，实线为 di=orig，虚线为同题 di=text 对照。",
    ):
        if not exp7p_layers and not vector_layers:
            st.info(missing)
        else:
            if exp7p_layers:
                with st.container(border=True):
                    st.markdown("**各层输入 H 的余弦相似度**")
                    _h_cos_grid(exp7p_layers, settings, text_layers=exp7p_layers_text or None)
            with st.container(border=True):
                st.markdown("**各层输入 H 的平均模长**")
                if not vector_layers:
                    st.info("缺少四区 H 模长，请重跑 exp7p 与 summarize.py。")
                else:
                    log = st.checkbox("对数纵轴", key="shallow_h_norm_log", help="仅显示正值。")
                    _h_norm_grid(
                        vector_layers, settings, log=log, text_layers=vector_layers_text or None,
                    )

    with _section(
        "L0 干扰区打分与注意力分布",
        caption="本节展示 D=all、di=orig 下 L0 层干扰区的有效打分与各头全序列注意力占比分布。",
    ):
        l0_scores = group["exp7p_l0_scores"]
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
                st.info("缺少 L0 打分数据，请重跑 exp7p 与 summarize.py。")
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
        caption="本节展示 D=all 下的干扰区 V 偏置比、O 写入模长，以及问题区 Attn / MLP 相对同题 D=0 对 H 的写入变化"
                "（默认展示 L0–L7，实线为 di=orig，虚线为同题 di=text 对照）。",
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
            scoped_text = {
                key: [row for row in rows if lo <= row["layer"] <= hi]
                for key, rows in exp7p_layers_text.items()
            }
            left, right = st.columns(2, border=True)
            with left:
                title = "干扰区 V 偏置比"
                st.markdown(f"**{title}**")
                merged, metrics = _merge_exp7p_text(scoped, scoped_text, "di_v_r_bias_raw")
                if _exp7p_layer_chart(
                    merged, settings, f"{title}（layers[i].di_v_r_bias_raw）", metrics,
                    zero=True, pct=True, limits=(lo, hi),
                ):
                    _render_caption(
                        "逐 KV 头计算单题干扰区 V 均值向量模长与平均模长之比再跨头、跨题平均"
                        "（||E[V]|| / E[||V||]）；实线为 di=orig，虚线为同题 di=text。",
                        "越接近 100%，干扰区各位置 V 方向越一致（注意力加权后不易相互抵消）；越接近 0%，方向越分散。"
                        "对照实线与虚线可看清软压缩带来的 V 方向一致性抬升。",
                    )
            with right:
                title = "干扰区 O 写入模长"
                st.markdown(f"**{title}**")
                merged, metrics = _merge_exp7p_text(scoped, scoped_text, "di_post_o_norm")
                if _exp7p_layer_chart(
                    merged, settings, f"{title}（layers[i].di_post_o_norm）", metrics,
                    zero=True, limits=(lo, hi),
                ):
                    _render_caption(
                        "用问题区末位对全序列归一化后的注意力权重汇总干扰区 V，"
                        "拼接各头并经无偏置注意力输出映射得到 O 后取 L2 模长，再跨题平均；实线为 di=orig，虚线为同题 di=text。",
                        "数值越大，干扰区经注意力实际写入问题区末位 H 的幅值越强"
                        "（同时受注意力占比、V 方向一致性与 V 模长影响）；数值越小，干扰区对该层问题区的注入越弱。",
                    )
            with st.container(border=True):
                st.markdown("**问题区写入方向余弦（相对 D=0）**")
                _linked_grid(
                    scoped, settings,
                    panels={"ques_h_attn_delta_cos_vs_d0": "Attn", "ques_h_mlp_delta_cos_vs_d0": "MLP"},
                    field_fn=lambda row, field: row[field],
                    grid_key="upstream-grid-ques-write-cos",
                    description=(
                        "横轴为层号，纵轴为问题区 Attn（左）与 MLP（右）相对 D=0 的写入方向余弦"
                        "（layers[i].ques_h_attn_delta_cos_vs_d0 / ques_h_mlp_delta_cos_vs_d0）。"
                    ),
                    definition=(
                        "以同题同层 D=0 为基准，逐位置计算问题区 Attn（左）与 MLP（右）对 H 写入向量的方向余弦后取平均"
                        "（水平虚线为 1）；实线为 di=orig，虚线为同题 di=text。"
                    ),
                    read=(
                        "接近 1 表示存在干扰时该子层写入方向基本未偏离无干扰轨迹；跌向 0 表示近似正交，为负表示方向相反。"
                        "左右同轴对照可直接区分偏航由 Attn 还是 MLP 先触发，实虚线对照可验证换为纯文本干扰后方向是否回正。"
                    ),
                    panel_field="子层", reference=1.0, limits=(lo, hi), shared_y=True,
                    text_layers=scoped_text or None,
                )
            with st.container(border=True):
                st.markdown("**问题区写入模长比（相对 D=0）**")
                _linked_grid(
                    scoped, settings,
                    panels={
                        "ques_h_attn_delta_norm_ratio_vs_d0": "Attn",
                        "ques_h_mlp_delta_norm_ratio_vs_d0": "MLP",
                    },
                    field_fn=lambda row, field: row[field],
                    grid_key="upstream-grid-ques-write-norm-ratio",
                    description=(
                        "横轴为层号，纵轴为问题区 Attn（左）与 MLP（右）相对 D=0 的写入模长比"
                        "（layers[i].ques_h_attn_delta_norm_ratio_vs_d0 / ques_h_mlp_delta_norm_ratio_vs_d0）。"
                    ),
                    definition=(
                        "将当前条件与同题同层 D=0 下问题区 Attn（左）、MLP（右）对 H 写入向量的逐位置平均 L2 模长相除"
                        "（水平虚线为 1；两子图独立纵轴）；实线为 di=orig，虚线为同题 di=text。"
                    ),
                    read=(
                        "接近 1 表示写入幅值与无干扰基准一致；显著大于 1 表示异常放大，小于 1 表示幅值被压低。"
                        "左右联动对照可区分异常放大由 Attn 还是 MLP 主导，实虚线对照可验证异常放大是否由软干扰触发。"
                    ),
                    panel_field="子层", reference=1.0, limits=(lo, hi), shared_y=False,
                    text_layers=scoped_text or None,
                )

    render_vector_mlp(group, settings, _vector_ui())


def _geometry(group, settings):
    ui = _vector_ui()
    if not ui.selected(group.get("vector_decomp", {}), settings):
        with _section("全层 K / V 几何与对齐"):
            st.info("缺少全层 K / V 向量分解数据，请重跑 exp7p 与 summarize.py。")
        return
    render_vector_kv(group, settings, ui)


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


def _invert_runs(available_runs):
    for run in available_runs:
        key = f"run:{run}"
        st.session_state[key] = not st.session_state[key]


def main(argv=None):
    args = parse_args(argv)
    st.set_page_config(page_title="exp7p · 上游表示机理与成因分析", layout="wide")
    st.title("exp7p · 上游表示机理与成因分析")
    _sidebar_glossary()
    overview = sidebar_overview_card()
    data = load_dashboard_data(args.input_root)
    overview.caption("数据源 · summary.json" + ("" if data["summary_exists"] else "（缺失）"))
    if data["stale_runs"]:
        overview.warning(
            "以下运行与 summary.json 不同步，请运行 `summarize.py` 更新\n\n"
            + "\n\n".join(f"`{run}`" for run in data["stale_runs"])
        )
    if data["incomplete_runs"]:
        overview.warning("未完成运行\n\n" + "\n\n".join(f"`{run}`" for run in data["incomplete_runs"]))
    if not data["summary_exists"]:
        st.info(f"未找到汇总文件 `{data['summary_path']}`。请运行 exp7p 与 `summarize.py` 生成汇总。")
        return

    data = {**data, "conditions": select_pool_conditions(data["conditions"], overview)}
    cohorts = [name for name in ("answerable", "guard", "all") if any(
        name in item["cohorts"] for item in data["conditions"].values()
    )]
    if not cohorts:
        st.info("当前汇总文件中暂无已完成的实验数据，请运行 exp7p 与 `summarize.py`。")
        return
    view, render_outline = sidebar_nav_card(VIEWS)
    cohort = sidebar_view_card(cohorts, label="题群", format_func=COHORTS.__getitem__)
    entries = [e for e in _entries(data, cohort) if e["option"] == ("all", "full")]
    counts = {entry["samples"] for entry in entries}
    count = str(min(counts)) if len(counts) == 1 else f"{min(counts)}–{max(counts)}"
    overview.caption(f"{COHORTS[cohort]} · {len(entries)} 个运行 · 每运行 {count} 题")
    run_methods = {e["run"]: e["condition"]["method"] for e in entries}
    available_runs = list(run_methods)
    run_labels = _run_labels(entries)
    runs = sidebar_grouped_selector(
        items=available_runs,
        title="运行",
        group_key_fn=run_methods.__getitem__,
        group_label_fn=_method_label,
        item_label_fn=run_labels.__getitem__,
        child_label_fn=lambda run: _run_child_label(run, run_labels[run], run_methods[run]),
        key_fn=lambda run: f"run:{run}",
        help_fn=lambda run: None if run_labels[run] == run else run,
        key_prefix="exp7p-run",
        footer_fn=lambda chosen: f"当前选中 · {len(chosen)} / {len(available_runs)} 个运行",
    )
    if len(available_runs) > 1:
        st.sidebar.button("反选", key="exp7p-run-invert", type="tertiary",
                          on_click=_invert_runs, args=(available_runs,))
    if not runs:
        st.info("请勾选至少一个运行。")
        return
    settings, group = _cohort_view_data(data, cohort, runs)
    sections = []
    token = _ACTIVE_SECTIONS.set(sections)
    try:
        if view == VIEWS[0]:
            _l0_entry(group, settings)
        elif view == VIEWS[1]:
            _shallow(group, settings)
        else:
            _geometry(group, settings)
    finally:
        _ACTIVE_SECTIONS.reset(token)
    render_outline(sections)


if __name__ == "__main__":
    main()
