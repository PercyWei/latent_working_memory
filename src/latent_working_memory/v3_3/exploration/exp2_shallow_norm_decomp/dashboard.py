"""浅层输出模长与方向同向性分解的本地 Streamlit 看板。"""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import fmean

import streamlit as st

from latent_working_memory.v3_3.exploration import REGIONS
from latent_working_memory.v3_3.exploration.exp1_collapse_mechanism.dashboard import (
    BASE_HUES as BASE_HUES,
    REGION_COLORS as REGION_COLORS,
    REGION_LABELS as REGION_LABELS,
    SDCC_CHECKPOINT as SDCC_CHECKPOINT,
    series_color as _series_color,
    stamp_vega_spec as stamp_vega_spec,
)
from latent_working_memory.v3_3.exploration.exp2_shallow_norm_decomp import (
    EXPERIMENT_ARTIFACT_ROOT,
    summarize,
)


VIEWS = (
    "总览与跨模型对比",
    "投影因子归因 (B·G·C & A·S·R)",
    "L6 → L7 跳变与 Q 漂移",
    "四区构成与逐题/逐头诊断",
)
DISTRACTOR = "distractor_soft"
FACTOR_LABELS = {
    "delta_ln_b": "Δln B",
    "delta_ln_g": "Δln G",
    "delta_ln_c": "Δln C",
}
OUTPUT_LOG_LABELS = {**FACTOR_LABELS, "delta_ln_post_o_norm": "Δln post_o_norm"}
NO_POINTS = "当前筛选下暂无有效数据点。"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument(
        "--input-root", type=Path, default=EXPERIMENT_ARTIFACT_ROOT,
        help="实验产物根目录或 summary.json 文件",
    )
    return parser.parse_args(argv)


def series_color(method, checkpoint, compression, variant="full"):
    """沿用 exp1 的 checkpoint 色系和 full/text 深浅。"""
    return _series_color(method, checkpoint, compression, variant)


def series_label(c):
    """保留 checkpoint、压缩设置和对照类型，区分 Oracle 与 S。"""
    label = f"{c['method'].upper()} · {c['checkpoint']} ({c['compression']}) · {c['variant']}"
    return f"{label} · Oracle" if c["clock"] == "oracle" else label


def k_label(c):
    return str(c["k"])


def _summary_path(root):
    return root if root.suffix == ".json" and not root.is_dir() else root / "report/summary.json"


def _dir_signature(root, include_incomplete):
    """用路径、文件大小和 mtime 标记当前磁盘快照。"""
    configs = list(root.rglob("condition.json"))
    paths = set(configs)
    if configs:
        paths.update(root.rglob("plan.json"))
        for config in configs:
            run = config.parent.parent
            done = run / "done.json"
            paths.update((run / "plan.json", done))
            if include_incomplete or done.is_file():
                paths.add(config.with_name("records.jsonl"))
    else:
        paths.add(_summary_path(root))

    signature = []
    for path in sorted(paths):
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        signature.append((path, stat.st_size, stat.st_mtime_ns))
    return tuple(signature)


def _read_records(path, complete):
    """保留逐题原始行，并按汇总器的契约建立逐题、逐层索引。"""
    records, observations = {}, {}
    with path.open("rb") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if not complete and not line.endswith(b"\n"):
                    break
                raise
            qid = row["question_id"]
            layers = {layer["layer"]: layer for layer in row["layers"]}
            if qid in records or not layers or len(layers) != len(row["layers"]):
                raise ValueError(f"{path}: duplicate question or missing/duplicate layers for {qid}")
            records[qid], observations[qid] = row, layers
    if complete and not records:
        raise ValueError(f"{path}: no records")
    return records, observations


def _load_records(root, paths, include_incomplete):
    plans = {path.parent: json.loads(path.read_text(encoding="utf-8"))
             for path in sorted(paths) if path.name == "plan.json"}
    directories = {path.parent for path in paths if path.name == "condition.json"}
    for run, plan in plans.items():
        directories.update(run / name for name in plan.get("conditions", ())
                           if (run / name).is_relative_to(root))

    conditions, observations, raw, metadata, incomplete = {}, {}, {}, {}, []
    for directory in sorted(directories):
        name = str(directory.relative_to(root))
        config, records = directory / "condition.json", directory / "records.jsonl"
        complete = (directory.parent / "done.json").is_file()
        if not (complete and config in paths and records in paths):
            incomplete.append(name)
        if config not in paths or records not in paths or (not complete and not include_incomplete):
            continue
        rows, layers = _read_records(records, complete)
        if not rows:
            continue
        condition = json.loads(config.read_text(encoding="utf-8"))
        conditions[name] = summarize._condition_summary(condition, layers)
        raw[name], observations[name] = rows, layers
        plan = plans.get(directory.parent, {})
        metadata[name] = {
            "complete": complete,
            "expected_count": len(plan.get("question_ids", ())) or len(rows),
        }

    def sweep_order(item):
        name, result = item
        c = result["condition"]
        return Path(name).parent, c["k"] == "all", c["k"], c["variant"]

    conditions = dict(sorted(conditions.items(), key=sweep_order))
    summary = {
        "conditions": conditions,
        "paired": summarize._paired_comparisons(conditions, observations),
        "incomplete_conditions": incomplete,
    }
    return summary, metadata, raw


@st.cache_data(show_spinner="正在加载实验数据…", max_entries=4)
def _load_dashboard_cached(root, include_incomplete, signature):
    paths = {path for path, _, _ in signature}
    metadata, raw = {}, {}
    if any(path != root and path.name == "condition.json" for path in paths):
        source = "records"
        summary, metadata, raw = _load_records(root, paths, include_incomplete)
    else:
        source = "summary"
        report = _summary_path(root)
        summary = (json.loads(report.read_text(encoding="utf-8")) if report in paths else
                   {"conditions": {}, "paired": [], "incomplete_conditions": []})

    incomplete = set(summary["incomplete_conditions"])
    entries = [
        {
            **result,
            "id": name,
            **metadata.get(name, {"complete": name not in incomplete,
                                  "expected_count": result["samples"]}),
        }
        for name, result in summary["conditions"].items()
    ]
    return {
        "source": source,
        "has_records": bool(raw),
        **summary,
        "entries": entries,
        "records_by_condition": raw,
    }


def load_dashboard_data(input_root, include_incomplete=True):
    """优先聚合原始逐题记录，也可直接从 summary.json 加载。"""
    root = Path(input_root).expanduser().resolve()
    return _load_dashboard_cached(root, include_incomplete, _dir_signature(root, include_incomplete))


def _render_vega(data, spec):
    st.vega_lite_chart(stamp_vega_spec(data, spec), width="stretch")


def _color_encoding(colors):
    domain = list(colors)
    return {
        "field": "序列", "type": "nominal",
        "scale": {"domain": domain, "range": list(colors.values())},
        "legend": {"orient": "top", "title": None, "values": domain, "labelLimit": 0},
    }


def _line_chart(data, colors, *, dashes=None, layer_range=None, reference=None, log=False, pct=False):
    data = [row for row in data if row["值"] is not None and math.isfinite(row["值"])
            and (not log or row["值"] > 0)]
    if not data:
        st.info(NO_POINTS)
        return
    present = {row["序列"] for row in data}
    colors = {label: color for label, color in colors.items() if label in present}
    color = _color_encoding(colors)
    y_scale = {"type": "log"} if log else {"zero": False}
    if pct:
        y_scale["domain"] = [0, 1]
    x = {"field": "层", "type": "quantitative", "axis": {"tickMinStep": 1, "format": "d"}}
    if layer_range and layer_range[0] != layer_range[1]:
        x["scale"] = {"domain": list(layer_range), "nice": False}
    y = {"field": "值", "type": "quantitative", "scale": y_scale, "title": None}
    if pct:
        y["axis"] = {"format": ".0%"}
    encoding = {
        "x": x, "y": y, "color": color,
        "tooltip": [{"field": "序列"}, {"field": "层"},
                    {"field": "值", "type": "quantitative", "format": ".1%" if pct else ".4g"}],
    }
    if dashes:
        encoding["strokeDash"] = {
            **color, "scale": {"domain": list(colors), "range": [dashes[label] for label in colors]},
        }
    layers = [{"mark": {"type": "line", "point": True, "strokeWidth": 2.4}, "encoding": encoding}]
    if reference is not None:
        layers.insert(0, {
            "mark": {"type": "rule", "strokeDash": [4, 4], "color": "#888888"},
            "encoding": {"y": {"datum": reference}},
        })
    _render_vega(data, {"layer": layers, "height": 245})


def _grouped_bar(data, colors, x_order):
    if not data:
        st.info(NO_POINTS)
        return
    _render_vega(data, {
        "height": 260,
        "mark": "bar",
        "encoding": {
            "x": {"field": "区域", "type": "nominal", "sort": x_order, "axis": {"labelAngle": 0}},
            "xOffset": {"field": "序列", "type": "nominal", "sort": list(colors)},
            "y": {"field": "值", "type": "quantitative", "title": None},
            "color": _color_encoding(colors),
            "tooltip": [{"field": "区域"}, {"field": "序列"},
                        {"field": "值", "type": "quantitative", "format": ".4g"}],
        },
    })


def _checkpoint_key(c):
    return c["method"], c["checkpoint"], c["compression"]


def _checkpoint_groups(entries):
    groups, labels = defaultdict(list), {}
    for entry in entries:
        c = entry["condition"]
        key = _checkpoint_key(c)
        groups[key].append(entry)
        labels[key] = f"{c['method'].upper()} · {c['checkpoint']} ({c['compression']})"
    return groups, labels


def _select_k(entries, nonzero=False):
    options = {k_label(e["condition"]) for e in entries}
    if nonzero:
        options.discard("0")
    if not options:
        st.info("当前筛选下暂无对应的干扰档位。")
        return None
    order = sorted(options - {"all"}, key=int, reverse=True)
    if "all" in options:
        order.insert(0, "all")
    return st.selectbox("干扰档位 k", order)


def _select_clock(entries):
    clocks = sorted({entry["condition"]["clock"] for entry in entries})
    if len(clocks) <= 1:
        return entries
    clock = st.selectbox("评估时钟", clocks, index=clocks.index("s"))
    return [entry for entry in entries if entry["condition"]["clock"] == clock]


def _layer_range(entries, default_max):
    last = max((layer["layer"] for entry in entries for layer in entry["layers"]), default=0)
    if last == 0:
        return (0, 0)
    end = last if default_max is None else min(last, default_max)
    return st.slider("层号范围", 0, last, (0, end), format="L%d")


def _value(layer, region, metric):
    if layer is None:
        return None
    if region is not None:
        layer = layer["regions"][region]
    return layer.get(metric) if layer is not None else None


def _layer_chart(title, entries, metrics, layer_range, *, palette="series", reference=None,
                 log=False, pct=False):
    """为层指标生成稳定顺序的系列，保留 full/text 及同图指标的线型区分。"""
    st.markdown(f"**{title}**")
    region_colors = dict(zip(REGIONS, REGION_COLORS, strict=True))
    styles = (([1, 0], [6, 4]), ([2, 3], [8, 3, 2, 3]))
    data, colors, dashes, region_order = [], {}, {}, {}
    for entry in sorted(entries, key=lambda e: (*_checkpoint_key(e["condition"]),
                                                e["condition"]["clock"],
                                                e["condition"]["variant"])):
        c = entry["condition"]
        base = series_label(c)
        for index, (region, field, label) in enumerate(metrics):
            name = f"{base} · {label}" if label else base
            if palette == "region":
                name = f"{label} · {c['variant']}"
                if c["clock"] == "oracle":
                    name += " · Oracle"
                colors[name] = region_colors.get(region, "#666666")
                region_order[name] = index
            else:
                colors[name] = series_color(*_checkpoint_key(c), c["variant"])
            style = 0 if palette == "region" else index % len(styles)
            dashes[name] = styles[style][c["variant"] == "text"]
            data.extend(
                {"序列": name, "层": layer["layer"], "值": _value(layer, region, field)}
                for layer in entry["layers"]
                if layer_range[0] <= layer["layer"] <= layer_range[1]
            )
    if palette == "region":
        # 每个区域的两种对照在图例中相邻。
        colors = {name: colors[name] for name in sorted(colors, key=region_order.__getitem__)}
    _line_chart(data, colors, dashes=dashes, layer_range=layer_range, reference=reference,
                log=log, pct=pct)


def _render_overview(entries, paired):
    k = _select_k(entries)
    if k is None:
        return
    entries = [entry for entry in entries if k_label(entry["condition"]) == k]
    layer_range = _layer_range(entries, 15)
    log = st.checkbox("模长使用对数纵轴")
    pairs = {pair["full"]: pair["l4_l6"] for pair in paired}
    settings = defaultdict(dict)
    for entry in entries:
        c = entry["condition"]
        settings[(*_checkpoint_key(c), c["clock"])][c["variant"]] = entry

    rows = []
    for variants in settings.values():
        full, control = variants.get("full"), variants.get("text")
        c = (full or control)["condition"]
        shallow = pairs.get(full["id"]) if full else None
        jump = full["l6_to_l7"] if full else None
        l7 = next((layer for layer in full["layers"] if layer["layer"] == 7), None) if full else None
        rows.append({
            "Checkpoint": c["checkpoint"], "压缩": c["compression"], "时钟": c["clock"],
            "基座模型": c["model"], "样本数 full": full["samples"] if full else None,
            "样本数 text": control["samples"] if control else None,
            "L4–L6 干扰输出倍率": _value(shallow, DISTRACTOR, "post_o_ratio"),
            **{label: _value(shallow, DISTRACTOR, key)
               for key, label in FACTOR_LABELS.items()},
            "L7−L6 Q 模长比": _value(jump, None, "q_norm_ratio_vs_k0"),
            "L7 Q 逐位置漂移余弦": _value(l7, None, "q_drift_cosine_mean"),
            "L7 问题后缀注意力占比": _value(l7, "question_suffix", "mass"),
        })
    st.caption("L4–L6 的倍率与对数差使用同题 full/text 配对。L6 → L7 跳变与 L7 指标取自 full。")
    st.dataframe(rows, hide_index=True, column_config={
        "L7 问题后缀注意力占比": st.column_config.NumberColumn(format="percent"),
    })

    charts = (
        ("整体投影前 L2", None, "total_pre_o_norm", log, False),
        ("整体投影后 L2", None, "total_post_o_norm", log, False),
        ("干扰区投影后 L2", DISTRACTOR, "post_o_norm", log, False),
        ("问题后缀残差 L2", "question_suffix", "residual_norm", log, False),
        ("干扰区注意力占比 A", DISTRACTOR, "mass", False, True),
        ("干扰区无权 Value 方向偏置", DISTRACTOR, "unweighted_r_bias", False, False),
    )
    for left in range(0, len(charts), 2):
        for col, (title, region, field, log_axis, pct) in zip(
            st.columns(2), charts[left:left + 2], strict=True,
        ):
            with col:
                _layer_chart(title, entries, [(region, field, "")], layer_range,
                             log=log_axis, pct=pct)


def _share_pair(values, top):
    shares = [_value(values, None, f"top{top}_head_share_{variant}") for variant in ("full", "text")]
    return " / ".join("—" if share is None else f"{share:.1%}" for share in shares)


def _render_factors(entries, paired):
    groups, labels = _checkpoint_groups(entries)
    selected = st.selectbox("Checkpoint", sorted(groups), format_func=labels.__getitem__)
    entries = _select_clock(groups[selected])
    k = _select_k(entries, nonzero=True)
    if k is None:
        return
    entries = [entry for entry in entries if k_label(entry["condition"]) == k]
    region = st.selectbox("对照区域", REGIONS, index=REGIONS.index(DISTRACTOR),
                          format_func=REGION_LABELS.__getitem__)
    layer_range = _layer_range(entries, 15)
    by_id = {entry["id"]: entry for entry in entries}
    pair = next((p for p in paired if p["full"] in by_id and p["text"] in by_id), None)

    st.subheader("o_proj 三因子对数归因")
    st.caption("输出模长 = B · G · C。对数差为同题 full/text 的 ln 比值均值。")
    if pair is None:
        st.info("当前条件缺少 full/text 同题配对。")
    else:
        colors = dict(zip(OUTPUT_LOG_LABELS.values(), REGION_COLORS, strict=True))
        st.markdown(f"**{REGION_LABELS[region]} · 逐层对数差**")
        line = [{"序列": label, "层": layer["layer"], "值": _value(layer, region, field)}
                for layer in pair["layers"] if layer_range[0] <= layer["layer"] <= layer_range[1]
                for field, label in OUTPUT_LOG_LABELS.items()]
        _line_chart(line, colors, layer_range=layer_range, reference=0)
        st.markdown("**L4–L6 四区合并对照**")
        bars = [
            {"区域": REGION_LABELS[name], "序列": label, "值": value}
            for name in REGIONS for field, label in FACTOR_LABELS.items()
            if (value := _value(pair["l4_l6"], name, field)) is not None
        ]
        _grouped_bar(bars, {label: colors[label] for label in FACTOR_LABELS.values()},
                     list(REGION_LABELS.values()))

    st.subheader("投影前注意力几何")
    geometry = (
        ("注意力占比 A", [("mass", "")], True),
        ("Value 模长", [("s_attn", "加权 S"), ("unweighted_v_norm", "无权")], False),
        ("Value 方向同向性", [("r_attn", "加权 R"), ("unweighted_r_bias", "无权")], False),
        ("逐头输出集中度", [("top1_head_share", "Top 1"), ("top4_head_share", "Top 4")], True),
    )
    for left in range(0, len(geometry), 2):
        for col, (title, fields, pct) in zip(st.columns(2), geometry[left:left + 2], strict=True):
            with col:
                _layer_chart(title, entries, [(region, field, label) for field, label in fields],
                             layer_range, pct=pct)

    st.subheader("完整归因表")
    if pair is None:
        st.info("当前筛选下暂无归因数据。")
        return
    st.caption("L4–L6 合并三层配对。Top 1 与 Top 4 按 full / text 顺序显示。")
    layers = {layer["layer"]: layer for layer in pair["layers"]}
    table_layers = [(f"L{layer}", layers.get(layer)) for layer in range(4, 8)]
    table_layers.append(("L4–L6", pair["l4_l6"]))
    rows = []
    for layer_label, layer in table_layers:
        for name in REGIONS:
            values = layer["regions"][name] if layer is not None else None
            rows.append({
                "层": layer_label, "区域": REGION_LABELS[name],
                "有效/全部配对": f"{values['positive_pairs']}/{values['pairs']}" if values else "—",
                "输出倍率": _value(values, None, "post_o_ratio"),
                "因子乘积倍率": _value(values, None, "factor_ratio"),
                **{label: _value(values, None, field) for field, label in FACTOR_LABELS.items()},
                "Top 1": _share_pair(values, 1), "Top 4": _share_pair(values, 4),
            })
    st.dataframe(rows, hide_index=True)


def _region_metrics(field):
    return [(region, field, REGION_LABELS[region]) for region in REGIONS]


def _jump_table(entries):
    """展开浅层观测与汇总中按同题计算的 L7−L6 差值。"""
    rows = []
    for entry in entries:
        layers = [(f"L{layer['layer']}", layer) for layer in entry["layers"]
                  if 4 <= layer["layer"] <= 8]
        if entry["l6_to_l7"] is not None:
            layers.append(("L7−L6", entry["l6_to_l7"]))
        for label, layer in layers:
            row = {
                "条件": series_label(entry["condition"]),
                "层": label,
                "整体 LSE": _value(layer, None, "lse_all"),
            }
            for region in REGIONS:
                for field, metric_label in (("lse", "LSE"), ("eff_per_token_logit", "逐词有效 logit")):
                    row[f"{REGION_LABELS[region]} {metric_label}"] = _value(layer, region, field)
            row.update({
                "干扰投影 L2": _value(layer, "distractor_soft", "post_o_norm"),
                "Q 逐位置漂移余弦": _value(layer, None, "q_drift_cosine_mean"),
                "T 漂移余弦": _value(layer, None, "q_drift_cosine_last"),
                "Q 模长比": _value(layer, None, "q_norm_ratio_vs_k0"),
                "Q 内部余弦": _value(layer, None, "q_intra_cosine"),
            })
            rows.append(row)
    st.subheader("L4–L8 与 L7−L6 跳变详情")
    if rows:
        st.caption("L7−L6 对同题两层均可观测的值求差，再取题间均值。")
        st.dataframe(rows, hide_index=True)
    else:
        st.info("当前筛选下暂无 L4–L8 观测。")


def _render_jump(entries):
    """比较跨模型的 Q 漂移，并细看一个 checkpoint 的残差与打分。"""
    groups, labels = _checkpoint_groups(entries)
    checkpoints = st.multiselect(
        "选择 checkpoint", list(groups), default=list(groups), format_func=labels.__getitem__
    )
    if not checkpoints:
        st.info("请选择至少一个 checkpoint。")
        return
    selected = _select_clock([entry for checkpoint in checkpoints for entry in groups[checkpoint]])
    k = _select_k(selected)
    selected = [entry for entry in selected if k_label(entry["condition"]) == k]
    available, _ = _checkpoint_groups(selected)
    checkpoint = st.selectbox("四区细看 checkpoint", list(available), format_func=labels.__getitem__)
    focus = available[checkpoint]
    layer_range = _layer_range(selected, 12)
    log = st.checkbox("残差模长使用对数坐标")

    left, right = st.columns(2)
    with left:
        _layer_chart(
            "Q 模长比（相对 k=0）", selected,
            ((None, "q_norm_ratio_vs_k0", "Q 模长比"),), layer_range, reference=1,
        )
    with right:
        _layer_chart(
            "Q 漂移余弦（相对 k=0）", selected,
            ((None, "q_drift_cosine_mean", "Q 逐位置平均"),
             (None, "q_drift_cosine_last", "末位词元 T")), layer_range,
        )
    left, right = st.columns(2)
    with left:
        _layer_chart(
            "四区残差流模长", focus, _region_metrics("residual_norm"),
            layer_range, palette="region", log=log,
        )
    with right:
        _layer_chart(
            "Q 内部余弦", selected, ((None, "q_intra_cosine", "Q 内部余弦"),), layer_range,
        )
    left, right = st.columns(2)
    with left:
        _layer_chart(
            "整体与四区 LSE", focus, [(None, "lse_all", "整体"), *_region_metrics("lse")],
            layer_range, palette="region",
        )
    with right:
        _layer_chart(
            "四区逐词有效 logit", focus, _region_metrics("eff_per_token_logit"),
            layer_range, palette="region",
        )
    _jump_table(selected)


def _stacked_mass(entry):
    """按固定区域顺序展示原始注意力占比。"""
    data = []
    for layer in entry["layers"]:
        for order, region in enumerate(REGIONS):
            mass = _value(layer, region, "mass")
            if mass is not None:
                data.append({
                    "层号": layer["layer"], "区域": REGION_LABELS[region], "顺序": order,
                    "注意力占比": mass,
                })
    if not data:
        st.info("当前条件暂无有效的四区注意力占比。")
        return
    _render_vega(data, {
        "mark": "bar",
        "height": 260,
        "encoding": {
            "x": {
                "field": "层号", "type": "ordinal",
                "axis": {"labelAngle": 0, "labelExpr": "'L' + datum.label"},
            },
            "y": {
                "field": "注意力占比", "type": "quantitative", "stack": "zero",
                "scale": {"domain": [0, 1]}, "axis": {"format": ".0%"},
            },
            "color": {
                "field": "区域", "type": "nominal",
                "scale": {"domain": [REGION_LABELS[region] for region in REGIONS],
                          "range": REGION_COLORS},
                "legend": {"orient": "top", "title": None},
            },
            "order": {"field": "顺序", "type": "quantitative", "sort": "ascending"},
            "tooltip": [
                {"field": "层号"}, {"field": "区域"},
                {"field": "注意力占比", "type": "quantitative", "format": ".1%"},
            ],
        },
    })


HEAD_METRIC_LABELS = {
    "head_post_norm": "投影后 L2",
    "head_pre_norm": "投影前 L2",
    "head_mass": "注意力占比 A",
    "head_s_attn": "加权 Value 模长 S",
    "head_r_attn": "加权 Value 同向性 R",
}


def _head_points(records, metric):
    """按层和 Query Head 对有效题目取均值。"""
    values = defaultdict(list)
    for row in records.values():
        for layer in row["layers"]:
            per_head = _value(layer, "distractor_soft", metric)
            if per_head is not None:
                for head, value in enumerate(per_head):
                    if value is not None:
                        values[(layer["layer"], head)].append(value)
    return [{"层号": layer, "Query Head": head, "均值": fmean(group), "样本数": len(group)}
            for (layer, head), group in sorted(values.items())]


def _head_heatmap(data, metric, upper):
    if not data:
        st.info("当前条件暂无干扰区逐头记录。")
        return
    fmt = ".1%" if metric == "head_mass" else ".4g"
    _render_vega(data, {
        "mark": "rect",
        "height": 360,
        "encoding": {
            "x": {
                "field": "层号", "type": "ordinal",
                "axis": {"labelAngle": 0, "labelExpr": "'L' + datum.label"},
            },
            "y": {"field": "Query Head", "type": "ordinal"},
            "color": {
                "field": "均值", "type": "quantitative", "title": HEAD_METRIC_LABELS[metric],
                "scale": {"domain": [0, upper], "scheme": "viridis"},
                "legend": {"format": fmt},
            },
            "tooltip": [
                {"field": "层号"}, {"field": "Query Head"}, {"field": "样本数"},
                {"field": "均值", "type": "quantitative", "format": fmt},
            ],
        },
    })


def _render_question(entries, records, layer_range):
    st.subheader("逐题下钻")
    question_ids = sorted({qid for records_for_entry in records.values() for qid in records_for_entry})
    if not question_ids:
        st.info("当前筛选下暂无可浏览的逐题记录。")
        return
    question_id = st.selectbox("题目 question_id", question_ids)
    matches = [(entry, records[entry["id"]][question_id]) for entry in entries
               if question_id in records[entry["id"]]]
    for col, (entry, row) in zip(st.columns(len(matches)), matches, strict=True):
        with col:
            st.markdown(f"**{entry['condition']['variant']}**")
            context = row["context"]
            st.caption(" · ".join(f"{key} = {context[key]}" for key in ("memory_tokens", "encoder_tokens")
                                  if key in context))
            st.json(context, expanded=False)

    question_entries = [{**entry, "layers": row["layers"], "samples": 1} for entry, row in matches]
    charts = (
        ("整体投影后 L2", None, "total_post_o_norm"),
        ("干扰区投影后 L2", "distractor_soft", "post_o_norm"),
        ("干扰区注意力占比", "distractor_soft", "mass"),
        ("Q 模长比（相对 k=0）", None, "q_norm_ratio_vs_k0"),
    )
    for start in range(0, len(charts), 2):
        for col, (title, region, field) in zip(st.columns(2), charts[start:start + 2], strict=True):
            with col:
                _layer_chart(
                    title, question_entries, ((region, field, title),), layer_range,
                    pct=field == "mass", reference=1 if field == "q_norm_ratio_vs_k0" else None,
                )


def _render_diagnostics(entries, dashboard):
    """展示四区构成，并在逐题数据可用时开放逐头与题目下钻。"""
    groups, labels = _checkpoint_groups(entries)
    checkpoint = st.selectbox("选择 checkpoint", list(groups), format_func=labels.__getitem__)
    selected = _select_clock(groups[checkpoint])
    k = _select_k(selected)
    selected = [entry for entry in selected if k_label(entry["condition"]) == k]
    by_variant = {entry["condition"]["variant"]: entry for entry in selected}
    layer_range = _layer_range(selected, None)

    st.subheader("四区注意力占比")
    for col, variant in zip(st.columns(2), ("full", "text"), strict=True):
        with col:
            st.markdown(f"**{variant}**")
            if variant in by_variant:
                filtered_layers = [layer for layer in by_variant[variant]["layers"]
                                   if layer_range[0] <= layer["layer"] <= layer_range[1]]
                _stacked_mass({**by_variant[variant], "layers": filtered_layers})
            else:
                st.info(f"当前档位暂无 {variant} 条件。")
    _layer_chart(
        "四区投影后输出模长", selected, _region_metrics("post_o_norm"), layer_range, palette="region",
    )

    if not dashboard["has_records"]:
        st.info("当前为汇总模式。传入含 records.jsonl 的完整产物目录即可查看逐头热力图与逐题下钻。")
        return
    records = {entry["id"]: dashboard["records_by_condition"].get(entry["id"], {}) for entry in selected}
    st.subheader("干扰区逐头热力图（跨题均值）")
    metric = st.selectbox(
        "干扰区逐头指标", list(HEAD_METRIC_LABELS),
        format_func=lambda field: f"{HEAD_METRIC_LABELS[field]} ({field})",
    )
    mode = st.radio("热力图模式", ("full", "text", "并排对比"), index=2, horizontal=True)
    variants = ("full", "text") if mode == "并排对比" else (mode,)
    panels = {}
    for variant in variants:
        entry = by_variant.get(variant)
        points = _head_points(records[entry["id"]], metric) if entry else []
        panels[variant] = [point for point in points if layer_range[0] <= point["层号"] <= layer_range[1]]
    upper = max((point["均值"] for points in panels.values() for point in points), default=0) or 1
    for col, (variant, points) in zip(st.columns(len(panels)), panels.items(), strict=True):
        with col:
            st.markdown(f"**{variant}**")
            _head_heatmap(points, metric, upper)
    _render_question(selected, records, layer_range)

def main(argv=None):
    args = parse_args(argv)
    st.set_page_config(page_title="exp2 · 浅层输出模长分解", layout="wide")
    st.title("exp2 · 浅层输出模长与方向同向性分解")

    root = args.input_root.expanduser().resolve()
    raw_mode = root.is_dir() and next(root.rglob("condition.json"), None) is not None
    include_incomplete = True
    if raw_mode:
        include_incomplete = st.sidebar.checkbox("包含正在运行中的条件（实时预览）", value=True)
    if st.sidebar.button("刷新最新磁盘数据"):
        _load_dashboard_cached.clear()

    dashboard = load_dashboard_data(root, include_incomplete)
    entries = dashboard["entries"]
    checkpoints = {(entry["condition"]["method"], entry["condition"]["checkpoint"]) for entry in entries}
    mode = "原始逐题记录" if dashboard["source"] == "records" else "仅汇总报告"
    st.sidebar.caption(
        f"产物路径：`{root}`  \n"
        f"数据源：**{mode}**  \n"
        f"已加载 **{len(checkpoints)}** 个 checkpoint、**{len(entries)}** 个条件  \n"
        f"未完成条件：**{len(dashboard['incomplete_conditions'])}**"
    )
    if not entries:
        st.info("当前产物路径下暂无可展示的实验数据。")
        return

    view = st.sidebar.radio("看板视图", VIEWS)
    if view == VIEWS[0]:
        _render_overview(entries, dashboard["paired"])
    elif view == VIEWS[1]:
        _render_factors(entries, dashboard["paired"])
    elif view == VIEWS[2]:
        _render_jump(entries)
    else:
        _render_diagnostics(entries, dashboard)


if __name__ == "__main__":
    main()
