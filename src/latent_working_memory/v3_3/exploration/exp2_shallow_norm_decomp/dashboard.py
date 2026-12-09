"""浅层输出模长与方向同向性分解的本地 Streamlit 看板。"""

import argparse
from collections import defaultdict
from colorsys import rgb_to_hls
import json
import math
from pathlib import Path
from statistics import fmean

import streamlit as st

from latent_working_memory.dashboard_charts import (
    GROUPED_BAR_CONFIG,
    grouped_bar_x_encoding,
    grouped_bar_x_offset_encoding,
    interactive_line_chart_spec,
    reference_rule_layer,
    render_vega_chart,
    stamp_vega_spec as stamp_vega_spec,
    zero_bar_indicator_layers,
)
from latent_working_memory.v3_3.exploration import REGIONS
from latent_working_memory.v3_3.exploration.exp1_collapse_mechanism.dashboard import (
    BASE_HUES as BASE_HUES,
    REGION_COLORS as REGION_COLORS,
    SDCC_CHECKPOINT as SDCC_CHECKPOINT,
    _hex,
    series_color as series_color,
)
from latent_working_memory.v3_3.exploration.exp2_shallow_norm_decomp import (
    EXPERIMENT_ARTIFACT_ROOT,
    summarize,
)


VIEWS = (
    "总览与跨模型对比",
    "单头分解与投影归因（阶段 1 & 2）",
    "L6 → L7 跳变与 Q 漂移（阶段 3）",
    "四区构成与逐题/逐头诊断",
)
REGION_LABELS = {
    "sink_or_system": "系统头",
    "evidence_soft": "证据区",
    "distractor_soft": "干扰区",
    "question_suffix": "问题后缀 Q",
}
DISTRACTOR = "distractor_soft"
METRIC_HUES = (0.62, 0.08, 0.38, 0.83)
FACTOR_LABELS = {
    "delta_ln_b": "Δln B",
    "delta_ln_g": "Δln G",
    "delta_ln_c": "Δln C",
}
OUTPUT_LOG_LABELS = {
    "delta_ln_b": "Δln B (投影前模长和)",
    "delta_ln_g": "Δln G (o_proj 增益)",
    "delta_ln_c": "Δln C (跨头同向性)",
    "delta_ln_post_o_norm": "Δln ‖oᵖᵒˢᵗ‖₂ (区域投影后总输出)",
}
NO_POINTS = "当前筛选下暂无有效数据点。"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument(
        "--input-root", type=Path, default=EXPERIMENT_ARTIFACT_ROOT,
        help="实验产物根目录或 summary.json 文件",
    )
    return parser.parse_args(argv)


def series_label(c):
    """保留 checkpoint、压缩设置和对照类型，区分 Oracle 与 S。"""
    label = f"{c['method'].upper()} · {c['checkpoint']} ({c['compression']}) · {c['variant']}"
    return f"{label} · Oracle" if c["source"] == "oracle" else label


def distractor_label(c):
    return str(c["distractors"])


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
            for layer in layers.values():
                distractor = layer["regions"][DISTRACTOR]
                if distractor is None:
                    continue
                location = f"{path}: {qid} L{layer['layer']} {DISTRACTOR}"
                if not isinstance(distractor, dict):
                    raise ValueError(f"{location} must be an object or null")
                for metric in HEAD_METRIC_LABELS:
                    if metric not in distractor:
                        raise ValueError(f"{location} missing {metric}")
                    value = distractor[metric]
                    if value is not None and not isinstance(value, list):
                        raise ValueError(f"{location} {metric} must be a list or null")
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
        return Path(name).parent, c["distractors"] == "all", c["distractors"], c["variant"]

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
    render_vega_chart(data, spec)


def _color_encoding(colors):
    domain = list(colors)
    return {
        "field": "序列", "type": "nominal",
        "scale": {"domain": domain, "range": list(colors.values())},
        "legend": {"orient": "top", "title": None, "values": domain, "labelLimit": 0},
    }


def _reference_line(axis, value):
    return reference_rule_layer(axis, value)


def _line_chart(data, colors, *, dashes=None, layer_range=None, reference=None, log=False, pct=False,
                y_title=None, y_domain=None, x_ref=None):
    data = [row for row in data if row["值"] is not None and math.isfinite(row["值"])
            and (not log or row["值"] > 0)]
    if not data:
        st.info(NO_POINTS)
        return
    present = {row["序列"] for row in data}
    colors = {label: color for label, color in colors.items() if label in present}
    y_scale = {"type": "log"} if log else {"zero": False}
    if not log and (y_domain is not None or pct):
        y_scale["domain"] = list(y_domain) if y_domain is not None else [0, 1]
    x = {
        "field": "层", "type": "quantitative", "title": "层号",
        "axis": {"tickMinStep": 1, "format": "d", "labelExpr": "'L' + datum.label"},
    }
    if layer_range and layer_range[0] != layer_range[1]:
        x["scale"] = {"domain": list(layer_range), "nice": False}
    y = {"field": "值", "type": "quantitative", "scale": y_scale, "title": y_title}
    if pct:
        y["axis"] = {"format": ".0%"}
    tooltip = [
        {"field": "序列"},
        {"field": "层", "type": "quantitative", "format": "d"},
        {"field": "值", "type": "quantitative", "format": ".1%" if pct else ".4g"},
    ]
    y_references = (reference,) if reference is not None else ()
    x_references = ()
    if x_ref is not None and layer_range is not None and layer_range[0] <= x_ref <= layer_range[1]:
        x_references = (x_ref,)
    spec = interactive_line_chart_spec(
        x=x,
        y=y,
        colors=colors,
        dashes=dashes or None,
        tooltip=tooltip,
        x_references=x_references,
        y_references=y_references,
    )
    _render_vega(data, spec)


def _grouped_bar(data, colors, x_order, y_title=None, reference=None):
    if not data:
        st.info(NO_POINTS)
        return
    x = grouped_bar_x_encoding({
        "field": "区域", "type": "nominal", "sort": x_order,
        "axis": {"labelAngle": 0, "title": None},
    })
    x_offset = grouped_bar_x_offset_encoding({"field": "序列", "type": "nominal", "sort": list(colors)})
    color = _color_encoding(colors)
    tooltip = [
        {"field": "区域"}, {"field": "序列"},
        {"field": "值", "type": "quantitative", "format": ".4g"},
    ]
    bar = {
        "mark": "bar",
        "encoding": {
            "x": x,
            "xOffset": x_offset,
            "y": {"field": "值", "type": "quantitative", "title": y_title},
            "color": color,
            "tooltip": tooltip,
        },
    }
    layers = [_reference_line("y", reference)] if reference is not None else []
    layers.append(bar)
    layers.extend(zero_bar_indicator_layers(x, x_offset, "值", color, tooltip=tooltip))
    _render_vega(data, {
        "height": 260, "layer": layers, "resolve": {"legend": {"color": "independent"}},
        "config": GROUPED_BAR_CONFIG,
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


def _select_distractors(entries, nonzero=False):
    options = {distractor_label(e["condition"]) for e in entries}
    if nonzero:
        options.discard("0")
    if not options:
        st.info("当前筛选下暂无对应的干扰会话数。")
        return None
    order = sorted(options - {"all"}, key=int, reverse=True)
    if "all" in options:
        order.insert(0, "all")
    return st.selectbox("干扰会话数 D", order)


def _select_source(entries):
    sources = sorted({entry["condition"]["source"] for entry in entries})
    if len(sources) <= 1:
        return entries
    source = st.selectbox("数据来源", sources, index=sources.index("s"))
    return [entry for entry in entries if entry["condition"]["source"] == source]


def _layer_range(entries, default_max):
    last = max((layer["layer"] for entry in entries for layer in entry["layers"]), default=0)
    if last == 0:
        return (0, 0)
    end = last if default_max is None else min(last, default_max)
    return st.slider("层号范围", 0, last, (0, end), format="L%d")


def _value(layer, region, metric):
    if layer is None:
        return None
    if callable(metric):
        return metric(layer, region)
    if region is not None:
        layer = layer["regions"][region]
    return layer.get(metric) if layer is not None else None


def _layer_chart(title, entries, metrics, layer_range, *, palette="series", reference=None,
                 log=False, pct=False, caption=None, y_title=None, y_domain=None, x_ref=None):
    """为层指标生成稳定顺序的系列，保留 full/text 及同图指标的线型区分。"""
    st.markdown(f"**{title}**")
    if caption:
        st.caption(caption)
    region_colors = dict(zip(REGIONS, REGION_COLORS, strict=True))
    styles = (([1, 0], [6, 4]), ([2, 3], [8, 3, 2, 3]))
    compact = palette in ("region", "metric")
    data, colors, dashes, metric_order = [], {}, {}, {}
    for entry in sorted(entries, key=lambda e: (*_checkpoint_key(e["condition"]),
                                                e["condition"]["source"],
                                                e["condition"]["variant"])):
        c = entry["condition"]
        base = series_label(c)
        control = c["variant"] == "text"
        for index, (region, field, label) in enumerate(metrics):
            name = f"{base} · {label}" if label else base
            if compact:
                name = f"{label} · {c['variant']}"
                if c["source"] == "oracle":
                    name += " · Oracle"
                metric_order[name] = index
            if palette == "metric":
                colors[name] = _hex(METRIC_HUES[index], 0.66 if control else 0.40)
            elif palette == "region":
                color = region_colors.get(region, "#666666")
                if control:
                    hue, lightness, saturation = rgb_to_hls(
                        *(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))
                    )
                    color = _hex(hue, lightness + (1 - lightness) * 0.35, saturation)
                colors[name] = color
            else:
                colors[name] = series_color(*_checkpoint_key(c), c["variant"])
            style = 0 if compact else index % len(styles)
            dashes[name] = styles[style][control]
            data.extend(
                {"序列": name, "层": layer["layer"], "值": _value(layer, region, field)}
                for layer in entry["layers"]
                if layer_range[0] <= layer["layer"] <= layer_range[1]
            )
    if compact:
        colors = {name: colors[name] for name in sorted(colors, key=metric_order.__getitem__)}
    _line_chart(data, colors, dashes=dashes, layer_range=layer_range, reference=reference,
                log=log, pct=pct, y_title=y_title, y_domain=y_domain, x_ref=x_ref)


def _render_overview(entries, paired):
    distractor_col, layer_col, log_col = st.columns((1, 2, 1))
    with distractor_col:
        distractors = _select_distractors(entries)
    if distractors is None:
        return
    entries = [entry for entry in entries if distractor_label(entry["condition"]) == distractors]
    with layer_col:
        layer_range = _layer_range(entries, 15)
    log = log_col.checkbox("模长使用对数纵轴")
    pairs = {pair["full"]: pair["l4_l6"] for pair in paired}
    settings = defaultdict(dict)
    for entry in entries:
        c = entry["condition"]
        settings[(*_checkpoint_key(c), c["source"])][c["variant"]] = entry

    rows = []
    for variants in settings.values():
        full, control = variants.get("full"), variants.get("text")
        c = (full or control)["condition"]
        shallow = pairs.get(full["id"]) if full else None
        jump = full["l6_to_l7"] if full else None
        l7 = next((layer for layer in full["layers"] if layer["layer"] == 7), None) if full else None
        rows.append({
            "Checkpoint": c["checkpoint"], "压缩": c["compression"], "来源": c["source"],
            "基座模型": c["model"], "样本数 full": full["samples"] if full else None,
            "样本数 text": control["samples"] if control else None,
            "L4–L6 干扰输出倍率": _value(shallow, DISTRACTOR, "post_o_ratio"),
            **{label: _value(shallow, DISTRACTOR, key)
               for key, label in FACTOR_LABELS.items()},
            "L7−L6 Q 模长比": _value(jump, None, "q_norm_ratio_vs_d0"),
            "L7 Q 逐位置漂移余弦": _value(l7, None, "q_drift_cosine_mean"),
            "L7 问题后缀注意力占比": _value(l7, "question_suffix", "mass"),
        })
    st.caption(
        "L4–L6 倍率与对数差为阶段 2 的同题 full/text 配对统计。"
        "L7−L6 的 Q 模长比差值和 L7 的 Q 漂移余弦属于阶段 3，"
        "L7 问题后缀注意力占比属于阶段 1，三项均取自 full。"
    )
    st.dataframe(rows, hide_index=True, column_config={
        "L7 问题后缀注意力占比": st.column_config.NumberColumn(format="percent"),
    })

    st.caption("同色系区分 checkpoint；深色实线 = full（软干扰），浅色虚线 = text（等长普通 token 对照）。")
    output_charts = (
        (
            "整体投影前平均模长", None, "total_pre_o_norm", "逐头平均 L2 模长",
            "末位 token T 读取整个可见序列后的投影前输出，逐查询头取 L2 模长再平均。",
            {"log": log},
        ),
        (
            "整体投影后输出模长", None, "total_post_o_norm", "整体输出 L2 模长",
            "末位 token T 经 `o_proj` 后的整体注意力输出 L2 模长，包含投影偏置。",
            {"log": log},
        ),
        (
            "干扰区 · 投影后输出模长", DISTRACTOR, "post_o_norm", "区域输出 L2 模长",
            r"阶段 2 的 $\|\mathbf o_r^{\mathrm{post}}\|_2$，衡量干扰区写入 T 的合并输出幅度。",
            {"log": log},
        ),
        (
            "问题后缀 Q · 残差流模长", "question_suffix", "residual_norm", "平均残差 L2 模长",
            "阶段 3 在每层 `input_layernorm` 前对 Q 各位置的残差向量取 L2 模长并平均。",
            {"log": log},
        ),
    )
    stage1_charts = (
        (
            "区域注意力占比", "mass", "注意力占比",
            r"$\bar A_r$ 为查询头平均的区域注意力份额，越高表示干扰区分得的权重越多。",
            {"pct": True, "y_domain": (0, 1)},
        ),
        (
            "区域加权 Value 模长", "s_attn", "加权 Value 模长",
            r"$\bar S_r^{\mathrm{attn}}$ 为查询头平均的加权 Value 模长，反映 T 所读位置的典型幅度。",
            {"log": log},
        ),
        (
            "区域加权 Value 同向性", "r_attn", "加权 Value 同向性",
            r"$\bar R_r^{\mathrm{attn}}$ 衡量注意力加权后 Value 的方向一致程度，越接近 1 抵消越少。",
            {"y_domain": (0, 1)},
        ),
        (
            "区域无权 Value 方向偏置比", "unweighted_r_bias", "无权 Value 方向偏置比",
            r"$\bar R_r^{\mathrm{unw}}$ 按 KV 头平均区域内等权 Value 的同向性，反映区域自带的方向偏置。",
            {"y_domain": (0, 1)},
        ),
    )
    for section, charts in (
        ("全局输出与残差总览", output_charts),
        ("跨模型阶段 1 干扰区核心对照", [
            (f"干扰区 · {title}", DISTRACTOR, field, y_title, caption, options)
            for title, field, y_title, caption, options in stage1_charts
        ]),
    ):
        st.subheader(section)
        for left in range(0, len(charts), 2):
            for col, (title, region, field, y_title, caption, options) in zip(
                st.columns(2), charts[left:left + 2], strict=True,
            ):
                with col:
                    _layer_chart(
                        f"{title} ({field})", entries, [(region, field, "")], layer_range,
                        caption=caption, y_title=y_title, **options,
                    )


def _share_pair(values, top):
    shares = [_value(values, None, f"top{top}_head_share_{variant}") for variant in ("full", "text")]
    return " / ".join("—" if share is None else f"{share:.1%}" for share in shares)


def _norm_ratio(layer, region):
    weighted = _value(layer, region, "s_attn")
    unweighted = _value(layer, region, "unweighted_v_norm")
    if weighted is None or unweighted in (None, 0) or not all(map(math.isfinite, (weighted, unweighted))):
        return None
    ratio = weighted / unweighted
    return ratio if math.isfinite(ratio) else None


def _alignment_difference(layer, region):
    weighted = _value(layer, region, "r_attn")
    unweighted = _value(layer, region, "unweighted_r_bias")
    if weighted is None or unweighted is None or not all(map(math.isfinite, (weighted, unweighted))):
        return None
    difference = weighted - unweighted
    return difference if math.isfinite(difference) else None


def _render_value_comparisons(entries, region, layer_range, log):
    label = REGION_LABELS[region]
    left, right = st.columns(2)
    with left:
        _layer_chart(
            f"{label} · Value 模长对照：区域加权 (s_attn) vs 区域无权 (unweighted_v_norm)",
            entries, ((region, "s_attn", "加权模长"), (region, "unweighted_v_norm", "无权模长")),
            layer_range, palette="metric", log=log, y_title="Value 模长",
            caption=(
                r"$\bar S_r^{\mathrm{attn}}$ 衡量查询头注意力加权后所读位置的典型模长，"
                r"$\bar V_r^{\mathrm{unw}}$ 为所有实际位置等权统计的 KV 头平均模长。"
                "加权曲线高于无权曲线时，注意力偏向高模长位置。"
            ),
        )
    with right:
        _layer_chart(
            f"{label} · Value 同向性对照：区域加权 (r_attn) vs 区域无权 (unweighted_r_bias)",
            entries, ((region, "r_attn", "加权同向性"), (region, "unweighted_r_bias", "无权方向偏置比")),
            layer_range, palette="metric", y_title="Value 同向性", y_domain=(0, 1),
            caption=(
                r"$\bar R_r^{\mathrm{attn}}$ 为加权 Value 的方向一致程度，"
                r"$\bar R_r^{\mathrm{unw}}$ 为 KV 头内等权 Value 的方向偏置比。"
                "两者越接近 1，各位置的 Value 向量抵消越少。"
            ),
        )


def _render_factors(entries, paired):
    groups, labels = _checkpoint_groups(entries)
    checkpoint_col, distractor_col, region_col = st.columns((3, 1, 1))
    selected = checkpoint_col.selectbox("Checkpoint", sorted(groups), format_func=labels.__getitem__)
    with distractor_col:
        entries = _select_source(groups[selected])
        distractors = _select_distractors(entries, nonzero=True)
    if distractors is None:
        return
    entries = [entry for entry in entries if distractor_label(entry["condition"]) == distractors]
    region = region_col.selectbox(
        "对照区域", REGIONS, index=REGIONS.index(DISTRACTOR), format_func=REGION_LABELS.__getitem__,
    )
    layer_col, log_col = st.columns((3, 1))
    with layer_col:
        layer_range = _layer_range(entries, 15)
    log = log_col.checkbox("模长使用对数纵轴")
    label = REGION_LABELS[region]

    st.subheader("阶段 1：单头读出分解与 Value 几何特征")
    st.caption(
        r"单头读出满足 $\|\mathbf o_{h,r}\|_2 = A_{h,r} S^{\mathrm{attn}}_{h,r} R^{\mathrm{attn}}_{h,r}$。"
        "对照图以蓝、橙区分指标，同色系深色实线表示 full，浅色虚线表示 text。"
    )
    left, right = st.columns(2)
    with left:
        _layer_chart(
            f"{label} · 区域注意力占比 (mass)", entries, ((region, "mass", "注意力占比"),),
            layer_range, palette="metric", pct=True, y_domain=(0, 1), y_title="注意力占比",
            caption=r"$\bar A_r$ 为分配给该区域的注意力份额，按查询头取均值。",
        )
    with right:
        _layer_chart(
            f"{label} · 区域投影前平均模长 (pre_o_norm)", entries,
            ((region, "pre_o_norm", "投影前平均模长"),), layer_range,
            palette="metric", log=log, y_title="平均输出 L2 模长",
            caption=r"$\bar O^{\mathrm{pre}}_r = B_r / H_q$ 为各查询头进入 `o_proj` 前的区域读出模长均值。",
        )
    _render_value_comparisons(entries, region, layer_range, log)

    left, right = st.columns(2)
    with left:
        _layer_chart(
            f"{label} · Value 模长加权/无权比 (s_attn / unweighted_v_norm)", entries,
            ((region, _norm_ratio, "模长加权/无权比"),), layer_range,
            palette="metric", reference=1, y_title="加权 / 无权比",
            caption=(
                r"$\bar S_r^{\mathrm{attn}} / \bar V_r^{\mathrm{unw}}$ 大于 1 时注意力偏向高模长位置，"
                "接近 1 时读出幅度主要由区域整体尺度决定，小于 1 时注意力偏向低模长位置。"
            ),
        )
    with right:
        _layer_chart(
            f"{label} · Value 同向性加权−无权差 (r_attn − unweighted_r_bias)", entries,
            ((region, _alignment_difference, "同向性加权−无权差"),), layer_range,
            palette="metric", reference=0, y_title="加权 − 无权差",
            caption=(
                r"$\bar R_r^{\mathrm{attn}} - \bar R_r^{\mathrm{unw}}$ 大于 0 时注意力增强方向一致性，"
                "接近 0 时同向性主要由原始 Value 偏置决定。"
            ),
        )
    with st.expander("展开：阶段 1 逐层数值对照表（full vs text）", expanded=False):
        fields = ("mass", "pre_o_norm", "s_attn", "unweighted_v_norm", "r_attn", "unweighted_r_bias")
        rows = [
            {
                "层号": f"L{layer['layer']}", "条件": entry["condition"]["variant"],
                **{field: _value(layer, region, field) for field in fields},
                "模长加权/无权比": _norm_ratio(layer, region),
                "同向性加权−无权差": _alignment_difference(layer, region),
            }
            for entry in entries for layer in entry["layers"]
            if layer_range[0] <= layer["layer"] <= layer_range[1]
        ]
        rows.sort(key=lambda row: (int(row["层号"][1:]), row["条件"]))
        st.dataframe(rows, hide_index=True, column_config={
            "mass": st.column_config.NumberColumn(format="percent"),
        })

    by_id = {entry["id"]: entry for entry in entries}
    pair = next((p for p in paired if p["full"] in by_id and p["text"] in by_id), None)
    st.subheader("阶段 2：多头输出时的放大归因与头分布")
    st.caption(
        r"$\|\mathbf o_r^{\mathrm{post}}\|_2 = B_r G_r C_r$，"
        r"$\Delta\ln\|\mathbf o_r^{\mathrm{post}}\|_2 = \Delta\ln B_r + \Delta\ln G_r + \Delta\ln C_r$。"
        "按同题同层对 full/text 取自然对数差，再对有效配对取平均。"
    )
    if pair is None:
        st.info("当前条件缺少 full/text 同题配对。")
    else:
        colors = dict(zip(OUTPUT_LOG_LABELS.values(), REGION_COLORS, strict=True))
        left, right = st.columns(2)
        with left:
            st.markdown(f"**{label} · 逐层三因子对数差 (Δln B / Δln G / Δln C / Δln post_o_norm)**")
            st.caption("每层正值表示 full 提高该因子或合并输出的模长倍率，负值表示降低倍率。")
            line = [
                {"序列": series, "层": layer["layer"], "值": _value(layer, region, field)}
                for layer in pair["layers"] if layer_range[0] <= layer["layer"] <= layer_range[1]
                for field, series in OUTPUT_LOG_LABELS.items()
            ]
            _line_chart(line, colors, layer_range=layer_range, reference=0, y_title="Δln (full / text)")
        with right:
            st.markdown("**L4–L6 四区三因子对数差对照 (Δln B / Δln G / Δln C)**")
            st.caption("各区域合并 L4–L6 的有效配对，用于比较放大或抵消主要发生在哪个因子。")
            bars = [
                {"区域": REGION_LABELS[name], "序列": OUTPUT_LOG_LABELS[field], "值": value}
                for name in REGIONS for field in FACTOR_LABELS
                if (value := _value(pair["l4_l6"], name, field)) is not None
            ]
            _grouped_bar(
                bars, {OUTPUT_LOG_LABELS[field]: colors[OUTPUT_LOG_LABELS[field]] for field in FACTOR_LABELS},
                list(REGION_LABELS.values()), reference=0, y_title="L4–L6 平均 Δln",
            )

    left, right = st.columns(2)
    with left:
        _layer_chart(
            f"{label} · 区域投影后输出模长 (post_o_norm)", entries,
            ((region, "post_o_norm", "投影后输出模长"),), layer_range,
            palette="metric", log=log, y_title="区域输出 L2 模长",
            caption=r"$\|\mathbf o_r^{\mathrm{post}}\|_2$ 为各头经 `o_proj` 投影并相加后的区域输出模长。",
        )
    with right:
        _layer_chart(
            f"{label} · 投影后逐头输出集中度 (top1_head_share vs top4_head_share)", entries,
            ((region, "top1_head_share", "Top 1"), (region, "top4_head_share", "Top 4")),
            layer_range, palette="metric", pct=True, y_domain=(0, 1), y_title="逐头投影模长占比",
            caption=(
                r"最大一项和前四项 $\|\mathbf p_{h,r}\|_2$ 之和分别占全部头投影模长之和的比例。"
                "占比越高，输出越集中于少数头。"
            ),
        )

    if pair is None:
        return
    st.subheader("完整归因表")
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
                for field, metric_label in (("lse", "LSE"), ("eff_per_token_logit", "逐 token 有效 logit")):
                    row[f"{REGION_LABELS[region]} {metric_label}"] = _value(layer, region, field)
            row.update({
                "干扰区投影后输出模长": _value(layer, DISTRACTOR, "post_o_norm"),
                "Q 逐位置漂移余弦": _value(layer, None, "q_drift_cosine_mean"),
                "末位 token T 漂移余弦": _value(layer, None, "q_drift_cosine_last"),
                "Q 模长比": _value(layer, None, "q_norm_ratio_vs_d0"),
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
    checkpoint_col, source_col, distractor_col = st.columns([3, 1, 1])
    with checkpoint_col:
        checkpoints = st.multiselect(
            "选择 checkpoint", list(groups), default=list(groups), format_func=labels.__getitem__,
        )
    if not checkpoints:
        st.info("请选择至少一个 checkpoint。")
        return
    with source_col:
        selected = _select_source([entry for checkpoint in checkpoints for entry in groups[checkpoint]])
    with distractor_col:
        distractors = _select_distractors(selected)
    selected = [entry for entry in selected if distractor_label(entry["condition"]) == distractors]
    available, _ = _checkpoint_groups(selected)
    focus_col, range_col, log_col = st.columns([3, 2, 1])
    with focus_col:
        checkpoint = st.selectbox("四区细看 checkpoint", list(available), format_func=labels.__getitem__)
    with range_col:
        layer_range = _layer_range(selected, 12)
    with log_col:
        log = st.checkbox("残差模长使用对数纵轴")
    focus = available[checkpoint]

    st.caption("竖向虚线标记 L6 → L7 的跨层边界。")
    left, right = st.columns(2)
    with left:
        _layer_chart(
            "Q 模长比（相对 D=0） (q_norm_ratio_vs_d0)", selected,
            ((None, "q_norm_ratio_vs_d0", "Q 模长比"),), layer_range, reference=1, x_ref=6.5,
            caption="同题当前 Q 的平均残差流模长除以 D=0 的平均模长。高于 1 表示模长膨胀。",
            y_title="当前 / D=0 模长比",
        )
    with right:
        _layer_chart(
            "Q 漂移余弦 (q_drift_cosine_mean / q_drift_cosine_last)", selected,
            ((None, "q_drift_cosine_mean", "Q 逐位置平均"),
             (None, "q_drift_cosine_last", "末位 token T")), layer_range,
            palette="metric" if len(available) == 1 else "series", reference=1, x_ref=6.5,
            caption="同题同位置相对 D=0 的余弦，分别展示 Q 全部位置的均值与末位 token T。"
                    "越接近 1，方向越接近无干扰基准。",
            y_title="相对 D=0 的余弦",
        )
    left, right = st.columns(2)
    with left:
        _layer_chart(
            "四区残差流模长 (residual_norm)", focus, _region_metrics("residual_norm"),
            layer_range, palette="region", log=log, x_ref=6.5,
            caption="各区域在 `input_layernorm` 前的逐 token L2 模长均值，用于观察哪一区域随深度变大。",
            y_title="残差流平均 L2 模长",
        )
    with right:
        _layer_chart(
            "Q 内部余弦 (q_intra_cosine)", selected, ((None, "q_intra_cosine", "Q 内部余弦"),),
            layer_range, x_ref=6.5, y_title="位置间平均余弦",
            caption="同层 Q 内不同位置的两两余弦均值。值增大表示问题内各位置的隐态方向趋同。",
        )
    left, right = st.columns(2)
    with left:
        _layer_chart(
            "整体与四区注意力得分 LSE (lse_all / lse)", focus,
            [(None, "lse_all", "整体"), *_region_metrics("lse")], layer_range, palette="region",
            x_ref=6.5, y_title="平均 log-sum-exp",
            caption="对全序列或各区域的注意力得分逐头取 log-sum-exp，再对头取均值。"
                    "区域 LSE 越大，对 softmax 分母的竞争权重越高。",
        )
    with right:
        _layer_chart(
            "四区逐 token 有效 logit (eff_per_token_logit)", focus,
            _region_metrics("eff_per_token_logit"), layer_range, palette="region",
            x_ref=6.5, y_title="逐 token 有效 logit",
            caption=r"区域 `lse` 减去区域实际位置数的自然对数 $\ln |\mathcal I_r|$，"
                    "用来比较不同长度区域的单位置注意力吸引力。",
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
                "field": "注意力占比", "type": "quantitative", "title": "区域注意力占比", "stack": "zero",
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
    "head_post_norm": "单头投影后输出模长 ‖p‖₂",
    "head_pre_norm": "单头投影前输出模长 ‖o‖₂",
    "head_mass": "单头注意力占比 A",
    "head_s_attn": "单头加权 Value 模长 S",
    "head_r_attn": "单头加权 Value 同向性 R",
    "kv_head_unweighted_v_norm": "单 KV 头无权 Value 模长 v̄",
    "kv_head_unweighted_r_bias": "单 KV 头无权 Value 同向性 ρ",
}


def _head_axis(metric):
    return ("KV Head", "KV 头") if metric.startswith("kv_head_") else ("Query Head", "查询头")


def _head_points(records, metric):
    """按层和头号对有效题目取均值。"""
    axis, _ = _head_axis(metric)
    values = defaultdict(list)
    for row in records.values():
        for layer in row["layers"]:
            region = layer["regions"][DISTRACTOR]
            per_head = region[metric] if region is not None else None
            if per_head is not None:
                for head, value in enumerate(per_head):
                    if value is not None:
                        values[(layer["layer"], head)].append(value)
    return [{"层号": layer, axis: head, "均值": fmean(group), "样本数": len(group)}
            for (layer, head), group in sorted(values.items())]


def _head_heatmap(data, metric, upper):
    if not data:
        st.info("当前条件暂无干扰区逐头记录。")
        return
    axis, _ = _head_axis(metric)
    fmt = ".1%" if metric == "head_mass" else ".4g"
    _render_vega(data, {
        "mark": "rect",
        "height": 360,
        "encoding": {
            "x": {
                "field": "层号", "type": "ordinal",
                "axis": {"labelAngle": 0, "labelExpr": "'L' + datum.label"},
            },
            "y": {"field": axis, "type": "ordinal"},
            "color": {
                "field": "均值", "type": "quantitative", "title": HEAD_METRIC_LABELS[metric],
                "scale": {"domain": [0, upper], "scheme": "viridis"},
                "legend": {"format": fmt},
            },
            "tooltip": [
                {"field": "层号"}, {"field": axis}, {"field": "样本数"},
                {"field": "均值", "type": "quantitative", "format": fmt},
            ],
        },
    })


def _render_question(entries, records, layer_range, log):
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
    left, right = st.columns(2)
    with left:
        _layer_chart(
            "整体投影后输出模长 (total_post_o_norm)", question_entries,
            [(None, "total_post_o_norm", "整体")], layer_range, palette="metric", log=log,
            caption="本题末位 token T 经 `o_proj` 后含偏置的整体 L2 模长。",
            y_title="整体输出 L2 模长",
        )
    with right:
        _layer_chart(
            "干扰区 · 区域投影后输出模长 (post_o_norm)", question_entries,
            [(DISTRACTOR, "post_o_norm", "干扰区")], layer_range, palette="metric", log=log,
            caption=r"本题干扰区经 `o_proj` 合并多头后的输出模长 $\|\mathbf o_r^{\mathrm{post}}\|_2$。",
            y_title="区域输出 L2 模长",
        )
    left, right = st.columns(2)
    with left:
        _layer_chart(
            "干扰区 · 区域注意力占比 (mass)", question_entries,
            [(DISTRACTOR, "mass", "干扰区")], layer_range, palette="metric", pct=True, y_domain=(0, 1),
            caption=r"本题末位 token T 各查询头分配给干扰区的注意力份额均值 $\bar A_r$。",
            y_title="区域注意力占比",
        )
    with right:
        _layer_chart(
            "Q 模长比（相对 D=0） (q_norm_ratio_vs_d0)", question_entries,
            [(None, "q_norm_ratio_vs_d0", "Q 模长比")], layer_range, palette="metric", reference=1,
            caption="本题当前 Q 的平均残差流模长与 D=0 基准之比。高于 1 表示模长膨胀。",
            y_title="当前 / D=0 模长比",
        )
    _render_value_comparisons(question_entries, DISTRACTOR, layer_range, log)


def _render_diagnostics(entries, dashboard):
    """展示四区构成，并在逐题数据可用时开放逐头与题目下钻。"""
    groups, labels = _checkpoint_groups(entries)
    checkpoint = st.selectbox("选择 checkpoint", list(groups), format_func=labels.__getitem__)
    selected = _select_source(groups[checkpoint])
    distractors = _select_distractors(selected)
    selected = [entry for entry in selected if distractor_label(entry["condition"]) == distractors]
    by_variant = {entry["condition"]["variant"]: entry for entry in selected}
    layer_range = _layer_range(selected, None)
    log = st.checkbox("模长使用对数纵轴")

    st.subheader("四区注意力构成 (mass)")
    st.caption(r"每层堆叠四区的区域注意力占比 $\bar A_r$，总和为 100%。")
    for col, variant in zip(st.columns(2), ("full", "text"), strict=True):
        with col:
            st.markdown(f"**{variant}**")
            if variant in by_variant:
                filtered_layers = [layer for layer in by_variant[variant]["layers"]
                                   if layer_range[0] <= layer["layer"] <= layer_range[1]]
                _stacked_mass({**by_variant[variant], "layers": filtered_layers})
            else:
                st.info(f"当前干扰会话数下暂无 {variant} 条件。")
    st.caption("色相区分四区。同一区域用深色实线表示 full、浅色虚线表示 text。")
    left, right = st.columns(2)
    with left:
        _layer_chart(
            "四区注意力占比 (mass)", selected, _region_metrics("mass"), layer_range,
            palette="region", pct=True, y_domain=(0, 1), y_title="区域注意力占比",
            caption=r"逐区对照末位 token T 的区域注意力占比 $\bar A_r$，观察 full 与 text 的分配差异。",
        )
    with right:
        _layer_chart(
            "四区投影后输出模长 (post_o_norm)", selected, _region_metrics("post_o_norm"),
            layer_range, palette="region", log=log, y_title="区域输出 L2 模长",
            caption=r"对照四区各自经 `o_proj` 合并多头后的输出模长 $\|\mathbf o_r^{\mathrm{post}}\|_2$。",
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
    _, head_label = _head_axis(metric)
    st.caption(f"{HEAD_METRIC_LABELS[metric]} (`{metric}`) 按层和 {head_label} 对有效题目取均值。"
               "full 与 text 共用色标，可直接比较同一层的各头强度。")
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
    _render_question(selected, records, layer_range, log)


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
