"""路线一三步验证实验的本地交互式看板（Streamlit），支持已完成运行与实时进行中预览。"""

import argparse
from collections import defaultdict
from colorsys import hls_to_rgb
import hashlib
import json
from pathlib import Path

import streamlit as st

from benchmarks.longmemeval.data import QUESTION_TYPES
from latent_working_memory.dashboard_charts import (
    GROUPED_BAR_CONFIG,
    grouped_bar_x_encoding,
    grouped_bar_x_offset_encoding,
    interactive_line_chart_spec,
    render_vega_chart,
    stamp_vega_spec as stamp_vega_spec,
    zero_bar_indicator_layers,
)
from latent_working_memory.v3_3.exploration import REGIONS
from latent_working_memory.v3_3.exploration.exp1_collapse_mechanism import (
    EXPERIMENT_ARTIFACT_ROOT,
)
from latent_working_memory.v3_3.exploration.exp1_collapse_mechanism.summarize_results import (
    _cohort, _judgments,
)


DISTRACTOR_ORDER = ("Oracle 0", "D=0", "D=2", "D=4", "D=8", "D=16", "D=32", "D=all")
DISTRACTOR_AXIS = "干扰会话数 D"
REGION_LABELS = {
    "sink_or_system": "系统头 / Sink",
    "evidence_soft": "核心证据软槽",
    "distractor_soft": "无关干扰区",
    "question_suffix": "末尾问题 Q",
}
REGION_COLORS = ["#4c78a8", "#54a24b", "#e45756", "#f58518"]
QUESTION_TYPE_LABELS = {
    "single-session-user": "单会话·用户",
    "single-session-preference": "单会话·偏好",
    "single-session-assistant": "单会话·助手",
    "multi-session": "跨会话",
    "temporal-reasoning": "时间推理",
    "knowledge-update": "知识更新",
}
SDCC_CHECKPOINT = (
    "ctxcomp-semi-dynamic-mean_pooling-doclen=1200to64-ratios=0.5_0.03125-"
    "enc=Qwen3-4B-Instruct-2507-lora-dec=Qwen3-4B-Instruct-2507-lora"
)
BASE_HUES = {
    ("icae", "mistral_7b_ft_icae", "cr4"): 0.62,
    ("icae", "qwen3-4b-instruct-2507_finetune-e2_mem128-cr4", "cr4"): 0.83,
    ("sdcc", SDCC_CHECKPOINT, "dynamic"): 0.08,
    ("sdcc", SDCC_CHECKPOINT, "ratio0.125"): 0.38,
    ("sdcc", SDCC_CHECKPOINT, "ratio0.0625"): 0.50,
}
VARIANT_LABELS = {"full": "原软前缀", "slice": "证据切片剥离", "text": "等长普通文本对照"}
POSITION_LABELS = {
    "chronological": "自然时间序",
    "front": "证据置前",
    "middle": "证据居中",
    "back": "证据置后",
}


def _hex(hue, lightness, saturation=0.68):
    rgb = hls_to_rgb(hue % 1.0, lightness, saturation)
    return "#" + "".join(f"{round(v * 255):02x}" for v in rgb)


def _series_hue(method, checkpoint, compression):
    key = (method, checkpoint, compression)
    if key in BASE_HUES:
        return BASE_HUES[key]
    digest = hashlib.sha256("/".join(key).encode()).digest()
    return int.from_bytes(digest[:2], "big") / 65536


def series_color(
    method, checkpoint, compression, variant="full", demean=False, position="chronological"
):
    """同一 checkpoint 与压缩设置使用同色系不同深浅。"""
    lightness = 0.40
    if variant == "slice":
        lightness = 0.62
    elif variant == "text":
        lightness = 0.66
    elif demean:
        lightness = 0.60
    elif position != "chronological":
        lightness = {"front": 0.36, "middle": 0.50, "back": 0.64}.get(position, 0.52)
    return _hex(_series_hue(method, checkpoint, compression), lightness)


def series_label(c, include_position=False, include_demean=False):
    parts = [f"{c['method'].upper()} · {c['checkpoint']} ({c['compression']})"]
    if c["variant"] != "full":
        parts.append(VARIANT_LABELS[c["variant"]])
    if include_position and c["position"] != "chronological":
        parts.append(POSITION_LABELS[c["position"]])
    if include_demean:
        parts.append("去均值" if c["demean"] else "仅打分校准")
    return " · ".join(parts)


def _select_checkpoint(entries, widget, label, **kwargs):
    groups = defaultdict(list)
    labels = {}
    for entry in entries:
        c = entry["condition"]
        key = (c["method"], c["checkpoint"])
        groups[key].append(entry)
        labels[key] = f"{c['method'].upper()} · {c['checkpoint']} ({c['model']})"
    selected = widget(label, sorted(groups), format_func=labels.__getitem__, **kwargs)
    return groups[selected]


def distractor_label(c):
    if c["source"] == "oracle" and c["distractors"] == 0:
        return "Oracle 0"
    return f"D={c['distractors']}"


def _read_jsonl_safe(path):
    rows = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            rows.append(json.loads(text))
        except json.JSONDecodeError:
            # 实时读取进行中实验时，安全跳过最末尾尚未刷完的半行。
            break
    return rows


def _dir_signature(root, include_incomplete):
    """用文件大小与修改时间生成轻量快照签名，兼顾秒级交互响应与实时落盘自动失效。"""
    sig = []
    for cond_path in sorted(root.rglob("condition.json")):
        directory = cond_path.parent
        complete = (directory / "predictions.jsonl").is_file()
        if not complete and not include_incomplete:
            continue
        files = []
        for name in ("condition.json", "records.jsonl", "predictions.jsonl", "details.jsonl"):
            fp = directory / name
            if fp.is_file():
                st_info = fp.stat()
                files.append((name, st_info.st_size, st_info.st_mtime_ns))
        sig.append((str(directory.relative_to(root)), tuple(files)))
    return tuple(sig)


def _load_entries_uncached(root_str, include_incomplete):
    root = Path(root_str)
    entries = []
    for cond_path in sorted(root.rglob("condition.json")):
        directory = cond_path.parent
        plan_path = directory.parent / "plan.json"
        plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.is_file() else {}
        expected_total = len(plan.get("question_ids", ()))
        complete = (directory / "predictions.jsonl").is_file()
        if not complete and not include_incomplete:
            continue
        rows = _read_jsonl_safe(directory / "records.jsonl")
        if not rows:
            continue
        condition = json.loads(cond_path.read_text(encoding="utf-8"))
        predictions = {row["question_id"]: row["hypothesis"] for row in rows}
        labels = _judgments(directory, predictions) if complete else {}
        groups = defaultdict(list)
        records_by_qid = {}
        for row in rows:
            qid = row["question_id"]
            row_with_judge = {**row, "judge_label": labels.get(qid)}
            records_by_qid[qid] = row_with_judge
            cohort = (
                "locomo"
                if condition["benchmark"] == "locomo"
                else ("guard" if "_abs" in qid else "answerable")
            )
            groups[cohort].append(row)
        cohorts = {}
        for cohort, group_rows in groups.items():
            cohorts[cohort], _ = _cohort(group_rows, condition, labels)
        entries.append(
            {
                "id": str(directory.relative_to(root)),
                "directory": directory,
                "condition": condition,
                "complete": complete,
                "done_count": len(rows),
                "expected_count": expected_total or len(rows),
                "cohorts": cohorts,
                "records": records_by_qid,
            }
        )
    return entries


@st.cache_data(show_spinner="正在加载实验记录...", max_entries=4)
def _load_entries_cached(root_str, include_incomplete, signature):
    return _load_entries_uncached(root_str, include_incomplete)


def load_dashboard_data(input_root, include_incomplete=True):
    """从条件目录加载逐题记录，也可从 summary.json 加载汇总视图。"""
    root = Path(input_root).expanduser().resolve()
    report = root
    if root.is_dir():
        signature = _dir_signature(root, include_incomplete)
        if entries := _load_entries_cached(str(root), include_incomplete, signature):
            return entries
        report = root / "report/summary.json"
    if not report.is_file():
        return []

    runs = json.loads(report.read_text(encoding="utf-8"))["runs"]
    entries = []
    for name, run in runs.items():
        count = sum(cohort["samples"] for cohort in run["cohorts"].values())
        entries.append({
            "id": name,
            "directory": report.parent.parent / name,
            **run,
            "complete": True,
            "done_count": count,
            "expected_count": count,
            "records": {},
        })
    return entries


def _render_vega(data, spec):
    render_vega_chart(data, spec)


def _line_chart(
    data,
    x_field,
    y_field,
    color_domain,
    color_range,
    x_sort=None,
    pct=False,
    zero_rule=False,
    height=280,
    x_title=None,
):
    if not data:
        st.info("当前筛选下暂无有效数据点。")
        return
    y_enc = {"field": y_field, "type": "quantitative"}
    if pct:
        y_enc["scale"] = {"domain": [0, 1]}
        y_enc["axis"] = {"format": ".0%"}
    x_enc = {
        "field": x_field,
        "type": "ordinal" if x_sort else "quantitative",
        "axis": {"labelAngle": 0, "title": x_title},
    }
    if x_sort:
        x_enc["sort"] = list(x_sort)
    tooltip = [
        {"field": "序列"},
        {"field": x_field},
        {"field": y_field, "type": "quantitative", "format": ".1%" if pct else ".3f"},
        {"field": "样本数"},
    ]
    present = {row["序列"] for row in data}
    colors = {
        label: color
        for label, color in zip(color_domain, color_range, strict=True)
        if label in present
    }
    if not colors:
        st.info("当前筛选下暂无有效数据点。")
        return
    spec = interactive_line_chart_spec(
        x=x_enc,
        y=y_enc,
        colors=colors,
        tooltip=tooltip,
        height=height,
        y_references=(0,) if zero_rule else (),
    )
    _render_vega(data, spec)


def _grouped_bar(
    data, x_field, y_field, color_domain, color_range, x_sort=None, pct=True, height=300
):
    if not data:
        st.info("当前筛选下暂无有效数据点。")
        return
    x = grouped_bar_x_encoding({
        "field": x_field,
        "type": "nominal",
        "sort": x_sort,
        "axis": {"labelAngle": 0, "title": None},
    })
    x_offset = grouped_bar_x_offset_encoding({"field": "序列", "type": "nominal", "sort": color_domain})
    y_enc = {"field": y_field, "type": "quantitative", "title": None}
    if pct:
        y_enc["scale"] = {"domain": [0, 1]}
        y_enc["axis"] = {"format": ".0%"}
    color = {
        "field": "序列",
        "type": "nominal",
        "scale": {"domain": color_domain, "range": color_range},
        "legend": {"orient": "top", "title": None, "values": color_domain, "labelLimit": 0},
    }
    _render_vega(
        data,
        {
            "encoding": {
                "x": x,
                "xOffset": x_offset,
                "y": y_enc,
                "tooltip": [
                    {"field": "序列"},
                    {"field": x_field},
                    {"field": y_field, "type": "quantitative", "format": ".1%" if pct else ".3f"},
                ],
            },
            "layer": [
                {"mark": "bar", "encoding": {"color": color}},
                *zero_bar_indicator_layers(x, x_offset, y_field, color, show_label=False),
                {
                    "mark": {"type": "text", "dy": -7, "fontSize": 11},
                    "encoding": {
                        "text": {
                            "field": y_field,
                            "type": "quantitative",
                            "format": ".1%" if pct else ".2f",
                        }
                    },
                },
            ],
            "height": height,
            "resolve": {"legend": {"color": "independent"}},
            "config": GROUPED_BAR_CONFIG,
        },
    )


def _palette_order(items):
    """按方法、checkpoint、压缩设置和变体排列图例，使同色系相邻。"""
    seen = {}
    ordered = sorted(
        items,
        key=lambda e: (
            e["condition"]["method"],
            e["condition"]["checkpoint"],
            e["condition"]["compression"],
            e["condition"]["variant"] != "full",
            e["condition"]["variant"],
            e["condition"]["demean"],
            e["condition"]["position"] != "chronological",
            e["condition"]["position"],
        ),
    )
    for entry in ordered:
        c = entry["condition"]
        label = entry["_series"]
        if label not in seen:
            seen[label] = series_color(
                c["method"], c["checkpoint"], c["compression"],
                c["variant"], c["demean"], c["position"],
            )
    return list(seen.keys()), list(seen.values())


def render_step1(entries):
    step1 = [e for e in entries if e["condition"]["step"] == 1 and "answerable" in e["cohorts"]]
    if not step1:
        st.info("尚未检测到 Step 1 实验产物。")
        return

    any_judged = any(e["cohorts"]["answerable"]["judged_samples"] > 0 for e in step1)
    metric_options = {
        "judge_accuracy": "官方裁判准确率 (Judge Acc)",
        "local_token_f1": "本地参考 Token F1",
    }
    default_idx = 0 if any_judged else 1
    score_key = st.radio(
        "任务表现指标",
        list(metric_options),
        index=default_idx,
        format_func=metric_options.__getitem__,
        horizontal=True,
    )

    chrono = [e for e in step1 if e["condition"]["position"] == "chronological"]
    for e in chrono:
        e["_series"] = series_label(e["condition"])
    domain, colors = _palette_order(chrono)

    st.subheader("1. 干扰会话扩展相变曲线（自然时间序）")
    cols = st.columns(2)
    score_pts, eos_pts, rep_pts, deos_pts = [], [], [], []
    for e in chrono:
        c, s = e["condition"], e["cohorts"]["answerable"]
        level = distractor_label(c)
        common = {"序列": e["_series"], DISTRACTOR_AXIS: level, "样本数": s["samples"]}
        if s[score_key] is not None:
            score_pts.append({**common, "得分": s[score_key]})
        eos_pts.append({**common, "首词空串率": s["first_eos_rate"]})
        rep_pts.append({**common, "预算复读率": s["repetition_rate"]})
        deos_pts.append({**common, "Δ_eos": s["delta_eos"]})

    with cols[0]:
        st.markdown(f"**{metric_options[score_key]}**")
        _line_chart(
            score_pts, DISTRACTOR_AXIS, "得分", domain, colors, DISTRACTOR_ORDER,
            pct=True, x_title=DISTRACTOR_AXIS,
        )
    with cols[1]:
        st.markdown("**首步结束符裕度 Δ_eos（> 0 即触发首词空串）**")
        _line_chart(
            deos_pts,
            DISTRACTOR_AXIS,
            "Δ_eos",
            domain,
            colors,
            DISTRACTOR_ORDER,
            zero_rule=True,
            x_title=DISTRACTOR_AXIS,
        )

    cols2 = st.columns(2)
    with cols2[0]:
        st.markdown("**首词 EOS 空串率**")
        _line_chart(
            eos_pts,
            DISTRACTOR_AXIS,
            "首词空串率",
            domain,
            colors,
            DISTRACTOR_ORDER,
            pct=True,
            x_title=DISTRACTOR_AXIS,
        )
    with cols2[1]:
        st.markdown("**耗尽预算复读率**")
        _line_chart(
            rep_pts,
            DISTRACTOR_AXIS,
            "预算复读率",
            domain,
            colors,
            DISTRACTOR_ORDER,
            pct=True,
            x_title=DISTRACTOR_AXIS,
        )

    slices = [e for e in chrono if e["cohorts"]["answerable"]["slice_fidelity"]]
    if slices:
        st.subheader("2. SDCC 双向编码超窗检查（证据切片向量保真度）")
        s_domain, s_colors = _palette_order(slices)
        cos_pts, norm_pts = [], []
        for e in slices:
            fid = e["cohorts"]["answerable"]["slice_fidelity"]
            level = distractor_label(e["condition"])
            cos_pts.append(
                {
                    "序列": e["_series"],
                    DISTRACTOR_AXIS: level,
                    "对齐槽余弦相似度": fid["mean_slot_cosine"],
                    "样本数": e["cohorts"]["answerable"]["samples"],
                }
            )
            if fid["l2_norm_ratio"] is not None:
                norm_pts.append(
                    {
                        "序列": e["_series"],
                        DISTRACTOR_AXIS: level,
                        "对齐槽 L2 范数比": fid["l2_norm_ratio"],
                        "样本数": e["cohorts"]["answerable"]["samples"],
                    }
                )
        fcols = st.columns(2)
        with fcols[0]:
            st.markdown("**抠出证据切片 vs. 零干扰证据的逐槽余弦相似度**")
            _line_chart(
                cos_pts,
                DISTRACTOR_AXIS,
                "对齐槽余弦相似度",
                s_domain,
                s_colors,
                DISTRACTOR_ORDER,
                x_title=DISTRACTOR_AXIS,
            )
        with fcols[1]:
            st.markdown("**抠出证据切片 vs. 零干扰证据的 L2 范数比**")
            _line_chart(
                norm_pts,
                DISTRACTOR_AXIS,
                "对齐槽 L2 范数比",
                s_domain,
                s_colors,
                DISTRACTOR_ORDER,
                x_title=DISTRACTOR_AXIS,
            )

    pos_runs = [e for e in step1 if e["condition"]["position"] != "chronological"]
    if pos_runs:
        st.subheader("3. 单会话提取题位置敏感度（前 / 中 / 后）")
        for e in pos_runs:
            e["_series"] = series_label(e["condition"], include_position=True)
        p_domain, p_colors = _palette_order(pos_runs)
        p_pts = []
        for e in pos_runs:
            s = e["cohorts"]["answerable"]
            val = s[score_key]
            if val is not None:
                p_pts.append(
                    {"序列": e["_series"], DISTRACTOR_AXIS: distractor_label(e["condition"]), "得分": val}
                )
        _grouped_bar(
            p_pts, DISTRACTOR_AXIS, "得分", p_domain, p_colors, x_sort=DISTRACTOR_ORDER
        )

    with st.expander("Step 1 详细统计表（含样本进度与护栏题）"):
        table = []
        for e in step1:
            c = e["condition"]
            for cohort, s in e["cohorts"].items():
                status = (
                    "已完成"
                    if e["complete"]
                    else f"进行中 ({e['done_count']}/{e['expected_count']})"
                )
                table.append(
                    {
                        "状态": status,
                        "方法": c["method"],
                        "Checkpoint": c["checkpoint"],
                        "基座模型": c["model"],
                        "压缩设置": c["compression"],
                        "位置": POSITION_LABELS[c["position"]],
                        "数据来源": c["source"],
                        DISTRACTOR_AXIS: distractor_label(c),
                        "变体": VARIANT_LABELS[c["variant"]],
                        "题群": "可答题" if cohort == "answerable" else "拒答护栏",
                        "样本数": s["samples"],
                        "平均软槽数": s["soft_tokens"],
                        "空串率": s["first_eos_rate"],
                        "复读率": s["repetition_rate"],
                        "Δ_eos": s["delta_eos"],
                        "裁判准确率": s["judge_accuracy"],
                        "本地 F1": s["local_token_f1"],
                    }
                )
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={
                k: st.column_config.NumberColumn(format="percent", step=0.001)
                for k in ("空串率", "复读率", "裁判准确率", "本地 F1")
            },
        )


def render_step2(entries):
    step2 = [e for e in entries if e["condition"]["step"] == 2 and "answerable" in e["cohorts"]]
    if not step2:
        st.info("尚未检测到 Step 2 实验产物。")
        return

    sub = _select_checkpoint(step2, st.radio, "选择 checkpoint 查看微观探针", horizontal=True)
    start_layer = sub[0]["condition"]["start_layer"]

    st.subheader(f"1. 中深层（Layer ≥ {start_layer}）四区域注意力分配 vs. 等长普通文本对照")
    stack_rows, crash_rows = [], []
    label_map, layer_colors = {}, {}
    for e in sorted(
        sub,
        key=lambda x: (
            x["condition"]["compression"],
            DISTRACTOR_ORDER.index(distractor_label(x["condition"])),
            x["condition"]["variant"] != "full",
        ),
    ):
        c, s = e["condition"], e["cohorts"]["answerable"]
        variant = VARIANT_LABELS[c["variant"]]
        level = distractor_label(c)
        tag = f"{c['compression']} · {level} · {variant}"
        label_map[tag] = e
        hue = _series_hue(c["method"], c["checkpoint"], c["compression"])
        shade = 0.27 + 0.05 * DISTRACTOR_ORDER.index(level) + (0.12 if c["variant"] == "text" else 0)
        layer_colors[tag] = _hex(hue, shade)
        for reg in REGIONS:
            stack_rows.append(
                {
                    "条件": tag,
                    "区域": REGION_LABELS[reg],
                    "注意力占比": s[f"deep_{reg}"],
                }
            )
        e["_series"] = f"{c['compression']} · {variant}"
        crash_rows.append(
            {
                "序列": e["_series"],
                DISTRACTOR_AXIS: level,
                "异常生成率 (空串+复读)": min(1.0, s["first_eos_rate"] + s["repetition_rate"]),
            }
        )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**中深层四区域注意力占比（总和 100%）**")
        _render_vega(
            stack_rows,
            {
                "mark": "bar",
                "encoding": {
                    "x": {
                        "field": "条件",
                        "type": "nominal",
                        "sort": list(label_map),
                        "axis": {"labelAngle": -20, "title": None},
                    },
                    "y": {
                        "field": "注意力占比",
                        "type": "quantitative",
                        "scale": {"domain": [0, 1]},
                        "axis": {"format": ".0%"},
                    },
                    "color": {
                        "field": "区域",
                        "type": "nominal",
                        "scale": {
                            "domain": [REGION_LABELS[r] for r in REGIONS],
                            "range": REGION_COLORS,
                        },
                        "legend": {"orient": "top", "title": None},
                    },
                    "tooltip": [
                        {"field": "条件"},
                        {"field": "区域"},
                        {"field": "注意力占比", "type": "quantitative", "format": ".1%"},
                    ],
                },
                "height": 300,
            },
        )
    with c2:
        st.markdown("**原软前缀 vs. 等长普通文本的异常生成率（空串 + 复读）**")
        d_dom, d_col = _palette_order(sub)
        _grouped_bar(
            crash_rows,
            DISTRACTOR_AXIS,
            "异常生成率 (空串+复读)",
            d_dom,
            d_col,
            x_sort=DISTRACTOR_ORDER,
        )

    st.subheader("2. 逐层（Layer 0 → 末层）微观动力学曲线")
    defaults = [k for k in label_map if "D=0" in k or "D=32" in k or "D=all" in k][:3]
    chosen_keys = st.multiselect(
        "选择对比的条件曲线", list(label_map), default=defaults or list(label_map)[:2]
    )
    if chosen_keys:
        l_cols = st.columns(3)
        palette = [layer_colors[key] for key in chosen_keys]
        for col, (field, title, pct) in zip(
            l_cols,
            (
                ("sink_or_system", "系统头 / Sink 注意力占比", True),
                ("question_suffix", "末尾问题 Q 注意力占比", True),
                ("r_bias", "软槽 Value 同向偏置比 R_bias", False),
            ),
            strict=True,
        ):
            pts = [
                {
                    "序列": key,
                    "层号": row["layer"],
                    title: row[field],
                    "样本数": label_map[key]["cohorts"]["answerable"]["samples"],
                }
                for key in chosen_keys
                for row in label_map[key]["cohorts"]["answerable"]["layers"]
            ]
            with col:
                st.markdown(f"**{title}**")
                _line_chart(
                    pts,
                    "层号",
                    title,
                    chosen_keys,
                    palette,
                    pct=pct,
                    height=250,
                    x_title="Decoder Layer",
                )

        norm_pts = [
            {
                "序列": key,
                "层号": row["layer"],
                "o_proj 后模长": row["post_o_norm"],
                "样本数": label_map[key]["cohorts"]["answerable"]["samples"],
            }
            for key in chosen_keys
            for row in label_map[key]["cohorts"]["answerable"]["layers"]
        ]
        st.markdown("**各层注意力输出模长（`o_proj` 后 L2 范数）**")
        _line_chart(
            norm_pts,
            "层号",
            "o_proj 后模长",
            chosen_keys,
            palette,
            height=230,
            x_title="Decoder Layer",
        )

    with st.expander("Step 2 汇总与异题末层隐态相似度表"):
        rows = []
        for key, e in label_map.items():
            s = e["cohorts"]["answerable"]
            rows.append(
                {
                    "条件": key,
                    "数据来源": e["condition"]["source"],
                    "样本数": s["samples"],
                    "平均软槽": s["soft_tokens"],
                    "中深层系统头": s["deep_sink_or_system"],
                    "中深层证据区": s["deep_evidence_soft"],
                    "中深层干扰区": s["deep_distractor_soft"],
                    "中深层问题 Q": s["deep_question_suffix"],
                    "中深层 R_bias": s["deep_r_bias"],
                    "异题末层隐态余弦": s["mean_hidden_pair_cosine"],
                    "空串率": s["first_eos_rate"],
                    "复读率": s["repetition_rate"],
                    "裁判准确率": s["judge_accuracy"],
                }
            )
        st.dataframe(
            rows,
            hide_index=True,
            width="stretch",
            column_config={
                k: st.column_config.NumberColumn(format="percent", step=0.001)
                for k in (
                    "中深层系统头",
                    "中深层证据区",
                    "中深层干扰区",
                    "中深层问题 Q",
                    "空串率",
                    "复读率",
                    "裁判准确率",
                )
            },
        )


def render_step3(entries):
    step3 = [e for e in entries if e["condition"]["step"] == 3]
    if not step3:
        st.info("尚未检测到 Step 3 实验产物。")
        return

    lme = [
        e
        for e in step3
        if e["condition"]["benchmark"] == "longmemeval" and "answerable" in e["cohorts"]
    ]
    if lme:
        st.subheader("1. LongMemEval 零训练注意力分母校准扫描（D=all）")
        for e in lme:
            e["_series"] = series_label(e["condition"], include_demean=True)
        domain, colors = _palette_order(lme)
        any_judged = any(e["cohorts"]["answerable"]["judged_samples"] > 0 for e in lme)
        score_key = "judge_accuracy" if any_judged else "local_token_f1"
        score_title = "可答题裁判准确率" if any_judged else "可答题本地参考 Token F1（待裁判）"

        gammas = sorted(
            {f"γ={e['condition']['gamma']:g}" for e in lme},
            key=lambda s: float(s.removeprefix("γ=")),
        )
        acc_pts, crash_pts, attn_pts, guard_pts = [], [], [], []
        for e in lme:
            g = f"γ={e['condition']['gamma']:g}"
            s = e["cohorts"]["answerable"]
            common = {"序列": e["_series"], "校准强度": g, "样本数": s["samples"]}
            if s[score_key] is not None:
                acc_pts.append({**common, score_title: s[score_key]})
            crash = min(1.0, s["first_eos_rate"] + s["repetition_rate"])
            crash_pts.append({**common, "异常生成率 (空串+复读)": crash})
            restored = s["deep_sink_or_system"] + s["deep_question_suffix"]
            attn_pts.append({**common, "系统头 + 问题 Q 注意力之和": restored})
            if "guard" in e["cohorts"]:
                gs = e["cohorts"]["guard"]
                g_val = (
                    gs["judge_accuracy"] if gs["judge_accuracy"] is not None else gs["refusal_rate"]
                )
                guard_pts.append(
                    {
                        "序列": e["_series"],
                        "校准强度": g,
                        "护栏拒答率": g_val,
                        "样本数": gs["samples"],
                    }
                )

        r1 = st.columns(2)
        with r1[0]:
            st.markdown(f"**{score_title}**")
            _line_chart(acc_pts, "校准强度", score_title, domain, colors, gammas, pct=True)
        with r1[1]:
            st.markdown("**异常生成率（首词空串 + 预算复读）**")
            _line_chart(
                crash_pts, "校准强度", "异常生成率 (空串+复读)", domain, colors, gammas, pct=True
            )

        r2 = st.columns(2)
        with r2[0]:
            st.markdown("**中深层（系统头 + 末尾问题 Q）注意力份额恢复**")
            _line_chart(
                attn_pts, "校准强度", "系统头 + 问题 Q 注意力之和", domain, colors, gammas, pct=True
            )
        with r2[1]:
            st.markdown("**20 道 `_abs` 护栏题拒答表现（监控假阳性全拒答）**")
            _line_chart(guard_pts, "校准强度", "护栏拒答率", domain, colors, gammas, pct=True)

    loco = [
        e for e in step3 if e["condition"]["benchmark"] == "locomo" and "locomo" in e["cohorts"]
    ]
    if loco:
        st.subheader("2. LoCoMo 跨基准免裁判复核（官方 Token F1）")
        bars, series_seen = [], {}
        for e in sorted(
            loco,
            key=lambda x: (
                x["condition"]["method"],
                x["condition"]["checkpoint"],
                x["condition"]["compression"],
                x["condition"]["demean"],
                x["condition"]["gamma"],
            ),
        ):
            c, s = e["condition"], e["cohorts"]["locomo"]
            label = f"{series_label(c, include_demean=True)} · γ={c['gamma']:g}"
            hue = _series_hue(c["method"], c["checkpoint"], c["compression"])
            shade = 0.34 + 0.10 * min(3.0, c["gamma"] * 2) + (0.06 if c["demean"] else 0.0)
            series_seen[label] = _hex(hue, min(0.76, shade))
            official = s.get("official_locomo", {})
            overall = official.get("score", s["locomo_f1"])
            bars.append({"序列": label, "指标": "总体 F1", "Token F1": overall})
            for group in official.get("groups", ()):
                bars.append(
                    {"序列": label, "指标": f"类别 {group['category']}", "Token F1": group["score"]}
                )
        _grouped_bar(
            bars,
            "指标",
            "Token F1",
            list(series_seen),
            list(series_seen.values()),
            x_sort=["总体 F1", "类别 1", "类别 2", "类别 3", "类别 4"],
        )


def render_examples(entries):
    st.subheader("同题多条件生成结果并排对照")
    entries = [e for e in entries if e["records"]]
    if not entries:
        st.info("暂无可浏览的逐题记录。")
        return
    steps = sorted({e["condition"]["step"] for e in entries})
    c_top = st.columns(3)
    step = c_top[0].selectbox("选择实验步骤", steps, format_func=lambda s: f"Step {s}")
    matched = _select_checkpoint(
        [e for e in entries if e["condition"]["step"] == step],
        c_top[1].selectbox,
        "选择 checkpoint",
    )
    benchmarks = sorted({e["condition"]["benchmark"] for e in matched})
    benchmark = c_top[2].selectbox("数据集", benchmarks)

    matched = [e for e in matched if e["condition"]["benchmark"] == benchmark]
    all_qids = sorted({qid for e in matched for qid in e["records"]})
    if not all_qids:
        st.info("暂无可浏览的逐题记录。")
        return

    sample_meta = {}
    for e in matched:
        for qid, row in e["records"].items():
            sample_meta.setdefault(qid, row)

    if benchmark == "longmemeval":
        f1, f2 = st.columns([2, 1])
        qtype = f1.selectbox(
            "按题型筛选",
            [None, *QUESTION_TYPES],
            format_func=lambda k: "全部题型" if k is None else QUESTION_TYPE_LABELS[k],
        )
        only_guard = f2.checkbox("仅看 `_abs` 不可回答护栏题")
        all_qids = [
            qid
            for qid in all_qids
            if (qtype is None or sample_meta[qid]["metadata"].get("question_type") == qtype)
            and (not only_guard or "_abs" in qid)
        ]
    if not all_qids:
        st.info("当前筛选下没有匹配的题目。")
        return

    qid = st.selectbox(
        "选择题目",
        all_qids,
        format_func=lambda q: f"{q} · {sample_meta[q]['metadata'].get('question', '')[:70]}",
    )
    meta_row = sample_meta[qid]
    st.markdown(f"**问题**：{meta_row['metadata'].get('question', '')}")
    st.caption(f"参考答案：`{meta_row['reference']}`")

    cards = [e for e in matched if qid in e["records"]]
    for start in range(0, len(cards), 3):
        batch = cards[start : start + 3]
        for col, e in zip(st.columns(len(batch)), batch, strict=True):
            c = e["condition"]
            row = e["records"][qid]
            title = (
                f"γ={c['gamma']:g}" + (" · 去均值" if c["demean"] else "")
                if step == 3
                else f"{distractor_label(c)} · {VARIANT_LABELS[c['variant']]}"
            )
            if c["compression"] not in {"cr4", "dynamic"}:
                title = f"{c['compression']} · {title}"
            if c["position"] != "chronological":
                title = f"{POSITION_LABELS[c['position']]} · {title}"
            judge_txt = (
                f" · 裁判：{'✅ 正确' if row['judge_label'] else '❌ 错误'}"
                if row["judge_label"] is not None
                else (f" · F1={row['score']:.2f}" if "score" in row else "")
            )
            with col.container(border=True):
                st.markdown(f"**{title}**")
                st.caption(
                    f"数据来源 {c['source']} · "
                    f"软槽/总长: {row['context']['memory_tokens']}/{row['reader_tokens']} · "
                    f"生成词数: {row['generated_tokens']} ({row['stop_reason']}) · "
                    f"Δ_eos={row['delta_eos']:+.2f}{judge_txt}"
                )
                if row["layers"]:
                    deep = [item for item in row["layers"] if item["layer"] >= c["start_layer"]]
                    sink_m = sum(item["sink_or_system"] for item in deep) / len(deep)
                    q_m = sum(item["question_suffix"] for item in deep) / len(deep)
                    rb_m = sum(item["r_bias"] for item in deep) / len(deep)
                    st.caption(
                        f"L{c['start_layer']}+ 系统头 {sink_m:.1%} · "
                        f"问题Q {q_m:.1%} · R_bias {rb_m:.2f}"
                    )
                empty_hint = "<空字符串 '' — 首词直接生成 EOS 或全空白>"
                text = row["hypothesis"] if row["hypothesis"] else empty_hint
                st.code(text, language=None, wrap_lines=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument(
        "--input-root",
        type=Path,
        default=EXPERIMENT_ARTIFACT_ROOT,
        help="实验产物根目录或 report/summary.json 文件",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    st.set_page_config(page_title="路线一 · 崩溃机理验证看板", layout="wide")
    st.title("路线一 · 超长软压缩崩溃机理验证看板")

    include_live = st.sidebar.checkbox("包含正在运行中的条件（实时预览）", value=True)
    if st.sidebar.button("刷新最新磁盘数据"):
        _load_entries_cached.clear()
        st.rerun()

    entries = load_dashboard_data(args.input_root, include_incomplete=include_live)
    if not entries:
        st.info(f"目录 `{args.input_root}` 下暂未发现实验记录。")
        return

    done_n = sum(e["complete"] for e in entries)
    judged_n = sum(
        any(s["judged_samples"] > 0 for s in e["cohorts"].values())
        for e in entries
        if e["condition"]["benchmark"] == "longmemeval"
    )
    st.sidebar.caption(
        f"产物目录：`{args.input_root}`  \n"
        f"已加载条件：**{len(entries)}**（已完成 **{done_n}**，已获裁判 **{judged_n}**）"
    )

    view = st.sidebar.radio(
        "实验步骤视图",
        (
            "Step 1 · 相变与切片剥离",
            "Step 2 · 逐层探针与位置对照",
            "Step 3 · 注意力校准与复核",
            "逐题生成对照",
        ),
    )
    if view.startswith("Step 1"):
        render_step1(entries)
    elif view.startswith("Step 2"):
        render_step2(entries)
    elif view.startswith("Step 3"):
        render_step3(entries)
    else:
        render_examples(entries)


if __name__ == "__main__":
    main()
