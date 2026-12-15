"""LongMemEval 软上下文统一诊断的本地 Streamlit 看板。"""

import argparse
from collections import Counter
import json
from pathlib import Path

import streamlit as st

from latent_working_memory.dashboard_charts import (
    GROUPED_BAR_CONFIG,
    dashboard_section,
    interactive_bar_chart_spec,
    interactive_line_chart_spec,
    reference_rule_layer,
    render_vega_chart,
)
from latent_working_memory.v3_3.exploration import REGIONS
from latent_working_memory.v3_3.exploration.exp1_collapse_mechanism.dashboard import (
    _hex,
    _series_hue,
    series_color,
)
from latent_working_memory.v3_3.exploration.exp2_shallow_norm_decomp.dashboard import METRIC_HUES
from latent_working_memory.v3_3.exploration.exp7_unified_xray_probe import (
    EXPERIMENT_ARTIFACT_ROOT,
    summarize,
)
from latent_working_memory.v3_3.exploration.exp7_unified_xray_probe.summarize import (
    COHORTS,
    RECORD_COHORTS,
    SLICE_NAMES,
    SOFT_REGIONS,
)


REGION_LABELS = {
    "sink_or_system": "系统区",
    "evidence_soft": "证据区",
    "distractor_soft": "干扰区",
    "question_suffix": "问题区",
}
VIEWS = (
    "总览、H 历史上下文与 Q 问题区",
    "K 宏观四区分配与同题配对",
    "K 微观集中度、Top-10 归因与相位",
    "V/O 静态偏置与投影输出",
)
CONDITIONS = ((0, "full"), (8, "full"), (8, "text"), ("all", "full"), ("all", "text"))
CONTRASTS = {"full_minus_text": "D=all：full − text", "dall_minus_d0": "full：D=all − D=0"}
DASHES = {"full": [1, 0], "text": [6, 4], "d0": [8, 3, 2, 3]}
NO_POINTS = "当前筛选下暂无有效数据点。"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--input-root", type=Path, default=EXPERIMENT_ARTIFACT_ROOT,
                        help="实验产物目录或 summary.json 文件")
    parser.add_argument("--exp1-summary", type=Path, help="可选的 exp1 行为表 report/summary.json")
    return parser.parse_args(argv)


def _summary_path(root):
    return root if root.suffix == ".json" and not root.is_dir() else root / "report/summary.json"


def _sibling_exp1(root):
    return _summary_path(root).parent.parent.parent / "exp1_collapse_mechanism/report/summary.json"


@st.cache_data(show_spinner="正在加载实验数据…", max_entries=4)
def _load_dashboard_cached(root, exp1_path, signature):
    report = _summary_path(root)
    candidate = exp1_path or _sibling_exp1(root)
    times = {path: mtime for path, _, mtime in signature}
    # exp1 的修改只影响行为联动，不参与 exp7 的新旧判断。
    linked = candidate if times.pop(candidate, None) is not None else None
    if report in times and times[report] == max(times.values()):
        data = json.loads(report.read_text(encoding="utf-8"))
        if linked and data["conditions"] and (exp1_path or not data["exp1_behavior"]):
            data["exp1_behavior"] = summarize._exp1_behavior(linked, data["conditions"])
        return {"source": "summary", **data}
    return {"source": "records", **summarize.collect(root, exp1_summary=linked)}


def load_dashboard_data(input_root, exp1_summary=None):
    root = Path(input_root).expanduser().resolve()
    exp1_path = Path(exp1_summary).expanduser().resolve() if exp1_summary is not None else None
    paths = summarize.artifact_paths(root)
    candidate = exp1_path or _sibling_exp1(root)
    if candidate.is_file():
        paths.add(candidate)
    signature = []
    for path in sorted(paths):
        stat = path.stat()
        signature.append((path, stat.st_size, stat.st_mtime_ns))
    return _load_dashboard_cached(root, exp1_path, tuple(signature))


def _condition_label(option):
    return f"D={option[0]} · {option[1]}"


def _run_order_key(run, condition):
    compression = condition["compression"]
    ratio = compression.partition("_w")[0]
    if ratio.startswith("cr") and ratio[2:].isdigit():
        comp_key = (0, int(ratio[2:]), compression)
    elif compression == "full_context":
        comp_key = (2, 0, compression)
    else:
        comp_key = (1, 0, compression)
    return (condition["method"], comp_key, condition["source"], run)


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
    return sorted(entries, key=lambda e: (_run_order_key(e["run"], e["condition"]), CONDITIONS.index(e["option"])))


def _run_labels(entries):
    """图例中省略重复的长路径，设置相同时保留运行标识。"""
    labels = {}
    for entry in entries:
        c = entry["condition"]
        if c["method"] == "full_context":
            labels[entry["run"]] = f"{c['model']} full_context · {c['source']}"
        else:
            labels[entry["run"]] = f"{c['method'].upper()} {c['compression']} · {c['source']}"
    counts = Counter(labels.values())
    return {run: label if counts[label] == 1 else run for run, label in labels.items()}


def _sidebar_checkboxes(title, options, key_prefix, label_fn=str, help_fn=None):
    st.sidebar.markdown(f"**{title}**")
    selected = []
    for option in options:
        tooltip = help_fn(option) if help_fn is not None else None
        if st.sidebar.checkbox(label_fn(option), value=True, key=f"{key_prefix}:{option}", help=tooltip):
            selected.append(option)
    return selected


def _series_color(c, metric=0):
    key = c["method"], c["checkpoint"], c["compression"]
    if c["distractors"] == "all" and metric == 0 and c["source"] == "s":
        return series_color(*key, c["variant"])
    lightness = {0: 0.24, 8: 0.32, "all": 0.40}[c["distractors"]]
    if c["variant"] == "text":
        lightness += 0.26
    if c["source"] == "oracle":
        lightness += 0.04
    return _hex(_series_hue(*key), lightness + 0.055 * metric, 0.68 - 0.18 * metric)


def _chart(title, entries, fields, pct=False, reference=None, log=False, x="层号", bars=None):
    """默认绘制逐层曲线。柱状图由 bars 提供横轴各组对应的指标行。"""
    st.markdown(f"**{title}**")
    if log:
        observed = [row[key] for e in entries for row in e["layers"] for key in fields
                    if row[key] is not None]
        log = any(value > 0 for value in observed)
        if observed and not log:
            st.caption("当前范围没有正值，使用线性纵轴。")
        elif any(value <= 0 for value in observed):
            st.caption("对数纵轴仅显示正值。")
    points, colors, dashes, groups = [], {}, {}, {}
    order = {}
    group_conditions = len(fields) > 1 and len({e["run"] for e in entries}) == 1
    for entry in entries:
        c = entry["condition"]
        if bars is None:
            rows = {row["layer"]: row for row in entry["layers"]}
        else:
            rows = bars(entry)
            order.update(dict.fromkeys(rows))
        for index, (field, label) in enumerate(fields.items()):
            series = " · ".join(part for part in (entry["label"], label) if part)
            values = [{x: pos, "序列": series, "值": row[field]} for pos, row in rows.items()
                      if row is not None and row[field] is not None and (not log or row[field] > 0)]
            if not values:
                continue
            points.extend(values)
            colors[series] = _series_color(c, index)
            dashes[series] = DASHES["d0" if c["distractors"] == 0 else c["variant"]]
            group = entry["label"] if group_conditions else entry["run"]
            groups.setdefault(group, []).append(series)
    if not points:
        st.info(NO_POINTS)
        return
    y = {"field": "值", "type": "quantitative", "title": None}
    if pct:
        y.update(scale={"domain": [0, 1]}, axis={"format": ".0%"})
    elif bars is None:
        y["scale"] = {"type": "log"} if log else {"zero": False}
    tooltip = [
        {"field": "序列"}, {"field": x},
        {"field": "值", "type": "quantitative", "format": ".1%" if pct else ".4g"},
    ]
    description = f"横轴为{x}，纵轴为{title}（{'、'.join(fields)}）"
    if log:
        description += "，对数刻度，仅显示正值"
    options = {
        "y": y, "colors": colors, "tooltip": tooltip, "legend_groups": list(groups.values()),
        "y_references": () if reference is None else (reference,),
    }
    if bars is None:
        spec = interactive_line_chart_spec(
            x={"field": x, "type": "quantitative", "title": None, "scale": {"zero": False},
               "axis": {"format": "d", "tickMinStep": 1, "labelExpr": "'L' + datum.label"}},
            dashes=dashes, **options,
        )
        spec["description"] = description
    else:
        spec = interactive_bar_chart_spec(
            x={"field": x, "type": "nominal", "title": None, "sort": list(order),
               "axis": {"labelAngle": 0, "title": None}},
            description=description, **options,
        )
    render_vega_chart(points, spec)


def _l0_regions(entry):
    return {REGION_LABELS[name]: entry["geometry"]["l0_hidden"][name] for name in SOFT_REGIONS}


def _overview_table(entries):
    table = []
    for entry in entries:
        l0 = entry["slices"]["L0"]
        peak = entry["max_q_norm_rel_step"]
        regions = _l0_regions(entry)

        def comparison(field):
            return " / ".join(summarize._fmt(row[field] if row else None) for row in regions.values())

        table.append({
            "运行": entry["run"], "条件": _condition_label(entry["option"]), "题数": entry["samples"],
            "词表平均模长": entry["vocab_norm"],
            "L0 证据/干扰模长比": comparison("norm_ratio_vs_vocab"),
            "L0 证据/干扰主夹角 (°)": comparison("subspace_angle_mean_vs_vocab"),
            "最大相邻层 Q 相对模长比": (
                f"L{peak['layer'] - 1}→L{peak['layer']} · {peak['value']:.4g}" if peak else "—"
            ),
            "L0 证据−干扰 eff": l0["core_minus_di_eff"],
            "L0 干扰 C10": l0["c10"], "L0 干扰 r_eff": l0["r_eff"],
        })
    st.dataframe(table, hide_index=True, width="stretch")


def _behavior(entries, behavior, cohort):
    selected = {summarize._behavior_key(e["condition"]) for e in entries}
    cohorts = RECORD_COHORTS if cohort == "all" else (cohort,)
    rows = []
    for item in behavior.values():
        c = item["condition"]
        if summarize._behavior_key(c) not in selected:
            continue
        for name in cohorts:
            if name not in item["cohorts"]:
                continue
            stats = item["cohorts"][name]
            rows.append({
                "步骤": c["step"], "条件": summarize._label(c),
                **({"题群": COHORTS[name]} if cohort == "all" else {}),
                "题数": stats["samples"], "空串率": stats["first_eos_rate"],
                "复读率": stats["repetition_rate"], "ΔEOS": stats["delta_eos"],
                "模板拒答率": stats["refusal_rate"], "裁判准确率": stats["judge_accuracy"],
                "已裁数": stats["judged_samples"], "参考 F1": stats["local_token_f1"],
            })
    if not rows:
        st.info("当前筛选下暂无匹配行为。可用 --exp1-summary 指定 exp1 的 report/summary.json。")
        return
    st.dataframe(rows, hide_index=True, width="stretch", column_config={
        name: st.column_config.NumberColumn(format="percent", step=0.001)
        for name in ("空串率", "复读率", "模板拒答率", "裁判准确率")
    })
    st.caption("“全部”视图仍分行列出可答题和不可答题的行为。题数取自 exp1，未与探针逐题配对。"
               "text 在 exp1 中替换整个干扰区，在 exp7 中逐会话等长替换。")


def _overview(entries, behavior, cohort):
    with dashboard_section("实验摘要"):
        _overview_table(entries)
    with dashboard_section("H 端（历史上下文区）：L0 输入几何与相对 L0 方向余弦"):
        left, right = st.columns(2)
        with left:
            _chart("L0 相对词表的模长比", entries, {"norm_ratio_vs_vocab": ""},
                   x="区域", bars=_l0_regions, reference=1.0)
        with right:
            _chart("L0 与词表的平均主夹角 (°)", entries, {"subspace_angle_mean_vs_vocab": ""},
                   x="区域", bars=_l0_regions)
        _chart("干扰区残差与 L0 的余弦", entries, {"cos_to_l0": ""}, reference=0)
    with dashboard_section("Q 端（问题区）：相对 D=0 变化与相邻层模长比"):
        left, right = st.columns(2)
        with left:
            _chart("Q 余弦（相对 D=0）", entries, {"q_cosine_vs_d0": ""}, reference=1.0)
        with right:
            _chart("Q 模长比（相对 D=0）", entries, {"q_norm_ratio_vs_d0": ""}, reference=1.0)
        left, right = st.columns(2)
        with left:
            _chart("相邻层 Q 模长比（相对 D=0）", entries, {"q_norm_rel_step_ratio": ""}, reference=1.0)
        with right:
            _chart("相邻层 Q 模长比", entries, {"q_norm_step_ratio": ""}, reference=1.0)
        log = st.checkbox("Q 模长使用对数纵轴")
        _chart("Q 平均模长", entries, {"q_norm": ""}, log=log)
    with dashboard_section("exp1 外显行为联动"):
        _behavior(entries, behavior, cohort)


def _paired(data, runs, cohort, layer_range):
    pairs = [pair for pair in data["paired"] if cohort in pair["cohorts"]
             and str(Path(pair["target"]).parent) in runs]
    if not pairs:
        st.info("当前筛选下暂无同题配对记录。")
        return
    options = [key for key in CONTRASTS if any(p["contrast"] == key for p in pairs)]
    if "full_minus_text" not in options:
        st.info("当前运行没有 D=all 的 full − text 配对。")
    contrast = st.selectbox("配对方向", options, format_func=CONTRASTS.__getitem__)
    st.caption("按所选运行和题群配对。逐题、逐层作差后取均值，任一侧无定义的指标留空。")
    entries = []
    for pair in pairs:
        if pair["contrast"] != contrast:
            continue
        run = str(Path(pair["target"]).parent)
        stats = pair["cohorts"][cohort]
        entries.append({
            **stats, "run": run, "label": runs[run],
            "condition": data["conditions"][pair["target"]]["condition"],
            "layers": stats["layers"][layer_range[0]:layer_range[1] + 1],
        })
    run_order = {run: i for i, run in enumerate(runs)}
    entries.sort(key=lambda e: run_order[e["run"]])

    eff = {
        "core_minus_di_eff": "Δ(证据−干扰)", "eff_evidence_soft": "Δ证据",
        "eff_distractor_soft": "Δ干扰",
    }
    left, right = st.columns(2)
    with left:
        _chart("有效打分差值 Δeff", entries, eff, reference=0)
    with right:
        _chart("干扰区注意力质量差值 Δmass", entries, {"mass_distractor_soft": ""}, reference=0)
    left, right = st.columns(2)
    with left:
        _chart("干扰区输出投影模长差值 Δpost_o_norm", entries, {"post_o_norm": ""}, reference=0)
    with right:
        _chart("干扰区 Top-10 质量占比差值 ΔC10", entries, {"c10": ""}, reference=0)
    table = [
        {"运行": e["run"], "配对数": e["samples"], "层切片": name,
         **{f"{label} eff": row[field] for field, label in eff.items()},
         "Δ干扰区质量": row["mass_distractor_soft"], "Δ输出投影模长": row["post_o_norm"],
         "ΔTop-10 占比": row["c10"]}
        for e in entries for name in SLICE_NAMES if (row := e["slices"][name]) is not None
    ]
    st.dataframe(table, hide_index=True, width="stretch")


def _macro(entries, data, runs, cohort, layer_range):
    with dashboard_section("四区注意力质量与有效打分"):
        left, right = st.columns(2)
        with left:
            _chart("证据 vs 干扰注意力质量", entries,
                   {f"mass_{r}": REGION_LABELS[r] for r in SOFT_REGIONS}, pct=True)
        with right:
            _chart("证据减干扰有效打分 (core_minus_di_eff)", entries,
                   {"core_minus_di_eff": ""}, reference=0)
        slices = [name for name in SLICE_NAMES if any(e["slices"][name] for e in entries)]
        selected = st.selectbox("层切片", slices)

        def region_rows(entry):
            row = entry["slices"][selected]
            return {
                REGION_LABELS[r]: {key: row[f"{key}_{r}"] for key in ("mass", "eff")} if row else None
                for r in REGIONS
            }

        left, right = st.columns(2)
        with left:
            _chart("四区注意力质量（选定切片）", entries, {"mass": ""}, pct=True, x="区域", bars=region_rows)
        with right:
            _chart("四区有效打分 eff（选定切片）", entries, {"eff": ""}, x="区域", bars=region_rows)
    with dashboard_section("干扰区 Jensen 差距、仅偏置打分与 RoPE 前 K 几何"):
        left, right = st.columns(2)
        with left:
            _chart("干扰区有效打分：原始 vs 仅偏置", entries,
                   {"eff_distractor_soft": "原始", "di_eff_bias_only": "仅偏置"})
        with right:
            _chart("干扰区平均 logit：原始 vs 仅偏置", entries,
                   {"mean_logit": "原始", "mean_logit_bias_only": "仅偏置"})
        left, right = st.columns(2)
        with left:
            _chart("干扰区 Jensen 差距 (eff − mean_logit)", entries, {"jensen_gap": ""}, reference=0)
            st.caption("此处 eff 以可见位置数归一化，四区 eff 以区域总位置数归一化。")
        with right:
            _chart("RoPE 前 K 全局能量占比", entries,
                   {f"k_pre_rope_p_global_{r}": REGION_LABELS[r] for r in SOFT_REGIONS}, pct=True)
        left, right = st.columns(2)
        with left:
            _chart("RoPE 前 K 中心有效秩", entries,
                   {f"k_pre_rope_erank_centered_{r}": REGION_LABELS[r] for r in SOFT_REGIONS})
        with right:
            _chart("RoPE 前干扰区 K 均值与 text 余弦", entries, {"k_pre_rope_mean_cos_vs_text": ""}, reference=1.0)
    with dashboard_section("同题配对差值（full − text / D=all − D=0）"):
        _paired(data, runs, cohort, layer_range)


def _phase(entries, layer_range):
    choices = {}
    for entry in entries:
        phase = entry["geometry"]["distractor_phase_lift"]
        if phase["phase_period"] is None:
            continue
        layers = {
            int(i): row for i, row in phase["layers"].items()
            if layer_range[0] <= int(i) <= layer_range[1]
            and any(lift is not None for lift in row["phase_lift"])
        }
        if layers:
            choices[entry["label"]] = (entry, phase, layers)
    if not choices:
        st.info("当前选中条件无周期槽位相位数据。原生纯文本（full_context）、SDCC、LCLM full_context "
                "和整篇编码的 LatentPress 均无固定槽位周期。")
        return

    left, right = st.columns([2, 1])
    selected = left.selectbox("相位条件", list(choices))
    entry, phase, layers = choices[selected]
    peak, peak_layer, peak_slot = summarize._phase_peak(layers)
    indices = sorted(layers)
    layer = right.selectbox("相位层号", indices, index=indices.index(peak_layer),
                            format_func=lambda i: f"L{i}")
    kind, period, lift, location = st.columns(4)
    kind.metric("相位类型", phase["phase_kind"])
    period.metric("周期", phase["phase_period"])
    lift.metric("所选范围最高相位比值", f"{peak:.4g}")
    location.metric("峰值位置", f"L{peak_layer} · 槽位 {peak_slot}")

    row = layers[layer]
    slots = [
        {"phase_slot": slot, "phase_lift": value, "phase_mass": row["phase_mass"][slot],
         "phase_exposure": row["phase_exposure"][slot]}
        for slot, value in enumerate(row["phase_lift"]) if value is not None
    ]
    st.markdown(f"**L{layer} 各槽位相位比值（质量 / 可见曝光）**")
    render_vega_chart(slots, {
        "description": f"L{layer} 横轴为周期内槽位 phase_slot，纵轴为 phase_lift，均匀分布基准为 1",
        "height": 260,
        "layer": [
            {"mark": {"type": "bar", "color": _series_color(entry["condition"])},
             "encoding": {
                 "x": {"field": "phase_slot", "type": "ordinal", "title": None,
                       "scale": {"domain": list(range(phase["phase_period"])), "paddingInner": 0.1},
                       "axis": {"labelAngle": 0, "labelOverlap": "greedy", "tickMinStep": 1}},
                 "y": {"field": "phase_lift", "type": "quantitative", "title": None},
                 "tooltip": [{"field": key, "type": "quantitative",
                              "format": "d" if key == "phase_slot" else ".4g"} for key in slots[0]],
             }},
            reference_rule_layer("y", 1.0, color=_hex(METRIC_HUES[1], 0.45)),
        ],
        "config": {"view": {"stroke": None}, **GROUPED_BAR_CONFIG},
    })
    st.markdown(f"**L{layer} 相位比值最高的 10 个槽位**")
    table = [
        {"槽位": s["phase_slot"], "相位比值": s["phase_lift"],
         "质量": s["phase_mass"], "可见曝光": s["phase_exposure"]}
        for s in sorted(slots, key=lambda s: s["phase_lift"], reverse=True)[:10]
    ]
    st.dataframe(table, hide_index=True, width="stretch")


def _micro(entries, layer_range):
    with dashboard_section("干扰区注意力集中度（按干扰质量加权）"):
        left, right = st.columns(2)
        with left:
            _chart("Top-k 质量占比 C(1) / C(5) / C(10)", entries,
                   {f"c{k}": f"C({k})" for k in (1, 5, 10)}, pct=True)
        with right:
            _chart("移除 Top-10 后的 ΔLSE", entries, {"delta_lse_drop10": ""}, reference=0)
        left, right = st.columns(2)
        with left:
            _chart("有效位置比例 r_eff", entries, {"r_eff": ""}, pct=True)
        with right:
            log = st.checkbox("n_eff 使用对数纵轴")
            _chart("有效位置数 n_eff", entries, {"n_eff": ""}, log=log)
    with dashboard_section("Top-10 位置归因（偏置 vs 残差、跨头重合与位置特征）"):
        left, right = st.columns(2)
        with left:
            _chart("Top-10 偏置增量 vs 残差增量（相对均值）", entries,
                   {"top10_bias_lift": "偏置", "top10_residual_lift": "残差"}, reference=0)
        with right:
            _chart("跨头 Top-10 Jaccard 重合度", entries, {"top10_head_jaccard": ""}, pct=True)
        left, right = st.columns(2)
        with left:
            _chart("Top-10 会话边界命中率", entries, {"top10_session_boundary_rate": ""}, pct=True)
        with right:
            _chart("Top-10 相对问题区末位距离 (T − j) · token", entries, {"top10_mean_rel_distance": ""})
    methods = {entry["condition"]["method"] for entry in entries}
    sources = {"icae": "ICAE", "lclm": "LCLM 压缩模式", "latentpress": "LatentPress 分窗"}
    labels = " / ".join(label for method, label in sources.items() if method in methods)
    with dashboard_section(f"周期槽位相位分布（{labels}）" if labels else "周期槽位相位分布"):
        _phase(entries, layer_range)


def _residual(entries):
    def slices(entry):
        return {name: entry["slices"][name] for name in SLICE_NAMES}

    with dashboard_section("V 端（干扰区）：静态偏置原始 vs 双折样本外去均值"):
        fields = {"v_r_bias_raw": "原始", "v_r_bias_debias_mean": "去均值"}
        _chart("逐层 V 偏置比", entries, fields, pct=True)
        _chart("各切片 V 偏置比", entries, fields, pct=True, x="层切片", bars=slices)
    with dashboard_section("O 端（干扰区）：输出投影模长（post_o_norm）"):
        log = st.checkbox("post_o_norm 使用对数纵轴")
        _chart("逐层输出投影模长", entries, {"post_o_norm": ""}, log=log)
        _chart("各切片输出投影模长", entries, {"post_o_norm": ""}, x="层切片", bars=slices)
    with dashboard_section("切片数值汇总表"):
        table = []
        for entry in entries:
            for name, row in slices(entry).items():
                if row is None:
                    continue
                raw, debias = row["v_r_bias_raw"], row["v_r_bias_debias_mean"]
                table.append({
                    "运行": entry["run"], "条件": _condition_label(entry["option"]), "层切片": name,
                    "V 偏置比（原始）": raw, "V 偏置比（去均值）": debias,
                    "偏置差值 (raw − debias)": summarize._difference(raw, debias),
                    "输出投影模长": row["post_o_norm"], "相对 L0 余弦": row["cos_to_l0"],
                })
        st.dataframe(table, hide_index=True, width="stretch")


def main(argv=None):
    args = parse_args(argv)
    st.set_page_config(page_title="exp7 · 软上下文统一诊断", layout="wide")
    st.title("exp7 · 软上下文统一诊断")
    if st.sidebar.button("刷新数据"):
        st.cache_data.clear()
    data = load_dashboard_data(args.input_root, args.exp1_summary)
    source = "summary.json" if data["source"] == "summary" else "原始记录"
    behavior = data["exp1_behavior"]
    st.sidebar.caption(
        f"数据源 · {source}  \n"
        f"{len(data['geometry'])} 个运行 · {len(data['conditions'])} 个条件  \n"
        f"exp1 {'已联动 ' + str(len(behavior)) + ' 个条件' if behavior else '未联动'}"
    )
    if data["incomplete_runs"]:
        st.sidebar.warning("未完成运行\n\n" + "\n\n".join(f"`{run}`" for run in data["incomplete_runs"]))
    cohorts = [name for name in COHORTS if any(
        name in item["cohorts"] for item in data["conditions"].values()
    )]
    if not cohorts:
        st.info("当前产物路径下暂无已完成的实验数据。")
        return

    view = st.sidebar.radio("看板视图", VIEWS)
    cohort = st.sidebar.radio("题群", cohorts, format_func=COHORTS.__getitem__)
    entries = _entries(data, cohort)
    available_runs = list(dict.fromkeys(e["run"] for e in entries))
    run_labels = _run_labels(entries)
    runs = _sidebar_checkboxes(
        "运行",
        available_runs,
        key_prefix="run",
        label_fn=run_labels.__getitem__,
        help_fn=lambda run: None if run_labels[run] == run else run,
    )
    if not runs:
        st.info("请勾选至少一个运行。")
        return
    entries = [e for e in entries if e["run"] in runs]
    labels = _run_labels(entries)
    options = [option for option in CONDITIONS if any(e["option"] == option for e in entries)]
    selected = _sidebar_checkboxes("干扰与变体", options, key_prefix="option", label_fn=_condition_label)
    entries = [e for e in entries if e["option"] in selected]
    if not entries:
        st.info("请勾选至少一个干扰与变体条件。")
        return
    last = max(e["layers"][-1]["layer"] for e in entries)
    layer_range = st.sidebar.slider("层号范围", 0, last, (0, last), format="L%d") if last else (0, 0)
    for entry in entries:
        label = _condition_label(entry["option"])
        entry["label"] = f"{labels[entry['run']]} · {label}" if len(runs) > 1 else label
        entry["layers"] = entry["layers"][layer_range[0]:layer_range[1] + 1]

    st.caption("同一运行中，full 用深色实线，text 用浅色虚线，D=0 用点划线。"
               "层号范围控制逐层曲线和相位分析，固定切片和摘要表沿用完整汇总。")
    if view == VIEWS[0]:
        _overview(entries, behavior, cohort)
    elif view == VIEWS[1]:
        _macro(entries, data, labels, cohort, layer_range)
    elif view == VIEWS[2]:
        _micro(entries, layer_range)
    else:
        _residual(entries)


if __name__ == "__main__":
    main()
