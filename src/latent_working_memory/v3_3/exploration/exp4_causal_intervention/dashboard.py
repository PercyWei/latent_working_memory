"""软压缩在线因果干预的本地 Streamlit 看板。"""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import streamlit as st

from latent_working_memory.dashboard_charts import (
    dashboard_section,
    interactive_bar_chart_spec,
    interactive_line_chart_spec,
    render_vega_chart,
)
from latent_working_memory.v3_3.exploration.exp1_collapse_mechanism.dashboard import _hex
from latent_working_memory.v3_3.exploration.exp2_shallow_norm_decomp.dashboard import REGION_LABELS
from latent_working_memory.v3_3.exploration.exp4_causal_intervention import (
    EXPERIMENT_ARTIFACT_ROOT,
    summarize,
)
from latent_working_memory.v3_3.exploration.exp4_causal_intervention.interventions import PRESETS
from latent_working_memory.v3_3.exploration.exp4_causal_intervention.summarize import _display_text


VIEWS = (
    "总览与核心对比",
    "同题配对差（相对基线）",
    "逐层动力学曲线",
    "逐题诊断与生成对照",
)
DISTRACTOR_LABELS = {0: "D=0 (d0)", "all": "D=all (dall)"}
PRESET_ORDER = {name: index for index, name in enumerate(PRESETS)}
PRESET_COLORS = {
    "baseline": (0.60, 0.30, 0.16, 0.0),
    "norm_scale": (0.09, 0.44, 0.84, 0.0),
    "residual": (0.74, 0.45, 0.68, 0.0),
    "static": (0.77, 0.54, 0.46, 0.0),
    "v_l0_6": (0.59, 0.46, 0.78, -0.025),
    "v_all": (0.63, 0.35, 0.78, -0.025),
    "k_l0": (0.47, 0.41, 0.72, -0.02),
    "k_l0_6": (0.44, 0.31, 0.74, -0.02),
    "k_l0_mean_only": (0.26, 0.42, 0.62, -0.02),
    "k_l0_6_mean_only": (0.24, 0.34, 0.60, -0.02),
    "kv_l0_6": (0.99, 0.46, 0.78, 0.025),
    "kv_all": (0.95, 0.35, 0.78, 0.025),
}
JUDGE_LABELS = {
    "judge_overall_acc": "总准确率",
    "judge_answerable_acc": "可答题准确率",
    "judge_abstention_acc": "应拒答题准确率",
}
REFUSAL_LABELS = {
    "refusal_answerable_rate": "可答题拒答率",
    "refusal_abstention_rate": "应拒答题拒答率",
}
FAILURE_LABELS = {
    "first_eos": "首步 EOS",
    "budget_repetition": "预算内复读",
}
GENERATION_LABELS = {
    **FAILURE_LABELS,
    "delta_eos": "EOS margin",
    "generated_tokens": "生成长度",
}
LAYER_LABELS = {
    **{key: f"{label}注意力占比" for key, label in REGION_LABELS.items()},
    "pre_o_norm": "投影前输出模长",
    "post_o_norm": "投影后输出模长",
    "r_bias_soft": "软区 V 偏置比",
    "r_bias_evidence": "证据区 V 偏置比",
    "r_bias_distractor": "干扰区 V 偏置比",
    "q_norm": "Q 模长",
    "q_intra_cosine": "Q 内部余弦",
    "q_drift_cosine_mean": "Q 平均漂移余弦",
    "q_drift_cosine_last": "Q 末位漂移余弦",
    "q_norm_ratio_vs_d0": "相对 D=0 的 Q 模长比",
    "ev_eff_per_token_logit": "证据区逐 token 有效 logit",
    "di_eff_per_token_logit": "干扰区逐 token 有效 logit",
    "ev_minus_di_eff": "证据−干扰有效 logit (Δeff)",
    "soft_cos_to_l0": "软区 L0 余弦",
    "soft_rel_layer_delta": "软区相对残差更新",
    "soft_residual_norm": "软区残差模长",
    "ev_cos_to_l0": "证据区 L0 余弦",
    "di_cos_to_l0": "干扰区 L0 余弦",
}
Q_JUMP = "L7/L6 Q 模长比"
NO_POINTS = "当前筛选下暂无有效数据点。"

JUDGE_FLIPS = {
    (False, True): "翻对",
    (True, False): "翻错",
    (True, True): "均对",
    (False, False): "均错",
}
JUDGE_VERDICTS = {True: "对", False: "错", None: "待判定"}
REFUSAL_VERDICTS = {True: "是", False: "否", None: "待判定"}
DIAGNOSTIC_LAYER_FIELDS = (
    "q_norm", "q_norm_ratio_vs_d0", "q_drift_cosine_last", "soft_cos_to_l0", "r_bias_soft",
    "evidence_soft", "distractor_soft", "ev_minus_di_eff",
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--input-root", type=Path, default=EXPERIMENT_ARTIFACT_ROOT,
                        help="实验产物目录或 report/summary.json 文件")
    return parser.parse_args(argv)


def _summary_path(root):
    if root.suffix == ".json" and not root.is_dir():
        return root
    report = root / "report/summary.json"
    local = root / "summary.json"
    return local if local.is_file() and not report.is_file() else report


def _dir_signature(root, include_incomplete):
    """用文件大小和 mtime 标记当前磁盘快照。"""
    paths = {_summary_path(root)}
    if root.is_dir():
        names = {"plan.json", "condition.json", "done.json", "basis_summary.json"}
        paths.update(path for path in root.rglob("*") if path.name in names)
        for path in tuple(paths):
            if path.name == "plan.json":
                if basis := summarize._read_json(path).get("basis_path"):
                    paths.add(Path(basis).with_name("basis_summary.json"))
            elif path.name == "condition.json" and (
                include_incomplete or path.parent.parent / "done.json" in paths
            ):
                paths.update(path.with_name(name) for name in
                             ("records.jsonl", "details.jsonl", "judge_summary.json"))

    signature = []
    for path in sorted(paths):
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        signature.append((path, stat.st_size, stat.st_mtime_ns))
    return tuple(signature)


def _read_records(path, expected, complete):
    records = {}
    with path.open("rb") as stream:
        for line in stream:
            if not complete and not line.endswith(b"\n"):
                break
            record = json.loads(line)
            qid = record["question_id"]
            if qid in records or (expected is not None and qid not in expected):
                raise ValueError(f"{path}: unexpected or duplicate question {qid}")
            records[qid] = record
    return records


def _layer_means(records):
    layers = defaultdict(list)
    for record in records.values():
        for layer in record["layers"]:
            layers[layer["layer"]].append(layer)
    return [{**summarize._means(layers[index]), "layer": index} for index in sorted(layers)]


def _baseline_id(condition_id):
    return str(Path(condition_id).with_name(summarize.BASELINE_NAME))


def _load_run(root, run, directories, paths, include_incomplete, summary, raw, hidden_style_entries):
    run_id = str(run.relative_to(root))
    plan_path, done_path = run / "plan.json", run / "done.json"
    plan = summarize._read_json(plan_path) if plan_path in paths else {}
    done = summarize._read_json(done_path) if done_path in paths else None
    expected = set(plan["question_ids"]) if "question_ids" in plan else None
    planned = plan.get("conditions", {})
    if done is not None and expected is not None and (
        done["questions"], done["conditions"], done["records"]
    ) != (len(expected), len(planned), len(expected) * len(planned)):
        raise ValueError(f"{done_path}: completion counts differ from the plan")

    directories.update(run / name for name in planned)
    complete = done is not None and all(
        directory / name in paths for directory in directories
        for name in ("condition.json", "records.jsonl")
    )
    summary["runs"][run_id] = {"plan": plan, "done": done if complete else None}
    if not complete:
        summary["incomplete_runs"].append(run_id)

    visible = complete or include_incomplete
    observations, judgments = {}, {}
    for directory in sorted(directories):
        name, key = directory.name, str(directory.relative_to(root))
        config, record_path = directory / "condition.json", directory / "records.jsonl"
        condition = (summarize._read_json(config) if config in paths and (visible or name not in planned)
                     else planned[name])
        if not visible:
            # 保留配色占位，跳过进行中的逐题记录。
            hidden_style_entries.append({"id": key, "condition": condition})
            continue
        records = _read_records(record_path, expected, complete) if record_path in paths else {}
        if (name in planned and condition != planned[name]) or (
            complete and expected is not None and records.keys() != expected
        ):
            raise ValueError(f"{directory}: condition or question IDs differ from the plan")
        observations[key] = {qid: summarize._observation(row) for qid, row in records.items()}
        stats, judgments[key] = summarize._judgments(directory, expected if expected is not None else records)
        raw[key] = {
            qid: {
                **row,
                "judge_label": judgments[key]["judge"].get(qid),
                "refusal_label": judgments[key]["refusal"].get(qid),
            }
            for qid, row in records.items()
        }
        summary["conditions"][key] = {
            "condition": condition,
            "samples": len(records),
            "complete": complete or (expected is not None and records.keys() == expected),
            "expected_count": len(expected) if expected is not None else len(records),
            **summarize._aggregate(list(observations[key].values())),
            "layers": _layer_means(records),
            "stop_reasons": dict(Counter(row["stop_reason"] for row in records.values())),
            **stats,
        }

    for key, values in observations.items():
        baseline = _baseline_id(key)
        if key != baseline and baseline in observations:
            pair = summarize._compare(
                key, baseline, values, observations[baseline], judgments[key], judgments[baseline],
            )
            baseline_labels = judgments[baseline]["judge"]
            pair["judge_deltas"] = {qid: int(label) - int(baseline_labels[qid])
                                    for qid, label in judgments[key]["judge"].items()
                                    if qid in baseline_labels}
            summary["paired"].append(pair)


def _load_records(root, paths, include_incomplete, summary, raw, hidden_style_entries):
    directories_by_run = defaultdict(set)
    for path in paths:
        if path.name in ("plan.json", "done.json"):
            if path.parent not in directories_by_run:
                directories_by_run[path.parent] = set()
        elif path.name == "condition.json" and path.parent != root:
            directories_by_run[path.parent.parent].add(path.parent)
    for run, directories in sorted(directories_by_run.items()):
        _load_run(root, run, directories, paths, include_incomplete, summary, raw, hidden_style_entries)

    summary["bases"] = {
        str(path.relative_to(root) if path.is_relative_to(root) else path): summarize._read_json(path)
        for path in sorted(paths) if path.name == "basis_summary.json"
    }


@st.cache_data(show_spinner="正在加载实验数据…", max_entries=4)
def _load_dashboard_cached(root, include_incomplete, signature):
    paths = {path for path, _, _ in signature}
    report = _summary_path(root)
    summary = {"runs": {}, "conditions": {}, "paired": [], "incomplete_runs": [], "bases": {}}
    raw = {}
    hidden_style_entries = []
    if any(path.name == "condition.json" for path in paths) or (
        report not in paths and any(path.name in ("plan.json", "basis_summary.json") for path in paths)
    ):
        source = "records"
        _load_records(root, paths, include_incomplete, summary, raw, hidden_style_entries)
    else:
        source = "summary"
        if report in paths:
            summary = summarize._read_json(report)

    root_label = root.name
    if root == report:
        root_label = (root.parent.parent if root.parent.name == "report" else root.parent).name
    incomplete_runs = set(summary["incomplete_runs"])
    for key, result in summary["conditions"].items():
        run_id = str(Path(key).parent)
        result.update(id=key, run_id=run_id, run_tag=Path(run_id).name or root_label,
                      run_complete=run_id not in incomplete_runs, done_count=result["samples"])
        result.setdefault("complete", True)
        result.setdefault("expected_count", result["samples"])
        result.setdefault("layers", [])

    return {
        **summary,
        "source": source,
        "has_records": any(raw.values()),
        "entries": list(summary["conditions"].values()),
        "hidden_style_entries": hidden_style_entries,
        "records_by_condition": raw,
    }


def load_dashboard_data(input_root, include_incomplete=True):
    """优先聚合原始逐题记录，也可指定汇总报告。"""
    root = Path(input_root).expanduser().resolve()
    return _load_dashboard_cached(root, include_incomplete, _dir_signature(root, include_incomplete))


def _condition_order(condition):
    target = condition["norm_target"]
    return (PRESET_ORDER[condition["name"]], condition["lambda_v"], condition["lambda_k"],
            target if target is not None else 0.0)


def _run_style(run_tag):
    if "screen" in run_tag:
        return 0.09, 0.52, (2, 2)
    if run_tag.startswith("dall"):
        return 0.00, 1.00, (1, 0)
    if run_tag.startswith("d0"):
        return 0.16, 0.80, (6, 3)
    return 0.08, 0.72, (4, 2, 1, 2)


def _model_label(condition):
    return (f"{condition['method'].upper()} · {condition['model']} · {condition['checkpoint']}"
            f" ({condition['compression']}) · {condition['source']}")


def _unique_labels(labels):
    counts = Counter(labels.values())
    for index, key in enumerate(sorted(labels), start=1):
        label = labels[key]
        if counts[label] > 1:
            label = f"[{index}] {label}"
            while label in counts:
                label = f"[{index}] {label}"
            labels[key] = label
    return labels


def _compact_model_labels(entries):
    conditions = {_model_label(entry["condition"]): entry["condition"] for entry in entries}
    multiple_sources = len({condition["source"] for condition in conditions.values()}) > 1
    labels = {}
    for key, condition in conditions.items():
        checkpoint = condition["checkpoint"]
        name = checkpoint if len(checkpoint) <= 32 else condition["model"]
        label = f"{condition['method'].upper()} · {name} ({condition['compression']})"
        labels[key] = _display_text(f"{label} · {condition['source']}" if multiple_sources else label)
    return _unique_labels(labels)


def _run_label(entry):
    return _display_text(f"{_model_label(entry['condition'])} · {entry['run_tag']}")


def _run_choices(entries):
    return {entry["run_id"]: _run_label(entry) for entry in entries}


def _chart_labels(entries, model_labels):
    multiple_models = len({_model_label(entry["condition"]) for entry in entries}) > 1
    multiple_tags = len({entry["run_tag"] for entry in entries}) > 1
    labels = {}
    for entry in entries:
        condition = entry["condition"]
        parts = []
        if multiple_models:
            parts.append(model_labels[_model_label(condition)])
        if multiple_tags:
            parts.append(entry["run_tag"])
        parts.append(condition["condition_name"])
        labels[entry["id"]] = _display_text(" · ".join(parts))
    return _unique_labels(labels)


def _label_chart_rows(rows, entries):
    present = {row["序列"] for row in rows}
    visible = [entry for entry in entries if entry["id"] in present]
    grouped = defaultdict(list)
    for entry in visible:
        grouped[_model_label(entry["condition"]), entry["run_tag"]].append(entry)
    ordered_visible = [entry for group in grouped.values() for entry in group]
    labels = _chart_labels(ordered_visible, _compact_model_labels(ordered_visible))
    for row in rows:
        row["序列"] = labels[row["序列"]]
    ordered_series = {entry["id"]: labels[entry["id"]] for entry in ordered_visible}
    legend_groups = [[labels[entry["id"]] for entry in group] for group in grouped.values()]
    return ordered_series, legend_groups


def _series_styles(entries):
    styles, used = {}, set()
    for entry in sorted(entries, key=lambda item: (_condition_order(item["condition"]), item["id"])):
        condition = entry["condition"]
        key = entry["id"]
        run_tag = entry.get("run_tag") or Path(key).parent.name
        weakness = 1.0 - min(condition["lambda_v"], condition["lambda_k"])
        hue, lightness, saturation, hue_shift = PRESET_COLORS[condition["name"]]
        light_delta, sat_scale, dash = _run_style(run_tag)
        color = _hex(
            hue + hue_shift * weakness,
            min(0.74, max(0.22, lightness + 0.12 * weakness + light_delta)),
            saturation=min(0.92, max(0.10, saturation * sat_scale)),
        )
        while (color, dash) in used:
            color = f"#{(int(color[1:], 16) + 1) % 0x1000000:06x}"
        styles[key] = (color, dash)
        used.add((color, dash))
    return styles


def _default_run_tags(entries):
    tags = {entry["run_tag"] for entry in entries}
    complete = {entry["run_tag"] for entry in entries if entry["run_complete"]}

    def priority(tag):
        return (
            tag not in complete,
            tag != "dall-80-20",
            not tag.startswith("dall-80"),
            tag != "dall-screen-20",
            not tag.startswith("dall"),
            tag != "d0-80-20",
            not tag.startswith("d0"),
            tag,
        )

    return [min(tags, key=priority)] if tags else []


def _select_conditions(entries):
    models = list(dict.fromkeys(_model_label(entry["condition"]) for entry in entries))
    models = st.sidebar.multiselect("模型与压缩设置", models, default=models, format_func=_display_text)
    entries = [entry for entry in entries if _model_label(entry["condition"]) in models]

    tags = sorted({entry["run_tag"] for entry in entries})
    tags = st.sidebar.multiselect("评估运行 run-tag", tags, default=_default_run_tags(entries),
                                  format_func=_display_text)
    entries = [entry for entry in entries if entry["run_tag"] in tags]

    entries.sort(key=lambda entry: (_condition_order(entry["condition"]), entry["id"]))
    names = list(dict.fromkeys(entry["condition"]["condition_name"] for entry in entries))
    names = st.sidebar.multiselect("干预条件", names, default=names, format_func=_display_text)
    return [entry for entry in entries if entry["condition"]["condition_name"] in names], len(models)


def _slice_value(entry, slice_name, key):
    return (entry["layer_slices"][slice_name] or {}).get(key)


def _condition_columns(entry):
    return {
        "模型与压缩设置": _display_text(_model_label(entry["condition"])),
        "运行": _display_text(entry["run_tag"]),
        "干扰会话": DISTRACTOR_LABELS[entry["condition"]["distractors"]],
        "条件": _display_text(entry["condition"]["condition_name"]),
    }


def _bars(title, groups, styles, labels, pct=False, domain=None, reference=None):
    st.markdown(f"**{title}**")
    rows = [{"指标": metric, "序列": entry["id"], "值": value} for entry, metrics in groups
            for metric, value in metrics.items() if value is not None and math.isfinite(value)]
    if not rows:
        st.info(NO_POINTS)
        return
    ordered_series, legend_groups = _label_chart_rows(rows, [entry for entry, _ in groups])
    y = {"field": "值", "type": "quantitative", "title": None}
    if pct:
        y["axis"] = {"format": ".0%"}
    if domain is not None:
        y["scale"] = {"domain": domain}
    spec = interactive_bar_chart_spec(
        x={"field": "指标", "type": "nominal", "sort": list(labels),
           "axis": {"labelAngle": 0, "title": None}},
        y=y, colors={label: styles[key][0] for key, label in ordered_series.items()},
        tooltip=[{"field": "指标"}, {"field": "序列"},
                 {"field": "值", "type": "quantitative", "format": ".1%" if pct else ".4g"}],
        y_references=() if reference is None else (reference,),
        description=title,
        legend_groups=legend_groups if len(legend_groups) > 1 else None,
    )
    render_vega_chart(rows, spec)


def _render_bases(bases):
    with dashboard_section("静态基稳定性"):
        if not bases:
            st.info("当前产物中暂无静态基摘要。")
            return
        st.dataframe([
            {
                "缓存摘要": _display_text(path),
                "Fold 0 / 1 软 token 数": " / ".join(map(str, row["fold_soft_token_counts"])),
                "重叠会话": len(row["overlap_hashes"]),
                "L0 均值余弦": row["stability"]["h0_mean"],
                "K 均值余弦": row["stability"]["k_mean"]["mean"],
                "V 均值余弦": row["stability"]["v_mean"]["mean"],
                "位置模板余弦": row["stability"]["h0_slot_template"],
            }
            for path, row in bases.items()
        ], hide_index=True)


def _score_metrics(row, labels):
    return {label: row[field] for field, label in labels.items()}


def _failure_metrics(row):
    return {label: row["generation"].get(field) for field, label in FAILURE_LABELS.items()}


def _bar_groups(entries, split_models):
    if not split_models:
        yield None, entries
        return
    model_labels = _compact_model_labels(entries)
    groups = defaultdict(list)
    for entry in entries:
        groups[model_labels[_model_label(entry["condition"])]].append(entry)
    yield from groups.items()


def _render_overview(entries, bases, styles, split_models):
    _render_bases(bases)
    with dashboard_section("条件汇总"):
        st.dataframe([
            {
                **_condition_columns(entry),
                "进度": (f"{entry['done_count']}/{entry['expected_count']} · "
                       f"{'已完成' if entry['complete'] else '进行中'}"),
                "裁判题数": entry["judge_samples"],
                **_score_metrics(entry, JUDGE_LABELS | REFUSAL_LABELS),
                **{label: entry["generation"].get(field) for field, label in GENERATION_LABELS.items()},
                Q_JUMP: entry["l7_over_l6_q_norm"],
                "L1 Q 漂移余弦": _slice_value(entry, "L1", "q_drift_cosine_last"),
                "L4–L6 软区 L0 余弦": _slice_value(entry, "L4–L6", "soft_cos_to_l0"),
                "L7 证据占比": _slice_value(entry, "L7", "evidence_soft"),
                "L8+ 证据占比": _slice_value(entry, "L8+", "evidence_soft"),
                "L8+ Δeff": _slice_value(entry, "L8+", "ev_minus_di_eff"),
            }
            for entry in entries
        ], hide_index=True)

    for model, group in _bar_groups(entries, split_models):
        with dashboard_section(model or "核心指标对比"):
            _bars("官方裁判准确率", [(entry, _score_metrics(entry, JUDGE_LABELS)) for entry in group],
                  styles, JUDGE_LABELS.values(), pct=True, domain=[0, 1])
            _bars("语义拒答率", [(entry, _score_metrics(entry, REFUSAL_LABELS)) for entry in group],
                  styles, REFUSAL_LABELS.values(), pct=True, domain=[0, 1])
            _bars("生成失败行为", [(entry, _failure_metrics(entry)) for entry in group],
                  styles, FAILURE_LABELS.values(), pct=True, domain=[0, 1])
            _bars(Q_JUMP, [(entry, {Q_JUMP: entry["l7_over_l6_q_norm"]}) for entry in group],
                  styles, (Q_JUMP,), reference=1)


def _render_paired(entries, paired, styles, split_models):
    selected = {entry["id"]: entry for entry in entries}
    by_condition = {pair["condition"]: pair for pair in paired}
    pairs = [by_condition[key] for key in selected if key in by_condition]
    if not pairs:
        st.info("当前筛选下暂无同题配对差，需要同一运行内的干预条件与基线都有记录。")
        return
    with dashboard_section(
        "同题配对差汇总",
        caption="各差值按同运行内的同题干预值减基线值计算。准确率差和拒答率差统计两侧均已评分的题目。",
    ):
        st.dataframe([
            {
                **_condition_columns(selected[pair["condition"]]),
                "基线": _display_text(Path(pair["baseline"]).name),
                "配对题数": pair["pairs"],
                "裁判配对数": pair["judge_pairs"],
                **{f"Δ {label}": value
                   for label, value in _score_metrics(pair, JUDGE_LABELS | REFUSAL_LABELS).items()},
                **{f"Δ {label}": pair["generation"].get(field)
                   for field, label in GENERATION_LABELS.items()},
                f"Δ {Q_JUMP}": pair["l7_over_l6_q_norm"],
            }
            for pair in pairs
        ], hide_index=True)

    with dashboard_section("配对层指标设置"):
        left, right = st.columns(2)
        layer_slice = left.selectbox("配对层切片", list(summarize.LAYER_SLICES), index=3)
        field = right.selectbox(
            "配对层指标", list(LAYER_LABELS), index=list(LAYER_LABELS).index("soft_cos_to_l0"),
            format_func=LAYER_LABELS.__getitem__,
        )
    label = f"{layer_slice} {LAYER_LABELS[field]}"
    for model, group in _bar_groups([selected[pair["condition"]] for pair in pairs], split_models):
        with dashboard_section(model or "配对差对比"):
            by_entry = [(entry, by_condition[entry["id"]]) for entry in group]
            _bars("Δ 官方裁判准确率", [(entry, _score_metrics(pair, JUDGE_LABELS)) for entry, pair in by_entry],
                  styles, JUDGE_LABELS.values(), pct=True, reference=0)
            _bars("Δ 语义拒答率", [(entry, _score_metrics(pair, REFUSAL_LABELS)) for entry, pair in by_entry],
                  styles, REFUSAL_LABELS.values(), pct=True, reference=0)
            _bars("Δ 生成失败行为", [(entry, _failure_metrics(pair)) for entry, pair in by_entry],
                  styles, FAILURE_LABELS.values(), pct=True, reference=0)
            _bars("Δ 动力学指标", [(entry, {label: _slice_value(pair, layer_slice, field)})
                                 for entry, pair in by_entry],
                  styles, (label,), pct=field in REGION_LABELS, reference=0)


def _layer_chart(entries, styles, layer_range, field, pct=False, log=False, reference=None):
    title = LAYER_LABELS[field]
    st.markdown(f"**{title}**")
    rows = []
    for entry in entries:
        for layer in entry["layers"]:
            value = layer.get(field)
            if (layer_range[0] <= layer["layer"] <= layer_range[1]
                    and value is not None and math.isfinite(value) and (not log or value > 0)):
                rows.append({"层": layer["layer"], "序列": entry["id"], "值": value})
    if not rows:
        st.info(NO_POINTS)
        return
    ordered_series, legend_groups = _label_chart_rows(rows, entries)
    x = {"field": "层", "type": "quantitative", "title": "层号",
         "axis": {"tickMinStep": 1, "format": "d", "labelExpr": "'L' + datum.label"}}
    if layer_range[0] != layer_range[1]:
        x["scale"] = {"domain": list(layer_range), "nice": False}
    y = {"field": "值", "type": "quantitative", "title": title,
         "scale": {"type": "log"} if log else {"zero": False}}
    if pct:
        y["scale"]["domain"] = [0, 1]
        y["axis"] = {"format": ".0%"}
    spec = interactive_line_chart_spec(
        x=x, y=y, colors={label: styles[key][0] for key, label in ordered_series.items()},
        dashes={label: styles[key][1] for key, label in ordered_series.items()},
        tooltip=[{"field": "序列"}, {"field": "层", "type": "quantitative"},
                 {"field": "值", "type": "quantitative", "format": ".1%" if pct else ".4g"}],
        y_references=() if reference is None else (reference,),
        legend_groups=legend_groups if len(legend_groups) > 1 else None,
    )
    render_vega_chart(rows, spec)


def _render_dynamics(entries, styles):
    with dashboard_section("动力学范围"):
        runs = _run_choices(entries)
        selected = st.multiselect("动力学运行", list(runs), default=list(runs), format_func=runs.__getitem__)
        entries = [entry for entry in entries if entry["run_id"] in selected]
        if not entries:
            st.info("请选择至少一个运行以查看动力学曲线。")
            return
        layers = [layer["layer"] for entry in entries for layer in entry["layers"]]
        if not layers:
            st.info("当前筛选暂无逐层记录。传入含 records.jsonl 的目录可查看完整逐层曲线。")
            return
        layer_range = min(layers), max(layers)
        if layer_range[0] < layer_range[1]:
            layer_range = st.slider("层号范围", *layer_range, value=layer_range)
        else:
            st.caption(f"层号范围：L{layer_range[0]}")

    with dashboard_section("软区表征与 V 偏置"):
        left, right = st.columns(2)
        with left:
            field = st.selectbox("软区几何指标", ("soft_cos_to_l0", "ev_cos_to_l0", "di_cos_to_l0",
                                                 "soft_rel_layer_delta", "soft_residual_norm"),
                                 format_func=LAYER_LABELS.__getitem__)
            _layer_chart(entries, styles, layer_range, field)
        with right:
            field = st.selectbox("V 偏置区域", ("r_bias_soft", "r_bias_evidence", "r_bias_distractor"),
                                 format_func=LAYER_LABELS.__getitem__)
            _layer_chart(entries, styles, layer_range, field, pct=True)

    with dashboard_section("Q 模长与漂移"):
        left, right = st.columns(2)
        with left:
            log = st.checkbox("Q 模长使用对数纵轴")
            _layer_chart(entries, styles, layer_range, "q_norm", log=log)
        with right:
            _layer_chart(entries, styles, layer_range, "q_norm_ratio_vs_d0", reference=1)
        field = st.selectbox("Q 方向指标", ("q_drift_cosine_last", "q_drift_cosine_mean", "q_intra_cosine"),
                             format_func=LAYER_LABELS.__getitem__)
        _layer_chart(entries, styles, layer_range, field,
                     reference=None if field == "q_intra_cosine" else 1)

    with dashboard_section("注意力分配与证据区分"):
        left, right = st.columns(2)
        with left:
            region = st.selectbox("注意力区域",
                                  ("evidence_soft", "distractor_soft", "question_suffix", "sink_or_system"),
                                  format_func=REGION_LABELS.__getitem__)
            _layer_chart(entries, styles, layer_range, region, pct=True)
        with right:
            _layer_chart(entries, styles, layer_range, "ev_minus_di_eff", reference=0)


def _judge_flips(qids, baseline, target):
    flips = {}
    for qid in qids:
        labels = tuple(record.get(qid, {}).get("judge_label") for record in (baseline, target))
        if labels in JUDGE_FLIPS:
            flips[qid] = JUDGE_FLIPS[labels]
    return flips


def _diagnostic_metrics(row, layer):
    selected = next((item for item in row["layers"] if item["layer"] == layer), {})
    return {
        **{label: row.get(field) for field, label in GENERATION_LABELS.items()},
        "停止原因": _display_text(row["stop_reason"]),
        **{LAYER_LABELS[field]: selected.get(field) for field in DIAGNOSTIC_LAYER_FIELDS},
    }


def _question_comparison(conditions, records, qid, layer, defaults):
    chosen = st.multiselect(
        "对照条件", list(conditions), default=defaults,
        format_func=lambda key: _display_text(conditions[key]["condition"]["condition_name"]),
    )
    if not chosen:
        st.info("请选择至少一个对照条件。")
        return

    for start in range(0, len(chosen), 3):
        group = chosen[start:start + 3]
        for column, key in zip(st.columns(len(group)), group, strict=True):
            with column.container(border=True):
                st.markdown(f"**{_display_text(conditions[key]['condition']['condition_name'])}**")
                row = records[key].get(qid)
                if row is None:
                    st.info("该条件暂无此题记录。")
                    continue
                st.caption(f"裁判判定 · {JUDGE_VERDICTS[row.get('judge_label')]}")
                st.caption(f"语义拒答 · {REFUSAL_VERDICTS[row.get('refusal_label')]}")
                st.markdown("**生成回答**")
                st.text(_display_text(row["hypothesis"]) or "（空回答）")
                st.markdown("**参考答案**")
                st.text(_display_text(row["reference"]))
                values = _diagnostic_metrics(row, layer)
                st.dataframe(
                    [
                        {"指标": label, "值": f"{value:.4g}" if type(value) is float else str(value)}
                        for label, value in values.items() if value is not None
                    ],
                    hide_index=True, width="stretch",
                )


def _render_diagnostics(data, selected_conditions):
    if not data["has_records"]:
        st.info("逐题诊断需要原始逐题记录。请在 --input-root 中指定实验产物目录。")
        return

    runs = _run_choices(selected_conditions)
    if not runs:
        st.info("当前筛选下暂无可浏览的逐题记录。")
        return
    with dashboard_section("诊断筛选与裁判翻转"):
        run = st.selectbox("诊断运行", list(runs), format_func=runs.__getitem__)
        conditions = {entry["id"]: entry for entry in selected_conditions if entry["run_id"] == run}
        records = data["records_by_condition"]
        targets = [key for key in conditions if key != _baseline_id(key)]

        queue_col, target_col, flip_col = st.columns(3)
        with queue_col:
            queue = st.selectbox("队列", ("全部", "可答题", "应拒答题"))
        with target_col:
            target = st.selectbox(
                "目标干预条件", targets, disabled=not targets,
                format_func=lambda key: _display_text(conditions[key]["condition"]["condition_name"]),
            )
        baseline = None
        if target is not None:
            baseline = _baseline_id(target)
            if baseline in data["conditions"] and baseline not in conditions:
                conditions[baseline] = data["conditions"][baseline]
            st.caption(f"同运行基线 · {Path(baseline).name}")
        conditions = dict(sorted(
            conditions.items(), key=lambda item: _condition_order(item[1]["condition"]),
        ))
        records = {key: records.get(key, {}) for key in conditions}
        qids = sorted({
            qid for rows in records.values() for qid in rows
            if queue == "全部" or ("_abs" in qid) == (queue == "应拒答题")
        })
        flips = _judge_flips(qids, records.get(baseline, {}), records.get(target, {}))
        with flip_col:
            flip = st.selectbox("裁判翻转", ("全部", *JUDGE_FLIPS.values()) if flips else ("全部",))
        if flips:
            counts = Counter(flips.values())
            for column, label in zip(st.columns(len(JUDGE_FLIPS)), JUDGE_FLIPS.values(), strict=True):
                column.metric(label, counts[label])
        elif target is not None:
            st.info("当前队列暂无同题裁判配对，可浏览已有逐题记录。")
        if flip != "全部":
            qids = [qid for qid in qids if flips.get(qid) == flip]
        if not qids:
            st.info("当前筛选下暂无可浏览的逐题记录。")
            return

    with dashboard_section("逐题指标"):
        layers = sorted({row["layer"] for entry in conditions.values() for row in entry["layers"]})
        layer = st.selectbox("诊断层号", layers, index=layers.index(7) if 7 in layers else 0,
                             format_func=lambda value: f"L{value}", disabled=not layers)
        st.dataframe([
            {
                "题目": _display_text(qid),
                "条件": _display_text(conditions[key]["condition"]["condition_name"]),
                "裁判判定": JUDGE_VERDICTS[row.get("judge_label")],
                "语义拒答": REFUSAL_VERDICTS[row.get("refusal_label")],
                "裁判翻转": flips.get(qid) if key == target else None,
                **_diagnostic_metrics(row, layer),
            }
            for qid in qids for key, rows in records.items() if (row := rows.get(qid)) is not None
        ], hide_index=True, width="stretch")
    with dashboard_section("单题生成对照"):
        qid = st.selectbox("题目 question_id", qids, format_func=_display_text)
        defaults = [key for key in conditions if key in (baseline, target) and qid in records[key]]
        if not defaults:
            defaults = [next(key for key, rows in records.items() if qid in rows)]
        _question_comparison(conditions, records, qid, layer, defaults)


def main(argv=None):
    args = parse_args(argv)
    st.set_page_config(page_title="exp4 · 软压缩在线因果干预", layout="wide")
    st.title("exp4 · 软压缩在线因果干预")

    root = args.input_root.expanduser().resolve()
    raw_mode = root.is_dir() and next(root.rglob("condition.json"), None) is not None
    include_incomplete = st.sidebar.checkbox("显示进行中运行", value=True) if raw_mode else True
    if st.sidebar.button("刷新最新磁盘数据"):
        _load_dashboard_cached.clear()
    data = load_dashboard_data(root, include_incomplete)
    entries = data["entries"]
    mode = "原始逐题记录" if data["source"] == "records" else "汇总报告"
    complete = sum(info["done"] is not None for info in data["runs"].values())
    judged = sum(bool(entry["judge_samples"]) for entry in entries)
    st.sidebar.caption(
        f"产物路径：`{_display_text(root)}`  \n"
        f"数据源：**{mode}**  \n"
        f"已完成 **{complete}** 个运行，未完成 **{len(data['incomplete_runs'])}** 个运行  \n"
        f"已加载 **{len(entries)}** 个条件，其中 **{judged}** 个已有裁判结果"
    )
    view = st.sidebar.radio("看板视图", VIEWS)
    if not entries:
        if view == VIEWS[0] and data["bases"]:
            _render_bases(data["bases"])
        elif view == VIEWS[3]:
            _render_diagnostics(data, entries)
        else:
            st.info("当前产物路径下暂无可展示的实验数据。")
        return
    selected, model_count = _select_conditions(entries)
    split_models = False
    if view in VIEWS[:2] and model_count > 1:
        split_models = st.radio("图表布局", ("按模型分图", "合并同图"), horizontal=True) == "按模型分图"
    if not selected:
        st.info("当前筛选下暂无可展示的条件。")
        return
    if view == VIEWS[3]:
        _render_diagnostics(data, selected)
        return
    styles = _series_styles([*entries, *data["hidden_style_entries"]])
    if view == VIEWS[0]:
        _render_overview(selected, data["bases"], styles, split_models)
    elif view == VIEWS[1]:
        _render_paired(selected, data["paired"], styles, split_models)
    else:
        _render_dynamics(selected, styles)


if __name__ == "__main__":
    main()
