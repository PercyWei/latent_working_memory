"""按原始问题 ID 对照 LongMemEval-S 和 Oracle 的准确率与逐题回答。"""

from collections import Counter
from colorsys import hls_to_rgb
import json

import streamlit as st

from benchmarks.comparison_dashboard import comparison_selection, load_prepared_cached, parse_run_paths
from benchmarks.comparison_runs import assign_compact_labels, config_entries
from benchmarks.dashboard_data import file_signature, load_details, sample_counts, show_skipped
from benchmarks.dashboard_ui import (
    NO_POINTS as NO_POINTS,
    legend_groups_from_runs as _legend_groups,
    matches_scores,
    percent_columns,
    render_answer_cards,
    render_grouped_bar_chart,
    render_run_configs,
    select_question,
    sidebar_overview_card,
)
from benchmarks.longmemeval.data import QUESTION_TYPES
from latent_working_memory.dashboard_charts import dashboard_section


SETTINGS = {"longmemeval_s_cleaned": "S", "longmemeval_oracle": "Oracle"}
SCOPE_TITLES = {key: f"LongMemEval-{label}" for key, label in SETTINGS.items()}
QUESTION_TYPE_LABELS = {
    "single-session-user": "单会话·用户",
    "single-session-preference": "单会话·偏好",
    "single-session-assistant": "单会话·助手",
    "multi-session": "跨会话",
    "temporal-reasoning": "时间推理",
    "knowledge-update": "知识更新",
}
METRIC_NAMES = ("总体准确率", *(QUESTION_TYPE_LABELS[kind] for kind in QUESTION_TYPES), "不可回答")
COHORTS = {"all": "全部", "answerable": "可答题", "unanswerable": "不可答题"}
VIEWS = ("总览与准确率对比", "逐题回答对照")


def comparison_scores(metrics):
    """为公共看板和 checkpoint 看板提供相同顺序与标签的主图指标。"""
    groups = {group["question_type"]: group["score"] for group in metrics["groups"]}
    return {"总体准确率": metrics["score"],
            **{QUESTION_TYPE_LABELS[kind]: groups[kind] for kind in QUESTION_TYPES},
            "不可回答": metrics["abstention"]["score"]}


def load_run(label, directory):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if summary["benchmark"] not in SETTINGS or summary["metrics"]["metric"] != "accuracy":
        raise ValueError(f"{label} 需要 LongMemEval 的评分结果")
    path = directory / "details.jsonl"
    stat = path.stat()
    rows = load_details(path, (stat.st_size, stat.st_mtime_ns))
    records = {row["question_id"]: row for row in rows}
    if not rows or len(records) != len(rows) or any(not qid.strip() for qid in records):
        raise ValueError(f"{label} 的逐题结果为空或题号重复")
    if len(rows) != summary["metrics"]["samples"] or len(rows) != summary["data"]["samples"]:
        raise ValueError(f"{label} 的逐题记录与已评分题数不一致")
    return {"label": label, "directory": directory, "summary": summary, "records": records}


def load_runs(runs):
    """读取各设置的结果，核对同一设置的数据身份和各运行的题目对齐关系。"""
    loaded = [load_run(label, directory) for label, directory in runs]
    first = loaded[0]["records"]
    scope_data, scope_records = {}, {}
    for run in loaded:
        summary, records = run["summary"], run["records"]
        scope = summary["benchmark"]
        data = {key: summary["data"][key] for key in
                ("source_commit", "benchmark", "filename", "samples", "fingerprint")}
        if data["benchmark"] != scope or scope_data.setdefault(scope, data) != data:
            raise ValueError(f"{run['label']} 的同设置数据与其他运行不一致")
        same_scope = scope_records.setdefault(scope, records)
        if first.keys() != records.keys() or any(
            row["reference"] != first[qid]["reference"] or
            row["metadata"]["question"] != first[qid]["metadata"]["question"] or
            row["metadata"]["question_type"] != first[qid]["metadata"]["question_type"]
            for qid, row in records.items()
        ):
            raise ValueError(f"{run['label']} 的题目或参考答案与其他运行不一致")
        if any(row["metadata"]["question_date"] != same_scope[qid]["metadata"]["question_date"]
               for qid, row in records.items()):
            raise ValueError(f"{run['label']} 的同设置提问日期与其他运行不一致")
    return loaded


def load_prepared_runs(paths):
    """缓存整组运行，任一汇总或逐题结果变化时重新校验并排序。"""
    items = tuple(paths.items() if isinstance(paths, dict) else paths)
    signature = file_signature((directory for _, directory in items), ("summary.json", "details.jsonl"))
    return load_prepared_cached("LongMemEval", items, signature, load_runs)


def _config_entries(prepared):
    return config_entries(prepared, id_prefix="lme-config")


def _assign_compact_labels(configs):
    assign_compact_labels(configs, scope_labels=SETTINGS)


def _render_accuracy_chart(runs, colors, *, title_label, legend_groups=None,
                           label_key="chart_label", height=320):
    chart = []
    for run in runs:
        summary = run["summary"]
        entry = {"运行": run[label_key], "设置": SETTINGS[summary["benchmark"]]}
        if run.get("checkpoint"):
            entry["checkpoint / 模型"] = run["checkpoint"]
        for metric, score in comparison_scores(summary["metrics"]).items():
            if score is not None:
                chart.append({**entry, "指标": metric, "准确率": score})
    fields = ["运行", "设置"]
    if any(run.get("checkpoint") for run in runs):
        fields.append("checkpoint / 模型")
    render_grouped_bar_chart(
        chart, colors, x_field="指标", x_order=METRIC_NAMES, y_field="准确率",
        legend_groups=legend_groups,
        y_encoding={"scale": {"domain": [0, 1]}, "axis": {"format": ".0%"}},
        tooltip=[{"field": name} for name in (*fields, "指标")] + [
            {"field": "准确率", "type": "quantitative", "format": ".2%"},
        ],
        height=height, description=f"横轴为指标，纵轴为{title_label}准确率（0%–100%）",
    )


def _render_accuracy_table(runs, *, label_key="label"):
    table = []
    show_coverage = any(run["summary"]["metrics"].get("skipped_samples") for run in runs)
    for run in runs:
        summary = run["summary"]
        metrics = summary["metrics"]
        entry = {"运行": run[label_key], "设置": SETTINGS[summary["benchmark"]], "方法": summary["method"]}
        if run.get("checkpoint"):
            entry.update({"checkpoint / 模型": run["checkpoint"], "评估设置": run.get("setting") or "—"})
        counts = sample_counts(metrics) if show_coverage else {"题数": metrics["samples"]}
        table.append({
            **entry, "裁判": summary["judge"]["model"], **counts,
            "不可回答题数": metrics["abstention"]["samples"], **comparison_scores(metrics),
            "题型宏平均": metrics["task_averaged_accuracy"],
        })
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config=percent_columns((*METRIC_NAMES, "题型宏平均", "覆盖率")))
    st.caption("不可回答题属于六类题型中的子集，也计入所属题型及总体准确率。")


def _render_paired_delta_section(paired_configs):
    chart, rows = [], []
    for cfg in paired_configs:
        s = cfg["runs"]["longmemeval_s_cleaned"]
        oracle = cfg["runs"]["longmemeval_oracle"]
        s_metrics, oracle_metrics = s["summary"]["metrics"], oracle["summary"]["metrics"]
        s_scores, oracle_scores = comparison_scores(s_metrics), comparison_scores(oracle_metrics)
        deltas = {}
        for metric, score in s_scores.items():
            baseline = oracle_scores[metric]
            if score is None or baseline is None:
                continue
            deltas[metric] = score - baseline
            chart.append({
                "运行": cfg["label"], "checkpoint / 模型": cfg["checkpoint"], "指标": metric,
                "差值": deltas[metric], "Oracle": baseline, "S": score,
            })
        s_macro = s_metrics["task_averaged_accuracy"]
        oracle_macro = oracle_metrics["task_averaged_accuracy"]
        transitions = Counter(
            (row["autoeval_label"]["label"], oracle["records"][qid]["autoeval_label"]["label"])
            for qid, row in s["records"].items()
            if row["autoeval_label"] is not None
            and oracle["records"][qid]["autoeval_label"] is not None
        )
        rows.append({
            "运行": cfg["label"], "Oracle 总体": oracle_metrics["score"], "S 总体": s_metrics["score"],
            "Δ总体": deltas.get("总体准确率"),
            "Δ题型宏平均": s_macro - oracle_macro if s_macro is not None and oracle_macro is not None else None,
            "Δ不可回答": deltas.get("不可回答"),
            "同对": transitions[True, True], "仅 Oracle 对": transitions[False, True],
            "仅 S 对": transitions[True, False], "同错": transitions[False, False],
        })

    with dashboard_section(
        "同配置 S − Oracle 差值",
        caption="S 和 Oracle 各自在已答题上计算准确率，正误对照只统计双方均作答的题目。",
    ):
        render_grouped_bar_chart(
            chart, {cfg["label"]: cfg["color"] for cfg in paired_configs},
            x_field="指标", x_order=METRIC_NAMES, y_field="差值",
            legend_groups=_legend_groups(paired_configs, "label"),
            y_encoding={"axis": {"format": "+.0%"}},
            y_references=(0,),
            tooltip=[{"field": name} for name in ("运行", "checkpoint / 模型", "指标")] + [
                {"field": "差值", "type": "quantitative", "format": "+.2%"},
                {"field": "Oracle", "type": "quantitative", "format": ".2%"},
                {"field": "S", "type": "quantitative", "format": ".2%"},
            ],
            description="横轴为指标，纵轴为同配置 S 减 Oracle 的准确率差值，参考线为 0",
        )
        st.dataframe(rows, hide_index=True, width="stretch", column_config=percent_columns(
            ("Oracle 总体", "S 总体", "Δ总体", "Δ题型宏平均", "Δ不可回答")
        ))


def _select_question(runs):
    records = runs[0]["records"]
    verdicts = {"all": "全部"}
    if len(runs) > 1:
        verdicts.update(disagree="存在分歧", all_wrong="全部错误", all_correct="全部正确")
    else:
        verdicts.update(wrong="错误", correct="正确")

    filters = st.columns([1.2, 1.0, 1.1, 1.7])
    category = filters[0].selectbox(
        "题型", [None, *QUESTION_TYPES],
        format_func=lambda kind: "全部" if kind is None else QUESTION_TYPE_LABELS[kind],
    )
    cohort = filters[1].selectbox("题群", list(COHORTS), format_func=COHORTS.__getitem__)
    verdict = filters[2].selectbox("判定筛选", tuple(verdicts), format_func=verdicts.__getitem__)
    keyword = filters[3].text_input("关键词筛选", placeholder="题号或问题关键词").strip().casefold()

    correct_counts = {}
    for qid, row in records.items():
        metadata = row["metadata"]
        if category is not None and metadata["question_type"] != category:
            continue
        if cohort != "all" and (cohort == "unanswerable") != ("_abs" in qid):
            continue
        if keyword and keyword not in qid.casefold() and keyword not in metadata["question"].casefold():
            continue
        judgments = [run["records"][qid]["autoeval_label"] for run in runs]
        scores = [item["label"] if item is not None else None for item in judgments]
        if not matches_scores(scores, verdicts[verdict]):
            continue
        answered = [score for score in scores if score is not None]
        correct_counts[qid] = f"{sum(answered)}/{len(answered)} 对" if answered else "全部跳过"

    def question_label(qid):
        metadata = records[qid]["metadata"]
        kind = QUESTION_TYPE_LABELS[metadata["question_type"]]
        return (f"{qid} · [{kind}{' · 不可答' if '_abs' in qid else ''}] · "
                f"{correct_counts[qid]} · {metadata['question']}")

    qid = select_question(records, list(correct_counts), format_func=question_label)
    return qid, correct_counts.get(qid)


def _render_answers_content(runs, *, label_key="label"):
    with dashboard_section():
        qid, correct = _select_question(runs)
    if qid is None:
        return
    question = runs[0]["records"][qid]
    metadata = question["metadata"]
    kind = QUESTION_TYPE_LABELS[metadata["question_type"]]
    st.caption(f"题号 {qid} · {kind} · {'不可答' if '_abs' in qid else '可答'} · "
               f"当前选中运行 {correct}")
    st.text(metadata["question"])
    st.caption("参考答案")
    st.code(str(question["reference"]), language=None, wrap_lines=True)

    def render_body(run):
        row = run["records"][qid]
        if show_skipped(row):
            return
        verdict = ":green[正确]" if row["autoeval_label"]["label"] else ":red[错误]"
        task = SETTINGS[run["summary"]["benchmark"]]
        date = row["metadata"]["question_date"]
        st.markdown(f"判定 {verdict} · 设置 {task} · 提问日期 {date}")
        st.code(row["hypothesis"], language=None, wrap_lines=True)

    render_answer_cards(runs, render_body, label_key=label_key)


def show_scores(runs, colors=None, show_chart=True):
    """方法看板可直接使用 load_runs 的原始结果与自定义配色。"""
    if show_chart:
        if colors is None:
            colors, groups = {}, {}
            for run in runs:
                summary = run["summary"]
                identity = (summary["method"], json.dumps(summary["settings"], sort_keys=True),
                            summary["judge"]["model"])
                group = groups.setdefault(identity, len(groups))
                hue = (0.60 + group * 0.618) % 1
                lightness = 0.42 if SETTINGS[summary["benchmark"]] == "S" else 0.66
                rgb = hls_to_rgb(hue, lightness, 0.60)
                colors[run["label"]] = "#" + "".join(f"{round(v * 255):02x}" for v in rgb)
        _render_accuracy_chart(runs, colors, title_label="LongMemEval", label_key="label",
                               legend_groups=_legend_groups(runs, "label"))
    st.subheader("准确率统计")
    _render_accuracy_table(runs)


def show_answers(runs):
    st.subheader("逐题回答对照")
    _render_answers_content(runs)


def show_runs(runs):
    """展示一组（运行标签，已评分设置目录），供公共与各方法看板共用。"""
    try:
        runs = load_runs(runs)
    except (OSError, KeyError, ValueError) as error:
        st.error(f"无法读取评估结果。{error}")
        return
    with dashboard_section("准确率对比"):
        show_scores(runs)
        render_run_configs(runs)
    with dashboard_section("逐题回答对照"):
        _render_answers_content(runs)


def main(argv=None):
    paths = parse_run_paths("LongMemEval", argv)
    st.set_page_config(page_title="LongMemEval · 运行比较", layout="wide")
    st.title("LongMemEval · 运行比较")
    overview = sidebar_overview_card()
    try:
        prepared = load_prepared_runs(paths)
        configs = _config_entries(prepared)
        _assign_compact_labels(configs)
    except (OSError, KeyError, ValueError) as error:
        st.error(f"无法读取评估结果。{error}")
        return

    selection = comparison_selection(
        prepared, configs, SCOPE_TITLES, overview, views=VIEWS, key_prefix="lme",
    )
    if selection is None:
        return
    view, by_scope, selected, paired = selection
    if view == VIEWS[0]:
        for scope, runs in by_scope.items():
            with dashboard_section(f"{SCOPE_TITLES[scope]} · 准确率"):
                colors = {run["chart_label"]: run["color"] for run in runs}
                _render_accuracy_chart(runs, colors, title_label=SCOPE_TITLES[scope],
                                       legend_groups=_legend_groups(runs))
        if paired:
            _render_paired_delta_section(paired)
        with dashboard_section("准确率统计"):
            _render_accuracy_table(selected, label_key="chart_label")
            render_run_configs(selected)
    else:
        with dashboard_section("逐题回答对照"):
            _render_answers_content(selected)


if __name__ == "__main__":
    main()
