"""按推理跳数展示 MuSiQue 各运行的 Answer F1、EM、Judge Accuracy 和逐题回答。"""

import json

import streamlit as st

from benchmarks.comparison_dashboard import run_comparison, show_judge_accuracy_chart, show_score_panels
from benchmarks.dashboard_data import (
    load_details,
    load_judge_results,
    sample_counts,
    show_judge_answer,
    show_judge_statistics,
    show_skipped,
)
from benchmarks.dashboard_ui import (
    legend_groups_from_runs,
    matches_scores,
    percent_columns,
    render_answer_cards,
    render_grouped_bar_chart,
    render_run_configs,
    run_columns,
    select_question,
)
from benchmarks.musique.data import SPLIT_FILES
from latent_working_memory.dashboard_charts import dashboard_section


TASK_LABELS = {
    **{f"musique/{split}": f"MuSiQue · {split}" for split in SPLIT_FILES},
    "musique/dev/ext": "MuSiQue · dev 扩长版",
}
METRICS = {"Answer F1": "score", "Answer EM": "exact_match"}


def task_key(summary):
    task = f"musique/{summary['split']}"
    variant = summary["settings"].get("input_variant", "official")
    if variant != "official":
        task += f"/{variant}"
    return task


def comparison_panels(metrics):
    """分别比较 F1 与 EM，各图均按总体、2–4 跳排列。"""
    groups = {item["hops"]: item for item in metrics["groups"]}
    return {
        title: {f"总体 {title}": metrics[field], **{
            f"{hops}-hop": groups[hops][field] if groups[hops]["samples"] else None
            for hops in (2, 3, 4)
        }}
        for title, field in METRICS.items()
    }


def load_runs(runs):
    """按输入协议核对数据指纹，跨协议的逐题对照仍须按 question_id 对齐。"""
    loaded = []
    identities = {}
    for label, directory in runs:
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        if summary["benchmark"] != "musique" or summary["metrics"]["metric"] != "answer_f1":
            raise ValueError(f"{label} 需要 MuSiQue Answer F1 结果。")
        data = summary["data"]
        task = task_key(summary)
        if task not in TASK_LABELS or data["split"] != summary["split"]:
            raise ValueError(f"{label} 需要 MuSiQue dev 的评分结果。")
        source = (summary["split"], data["filename"], data["source_release"], data["fingerprint"],
                  summary["scoring"]["source_commit"])
        if identities.setdefault(task, source) != source:
            raise ValueError("参与比较的运行需要使用相同的 MuSiQue 划分、数据和评分器。")
        path = directory / "details.jsonl"
        stat = path.stat()
        rows = load_details(path, (stat.st_size, stat.st_mtime_ns))
        records = {row["question_id"]: row for row in rows}
        if not records or len(records) != len(rows) or any(not qid for qid in records):
            raise ValueError(f"{label} 的逐题结果包含空题号、重复题号或没有题目。")
        if len(records) != summary["metrics"]["samples"] or len(records) != data["samples"]:
            raise ValueError(f"{label} 的逐题结果没有覆盖完整的已评分题目集合。")
        if loaded:
            first = loaded[0]["records"]
            if records.keys() != first.keys() or any(
                any(row[field] != first[qid][field] for field in ("question", "hops", "references"))
                for qid, row in records.items()
            ):
                raise ValueError(f"{label} 的题目、推理跳数或参考答案与其他运行不一致。")
        judge = load_judge_results(directory, "musique", records.keys())
        loaded.append({"label": label, "scope": task, "directory": directory, "summary": summary,
                       "records": records, "judge": judge})
    return loaded


def show_scores(runs):
    totals, groups = [], []
    for run in runs:
        summary = run["summary"]
        metrics = summary["metrics"]
        entry = {**run_columns(run), "划分": summary["split"]}
        totals.append({**entry, **sample_counts(metrics),
                       "Answer F1": metrics["score"], "Answer EM": metrics["exact_match"]})
        groups.extend({**entry, "推理跳数": item["hops"], **sample_counts(item),
                       "Answer F1": item["score"], "Answer EM": item["exact_match"]}
                      for item in metrics["groups"])
    for title, rows in (("总体表现", totals), ("分推理跳数表现", groups)):
        st.subheader(title)
        st.dataframe(rows, hide_index=True, width="stretch",
                     column_config=percent_columns(["覆盖率", *METRICS]))
    show_judge_statistics(runs)


def _show_paired_deltas(paired_configs):
    chart, rows = [], []
    for cfg in paired_configs:
        dev = cfg["runs"]["musique/dev"]["summary"]["metrics"]
        extended = cfg["runs"]["musique/dev/ext"]["summary"]["metrics"]
        row = {"运行": cfg["label"]}
        for metric, field in METRICS.items():
            row.update({f"dev {metric}": dev[field], f"dev-ext {metric}": extended[field],
                        f"Δ{metric}": None})
            if extended[field] is None or dev[field] is None:
                continue
            delta = extended[field] - dev[field]
            chart.append({
                "运行": cfg["label"], "checkpoint / 模型": cfg["checkpoint"], "指标": metric,
                "差值": delta, "dev": dev[field], "dev-ext": extended[field],
            })
            row[f"Δ{metric}"] = delta
        rows.append(row)

    with dashboard_section(
        "同配置 dev-ext − dev 差值",
        caption="扩长版与原版各自在已答题上计算总体得分，再用扩长版减原版。",
    ):
        render_grouped_bar_chart(
            chart, {cfg["label"]: cfg["color"] for cfg in paired_configs},
            x_field="指标", x_order=list(METRICS), y_field="差值",
            y_encoding={"axis": {"format": "+.0%"}},
            tooltip=[{"field": name} for name in ("运行", "checkpoint / 模型", "指标")] + [
                {"field": "差值", "type": "quantitative", "format": "+.2%"},
                {"field": "dev", "type": "quantitative", "format": ".2%"},
                {"field": "dev-ext", "type": "quantitative", "format": ".2%"},
            ],
            description="横轴为指标，纵轴为同配置 dev-ext 减 dev 的得分差值，参考线为 0",
            legend_groups=legend_groups_from_runs(paired_configs, "label"), y_references=(0,),
        )
        st.dataframe(rows, hide_index=True, width="stretch",
                     column_config=percent_columns(name for name in rows[0] if name != "运行"))


def show_answers(runs):
    questions = runs[0]["records"]
    judged = all(run.get("judge") for run in runs)
    with dashboard_section():
        filters = st.columns([1, 1, 1.7])
        hops = filters[0].selectbox(
            "推理跳数", [None, *sorted({row["hops"] for row in questions.values()})],
            format_func=lambda value: "全部" if value is None else f"{value}-hop",
        )
        options = ("存在分歧", "全错", "全对") if len(runs) > 1 else ("错误", "正确")
        choice = filters[1].selectbox("判定筛选", ("全部", *options),
                                      help="按裁判判定筛选" if judged else "按 Answer EM 筛选")
        keyword = filters[2].text_input("关键词筛选", placeholder="题号或问题关键词").strip().casefold()
        ids = []
        for qid, row in questions.items():
            if hops is not None and row["hops"] != hops:
                continue
            if keyword and keyword not in qid.casefold() and keyword not in row["question"].casefold():
                continue
            scores = [run["judge"]["records"][qid]["correct"] if judged else run["records"][qid]["exact_match"]
                      for run in runs]
            if matches_scores(scores, choice):
                ids.append(qid)
        qid = select_question(questions, ids, label="问题", format_func=lambda q: questions[q]["question"])
    if qid is None:
        return
    row = questions[qid]
    st.text(row["question"])
    st.caption(f"题号 {qid} · {row['hops']}-hop · 参考答案")
    st.code("\n".join(row["references"]), language=None, wrap_lines=True)

    def render_body(run):
        answer = run["records"][qid]
        if show_skipped(answer):
            return
        st.caption(f"Answer F1 {answer['score']:.2%} · Answer EM {answer['exact_match']:.2%}")
        st.code(answer["predicted_answer"], language=None, wrap_lines=True)
        show_judge_answer(run.get("judge"), qid)

    render_answer_cards(runs, render_body)


def show_runs(runs):
    try:
        loaded = load_runs(runs)
    except (OSError, KeyError, ValueError) as error:
        st.error(str(error))
        return
    tasks = {run["scope"] for run in loaded}
    if len(tasks) > 1:
        task = st.selectbox("评估任务", [key for key in TASK_LABELS if key in tasks],
                            format_func=TASK_LABELS.__getitem__)
        loaded = [run for run in loaded if run["scope"] == task]
    show_score_panels(loaded, comparison_panels, colors=None)
    show_judge_accuracy_chart(loaded)
    with dashboard_section("指标统计"):
        show_scores(loaded)
        render_run_configs(loaded)
    with dashboard_section("逐题回答对照"):
        show_answers(loaded)


def main(argv=None):
    run_comparison("MuSiQue", load_runs, TASK_LABELS,
                   comparison_panels, show_scores, show_answers, argv, paired_section=_show_paired_deltas)


if __name__ == "__main__":
    main()
