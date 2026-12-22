"""展示同一 QASPER 划分中各运行的 Answer F1、Judge Accuracy 和逐题回答。"""

from functools import partial
import json

import streamlit as st

from benchmarks.comparison_dashboard import run_comparison, show_judge_accuracy_chart, show_score_chart
from benchmarks.dashboard_data import (
    QASPER_ANSWERABILITY_LABELS,
    QASPER_ANSWER_TYPE_LABELS as ANSWER_TYPE_LABELS,
    load_details,
    load_judge_results,
    sample_counts,
    show_judge_answer,
    show_judge_statistics,
    show_skipped,
)
from benchmarks.dashboard_ui import (
    matches_scores,
    percent_columns,
    render_answer_cards,
    render_run_configs,
    run_columns,
    select_question,
)
from benchmarks.qasper.data import SPLIT_FILES
from benchmarks.vendor.qasper import ANSWER_TYPES
from latent_working_memory.dashboard_charts import dashboard_section


TASK_LABELS = {f"qasper/{split}": f"QASPER · {split}" for split in SPLIT_FILES}


def comparison_scores(metrics):
    """统一主图指标顺序；没有题目的答案类型不绘制分数。"""
    groups = {group["answer_type"]: group for group in metrics["groups"]}
    return {"总体 Answer F1": metrics["score"], **{
        f"{ANSWER_TYPE_LABELS[kind]} F1": groups[kind]["score"] if groups[kind]["samples"] else None
        for kind in ANSWER_TYPES
    }}


def load_runs(runs):
    """读取一组（展示标签，已评分的划分目录），按同一划分的 question_id 对齐。"""
    loaded = []
    identity = None
    for label, directory in runs:
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        if summary["benchmark"] != "qasper" or summary["metrics"]["metric"] != "answer_f1":
            raise ValueError(f"{label} 需要 QASPER Answer F1 结果。")
        data = summary["data"]
        if summary["split"] not in SPLIT_FILES or data["split"] != summary["split"]:
            raise ValueError(f"{label} 需要 QASPER test 的评分结果。")
        source = (summary["split"], data["filename"], data["source_release"], data["fingerprint"],
                  summary["scoring"]["source_commit"])
        if identity is not None and source != identity:
            raise ValueError("参与比较的运行需要使用相同的 QASPER 划分、数据和评分器。")
        identity = source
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
                any(row[field] != first[qid][field] for field in ("paper_id", "question", "references"))
                for qid, row in records.items()
            ):
                raise ValueError(f"{label} 的题目、所属论文或参考答案与其他运行不一致。")
        judge = load_judge_results(directory, "qasper", records.keys())
        loaded.append({"label": label, "directory": directory, "summary": summary, "records": records,
                       "judge": judge})
    return loaded


def show_scores(runs, show_chart=True):
    scores = {run["label"]: comparison_scores(run["summary"]["metrics"]) for run in runs}
    if show_chart:
        st.subheader("Answer F1 对比")
        show_score_chart(runs, scores, None, title_label="Answer F1", y_field="Answer F1")
    totals, groups, answerability = [], [], []
    for run in runs:
        entry = run_columns(run)
        summary = run["summary"]
        metrics = summary["metrics"]
        totals.append({**entry, "划分": summary["split"], **sample_counts(metrics),
                       "Answer F1": metrics["score"]})
        by_type = {item["answer_type"]: item for item in metrics["groups"]}
        for kind in ANSWER_TYPES:
            name = ANSWER_TYPE_LABELS[kind]
            groups.append({**entry, "答案类型": name, **sample_counts(by_type[kind]),
                           "Answer F1": scores[run["label"]][f"{name} F1"]})
        for group in metrics.get("by_answerability", ()):
            answerability.append({
                **entry, "可答性": QASPER_ANSWERABILITY_LABELS[group["answerability"]],
                **sample_counts(group), "Answer F1": group["score"],
            })
    for title, rows in (
        ("总体表现", totals), ("分答案类型表现", groups), ("分可答性表现", answerability),
    ):
        if not rows:
            continue
        st.subheader(title)
        st.dataframe(rows, hide_index=True, width="stretch",
                     column_config=percent_columns(["覆盖率", "Answer F1"]))
    st.caption("答案类型取最高 F1 对应的人工标注，跳过题取首份标注。可答性按全部标注固定分组。")
    if show_chart:
        show_judge_accuracy_chart(runs)
    show_judge_statistics(runs)


def show_answers(runs):
    questions = runs[0]["records"]
    papers = list(dict.fromkeys(row["paper_id"] for row in questions.values()))
    with dashboard_section():
        filters = st.columns([1.3, 1, 1, 1.7])
        paper_id = filters[0].selectbox("论文", [None, *papers], format_func=lambda value: value or "全部")
        answer_type = filters[1].selectbox(
            "答案类型", [None, *ANSWER_TYPES],
            format_func=lambda value: "全部" if value is None else ANSWER_TYPE_LABELS[value],
            help="任一选中运行的最高 F1 标注属于该类型即保留。",
        )
        options = ("存在差异", "非满分", "全满分") if len(runs) > 1 else ("非满分", "满分")
        choice = filters[2].selectbox("得分筛选", ("全部", *options))
        keyword = filters[3].text_input("关键词筛选", placeholder="题号或问题关键词").strip().casefold()
        ids = []
        for qid, row in questions.items():
            if paper_id is not None and row["paper_id"] != paper_id:
                continue
            if keyword and keyword not in qid.casefold() and keyword not in row["question"].casefold():
                continue
            answers = [run["records"][qid] for run in runs]
            if answer_type is not None and not any(answer["answer_type"] == answer_type for answer in answers):
                continue
            if matches_scores([answer["score"] for answer in answers], choice):
                ids.append(qid)
        qid = select_question(questions, ids, label="问题", format_func=lambda q: questions[q]["question"])
    if qid is None:
        return
    row = questions[qid]
    st.text(row["question"])
    st.caption(f"论文 {row['paper_id']} · 题号 {qid} · 人工参考答案")
    st.code("\n".join(ref["answer"] for ref in row["references"]), language=None, wrap_lines=True)

    def render_body(run):
        answer = run["records"][qid]
        if show_skipped(answer):
            return
        st.caption(f"{ANSWER_TYPE_LABELS[answer['answer_type']]} · Answer F1 {answer['score']:.2%}")
        st.code(answer["predicted_answer"], language=None, wrap_lines=True)
        show_judge_answer(run.get("judge"), qid)

    render_answer_cards(runs, render_body)


def show_runs(runs):
    try:
        loaded = load_runs(runs)
    except (OSError, KeyError, ValueError) as error:
        st.error(str(error))
        return
    with dashboard_section("指标对比与统计"):
        show_scores(loaded)
        render_run_configs(loaded)
    with dashboard_section("逐题回答对照"):
        show_answers(loaded)


def main(argv=None):
    run_comparison("QASPER", load_runs, {"qasper": "QASPER · test"},
                   lambda metrics: {"Answer F1": comparison_scores(metrics)},
                   partial(show_scores, show_chart=False), show_answers, argv)


if __name__ == "__main__":
    main()
