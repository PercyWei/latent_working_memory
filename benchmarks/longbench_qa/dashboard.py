"""比较 LongBench-QA 各运行的总体及分数据集得分与逐题回答。"""

from functools import partial
import json

import streamlit as st

from benchmarks.comparison_dashboard import (
    run_comparison,
    show_judge_accuracy_chart,
    show_score_chart,
)
from benchmarks.dashboard_data import (
    LONGBENCH_QA_SUBSET_LABELS as SUBSET_LABELS,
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
from latent_working_memory.dashboard_charts import dashboard_section


TASK_LABELS = {"longbench_qa": "LongBench-QA"}
TASK_TYPES = {"single_doc_qa": "单文档问答", "multi_doc_qa": "多文档问答"}


def comparison_scores(metrics):
    return {
        "总体 Answer F1": metrics["score"],
        **{SUBSET_LABELS[g["dataset"]]: g["score"] for g in metrics["groups"] if g["samples"]},
    }


def load_runs(runs):
    """核对选定子集、数据和评分器，按带有子集前缀的题号对齐。"""
    loaded = []
    identity = None
    for label, directory in runs:
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        if summary["benchmark"] != "longbench_qa" or summary["metrics"]["metric"] != "answer_f1":
            raise ValueError(f"{label} 需要 LongBench-QA Answer F1 结果。")
        data = summary["data"]
        if data["split"] != "test" or summary["split"] != data["split"]:
            raise ValueError(f"{label} 需要 LongBench-QA test 的评分结果。")
        source = (data["split"], tuple(data["subsets"]), data["source_release"],
                  data["fingerprint"], summary["scoring"]["source_commit"])
        if identity is not None and source != identity:
            raise ValueError("参与比较的运行需要使用相同的 LongBench-QA 子集、数据和评分器。")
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
                row[key] != first[qid][key]
                for qid, row in records.items() for key in ("dataset", "question", "references")
            ):
                raise ValueError(f"{label} 的数据集、题目或参考答案与其他运行不一致。")
        judge = load_judge_results(directory, "longbench_qa", records.keys())
        loaded.append({"label": label, "directory": directory, "summary": summary,
                       "records": records, "judge": judge})
    return loaded


def show_scores(runs, show_chart=True):
    if show_chart:
        st.subheader("Answer F1 对比")
        scores = {run["label"]: comparison_scores(run["summary"]["metrics"]) for run in runs}
        show_score_chart(runs, scores, None, title_label="Answer F1", y_field="Answer F1")
    totals, groups = [], []
    for run in runs:
        entry = run_columns(run)
        metrics = run["summary"]["metrics"]
        totals.append({**entry, **sample_counts(metrics), "宏平均 F1": metrics["score"],
                       "微平均 F1": metrics["micro_score"]})
        groups.extend({
            **entry, "数据集": SUBSET_LABELS[group["dataset"]], "题型": TASK_TYPES[group["task_type"]],
            **sample_counts(group), "Answer F1": group["score"],
        } for group in metrics["groups"])
    st.subheader("总体表现")
    st.dataframe(totals, hide_index=True, width="stretch",
                 column_config=percent_columns(["覆盖率", "宏平均 F1", "微平均 F1"]))
    st.caption("宏平均对有回答的子集等权计算，微平均对全部已答题等权计算。")
    st.subheader("分数据集表现")
    st.dataframe(groups, hide_index=True, width="stretch",
                 column_config=percent_columns(["覆盖率", "Answer F1"]))
    if show_chart:
        show_judge_accuracy_chart(runs)
    show_judge_statistics(runs)


def show_answers(runs):
    questions = runs[0]["records"]
    judged = all(run.get("judge") for run in runs)
    subsets = [g["dataset"] for g in runs[0]["summary"]["metrics"]["groups"] if g["samples"]]
    with dashboard_section():
        filters = st.columns([1.2, 1, 1.7])
        dataset = filters[0].selectbox(
            "数据集", [None, *subsets],
            format_func=lambda value: "全部" if value is None else SUBSET_LABELS[value],
        )
        if judged:
            options = ("存在分歧", "全错", "全对") if len(runs) > 1 else ("错误", "正确")
        else:
            options = ("存在差异", "非满分", "全满分") if len(runs) > 1 else ("非满分", "满分")
        choice = filters[1].selectbox("判定筛选" if judged else "得分筛选", ("全部", *options),
                                      help="按裁判判定筛选" if judged else "按 Answer F1 筛选")
        keyword = filters[2].text_input("关键词筛选", placeholder="题号或问题关键词").strip().casefold()
        ids = []
        for qid, row in questions.items():
            if dataset is not None and row["dataset"] != dataset:
                continue
            if (keyword and keyword not in qid.casefold()
                    and keyword not in row["question"].casefold()):
                continue
            scores = [
                run["judge"]["records"][qid]["correct"] if judged else run["records"][qid]["score"]
                for run in runs
            ]
            if matches_scores(scores, choice):
                ids.append(qid)
        qid = select_question(questions, ids, label="问题",
                              format_func=lambda q: questions[q]["question"])
    if qid is None:
        return
    row = questions[qid]
    st.text(row["question"])
    st.caption(f"{SUBSET_LABELS[row['dataset']]} · 题号 {qid} · 参考答案")
    st.code("\n".join(row["references"]), language=None, wrap_lines=True)

    def render_body(run):
        answer = run["records"][qid]
        if show_skipped(answer):
            return
        st.caption(f"Answer F1 {answer['score']:.2%}")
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
    run_comparison("LongBench-QA", load_runs, TASK_LABELS,
                   lambda metrics: {"Answer F1": comparison_scores(metrics)},
                   partial(show_scores, show_chart=False), show_answers, argv)


if __name__ == "__main__":
    main()
