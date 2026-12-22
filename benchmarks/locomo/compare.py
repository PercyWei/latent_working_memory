"""比较指定 LoCoMo 运行的 F1、Judge Accuracy 和逐题回答。"""

import json

import streamlit as st

from benchmarks.comparison_dashboard import run_comparison, show_judge_accuracy_chart, show_score_chart
from benchmarks.dashboard_data import (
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
    run_columns,
    select_question as select_filtered_question,
)
from benchmarks.data import LOCOMO_CATEGORIES, LOCOMO_COMMIT
from latent_working_memory.dashboard_charts import dashboard_section


def load_run(label, directory):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    metrics = summary["metrics"]
    if (summary["benchmark"] != "locomo" or summary["data"]["source_commit"] != LOCOMO_COMMIT
            or metrics["metric"] != "f1"):
        raise ValueError(f"{label}：需要 LoCoMo 官方 F1 评估结果。")
    path = directory / "details.jsonl"
    stat = path.stat()
    rows = load_details(path, (stat.st_size, stat.st_mtime_ns))
    records = {row["id"]: row for row in rows}
    if not rows or len(records) != len(rows) or any(not qid.strip() for qid in records):
        raise ValueError(f"{label}：逐题结果为空或题号重复。")
    if len(rows) != metrics["samples"] or len(rows) != summary["data"]["samples"]:
        raise ValueError(f"{label}：逐题结果与汇总的题数不一致。")
    categories = {group["category"] for group in metrics["groups"]}
    if not categories or not categories.issubset(LOCOMO_CATEGORIES):
        raise ValueError(f"{label}：题型必须属于 LoCoMo 类别 1–4。")
    judge = load_judge_results(directory, "locomo", records.keys())
    return {"label": label, "directory": directory, "summary": summary, "records": records, "judge": judge}


def validate_runs(runs):
    reference = runs[0]
    expected_data = reference["summary"]["data"]
    expected_groups = {
        group["category"]: group["samples"] for group in reference["summary"]["metrics"]["groups"]
    }
    for run in runs[1:]:
        data = run["summary"]["data"]
        if any(data[key] != expected_data[key] for key in ("source_commit", "samples", "fingerprint")):
            raise ValueError(f"{run['label']} 与 {reference['label']} 的评估数据不一致。")
        groups = {group["category"]: group["samples"] for group in run["summary"]["metrics"]["groups"]}
        if groups != expected_groups or run["records"].keys() != reference["records"].keys():
            raise ValueError(f"{run['label']} 与 {reference['label']} 的题目范围不一致。")
        for sample_id, expected in reference["records"].items():
            actual = run["records"][sample_id]
            if actual["references"] != expected["references"] or any(
                actual["metadata"][key] != expected["metadata"][key]
                for key in ("question", "category", "conversation_id")
            ):
                raise ValueError(f"{run['label']} 的题目 {sample_id} 与参考运行不一致。")


def load_runs(runs):
    """读取已评分运行，并核对数据身份和逐题对齐关系。"""
    loaded = [load_run(label, directory) for label, directory in runs]
    validate_runs(loaded)
    return loaded


def comparison_scores(metrics):
    return {"总体 F1": metrics["score"], **{
        f"{LOCOMO_CATEGORIES[group['category']]} F1": group["score"]
        for group in sorted(metrics["groups"], key=lambda group: group["category"])
    }}


def show_comparison(runs, all_labels, colors=None, show_chart=True):
    st.subheader("F1 对比")
    scores = {run["label"]: comparison_scores(run["summary"]["metrics"]) for run in runs}
    if show_chart:
        show_score_chart(runs, scores, colors, all_labels, title_label="F1", y_field="F1")
    st.dataframe([
        {**run_columns(run), **sample_counts(run["summary"]["metrics"]), **scores[run["label"]]}
        for run in runs
    ], hide_index=True, width="stretch",
       column_config=percent_columns(["覆盖率", *scores[runs[0]["label"]]]))
    st.caption("总体及各题型 F1 均按已答题平均。")
    category_counts = [
        {"题型": group["category_name"], "题数": group["samples"]}
        for group in runs[0]["summary"]["metrics"]["groups"]
    ]
    if show_chart:
        with st.expander("各题型题数"):
            st.dataframe(category_counts, hide_index=True, width="stretch")
    else:
        st.caption("各题型题数　" + " · ".join(f"{row['题型']} {row['题数']} 题" for row in category_counts))
    if show_chart:
        show_judge_accuracy_chart(runs, colors, all_labels)
    show_judge_statistics(runs)


def select_question(runs, filter_label="筛选"):
    """单运行与跨运行共用；仅当所有运行都有裁判结果时按裁判筛选。"""
    records = runs[0]["records"]
    categories = sorted({row["metadata"]["category"] for row in records.values()})
    conversations = list(dict.fromkeys(row["metadata"]["conversation_id"] for row in records.values()))
    judged = all(run.get("judge") for run in runs)
    if judged:
        options = ("裁判分歧", "全错", "全对") if len(runs) > 1 else ("错误", "正确")
    else:
        options = ("存在差异", "非满分", "全满分") if len(runs) > 1 else ("非满分", "满分")
    with dashboard_section():
        filters = st.columns([1.2, 1, 1, 1.7])
        category = filters[0].selectbox(
            "题型", [None, *categories],
            format_func=lambda value: "全部" if value is None else LOCOMO_CATEGORIES[value],
        )
        conversation = filters[1].selectbox(
            "对话", [None, *conversations], format_func=lambda value: value or "全部",
        )
        choice = filters[2].selectbox(filter_label, ("全部", *options),
                                      help="按裁判判定筛选" if judged else "按 F1 筛选")
        keyword = filters[3].text_input("关键词筛选", placeholder="题号或问题关键词").strip().casefold()
        ids = []
        for qid, row in records.items():
            metadata = row["metadata"]
            if category is not None and category != metadata["category"]:
                continue
            if conversation is not None and conversation != metadata["conversation_id"]:
                continue
            if keyword and keyword not in qid.casefold() and keyword not in metadata["question"].casefold():
                continue
            scores = [run["judge"]["records"][qid]["correct"] if judged else run["records"][qid]["score"]
                      for run in runs]
            if matches_scores(scores, choice):
                ids.append(qid)
        return select_filtered_question(
            records, ids, format_func=lambda qid: f"{qid} · {records[qid]['metadata']['question']}",
        )


def show_answer_comparison(runs):
    sample_id = select_question(runs)
    if sample_id is None:
        return
    reference = runs[0]["records"][sample_id]
    st.text(reference["metadata"]["question"])
    st.caption("参考答案")
    st.code("\n".join(reference["references"]), language=None, wrap_lines=True)

    def render_body(run):
        row = run["records"][sample_id]
        if show_skipped(row):
            return
        st.caption(f"F1 {row['score']:.2%}")
        st.code(row["prediction"], language=None, wrap_lines=True)
        show_judge_answer(run.get("judge"), sample_id)

    render_answer_cards(runs, render_body)


def main(argv=None):
    run_comparison(
        "LoCoMo", load_runs, {"locomo": "LoCoMo"},
        lambda metrics: {"F1": comparison_scores(metrics)},
        lambda runs: show_comparison(runs, [run["label"] for run in runs], show_chart=False),
        show_answer_comparison, argv,
    )


if __name__ == "__main__":
    main()
