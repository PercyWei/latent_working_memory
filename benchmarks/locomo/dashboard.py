"""方法无关的 LoCoMo 看板组件：指标汇总、逐题查看与页面入口。"""

import argparse
import json
from pathlib import Path

import streamlit as st

from benchmarks.comparison_dashboard import show_judge_accuracy_chart
from benchmarks.dashboard_data import (
    file_signature,
    load_details,
    load_judge_results,
    sample_counts,
    show_judge_answer,
    show_judge_statistics,
    show_skipped,
)
from benchmarks.dashboard_ui import (
    VIEWS,
    render_grouped_bar_chart,
    render_run_configs,
    sidebar_overview_card,
    sidebar_view_card,
)
from benchmarks.documents import format_percent
from benchmarks.locomo.compare import comparison_scores, select_question
from benchmarks.longmemeval import dashboard as longmemeval
from benchmarks.qasper import dashboard as qasper_dashboard
from latent_working_memory.dashboard_charts import dashboard_section


def show_scores(metrics, extra_metrics=()):
    """显示官方 F1；方法可追加已格式化的（标签，数值）指标卡。"""
    cards = [("总体 F1", format_percent(metrics["score"])), ("题数", f"{metrics['samples']:,}"),
             *extra_metrics]
    if metrics.get("skipped_samples"):
        cards.append(("覆盖率", format_percent(metrics["coverage"])))
    for column, (label, value) in zip(st.columns(len(cards)), cards, strict=True):
        column.metric(label, value)
    st.caption("总体及各题型 F1 均按已答题平均。")

    scores = comparison_scores(metrics)
    render_grouped_bar_chart(
        [{"运行": "LoCoMo", "指标": metric, "F1": score}
         for metric, score in scores.items() if score is not None],
        None, x_field="指标", x_order=scores, y_field="F1",
        y_encoding={"scale": {"domain": [0, 1]}, "axis": {"format": ".0%"}},
        tooltip=[{"field": "指标"}, {"field": "F1", "type": "quantitative", "format": ".2%"}],
        description="横轴为总体及各题型，纵轴为 LoCoMo F1（0%–100%）",
    )
    st.subheader("题型表现")
    st.dataframe([
        {"题型": group["category_name"], **sample_counts(group),
         "F1 (%)": group["score"] * 100 if group["score"] is not None else None}
        for group in metrics["groups"]
    ], hide_index=True, width="stretch", column_config={
        "F1 (%)": st.column_config.ProgressColumn(format="%.2f%%", min_value=0, max_value=100),
        "覆盖率": st.column_config.NumberColumn(format="percent", step=0.0001),
    })


def _load_answers(directory, metrics):
    path = directory / "details.jsonl"
    stat = path.stat()
    rows = load_details(path, (stat.st_size, stat.st_mtime_ns))
    records = {row["id"]: row for row in rows}
    if len(records) != len(rows) or len(records) != metrics["samples"]:
        raise ValueError(f"{path} 的题号重复或题数与汇总不一致。")
    judge = load_judge_results(directory, "locomo", records.keys())
    return records, judge


def show_answers(directory, metrics):
    records, judge = _load_answers(directory, metrics)
    qid = select_question([{"records": records, "judge": judge}], filter_label="得分筛选")
    if qid is None:
        return
    row = records[qid]
    st.text(row["metadata"]["question"])
    prediction, references = st.columns(2)
    with prediction.container(border=True):
        st.markdown("**模型回答**")
        if not show_skipped(row):
            st.caption(f"F1 {row['score']:.2%}")
            st.code(row["prediction"], language=None, wrap_lines=True)
            show_judge_answer(judge, qid)
    with references.container(border=True):
        st.markdown("**参考答案**")
        st.code("\n".join(row["references"]), language=None, wrap_lines=True)


@st.cache_data(show_spinner=False, max_entries=4)
def _load_task(task, label, directory, signature):
    if task in qasper_dashboard.TASK_LABELS:
        return qasper_dashboard.load_runs([(label, directory)])[0]
    if task in longmemeval.SETTINGS:
        return longmemeval.load_runs([(label, directory)])[0]
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    return {"label": label, "directory": directory, "summary": summary}


def run_dashboard(method, title, render_results=None, argv=None, qasper=False):
    """从方法的运行目录选择已评分的 benchmark 设置。"""
    parser = argparse.ArgumentParser(description=f"查看 {title} 的 benchmark 结果。")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="包含已评分的 benchmark 设置子目录的运行目录")
    directory = parser.parse_args(argv).output_dir.expanduser().resolve()
    if not directory.is_dir():
        parser.error(f"--output-dir 必须指向已有的运行目录：{directory}")
    st.set_page_config(page_title=title, layout="wide")
    st.title(f"{title} · {directory.name}")
    overview = sidebar_overview_card()
    labels = {"locomo": "LoCoMo", **longmemeval.SCOPE_TITLES}
    if qasper:
        labels.update(qasper_dashboard.TASK_LABELS)
    choices = [key for key in labels if (directory / key / "summary.json").is_file()]
    if not choices:
        st.info(f"在 {directory} 下未找到已评分的评估结果。")
        return
    overview.caption(f"运行 · {directory.name}  \n已加载 · {len(choices)} 个任务 · "
                     + " / ".join(labels[key] for key in choices))
    view = sidebar_view_card(VIEWS)
    if len(choices) > 1:
        with st.sidebar.container(border=True):
            st.markdown("**评估任务**")
            selection = st.selectbox("评估任务", choices, format_func=labels.__getitem__,
                                     label_visibility="collapsed")
    else:
        selection = choices[0]
    task_dir = directory / selection
    try:
        run = _load_task(selection, labels[selection], task_dir, file_signature([task_dir]))
        summary = run["summary"]
        task = summary["benchmark"]
        if task == "qasper":
            task = f"qasper/{summary['split']}"
        if summary["method"] != method or task != selection:
            st.error(f"{task_dir} 中的评估结果与 {title} 的方法或任务设置不一致。")
            return
        if task == "locomo" and render_results is not None:
            render_results(task_dir, summary)
            return
        if checkpoint := summary["settings"].get("checkpoint"):
            st.caption(f"{labels[task]} · {Path(checkpoint).name}")
        if view == VIEWS[0]:
            with dashboard_section(labels[task]):
                if task == "locomo":
                    show_scores(summary["metrics"])
                    if (task_dir / "judge_summary.json").is_file():
                        _, run["judge"] = _load_answers(task_dir, summary["metrics"])
                        show_judge_accuracy_chart([run])
                        show_judge_statistics([run])
                elif task in qasper_dashboard.TASK_LABELS:
                    qasper_dashboard.show_scores([run])
                else:
                    longmemeval.show_scores([run])
                render_run_configs([run])
        else:
            with dashboard_section("逐题回答对照"):
                if task == "locomo":
                    show_answers(task_dir, summary["metrics"])
                elif task in qasper_dashboard.TASK_LABELS:
                    qasper_dashboard.show_answers([run])
                else:
                    longmemeval._render_answers_content([run])
    except (OSError, KeyError, ValueError) as error:
        st.error(f"无法读取评估结果。{error}")
