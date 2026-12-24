"""按任务选择并比较模型或 checkpoint 目录下的已评分运行。"""

import argparse
import json
from pathlib import Path

import streamlit as st

from benchmarks import ruler_dashboard as ruler
from benchmarks.comparison_dashboard import show_judge_accuracy_chart, show_score_chart, show_score_panels
from benchmarks.comparison_runs import assign_compact_labels, config_entries, prepare_runs
from benchmarks.dashboard_data import (
    file_signature, load_details, load_judge_results, sample_counts, show_judge_answer,
    show_judge_statistics, show_skipped,
)
from benchmarks.dashboard_ui import (
    VIEWS,
    percent_columns,
    render_answer_cards,
    render_run_configs,
    run_columns,
    select_question,
    sidebar_checkbox_card,
    sidebar_grouped_selector,
    sidebar_overview_card,
    sidebar_view_card,
)
from benchmarks.locomo import compare as locomo
from benchmarks.longbench_qa import dashboard as longbench_qa
from benchmarks.longmemeval import dashboard as longmemeval
from benchmarks.musique import dashboard as musique
from benchmarks.qasper import dashboard as qasper
from latent_working_memory.dashboard_charts import dashboard_section


TASK_LABELS = {
    "locomo": "LoCoMo",
    **longmemeval.SCOPE_TITLES,
    **qasper.TASK_LABELS,
    **musique.TASK_LABELS,
    **longbench_qa.TASK_LABELS,
    "babilong": "BABILong",
    "longbench_pro": "LongBench Pro",
}
DOCUMENT_METRICS = {"babilong": "accuracy", "longbench_pro": "official_score"}


@st.cache_data(show_spinner=False, max_entries=4)
def _discover_configs(method, task_labels, summaries):
    """先按所有任务的汇总确定配置、排序与配色，筛选不改变它们。"""
    runs = []
    for filename, _, _ in summaries:
        path = Path(filename)
        summary = json.loads(path.read_text(encoding="utf-8"))
        task = summary["benchmark"]
        if task == "musique":
            task = musique.task_key(summary)
        elif task == "qasper":
            task = f"qasper/{summary['split']}"
        if summary["method"] != method or task not in task_labels:
            raise ValueError(f"{path.parent} 中的方法或任务与 {method} 不一致。")
        runs.append({
            "label": f"{path.parent.parent.name}/{path.parent.name}", "directory": path.parent,
            "summary": summary, "scope": task,
        })

    configs = config_entries(prepare_runs(runs), id_prefix="checkpoint-run")
    assign_compact_labels(configs, omit_method=True, scope_labels=task_labels)
    return configs


def _load_document_runs(task, items):
    """校验 BABILong 与 LongBench Pro 的 test 子集、评分器和逐题对齐关系。"""
    fields = (("question", "target", "task", "length") if task == "babilong" else
              ("question", "answers", "primary_task", "secondary_task", "token_length",
               "contextual_requirement"))
    runs = []
    for label, directory in items:
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        metrics, data = summary["metrics"], summary["data"]
        if (summary["benchmark"] != task or summary["split"] != "test"
                or metrics["metric"] != DOCUMENT_METRICS[task]):
            raise ValueError(f"{label} 需要 {TASK_LABELS[task]} test 的评分结果。")
        identity = data["source_release"], data["fingerprint"], summary["scoring"]["source_commit"]
        path = directory / "details.jsonl"
        stat = path.stat()
        rows = load_details(path, (stat.st_size, stat.st_mtime_ns))
        records = {row["question_id"]: row for row in rows}
        if not records or any(not qid for qid in records) or not (
            len(records) == len(rows) == metrics["samples"] == data["samples"]
        ):
            raise ValueError(f"{label} 的逐题记录不完整或题号重复。")
        if not runs:
            expected, reference = identity, records
        elif identity != expected or records.keys() != reference.keys() or any(
            row[field] != reference[qid][field] for qid, row in records.items() for field in fields
        ):
            raise ValueError(f"{label} 的评估数据、参考答案或评分器与其他运行不一致。")
        judge = load_judge_results(directory, task, records.keys()) if task == "babilong" else None
        runs.append({"label": label, "directory": directory, "summary": summary,
                     "records": records, "judge": judge})
    return runs


def _document_groups(metrics):
    yield "总体", metrics
    for group in metrics["groups"]:
        label = (f"{group['task']} · {group['length']}" if metrics["metric"] == "accuracy"
                 else group["contextual_requirement"])
        yield label, group


def _document_scores(metrics):
    return {label: group["score"] for label, group in _document_groups(metrics)}


def _show_document_statistics(task, runs):
    rows = []
    for run in runs:
        for label, group in _document_groups(run["summary"]["metrics"]):
            row = {**run_columns(run), "范围": label, **sample_counts(group), "得分": group["score"]}
            if task == "longbench_pro":
                row["pass@1"] = group["pass_at_1"]
            rows.append(row)
    st.dataframe(rows, hide_index=True, width="stretch",
                 column_config=percent_columns(["覆盖率", "得分", "pass@1"]))
    show_judge_statistics(runs)


def _show_document_answers(task, runs):
    records = runs[0]["records"]
    with dashboard_section():
        keyword = st.text_input("关键词筛选", placeholder="题号或问题关键词").strip().casefold()
        ids = [qid for qid, row in records.items()
               if keyword in qid.casefold() or keyword in row["question"].casefold()]
        qid = select_question(records, ids, label="题号")
    if qid is None:
        return
    row = records[qid]
    if task == "babilong":
        group = f"{row['task']} · {row['length']}"
        reference, prediction = row["target"], "predicted_answer"
    else:
        group = f"{row['primary_task']} · {row['secondary_task']} · {row['token_length']}"
        reference, prediction = "\n".join(row["answers"]), "prediction"
    st.text(row["question"])
    st.caption(f"{group} · 参考答案")
    st.code(reference, language=None, wrap_lines=True)

    def render_body(run):
        answer = run["records"][qid]
        if show_skipped(answer):
            return
        st.caption(f"得分 {answer['score']:.2%}")
        st.code(answer[prediction], language=None, wrap_lines=True)
        show_judge_answer(run["judge"], qid)

    render_answer_cards(runs, render_body)


@st.cache_data(show_spinner="正在加载评估结果…", max_entries=16)
def _load_task(task, items, signature):
    """只读取并校验当前任务参与比较的运行，允许独立选择不同数据范围。"""
    if task == "locomo":
        return locomo.load_runs(items)
    if task in qasper.TASK_LABELS:
        return qasper.load_runs(items)
    if task in musique.TASK_LABELS:
        return musique.load_runs(items)
    if task == "longbench_qa":
        return longbench_qa.load_runs(items)
    if task in DOCUMENT_METRICS:
        return _load_document_runs(task, items)
    if task == "ruler":
        return ruler.load_runs(items)
    return longmemeval.load_runs(items)


def show_comparison_chart(runs, colors):
    """将所选运行合并展示，MuSiQue 的 F1 与 EM 分图比较。"""
    task = runs[0]["summary"]["benchmark"]
    if task == "musique":
        show_score_panels(runs, musique.comparison_panels, colors)
        return
    if task == "locomo":
        scores, metric = locomo.comparison_scores, "F1"
    elif task == "qasper":
        scores, metric = qasper.comparison_scores, "Answer F1"
    elif task == "longbench_qa":
        scores, metric = longbench_qa.comparison_scores, "Answer F1"
    elif task in DOCUMENT_METRICS:
        scores, metric = _document_scores, "准确率" if task == "babilong" else "官方得分"
    elif task == "ruler":
        scores, metric = ruler.comparison_scores, "准确率"
    else:
        scores, metric = longmemeval.comparison_scores, "准确率"
    scores_by_label = {run["label"]: scores(run["summary"]["metrics"]) for run in runs}
    show_score_chart(runs, scores_by_label, colors, title_label=metric, y_field=metric)


def _show_overview(task, runs, render_memory):
    colors = {run["label"]: run["color"] for run in runs}
    show_comparison_chart(runs, colors)
    show_judge_accuracy_chart(runs, colors)
    with st.expander("详细统计"):
        if task == "locomo":
            locomo.show_comparison(runs, list(colors), show_chart=False)
        elif task in qasper.TASK_LABELS:
            qasper.show_scores(runs, show_chart=False)
        elif task in musique.TASK_LABELS:
            musique.show_scores(runs)
        elif task == "longbench_qa":
            longbench_qa.show_scores(runs, show_chart=False)
        elif task in DOCUMENT_METRICS:
            _show_document_statistics(task, runs)
        elif task == "ruler":
            ruler.show_scores(runs)
        else:
            longmemeval.show_scores(runs, show_chart=False)
    render_run_configs(runs)
    if task == "locomo" and render_memory is not None:
        render_memory(runs)


def _show_answers(task, runs):
    if task == "locomo":
        locomo.show_answer_comparison(runs)
    elif task in qasper.TASK_LABELS:
        qasper.show_answers(runs)
    elif task in musique.TASK_LABELS:
        musique.show_answers(runs)
    elif task == "longbench_qa":
        longbench_qa.show_answers(runs)
    elif task in DOCUMENT_METRICS:
        _show_document_answers(task, runs)
    elif task == "ruler":
        ruler.show_answers(runs)
    else:
        longmemeval._render_answers_content(runs)


def run_dashboard(method, title, render_memory=None, argv=None):
    """按任务选择运行，联动展示核心指标、统计表和逐题回答。"""
    group_label = "模型" if method in ("vanilla", "bm25-rag", "dense-rag") else "checkpoint"
    task_labels = {**TASK_LABELS, "ruler": "RULER"} if method == "vanilla" else TASK_LABELS
    parser = argparse.ArgumentParser(description=f"比较 {title} {group_label} 下的全部评估运行。")
    parser.add_argument("--output-dir", type=Path, nargs="+", action="extend", required=True,
                        metavar="DIRECTORY", help=f"一个或多个包含已评分结果的 {group_label} 目录")
    directories = list(dict.fromkeys(path.expanduser().resolve()
                                    for path in parser.parse_args(argv).output_dir))
    for directory in directories:
        if not directory.is_dir():
            parser.error(f"--output-dir 必须指向已有的 {group_label} 目录：{directory}")
    if len({directory.name for directory in directories}) != len(directories):
        parser.error(f"参与比较的 {group_label} 目录名须各不相同。")
    st.set_page_config(page_title=title, layout="wide")
    st.title(f"{title} · {group_label + ' 比较' if len(directories) > 1 else directories[0].name}")
    overview = sidebar_overview_card()
    try:
        results = sorted(path.parent for root in directories for path in root.glob("*/summary.json"))
        configs = _discover_configs(method, task_labels, file_signature(results, ("summary.json",)))
    except (OSError, KeyError, ValueError) as error:
        st.error(f"无法读取评估结果。{error}")
        return
    if not configs:
        st.info(f"输入的 {group_label} 目录下未找到已评分的评估结果。")
        return

    tasks = [task for task in task_labels if any(task in cfg["runs"] for cfg in configs)]
    total = sum(len(cfg["runs"]) for cfg in configs)
    overview.caption(f"已加载 · {len(tasks)} 个任务 · {total} 份结果")
    view = sidebar_view_card(VIEWS)
    if len(tasks) > 1:
        tasks = sidebar_checkbox_card("评估任务", tasks, "checkpoint-task", task_labels.__getitem__)
        if not tasks:
            st.info("请在左侧勾选至少一个评估任务。")
            return

    def selection_count(selected):
        count = sum(task in cfg["runs"] for cfg in selected for task in tasks)
        return f"当前选中 · {count} / {total} 份结果"

    selected = sidebar_grouped_selector(
        [cfg for cfg in configs if any(task in cfg["runs"] for task in tasks)],
        title="参与比较的运行", group_key_fn=lambda cfg: cfg["checkpoint"],
        item_label_fn=lambda cfg: cfg["label"],
        child_label_fn=lambda cfg: cfg["short_label"].removeprefix(f"{cfg['checkpoint']} · "),
        key_fn=lambda cfg: cfg["id"], help_fn=lambda cfg: cfg["help"], key_prefix="checkpoint",
        footer_fn=selection_count,
    )
    if not selected:
        st.info("请在左侧勾选至少一个运行。")
        return

    tasks = [task for task in tasks if any(task in cfg["runs"] for cfg in selected)]
    if view == VIEWS[1] and len(tasks) > 1:
        tasks = [st.selectbox("评估任务", tasks, format_func=task_labels.__getitem__)]
    for task in tasks:
        chosen = [cfg for cfg in selected if task in cfg["runs"]]
        items = tuple((cfg["label"], cfg["runs"][task]["directory"]) for cfg in chosen)
        try:
            signature = file_signature(directory for _, directory in items)
            runs = _load_task(task, items, signature)
        except (OSError, KeyError, ValueError) as error:
            st.error(f"无法比较 {task_labels[task]} 的所选运行。{error}")
            continue
        for run, cfg in zip(runs, chosen, strict=True):
            run.update(checkpoint=cfg["checkpoint"], setting=cfg["setting"],
                       color=cfg["color"], color_group=cfg["color_group"])
        if view == VIEWS[0]:
            with dashboard_section(task_labels[task]):
                _show_overview(task, runs, render_memory)
        else:
            with dashboard_section("逐题回答对照"):
                _show_answers(task, runs)
