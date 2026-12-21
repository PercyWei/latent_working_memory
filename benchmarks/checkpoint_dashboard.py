"""按任务选择并比较模型或 checkpoint 目录下的已评分运行。"""

import argparse
import json
from pathlib import Path

import streamlit as st

from benchmarks import ruler_dashboard as ruler
from benchmarks.comparison_dashboard import show_judge_accuracy_chart, show_score_chart, show_score_panels
from benchmarks.comparison_runs import assign_compact_labels, config_entries, prepare_runs
from benchmarks.dashboard_data import file_signature
from benchmarks.dashboard_ui import (
    VIEWS,
    render_run_configs,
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
}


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
    elif task == "ruler":
        ruler.show_answers(runs)
    else:
        longmemeval._render_answers_content(runs)


def run_dashboard(method, title, render_memory=None, argv=None):
    """按任务选择运行，联动展示核心指标、统计表和逐题回答。"""
    full_context = method == "full-context"
    group_label = "模型" if full_context else "checkpoint"
    task_labels = {**TASK_LABELS, "ruler": "RULER"} if full_context else TASK_LABELS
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
