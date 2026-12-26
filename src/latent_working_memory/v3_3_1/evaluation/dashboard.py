"""本地比较 v3.3.1 的 LM、QA 独立评估结果及同题 Vanilla 基线。"""

import argparse
from collections import defaultdict
from pathlib import Path

import streamlit as st

from latent_working_memory.v3_3_1.evaluation import dashboard_data
from latent_working_memory.v3_3_1.evaluation.dashboard_data import (
    DEFAULT_INPUT_ROOT,
    PROJECT_ROOT,
    VANILLA_ROOT,
    _document_scope,
    condition_tag,
    config_tag,
    encoding_tag,
    load_details,
    load_judge_details,
    natural_key,
    scan_paths,
)
from latent_working_memory.v3_3_1.evaluation.dashboard_views import (
    LM_TRENDS,
    render_comparison,
    render_lm_samples,
    render_qa_samples,
    run_color,
    run_color_indices,
)


__all__ = [
    "DEFAULT_INPUT_ROOT", "PROJECT_ROOT", "VANILLA_ROOT", "LM_TRENDS", "condition_tag", "config_tag",
    "discover_eval_entries", "load_details", "load_judge_details", "main", "natural_key", "parse_args",
    "render_lm_samples", "render_qa_samples", "run_color",
]

PAGE_TITLE = "v3.3.1 评估看板"
TASK_LABELS = {"lm": "LM 评估", "qa": "QA 评估"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, nargs="+", action="extend", default=[], metavar="DIRECTORY",
        help=f"一个或多个产物目录，默认扫描 {DEFAULT_INPUT_ROOT} 和 {VANILLA_ROOT}",
    )
    args = parser.parse_args(argv)
    args.input = args.input or [DEFAULT_INPUT_ROOT]
    return args


def discover_eval_entries(input_paths):
    return dashboard_data.discover_eval_entries(scan_paths(input_paths, PROJECT_ROOT))


def main(argv=None):
    args = parse_args(argv)
    paths = scan_paths(args.input, PROJECT_ROOT)
    st.set_page_config(page_title=PAGE_TITLE, layout="wide")
    st.title(PAGE_TITLE)

    st.sidebar.header("扫描路径")
    for path in paths:
        st.sidebar.caption(str(path))
    if st.sidebar.button("刷新结果"):
        st.cache_data.clear()
        st.rerun()

    entries = dashboard_data.discover_eval_entries(paths)
    if not entries:
        st.info("未找到 LM 或 QA 评估结果。请检查扫描路径，或先运行 eval_lm.sh / eval_qa.sh。")
        return

    tasks = [task for task in TASK_LABELS if any(entry["task"] == task for entry in entries)]
    if len(tasks) > 1:
        task = st.sidebar.radio("评估任务", tasks, format_func=TASK_LABELS.__getitem__)
    else:
        task = tasks[0]
        st.sidebar.caption(TASK_LABELS[task])

    task_entries = [entry for entry in entries if entry["task"] == task]
    dataset_ids = sorted({entry["dataset_id"] for entry in task_entries}, key=natural_key)
    if len(dataset_ids) > 1:
        dataset_id = st.sidebar.selectbox("数据集", dataset_ids, key=f"dataset:{task}")
    else:
        dataset_id = dataset_ids[0]
        st.sidebar.caption(f"数据集 · {dataset_id}")

    runs = defaultdict(dict)
    for entry in task_entries:
        if entry["dataset_id"] != dataset_id:
            continue
        name, step = entry["series_label"], entry["step"]
        if step in runs[name]:
            st.error(
                f"{dataset_id} 检测到多份 {name} 结果，请用 --input 为同一条件与步数只指定一份结果。"
                f"冲突目录为 {runs[name][step]['directory']} 和 {entry['directory']}。"
            )
            return
        runs[name][step] = entry
    st.sidebar.header("运行筛选")
    selected = {}
    for name, by_step in runs.items():
        latest = by_step[max(by_step)]
        tag = latest["config_tag"] if name == latest["run_name"] else encoding_tag(latest["summary"]["config"])
        label = f"{name} · {tag}" if tag else name
        if st.sidebar.checkbox(label, value=True, key=f"run:{task}:{dataset_id}:{name}"):
            selected[name] = by_step
    if not selected:
        st.info("请在侧边栏勾选需要比较的运行。")
        return

    if task == "qa":
        _document_scope(selected, dataset_id)
    render_comparison(selected, task, dataset_id, run_color_indices(entries))


if __name__ == "__main__":
    main()
