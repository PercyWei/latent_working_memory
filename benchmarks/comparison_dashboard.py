"""公共 benchmark 看板的运行选择、核心指标图与逐题对照布局。"""

import argparse
from pathlib import Path

import streamlit as st

from benchmarks.comparison_runs import (
    assign_compact_labels,
    config_entries,
    prepare_runs,
    scope_name,
    series_color,
)
from benchmarks.dashboard_data import file_signature, judge_config, judge_groups
from benchmarks.dashboard_ui import (
    VIEWS,
    legend_groups_from_runs,
    render_grouped_bar_chart,
    render_run_configs,
    sidebar_checkbox_card,
    sidebar_grouped_selector,
    sidebar_overview_card,
    sidebar_view_card,
)
from latent_working_memory.dashboard_charts import dashboard_section


def show_score_chart(runs, scores_by_label, colors, color_labels=None, *, title_label="得分",
                     y_field="得分", legend_groups=None, label_key="label", height=320):
    """仅展示有得分的序列，配色沿用筛选前的运行顺序。"""
    if colors is None and all("color" in run for run in runs):
        colors = {run[label_key]: run["color"] for run in runs}
    if colors is None and color_labels is not None:
        colors = {label: series_color(index) for index, label in enumerate(color_labels)}
    if legend_groups is None:
        legend_groups = legend_groups_from_runs(runs, label_key)
    metrics = list(dict.fromkeys(metric for scores in scores_by_label.values() for metric in scores))
    chart = []
    fields = ["运行"]
    if any(run.get("checkpoint") for run in runs):
        fields.append("checkpoint / 模型")
    for run in runs:
        label = run[label_key]
        entry = {"运行": label}
        if run.get("checkpoint"):
            entry["checkpoint / 模型"] = run["checkpoint"]
        for metric, score in scores_by_label[label].items():
            if score is not None:
                chart.append({**entry, "指标": metric, y_field: score})
    render_grouped_bar_chart(
        chart, colors, x_field="指标", x_order=metrics, y_field=y_field,
        y_encoding={"scale": {"domain": [0, 1]}, "axis": {"format": ".0%"}},
        tooltip=[{"field": name} for name in (*fields, "指标")] + [
            {"field": y_field, "type": "quantitative", "format": ".2%"},
        ],
        description=f"横轴为指标，纵轴为{title_label}（0%–100%）",
        legend_groups=legend_groups, height=height,
    )


def show_score_panels(runs, score_panels, colors, *, scope_title=None, label_key="label"):
    """按指标面板绘图，并在各图中沿用同一运行顺序与配色。"""
    panels = {run[label_key]: score_panels(run["summary"]["metrics"]) for run in runs}
    for panel in next(iter(panels.values())):
        title = f"{scope_title} · {panel}" if scope_title else panel
        with dashboard_section(title):
            show_score_chart(runs, {label: scores[panel] for label, scores in panels.items()},
                             colors, title_label=title, label_key=label_key)


def show_judge_accuracy_chart(runs, colors=None, color_labels=None, *, scope_title=None, label_key="label"):
    scored = [run for run in runs if run.get("judge")]
    if not scored:
        return
    title = f"{scope_title} · Judge Accuracy" if scope_title else "Judge Accuracy"
    with dashboard_section(title):
        config = judge_config(scored[0]["judge"])
        if any(judge_config(run["judge"]) != config for run in scored[1:]):
            st.warning("所选运行的裁判配置不同。各运行的 Judge Accuracy 可在统计表中查看。")
            return
        st.caption(f"裁判模型 {config['model']} · 所选运行中 {len(scored)}/{len(runs)} 份已完成裁判评分")
        if config["benchmark"] == "qasper":
            st.caption("答案类型沿用各运行的 F1 归类。")
        elif config["benchmark"] == "longbench_qa":
            st.caption("总体为各子集的宏平均。")
        scores_by_label = {
            run[label_key]: {scope: group["score"] for scope, group in judge_groups(run["judge"])}
            for run in scored
        }
        if color_labels is None:
            color_labels = [run[label_key] for run in runs]
        show_score_chart(scored, scores_by_label, colors, color_labels, title_label=title,
                         y_field="Judge Accuracy", label_key=label_key)


def parse_run_paths(title, argv=None):
    """合并两种入口的目录，统一解析路径、检查重复并自动生成标签。"""
    parser = argparse.ArgumentParser(description=f"{title} 跨方法、checkpoint 和评估设置比较。")
    parser.add_argument("--run", nargs="+", action="extend", default=[],
                        metavar="DIRECTORY",
                        help="一个或多个直接包含 summary.json、details.jsonl 的结果目录；相对路径以项目根目录为基准")
    parser.add_argument("--run-file", type=Path, metavar="FILE",
                        help="UTF-8 目录清单，每行一个结果目录；相对路径以项目根目录为基准，忽略空行和 # 注释行")
    args = parser.parse_args(argv)
    if not args.run and args.run_file is None:
        parser.error("至少提供 --run 或 --run-file。")
    entries = [(f"--run 第 {number} 项", directory) for number, directory in enumerate(args.run, 1)]

    if args.run_file is not None:
        run_file = args.run_file.expanduser().resolve()
        try:
            lines = run_file.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError) as error:
            parser.error(f"无法读取运行目录清单 {run_file}：{error}")
        file_entries = [(f"{run_file}:{number}", line.strip()) for number, line in enumerate(lines, 1)
                        if line.strip() and not line.lstrip().startswith("#")]
        if not file_entries:
            parser.error(f"运行目录清单为空：{run_file}")
        entries.extend(file_entries)

    project_root = Path(__file__).resolve().parents[1]
    paths, seen = {}, set()
    for source, directory in entries:
        if not directory.strip():
            parser.error(f"{source} 的结果目录不能为空。")
        path = (project_root / Path(directory).expanduser()).resolve()
        if path in seen:
            parser.error(f"{source} 重复指定结果目录：{path}")
        seen.add(path)
        for depth in range(1, len(path.parts) + 1):
            label = str(Path(*path.parts[-depth:]))
            if label not in paths:
                paths[label] = path
                break
    return paths


@st.cache_data(show_spinner="正在加载评估结果…", max_entries=4)
def load_prepared_cached(title, items, signature, _load_runs):
    """任务名、路径及文件签名共同确定缓存，首次读取时核对整组题目。"""
    return prepare_runs(_load_runs(items))


def comparison_selection(prepared, configs, scope_titles, overview, *, views=VIEWS, key_prefix="cmp"):
    """侧边栏以配置为单位筛选，主图按设置拆分，统计和回答按配置并排。"""
    scope_names = {run["scope"]: scope_name(run["summary"]) for run in prepared}
    scopes = [scope for scope in scope_titles if scope in scope_names]
    methods = {cfg["method"] for cfg in configs}
    overview.caption(
        f"已加载 · {len(prepared)} 份结果 · {len(methods)} 个方法  \n"
        f"{' / '.join(scope_names[scope] for scope in scopes)} · {len(prepared[0]['records'])} 题"
    )
    view = sidebar_view_card(views)
    if len(scopes) > 1:
        scopes = sidebar_checkbox_card("评估设置", scopes, f"{key_prefix}-scope", scope_titles.__getitem__)
        if not scopes:
            st.info("请在左侧勾选至少一个评估设置。")
            return None

    def footer(selected):
        count = sum(scope in cfg["runs"] for cfg in selected for scope in scopes)
        return f"当前选中 · {count} / {len(prepared)} 份结果"

    available = [cfg for cfg in configs if any(scope in cfg["runs"] for scope in scopes)]
    configs = sidebar_grouped_selector(
        available, title="参与比较的配置", group_key_fn=lambda cfg: cfg["method"],
        item_label_fn=lambda cfg: cfg["label"], child_label_fn=lambda cfg: cfg["short_label"],
        key_fn=lambda cfg: cfg["id"], help_fn=lambda cfg: cfg["help"], key_prefix=key_prefix,
        footer_fn=footer,
    )
    if not configs:
        st.info("请在左侧勾选至少一个运行配置。")
        return None

    active = [scope for scope in scopes if any(scope in cfg["runs"] for cfg in configs)]
    by_scope = {scope: [] for scope in active}
    selected = []
    for cfg in configs:
        for scope in active:
            if scope not in cfg["runs"]:
                continue
            label = cfg["label"]
            run = {
                **cfg["runs"][scope], "color": cfg["color"], "chart_label": label,
                "label": f"{label} · {scope_names[scope]}" if len(active) > 1 else label,
            }
            by_scope[scope].append(run)
            selected.append(run)
    paired = [cfg for cfg in configs if len(active) == 2 and all(scope in cfg["runs"] for scope in active)]
    st.caption("悬停图例可高亮对应序列，单击图例可切换显隐。侧边栏可按设置与配置筛选。")
    return view, by_scope, selected, paired


def run_comparison(title, load_runs, scope_labels, score_panels, show_tables, show_answers, argv=None,
                   *, paired_section=None):
    """保留 benchmark 的读取和评分逻辑，统一多方法比较的交互。"""
    paths = parse_run_paths(title, argv)
    st.set_page_config(page_title=f"{title} · 运行比较", layout="wide")
    st.title(f"{title} · 运行比较")
    overview = sidebar_overview_card()
    try:
        prepared = load_prepared_cached(title, tuple(paths.items()), file_signature(paths.values()), load_runs)
        for run in prepared:
            if run["scope"] not in scope_labels:
                raise ValueError(f"{run['alias']} 的 benchmark 与当前看板不一致。")
        configs = config_entries(prepared)
        assign_compact_labels(configs, scope_labels=scope_labels)
    except (OSError, KeyError, ValueError) as error:
        st.error(f"无法比较评估结果。{error}")
        return

    selection = comparison_selection(prepared, configs, scope_labels, overview)
    if selection is None:
        return
    view, by_scope, selected, paired = selection
    if view == VIEWS[0]:
        for scope, runs in by_scope.items():
            colors = {run["chart_label"]: run["color"] for run in runs}
            show_score_panels(runs, score_panels, colors, scope_title=scope_labels[scope],
                              label_key="chart_label")
            show_judge_accuracy_chart(runs, colors, scope_title=scope_labels[scope], label_key="chart_label")
        if paired_section and paired:
            paired_section(paired)
        with dashboard_section("指标统计"):
            show_tables(selected)
            render_run_configs(selected)
    else:
        with dashboard_section("逐题回答对照"):
            show_answers(selected)
