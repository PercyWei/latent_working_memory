"""Benchmark 和方法看板共用的侧边栏、图表与对照卡片。"""

from collections import defaultdict

import streamlit as st

from benchmarks.comparison_runs import series_color
from benchmarks.dashboard_data import judge_config
from latent_working_memory.dashboard_charts import (
    dashboard_section,
    interactive_bar_chart_spec,
    render_vega_chart,
)
from latent_working_memory.dashboard_sidebar import (
    sidebar_checkbox_card as sidebar_checkbox_card,
    sidebar_grouped_selector as sidebar_grouped_selector,
    sidebar_overview_card as sidebar_overview_card,
    sidebar_view_card as sidebar_view_card,
)


VIEWS = ("总览与指标对比", "逐题回答对照")
NO_POINTS = "当前筛选下暂无有效数据点。"


def ordered_groups(groups, domain):
    """仅当多组图例按原顺序完整划分可见序列时启用分组。"""
    if not groups:
        return None
    visible = set(domain)
    groups = [[label for label in group if label in visible] for group in groups]
    groups = [group for group in groups if group]
    if (len(groups) > 1 and max(map(len, groups)) > 1
            and [label for group in groups for label in group] == list(domain)):
        return groups
    return None


def legend_groups_from_runs(runs, label_key="chart_label"):
    groups = defaultdict(list)
    use_colors = all("color_group" in run for run in runs)
    if not use_colors and not all("method" in run.get("summary", {}) for run in runs):
        return None  # 直接调用 show_score_chart 时可以只传运行标签。
    for run in runs:
        group = run["color_group"] if use_colors else run["summary"]["method"]
        groups[group].append(run[label_key])
    return ordered_groups(groups.values(), [run[label_key] for run in runs])


def render_grouped_bar_chart(chart, colors, *, x_field, x_order, y_field, y_encoding, tooltip,
                             description, series_field="运行", legend_groups=None, height=320,
                             y_references=()):
    if not chart:
        st.info(NO_POINTS)
        return
    labels = dict.fromkeys(row[series_field] for row in chart)
    palette = {label: colors[label] if colors is not None else series_color(index)
               for index, label in enumerate(labels)}
    spec = interactive_bar_chart_spec(
        x={"field": x_field, "type": "nominal", "sort": list(x_order),
           "axis": {"title": None, "labelAngle": 0}},
        y={"field": y_field, "type": "quantitative", "title": None, **y_encoding},
        colors=palette, series_field=series_field, tooltip=tooltip, height=height,
        y_references=y_references, description=description,
        legend_groups=ordered_groups(legend_groups, palette),
    )
    render_vega_chart(chart, spec)


def percent_columns(names):
    return {name: st.column_config.NumberColumn(format="percent", step=0.0001) for name in names}


def run_columns(run, label_key="label"):
    entry = {"运行": run[label_key]}
    if run.get("checkpoint"):
        entry.update({"checkpoint / 模型": run["checkpoint"], "评估设置": run.get("setting") or "—"})
    return entry


def render_run_configs(runs, *, label_key="label", config_fn=None):
    with st.expander("运行配置"):
        for run in runs:
            st.markdown(f"**{run[label_key]}**")
            if config_fn is not None:
                config = config_fn(run)
            else:
                summary = run["summary"]
                config = {"目录": str(run["directory"])}
                if summary["benchmark"] == "ruler":
                    config["模型配置"] = summary["model"]
                    if "protocol" in summary:
                        config["评估协议"] = summary["protocol"]
                    if "resources" in summary:
                        config["执行统计"] = summary["resources"]
                else:
                    config["模型配置"] = summary["settings"]
                if "judge" in summary:
                    config["评分配置"] = summary["judge"]
                if run.get("judge"):
                    config["裁判配置"] = judge_config(run["judge"])
            st.json(config, expanded=False)


def matches_scores(scores, choice):
    """F1 比较原始得分，判定筛选比较各运行的正误。"""
    if choice == "全部":
        return True
    if None in scores:
        return False
    if choice in ("存在差异", "存在分歧", "裁判分歧"):
        return len(set(scores)) > 1
    if choice == "非满分":
        return any(score != 1 for score in scores)
    if choice in ("满分", "全满分", "正确", "全对", "全部正确"):
        return all(score == 1 for score in scores)
    if choice in ("错误", "全错", "全部错误"):
        return not any(scores)
    raise ValueError(f"未知筛选条件 {choice}")


def select_question(records, ids, *, label="题目", format_func=str):
    st.caption(f"符合筛选条件：{len(ids)} / {len(records)} 题")
    if not ids:
        st.info("当前筛选条件下没有题目。")
        return None
    return st.selectbox(label, ids, format_func=format_func)


def render_answer_cards(runs, render_body, *, label_key="label"):
    for start in range(0, len(runs), 3):
        batch = runs[start:start + 3]
        for column, run in zip(st.columns(len(batch)), batch, strict=True):
            card_label = run[label_key]
            with column.container(border=True):
                st.markdown(f"**{card_label}**")
                if run.get("checkpoint") and run["checkpoint"] not in card_label:
                    st.caption(run["checkpoint"])
                render_body(run)


def render_memory_section(title, caption, overview, conversations, *, details_label,
                          overview_config=None, details_config=None):
    with dashboard_section(title, caption=caption):
        st.dataframe(overview, hide_index=True, width="stretch", column_config=overview_config)
        with st.expander(details_label):
            st.dataframe(conversations, hide_index=True, width="stretch", column_config=details_config)
