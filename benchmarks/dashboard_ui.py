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


VIEWS = ("总览与指标对比", "逐题回答对照")
NO_POINTS = "当前筛选下暂无有效数据点。"


def _sidebar_row():
    return st.container(horizontal=True, horizontal_alignment="distribute",
                        vertical_alignment="center", gap="xsmall")


def sidebar_overview_card():
    with st.sidebar.container(border=True):
        with _sidebar_row():
            st.markdown("**数据概览**", width="content")
            if st.button("刷新数据", type="tertiary", width="content"):
                st.cache_data.clear()
        return st.empty()


def sidebar_view_card(views=VIEWS, *, label="看板视图"):
    with st.sidebar.container(border=True):
        st.markdown(f"**{label}**")
        return st.radio(label, views, label_visibility="collapsed")


def sidebar_checkbox_card(title, options, key_prefix, label_fn=str):
    with st.sidebar.container(border=True):
        st.markdown(f"**{title}**")
        return [
            option for option in options
            if st.checkbox(label_fn(option), value=True, key=f"{key_prefix}:{option}")
        ]


def sidebar_grouped_selector(items, *, title, group_key_fn, group_label_fn=str, item_label_fn,
                             child_label_fn, key_fn, help_fn=None, key_prefix="grp", footer_fn=None):
    """父项联动同组子项，折叠和切换视图均保留各子项的选择。"""
    def set_selected(keys, selected):
        for key in keys:
            st.session_state[key] = selected

    def toggle_group(parent_key, keys):
        set_selected(keys, st.session_state[parent_key])

    def toggle_expand(key):
        st.session_state[key] = not st.session_state[key]

    def checkbox(item, label_fn):
        st.checkbox(label_fn(item), key=key_fn(item), help=help_fn(item) if help_fn else None,
                    persist_state="page")

    groups = defaultdict(list)
    for item in items:
        st.session_state.setdefault(key_fn(item), True)
        groups[group_key_fn(item)].append(item)

    with st.sidebar.container(border=True):
        with _sidebar_row():
            st.markdown(f"**{title}**", width="content")
            if len(items) > 1:
                keys = [key_fn(item) for item in items]
                with st.container(horizontal=True, vertical_alignment="center",
                                  gap="xsmall", width="content"):
                    st.button("全选", type="tertiary", width="content",
                              on_click=set_selected, args=(keys, True))
                    st.button("清空", type="tertiary", width="content",
                              on_click=set_selected, args=(keys, False))

        for group_id, group in groups.items():
            if len(group) == 1:
                checkbox(group[0], item_label_fn)
                continue
            parent_key = f"{key_prefix}-group:{group_id}"
            expanded_key = f"{key_prefix}-expand:{group_id}"
            child_keys = [key_fn(item) for item in group]
            count = sum(st.session_state[key] for key in child_keys)
            st.session_state[parent_key] = count == len(child_keys)
            expanded = st.session_state.setdefault(expanded_key, False)
            with _sidebar_row():
                st.checkbox(f"**{group_label_fn(group_id)}**（{count}/{len(group)}）", key=parent_key,
                            on_change=toggle_group, args=(parent_key, child_keys))
                st.button("▾" if expanded else "▸", key=f"{key_prefix}-toggle:{group_id}",
                          type="tertiary", width="content", help="收起子项" if expanded else "展开子项",
                          on_click=toggle_expand, args=(expanded_key,))
            if expanded:
                with st.columns([1, 16], gap="small")[1]:
                    for item in group:
                        checkbox(item, child_label_fn)

        selected = [item for item in items if st.session_state[key_fn(item)]]
        if footer_fn:
            st.caption(footer_fn(selected))
    return selected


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
