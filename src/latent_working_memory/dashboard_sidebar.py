"""Streamlit 看板共用的侧边栏卡片。"""

from collections import defaultdict

import streamlit as st


def _sidebar_row():
    return st.container(horizontal=True, horizontal_alignment="distribute",
                        vertical_alignment="center", gap="xsmall")


def sidebar_overview_card(*, title="数据概览", refresh_label="刷新数据"):
    with st.sidebar.container(border=True):
        with _sidebar_row():
            st.markdown(f"**{title}**", width="content")
            if st.button(refresh_label, type="tertiary", width="content"):
                st.cache_data.clear()
        return st.container()


def sidebar_view_card(options, *, label="看板视图", format_func=str):
    with st.sidebar.container(border=True):
        st.markdown(f"**{label}**")
        return st.radio(label, options, format_func=format_func, label_visibility="collapsed")


def _set_selected(keys, selected):
    for key in keys:
        st.session_state[key] = selected


def _selection_header(title, key_prefix, keys):
    with _sidebar_row():
        st.markdown(f"**{title}**", width="content")
        if len(keys) > 1:
            with st.container(horizontal=True, vertical_alignment="center",
                              gap="xsmall", width="content"):
                st.button("全选", key=f"{key_prefix}-select-all", type="tertiary", width="content",
                          on_click=_set_selected, args=(keys, True))
                st.button("清空", key=f"{key_prefix}-clear-all", type="tertiary", width="content",
                          on_click=_set_selected, args=(keys, False))


def sidebar_checkbox_card(title, options, key_prefix, label_fn=str, *, help_fn=None, bulk_actions=False):
    with st.sidebar.container(border=True):
        keys = [f"{key_prefix}:{option}" for option in options]
        for key in keys:
            st.session_state.setdefault(key, True)
        if bulk_actions and len(keys) > 1:
            _selection_header(title, key_prefix, keys)
        else:
            st.markdown(f"**{title}**")
        return [
            option for option, key in zip(options, keys, strict=True)
            if st.checkbox(label_fn(option), key=key, help=help_fn(option) if help_fn else None,
                           persist_state="page")
        ]


def sidebar_grouped_selector(items, *, title, group_key_fn, group_label_fn=str, item_label_fn,
                             child_label_fn, key_fn, help_fn=None, key_prefix="grp", footer_fn=None):
    """父项联动同组子项，折叠和切换视图均保留各子项的选择。"""
    def toggle_group(parent_key, keys):
        _set_selected(keys, st.session_state[parent_key])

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
        _selection_header(title, key_prefix, [key_fn(item) for item in items])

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
