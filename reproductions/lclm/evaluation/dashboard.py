"""LCLM 的 benchmark 结果看板。"""

import streamlit as st

from benchmarks.checkpoint_dashboard import run_dashboard
from benchmarks.dashboard_ui import render_memory_section


def show_memory(runs):
    overview = []
    conversations = []
    show_agent = any("mean_tool_calls" in run["summary"]["method_metrics"] for run in runs)
    caption = "保留比例为每段对话的记忆 token 数除以正文 token 数，表中均值按对话等权计算。纯文本模式保留全部正文。"
    overview_config = {
        "平均记忆 token 数": st.column_config.NumberColumn(format="%.1f"),
        "平均保留比例 (%)": st.column_config.NumberColumn(format="%.2f%%"),
    }
    if show_agent:
        caption = (
            "平均记忆 token 数和平均保留比例按对话等权计算。纯文本模式保留全部正文。"
            "Agent 的四项指标按未跳过的问题等权计算，有效保留比例为记忆 token 数与去重后展开的原文 "
            "token 数之和除以正文 token 数。"
        )
        overview_config.update({
            "平均调用次数": st.column_config.NumberColumn(format="%.2f"),
            "平均展开段数": st.column_config.NumberColumn(format="%.2f"),
            "有效保留比例 (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "未完成率 (%)": st.column_config.NumberColumn(format="%.2f%%"),
        })
    for run in runs:
        label = run["label"]
        summary = run["summary"]
        settings = summary["settings"]
        memory = summary["method_metrics"]
        row = {
            "运行": label,
            "模式": settings["mode"],
            "压缩倍率": f"{settings['compression_ratio']}×",
            "平均记忆 token 数": memory["mean_memory_tokens"],
            "平均保留比例 (%)": 100 * memory["mean_retention_ratio"],
        }
        if show_agent:
            retention = memory.get("mean_effective_retention_ratio")
            incomplete = memory.get("incomplete_rate")
            row.update({
                "平均调用次数": memory.get("mean_tool_calls"),
                "平均展开段数": memory.get("mean_expanded_segments"),
                "有效保留比例 (%)": 100 * retention if retention is not None else None,
                "未完成率 (%)": 100 * incomplete if incomplete is not None else None,
            })
        overview.append(row)
        for conversation_id, stats in summary["conversations"].items():
            conversations.append({
                "运行": label,
                "对话": conversation_id,
                "正文 token 数": stats["context_tokens"],
                "记忆 token 数": stats["memory_tokens"],
                "保留比例 (%)": 100 * stats["memory_tokens"] / stats["context_tokens"],
            })

    render_memory_section(
        "LoCoMo 记忆用量", caption, overview, conversations, details_label="各段对话的记忆用量",
        overview_config=overview_config,
        details_config={
            "保留比例 (%)": st.column_config.NumberColumn(format="%.2f%%"),
        },
    )


if __name__ == "__main__":
    run_dashboard("lclm", "LCLM", show_memory)
