"""LatentPress 的 benchmark 结果看板。"""

import streamlit as st

from benchmarks.checkpoint_dashboard import run_dashboard
from benchmarks.dashboard_ui import render_memory_section


def show_memory(runs):
    overview = []
    conversations = []
    for run in runs:
        label = run["label"]
        summary = run["summary"]
        settings = summary["settings"]
        memory = summary["method_metrics"]
        overview.append({
            "运行": label,
            "压缩倍率": f"{settings['factor']}×",
            "编码窗长": str(settings["enc_window"]) if settings["enc_window"] else "整段",
            "平均记忆 token 数": memory["mean_memory_tokens"],
            "平均保留比例 (%)": 100 * memory["mean_retention_ratio"],
        })
        for conversation_id, stats in summary["conversations"].items():
            conversations.append({
                "运行": label,
                "对话": conversation_id,
                "正文 token 数": stats["context_tokens"],
                "记忆 token 数": stats["memory_tokens"],
                "保留比例 (%)": 100 * stats["memory_tokens"] / stats["context_tokens"],
            })

    render_memory_section(
        "LoCoMo 记忆用量",
        "编码窗长以正文 token 计。保留比例为记忆 token 数除以正文 token 数，均值按对话等权计算。",
        overview, conversations, details_label="各段对话的记忆用量",
        overview_config={
            "平均记忆 token 数": st.column_config.NumberColumn(format="%.1f"),
            "平均保留比例 (%)": st.column_config.NumberColumn(format="%.2f%%"),
        },
        details_config={
            "保留比例 (%)": st.column_config.NumberColumn(format="%.2f%%"),
        },
    )


if __name__ == "__main__":
    run_dashboard("latentpress", "LatentPress", show_memory)
