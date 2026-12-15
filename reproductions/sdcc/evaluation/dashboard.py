"""SDCC 的 benchmark 结果看板。"""

from pathlib import Path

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
        ratio = settings.get("ratio")
        memory = summary["method_metrics"]
        overview.append({
            "运行": label,
            "基座": Path(settings["model_path"]).name,
            "压缩偏移": settings["compress_ratio_scale"] if ratio is None else None,
            "固定保留比例 (%)": 100 * ratio if ratio is not None else None,
            "预填充分块 (token)": settings.get("prefill_chunk_size"),
            "平均记忆 token 数": memory["mean_memory_tokens"],
            "平均保留比例 (%)": 100 * memory["mean_retention_ratio"],
        })
        for conversation_id, stats in summary["conversations"].items():
            conversations.append({
                "运行": label,
                "对话": conversation_id,
                "压缩倍率": f"{stats['compression_factor']}×",
                "正文 token 数": stats["context_tokens"],
                "记忆 token 数": stats["memory_tokens"],
                "保留比例 (%)": 100 * stats["memory_tokens"] / stats["context_tokens"],
            })

    render_memory_section(
        "LoCoMo 记忆用量",
        "固定保留比例为设定值。实际保留比例为记忆 token 数除以正文 token 数，均值按对话等权计算。压缩倍率表示池化窗口大小。",
        overview, conversations, details_label="各段对话的压缩倍率与记忆用量",
        overview_config={
            "固定保留比例 (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "平均记忆 token 数": st.column_config.NumberColumn(format="%.1f"),
            "平均保留比例 (%)": st.column_config.NumberColumn(format="%.2f%%"),
        },
        details_config={
            "保留比例 (%)": st.column_config.NumberColumn(format="%.2f%%"),
        },
    )


if __name__ == "__main__":
    run_dashboard("sdcc", "SDCC", show_memory)
