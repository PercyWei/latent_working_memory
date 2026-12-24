"""按模型和检索预算比较 Dense-RAG 的评估结果。"""

from benchmarks.checkpoint_dashboard import run_dashboard


if __name__ == "__main__":
    run_dashboard("dense-rag", "Dense-RAG")
