"""按模型和检索预算比较 BM25-RAG 的评估结果。"""

from benchmarks.checkpoint_dashboard import run_dashboard


if __name__ == "__main__":
    run_dashboard("bm25-rag", "BM25-RAG")
