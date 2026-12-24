"""为每个评估 worker 构造 BM25 索引器和共用阅读器。"""

import torch

from ..rag import RAGAdapter
from .retriever import BM25Retriever


def load_adapter(settings, device=torch.device("cuda", 0)):
    return RAGAdapter(settings, BM25Retriever(), device)
