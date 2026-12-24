"""配置本地向量模型，每个 worker 共用一套嵌入模型和阅读器。"""

from pathlib import Path

import torch

from benchmarks.locomo.records import file_identity
from latent_working_memory.cli import positive_int

from ..rag import RAGAdapter, parse_rag_evaluation
from .retriever import DEFAULT_QUERY_INSTRUCTION, DenseRetriever


def parse_dense_evaluation(parser, argv, context_prefix=""):
    # LongBench Pro 的独立摘要评分器也有自己的嵌入模型参数。
    parser.add_argument("--embedding-model-path", type=Path, dest="retrieval_embedding_model_path",
                        default=Path("~/models/Qwen3-Embedding-0.6B"))
    parser.add_argument("--embedding-batch-size", type=positive_int, default=32,
                        dest="retrieval_embedding_batch_size")
    parser.add_argument("--embedding-max-length", type=positive_int, default=1024)
    parser.add_argument("--query-instruction", default=DEFAULT_QUERY_INSTRUCTION)
    args, settings = parse_rag_evaluation(parser, argv, "dense", context_prefix)
    path = args.retrieval_embedding_model_path.expanduser().resolve()
    if not path.is_dir():
        parser.error(f"--embedding-model-path must be an existing directory: {path}")
    settings["retrieval"].update(
        embedding_model_path=str(path), embedding_files=file_identity(path),
        embedding_batch_size=args.retrieval_embedding_batch_size,
        embedding_max_length=args.embedding_max_length, query_instruction=args.query_instruction,
    )
    return args, settings


def load_adapter(settings, device=torch.device("cuda", 0)):
    retrieval = settings["retrieval"]
    retriever = DenseRetriever(
        retrieval["embedding_model_path"], device,
        batch_size=retrieval["embedding_batch_size"], max_length=retrieval["embedding_max_length"],
        query_instruction=retrieval["query_instruction"],
        attn_implementation=settings["model"]["attention_implementation"],
    )
    return RAGAdapter(settings, retriever, device)
