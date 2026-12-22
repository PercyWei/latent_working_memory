"""段落集多跳 QA 的检索、扩长、排段和固定正文生成。"""

from .bm25 import BM25, BM25Text, normalized
from .ordering import (
    ContextBudgetError,
    order_qa_paragraphs,
    paragraph_text,
    paragraph_token_lengths,
    qa_paragraph_order,
    render_ordered_paragraphs,
    reserved_wiki_title,
    select_qa_paragraphs,
    supporting_lengths,
)
from .pool import (
    atomic_output,
    build_extended_qa_pool,
    expand_qa_sample,
    extract_native_qa,
    load_qa_distractors,
    load_wiki_distractors,
    materialize_extended_rows,
    random_indices,
    read_qa_rows,
    sample_rows,
    separate_output,
    wikipedia_row,
    write_row,
)


__all__ = [
    "BM25",
    "BM25Text",
    "ContextBudgetError",
    "atomic_output",
    "build_extended_qa_pool",
    "expand_qa_sample",
    "extract_native_qa",
    "load_qa_distractors",
    "load_wiki_distractors",
    "materialize_extended_rows",
    "normalized",
    "order_qa_paragraphs",
    "paragraph_text",
    "paragraph_token_lengths",
    "qa_paragraph_order",
    "random_indices",
    "read_qa_rows",
    "render_ordered_paragraphs",
    "reserved_wiki_title",
    "sample_rows",
    "select_qa_paragraphs",
    "separate_output",
    "supporting_lengths",
    "wikipedia_row",
    "write_row",
]
