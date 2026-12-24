"""在每篇文档内用 Okapi BM25 排序，保留零分块供预算补位。"""

from benchmarks.qa_extension.bm25 import BM25Text


class BM25Retriever:
    @staticmethod
    def index(chunks: list[str]) -> BM25Text:
        return BM25Text(chunks, k1=1.5, b=0.75)

    @staticmethod
    def rank_batch(indices, queries) -> list[tuple[list[int], int]]:
        """每题返回完整排名和其中正分块的数量。"""
        rankings = []
        for index, query in zip(indices, queries, strict=True):
            hits = index.rank(query)
            matched = set(hits)
            hits.extend(i for i in range(len(index.norms)) if i not in matched)
            rankings.append((hits, len(matched)))
        return rankings
