"""仅依赖标准库的 Okapi BM25 和维基段落假阴性过滤。"""

from collections import Counter, defaultdict
import heapq
import math
import re
from unicodedata import normalize


_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "did", "do", "does", "for",
    "from", "had", "has", "have", "how", "in", "is", "it", "of", "on", "or", "that", "the",
    "their", "they", "this", "to", "was", "were", "what", "when", "where", "which", "who",
    "whom", "whose", "will", "with", "would",
}


def normalized(text):
    return " ".join(re.findall(r"[^\W_]+", normalize("NFKC", text).casefold()))


class BM25:
    def __init__(self, passages, k1=1.5, b=0.75):
        self.passages = []
        self.texts = []
        self.titles = []
        self.postings = defaultdict(list)
        lengths, seen = [], set()
        for paragraph in passages:
            title = normalized(paragraph["title"])
            if title in seen or not paragraph["text"].strip():
                continue
            seen.add(title)
            idx = len(self.passages)
            content = normalized(paragraph["title"] + " " + paragraph["text"])
            terms = content.split()
            self.titles.append(title)
            self.passages.append(paragraph)
            self.texts.append(" " + content + " ")
            lengths.append(len(terms))
            for word, frequency in Counter(terms).items():
                self.postings[word].append((idx, frequency))
        mean = sum(lengths) / max(len(lengths), 1)
        self.norms = [k1 * (1 - b + b * length / max(1, mean)) for length in lengths]
        self.k1 = k1

    def rank(self, query, limit: int | None = None):
        postings = {
            word: self.postings[word]
            for word in sorted(set(normalized(query).split()))
            if word in self.postings
        }
        n = len(self.passages)
        filtered = [
            posting for word, posting in postings.items()
            if word not in _STOPWORDS and (n < 1000 or len(posting) <= 0.5 * n)
        ]
        scores = defaultdict(float)
        for posting in filtered or postings.values():
            idf = math.log1p((n - len(posting) + 0.5) / (len(posting) + 0.5))
            for i, frequency in posting:
                scores[i] += idf * frequency * (1 + self.k1) / (frequency + self.norms[i])
        if limit is not None and limit < len(scores):
            return heapq.nsmallest(limit, scores, key=lambda i: (-scores[i], i))
        return sorted(scores, key=lambda i: (-scores[i], i))

    def negative_filter(self, excluded_titles, answers, supporting_entities=()):
        titles = {normalized(title) for title in excluded_titles}
        phrases = {normalized(text) for text in (*answers, *supporting_entities)}
        needles = tuple(f" {phrase} " for phrase in phrases if phrase)

        def allowed(i):
            return self.titles[i] not in titles and all(s not in self.texts[i] for s in needles)

        return allowed
