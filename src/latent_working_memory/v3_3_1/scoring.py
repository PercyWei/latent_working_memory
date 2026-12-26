"""MuSiQue 的多参考答案评分与独立 QA 评估的公共分组。"""

from collections import Counter, defaultdict
import re
import string


__all__ = ["score_answer", "summarize_qa_groups"]


def _words(text):
    stripped = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", stripped).split()


def score_answer(prediction, references):
    """返回在全部参考答案上分别取最大值的 token F1 和 EM。"""
    words = _words(prediction)
    counts = Counter(words)
    f1, em = 0.0, 0
    for text in references:
        target = _words(text)
        same = int(words == target)
        common = (counts & Counter(target)).total()
        size = len(words) + len(target)
        f1 = max(f1, 2 * common / size if size else 1.0)
        em = max(em, same)
    return f1, em


def summarize_qa_groups(rows, summarize):
    """各评分方式共用题目划分。MuSiQue 的跳数来自原题 ID，和分块后的证据数量无关。"""
    by_source = defaultdict(list)
    by_hops = defaultdict(list)
    by_group = defaultdict(list)
    for row in rows:
        by_source[row["source"]].append(row)
        if "group" in row:
            by_group[row["group"]].append(row)
        elif match := re.match(r"^([234])hop", str(row["id"])):
            by_hops[match[1]].append(row)
    result = {
        "overall": summarize(rows),
        "by_source": {source: summarize(group) for source, group in sorted(by_source.items())},
    }
    if sum(map(len, by_hops.values())) == len(rows):
        result["by_hops"] = {hops: summarize(group) for hops, group in sorted(by_hops.items())}
    if by_group:
        result["by_group"] = {label: summarize(group) for label, group in sorted(by_group.items())}
        paired = [row for row in rows if "gold_expand_prediction" in row]
        if 0 < len(paired) < len(rows):
            result["on_gold"] = summarize_qa_groups(paired, summarize)
    return result
