"""MuSiQue 的多参考答案口径，用于样本分桶与在线验证。"""

from collections import Counter
import re
import string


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
