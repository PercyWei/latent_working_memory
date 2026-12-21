# Adapted from THUDM/LongBench, LongBench/metrics.py and LongBench/eval.py.
# https://github.com/THUDM/LongBench/tree/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench
# MIT License. See LONGBENCH-LICENSE.txt.
"""LongBench 六个英文问答子集的任务设置和逐题 Answer F1。"""

from collections import Counter
import re
import string


EVALUATOR_REVISION = "2e00731f8d0bff23dc4325161044d0ed8af94c1e"
DATASET_REVISION = "5e628be450b7e67fb7ae6e201bd6d8f7056f7672"
QA_SUBSETS = ("narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique")
SUBSET_TASK_TYPES = {
    "narrativeqa": "single_doc_qa",
    "qasper": "single_doc_qa",
    "multifieldqa_en": "single_doc_qa",
    "hotpotqa": "multi_doc_qa",
    "2wikimqa": "multi_doc_qa",
    "musique": "multi_doc_qa",
}
SUBSET_MAX_NEW_TOKENS = {
    "narrativeqa": 128,
    "qasper": 128,
    "multifieldqa_en": 64,
    "hotpotqa": 32,
    "2wikimqa": 32,
    "musique": 32,
}


def normalize_answer(text):
    text = "".join(ch for ch in text.lower() if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def qa_f1_score(prediction, ground_truth):
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(prediction_tokens)
    recall = num_same / len(ground_truth_tokens)
    return (2 * precision * recall) / (precision + recall)


def score_answer(prediction, references):
    return max(qa_f1_score(prediction, ref) for ref in references)
