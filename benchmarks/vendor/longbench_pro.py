# Adapted from caskcsg/longcontext, LongBench-Pro/modules/{utils,evaluation}.py
# at 49ee3192bd2f9176515444370348aa55db5348ce and caskcsg/LongBench-Pro
# at 4996884deae51f5e5d23c88da9d857fc54e5fa15 (Apache-2.0).
# ROUGE-L follows pltrdy/rouge, rouge/rouge_score.py (Google Inc., Apache-2.0).
# NDCG@k follows usnistgov/trec_eval, m_ndcg_cut.c.
"""LongBench Pro 官方任务定义、答案归一化与逐题评分。"""

import importlib
import itertools
import math


EVALUATOR_REVISION = "49ee3192bd2f9176515444370348aa55db5348ce"
DATASET_REVISION = "4996884deae51f5e5d23c88da9d857fc54e5fa15"
DEFAULT_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-8B"
LANGUAGES = ("English", "Chinese")
DEFAULT_LANGUAGES = ("English",)
TOKEN_LENGTHS = ("8k", "16k", "32k", "64k", "128k", "256k")
DEFAULT_TOKEN_LENGTHS = ("8k", "16k")
CONTEXTUAL_REQUIREMENTS = ("Full", "Partial")
DEFAULT_CONTEXTUAL_REQUIREMENTS = CONTEXTUAL_REQUIREMENTS
DIFFICULTIES = ("Easy", "Moderate", "Hard", "Extreme")
PRIMARY_TASKS = (
    "T1. Retrieval & Ranking",
    "T2. Sequencing & Structure Reconstruction",
    "T3. Evidence-Grounded QA",
    "T4. Summarization & Synthesis",
    "T5. Attribution & Citation Alignment",
    "T6. Aggregation & Clustering",
    "T7. Consistency & Compliance Checking",
    "T8. Structured & Numeric Reasoning",
    "T9. Version & Code Diff Analysis",
    "T10. Rule Induction & In-Context Learning",
    "T11. Dialogue Memory & Long-Horizon Tracking",
)
TASK_METRIC_CONFIG = {
    "T1.1 Global Cohesive Retrieval": "NDCG",
    "T1.2 Key-Snippet Retrieval": "NDCG",
    "T2.1 Global Timeline Reconstruction": "Pairwise_Accuracy",
    "T2.2 Local Causal Chain Sorting": "Pairwise_Accuracy",
    "T3.1 Multi-Doc Integration QA": "Accuracy",
    "T3.2 Single-Hop Fact QA": "Accuracy",
    "T4.1 Global-Coverage Constrained Summary": "Summary",
    "T4.2 Query-Focused Summary": "Summary",
    "T5.1 Full-Sentence Citation Alignment": "F1_Score",
    "T5.2 Key-Statement Citation Alignment": "F1_Score",
    "T6.1 Large-Scale Document Clustering": "SubEM",
    "T6.2 Targeted Subset Cluster Identification": "F1_Score",
    "T6.3 Global Frequency Analysis": "Pairwise_Accuracy",
    "T7.1 Global Conflict & Inconsistency Localization": "F1_Score",
    "T7.2 Targeted Rule or Condition Violation Detection": "F1_Score",
    "T7.3 Comprehensive Error & Anomaly Sweep": "F1_Score",
    "T8.1 Structured Multi-Source Consistency Verification": "SubEM",
    "T8.2 Single-Source Targeted Aggregation": "SubEM",
    "T8.3 Long-Context Procedural State Tracking": "SubEM",
    "T9.1 Dependency-Aware Multi-Version Impact Analysis": "F1_Score",
    "T9.2 Localized Interface Change Detection": "F1_Score",
    "T10.1 Large-Scale In-Context Rule Induction": "SubEM",
    "T10.2 Targeted Example-Based Rule Induction": "SubEM",
    "T11.1 Long-Range Entity & Commitment Tracking": "Accuracy",
    "T11.2 Short-Range Reference Resolution & State Query": "Accuracy",
}
SUMMARY_PASS_THRESHOLD = 0.65


def get_answer_area(text: str) -> str:
    if "[Answer]" in text:
        text = text[text.rfind("[Answer]") + 8 :]
    elif "[答案]" in text:
        text = text[text.rfind("[答案]") + 4 :]
    return text.strip()


def normalize_answers(answers):
    return [" ".join(a.lower().strip().split()) for a in answers]


def normalize_prediction(prediction):
    return [" ".join(p.strip().split()) for p in get_answer_area(prediction).lower().split("\n")]


def normalize_prediction_abstract(abstract):
    return " ".join(abstract.lower().strip().split())


def accuracy_score(answers, prediction):
    answers = normalize_answers(answers)
    predictions = normalize_prediction(prediction)
    if not answers or not predictions:
        return 0.0
    return float(answers[0] == predictions[0])


def f1_score(answers, prediction):
    answers = set(normalize_answers(answers))
    predictions = set(normalize_prediction(prediction))
    common = answers & predictions
    if not common:
        return 0.0
    precision = len(common) / len(predictions)
    recall = len(common) / len(answers)
    return 2 * precision * recall / (precision + recall)


def sub_em_score(answers, prediction):
    answers = normalize_answers(answers)
    predictions = normalize_prediction(prediction)
    if not answers:
        return 0.0
    return sum(1.0 for a in answers if a in predictions) / len(answers)


def pairwise_accuracy_score(answers, prediction):
    answers = normalize_answers(answers)
    predictions = normalize_prediction(prediction)
    if len(answers) <= 1 or len(predictions) <= 1:
        return 0.0
    n_total = len(predictions) * (len(predictions) - 1) // 2
    prediction_indices = {p: i for i, p in enumerate(predictions)}
    n_correct = sum(
        prediction_indices[a] < prediction_indices[b]
        for a, b in itertools.combinations(answers, 2)
        if a in prediction_indices and b in prediction_indices
    )
    return n_correct / n_total


def ndcg_score(answers, prediction):
    """复现 pytrec_eval 的 ndcg_cut.k，重复项以最后一次出现的位置赋分。"""
    answers = normalize_answers(answers)
    predictions = normalize_prediction(prediction)
    k = len(answers)
    qrels = {a: k - i for i, a in enumerate(answers)}
    run = {p: len(predictions) - i for i, p in enumerate(predictions)}
    ranked = sorted(run.items(), key=lambda item: (-item[1], item[0]))
    dcg = sum(
        qrels[doc] / math.log2(rank + 2)
        for rank, (doc, _) in enumerate(ranked[:k])
        if qrels.get(doc, 0) > 0
    )
    ideal = sorted(qrels.values(), reverse=True)
    idcg = sum(rel / math.log2(rank + 2) for rank, rel in enumerate(ideal[:k]))
    return dcg / idcg if idcg > 0 else 0.0


def _lcs_words(reference, hypothesis):
    """参考句占行，预测句占列。回溯时遇到平局按上游规则向左走。"""
    m, n = len(reference), len(hypothesis)
    table = [[0] * (n + 1) for _ in range(m + 1)]
    for i, ref_word in enumerate(reference, 1):
        for j, hyp_word in enumerate(hypothesis, 1):
            if ref_word == hyp_word:
                table[i][j] = table[i - 1][j - 1] + 1
            else:
                table[i][j] = max(table[i - 1][j], table[i][j - 1])
    i, j = m, n
    while i and j:
        if reference[i - 1] == hypothesis[j - 1]:
            yield reference[i - 1]
            i -= 1
            j -= 1
        elif table[i - 1][j] > table[i][j - 1]:
            i -= 1
        else:
            j -= 1


def rouge_l_f1_score(hypothesis, reference):
    """按 Rouge(exclusive=True) 对所有句对的 LCS 词取并集。"""
    ref_sents = [s.split() for s in reference.split(".") if s.strip()]
    hyp_sents = [s.split() for s in hypothesis.split(".") if s.strip()]
    if not ref_sents or not hyp_sents:
        return 0.0

    m = len({word for sent in ref_sents for word in sent})
    n = len({word for sent in hyp_sents for word in sent})
    union = set()
    for ref in ref_sents:
        for hyp in hyp_sents:
            union.update(_lcs_words(ref, hyp))
    r, p = len(union) / m, len(union) / n
    return 2.0 * (p * r) / (p + r + 1e-8)


def summary_max_rouge_l(answers, prediction, is_zh=False):
    if is_zh:
        try:
            jieba = importlib.import_module("jieba")
        except ImportError as error:
            raise RuntimeError("LongBench Pro 中文 Summary 评分需要安装 jieba") from error
        answers = [" ".join(jieba.cut(a, cut_all=False)) for a in answers]
        prediction = " ".join(jieba.cut(prediction, cut_all=False))
    return max((rouge_l_f1_score(prediction, a) for a in answers), default=0.0)


def summary_score(embedding_scorer, answers, prediction, is_zh=False, alpha=0.5, beta=0.5):
    answers = normalize_answers(answers)
    prediction = normalize_prediction_abstract(prediction)
    if not answers or not prediction:
        return 0.0
    if embedding_scorer is None:
        raise ValueError("LongBench Pro Summary requires an embedding scorer")
    similarity = embedding_scorer.max_cosine_similarity(answers, prediction)
    rouge_l = summary_max_rouge_l(answers, prediction, is_zh)
    return min(max(alpha * similarity + beta * rouge_l, 0.0), 1.0)


_TEXT_METRICS = {
    "Accuracy": accuracy_score,
    "F1_Score": f1_score,
    "SubEM": sub_em_score,
    "Pairwise_Accuracy": pairwise_accuracy_score,
    "NDCG": ndcg_score,
}


def score_prediction(
    secondary_task, answers, prediction, is_zh=False, embedding_scorer=None
) -> tuple[bool, float]:
    if not prediction.strip():
        return False, 0.0
    metric = TASK_METRIC_CONFIG[secondary_task]
    if metric == "Summary":
        score = summary_score(embedding_scorer, answers, prediction, is_zh)
    else:
        score = _TEXT_METRICS[metric](answers, prediction)
    if not 0.0 <= score <= 1.0:
        raise ValueError(f"{metric} score outside [0, 1]: {score}")
    return True, score


def is_passed(primary_task: str, score: float) -> bool:
    return score > SUMMARY_PASS_THRESHOLD if "T4" in primary_task else score == 1.0
