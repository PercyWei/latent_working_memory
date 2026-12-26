"""使用 LongMemEval 官方提示词判分，并按官方口径汇总准确率。"""

from statistics import mean

from benchmarks.chat_api import chat_completion
from benchmarks.documents import coverage
from benchmarks.longmemeval.data import QUESTION_TYPES
from benchmarks.vendor.longmemeval import get_anscheck_prompt
from latent_working_memory.benchmark_defaults import JUDGE_MODEL


JUDGE_OPTIONS = {"reasoning_effort": "none", "temperature": 0, "max_completion_tokens": 10}
JUDGE_REVISION = "9e0b455f4ef0e2ab8f2e582289761153549043fc"


def judge_answer(sample, hypothesis, provider=None):
    """返回作者 evaluate_qa.py 的 autoeval_label，仅发送题目、参考答案和回答。"""
    prompt = get_anscheck_prompt(
        sample.question_type, sample.input.question, sample.answer, hypothesis,
        abstention="_abs" in sample.id,
    )
    last_error = None
    for _ in range(3):
        response = chat_completion(
            JUDGE_MODEL, [{"role": "user", "content": prompt}], provider=provider, **JUDGE_OPTIONS,
        )
        choice = response["choices"][0]
        content = (choice["message"]["content"] or "").strip()
        if choice["finish_reason"] == "stop" and content:
            return {"model": JUDGE_MODEL, "label": "yes" in content.lower()}
        last_error = ValueError(
            f"{sample.id}: incomplete judge reply (finish_reason={choice['finish_reason']})"
        )
    raise last_error


def summarize_scores(records):
    """按官方 print_qa_metrics.py 汇总；没有样本的统计项表示为 null。"""
    by_type = {question_type: [] for question_type in QUESTION_TYPES}
    abstention = []
    for record in records:
        if record.get("status") != "skipped":
            judgment = record["autoeval_label"]
            if judgment["model"] != JUDGE_MODEL or not isinstance(judgment["label"], bool):
                raise ValueError(
                    f"{record['question_id']}: expected a boolean {JUDGE_MODEL} judgment"
                )
        by_type[record["metadata"]["question_type"]].append(record)
        if "_abs" in record["question_id"]:
            abstention.append(record)

    def accuracy(rows):
        scores = [int(row["autoeval_label"]["label"]) for row in rows
                  if row.get("status") != "skipped"]
        return mean(scores) if scores else None

    groups = [
        {"question_type": task, **coverage(rows), "score": accuracy(rows)}
        for task, rows in by_type.items()
    ]
    scores = [group["score"] for group in groups]
    return {
        "metric": "accuracy", **coverage(records), "score": accuracy(records), "groups": groups,
        "task_averaged_accuracy": mean(scores) if None not in scores else None,
        "abstention": {"samples": len(abstention), "score": accuracy(abstention)},
    }
