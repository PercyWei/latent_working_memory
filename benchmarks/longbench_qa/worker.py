"""在一张 GPU 上复用相同正文的状态，按题保存 LongBench-QA 回答与 F1。"""

import argparse
from importlib import import_module
import json
from pathlib import Path

from benchmarks.documents import QuestionInput, answer_fields, evaluate_documents
from benchmarks.io import write_json
from benchmarks.progress import QuestionTimer
from benchmarks.vendor.longbench import score_answer
from .data import SUBSET_QUESTION_FORMATS, load_longbench_qa, longbench_qa_data_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--indices", type=int, nargs="+", required=True)
    args = parser.parse_args()
    plan = json.loads((args.directory / "evaluation_config.json").read_text(encoding="utf-8"))
    data_dir, subsets = plan["data"]["directory"], plan["subsets"]
    samples = load_longbench_qa(data_dir, subsets)
    if longbench_qa_data_identity(samples, data_dir, subsets) != plan["data"]:
        raise ValueError("LongBench-QA data changed after the run was planned")

    pending, by_history = {}, {}
    for i in args.indices:
        sample = samples[i]
        path = args.directory / "progress" / f"{i}.json"
        if not path.is_file():
            pending[sample.id] = (sample, path)
            by_history.setdefault(sample.history, []).append(sample)

    settings = plan["settings"]
    max_new_tokens = settings["max_new_tokens"]

    def documents():
        for history, group in by_history.items():
            questions = []
            for sample in group:
                budget = (max_new_tokens[sample.dataset] if isinstance(max_new_tokens, dict)
                          else max_new_tokens)
                suffix = SUBSET_QUESTION_FORMATS[sample.dataset].format(question=sample.question)
                questions.append(QuestionInput(sample.id, history + suffix, budget))
            yield history, questions

    total = len(pending)
    timer = QuestionTimer()
    factory = plan["adapter"]
    adapter = getattr(import_module(factory["module"]), factory["factory"])(settings)

    def commit(sample, answer, statistics):
        prediction = answer["prediction"]
        item, path = pending.pop(sample.id)
        score = None
        if prediction is not None:
            prediction = prediction.strip()
            score = score_answer(prediction, item.references)
        write_json(path, {
            **answer_fields(answer, statistics),
            "question_id": item.id, "source_id": item.source_id, "dataset": item.dataset,
            "document_id": item.document_id, "context_chars": item.context_chars,
            "task_type": item.task_type, "question": item.question,
            "predicted_answer": prediction, "references": list(item.references),
            "length": item.length, "score": score,
        })
        completed = total - len(pending)
        print(f"LongBench-QA | {completed}/{total} | {item.id} | {timer.format_rate(completed)}",
              flush=True)

    evaluate_documents(documents(), adapter, args.batch_size, commit)


if __name__ == "__main__":
    main()
