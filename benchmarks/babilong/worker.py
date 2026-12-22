"""在单卡上共享相同正文的状态，逐题生成并保存 BABILong 评分。"""

import argparse
from importlib import import_module
import json
from pathlib import Path

from benchmarks.documents import QuestionInput, answer_fields, evaluate_documents
from benchmarks.io import write_json
from benchmarks.progress import QuestionTimer
from benchmarks.vendor.babilong import score_answer
from .data import babilong_data_identity, load_babilong, question_suffix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--indices", type=int, nargs="+", required=True)
    args = parser.parse_args()
    plan = json.loads((args.directory / "evaluation_config.json").read_text(encoding="utf-8"))
    data_dir, tasks, lengths = plan["data"]["directory"], plan["tasks"], plan["lengths"]
    samples = load_babilong(data_dir, tasks, lengths)
    if babilong_data_identity(samples, data_dir, tasks, lengths) != plan["data"]:
        raise ValueError("BABILong data changed after the run was planned")

    pending, by_history = {}, {}
    for i in args.indices:
        sample = samples[i]
        path = args.directory / "progress" / f"{i}.json"
        if not path.is_file():
            pending[sample.id] = (sample, path)
            by_history.setdefault(sample.history, []).append(sample)

    settings = plan["settings"]
    budget = settings["max_new_tokens"]

    def documents():
        for history, group in by_history.items():
            yield history, [
                QuestionInput(s.id, history + question_suffix(s.task, s.question), budget)
                for s in group
            ]

    total = len(pending)
    timer = QuestionTimer()
    factory = plan["adapter"]
    adapter = getattr(import_module(factory["module"]), factory["factory"])(settings)

    def commit(question, answer, statistics):
        prediction = answer["prediction"]
        item, path = pending.pop(question.id)
        correct = None
        if prediction is not None:
            prediction = prediction.strip()
            correct = score_answer(item.task, item.target, prediction, item.question)
        write_json(path, {
            **answer_fields(answer, statistics),
            "question_id": item.id, "task": item.task, "length": item.length,
            "sample_index": item.sample_index, "question": item.question,
            "predicted_answer": prediction, "target": item.target,
            "correct": correct, "score": float(correct) if correct is not None else None,
        })
        completed = total - len(pending)
        print(f"BABILong | {completed}/{total} | {item.id} | {timer.format_rate(completed)}",
              flush=True)

    evaluate_documents(documents(), adapter, args.batch_size, commit)


if __name__ == "__main__":
    main()
