"""在一张 GPU 上生成 LongBench Pro 回答，按正文复用预填状态。"""

import argparse
from importlib import import_module
import json
from pathlib import Path

from benchmarks.documents import QuestionInput, evaluate_documents
from benchmarks.io import write_json
from benchmarks.progress import QuestionTimer
from .data import format_question_suffix, load_planned_samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--indices", type=int, nargs="+", required=True)
    args = parser.parse_args()
    plan = json.loads((args.directory / "evaluation_config.json").read_text(encoding="utf-8"))
    samples = load_planned_samples(plan["data"])

    pending, by_context = {}, {}
    for i in args.indices:
        sample = samples[i]
        path = args.directory / "progress" / f"{i}.json"
        if not path.is_file():
            pending[sample.id] = path
            by_context.setdefault(sample.context, []).append(sample)

    settings = plan["settings"]
    budget = settings["max_new_tokens"]
    prompt_mode = plan["prompt_mode"]

    def documents():
        for context, group in by_context.items():
            yield context, [
                QuestionInput(s.id, context + format_question_suffix(s, prompt_mode), budget)
                for s in group
            ]

    total = len(pending)
    timer = QuestionTimer()
    factory = plan["adapter"]
    adapter = getattr(import_module(factory["module"]), factory["factory"])(settings)

    def commit(question, answer, statistics):
        prediction = answer["prediction"]
        if not isinstance(prediction, str):
            raise ValueError(f"{question.id}: adapter must return a string prediction")
        write_json(pending.pop(question.id), {
            "question_id": question.id, "prediction": prediction.strip(),
        })
        completed = total - len(pending)
        print(f"LongBench Pro | {completed}/{total} | {question.id} | "
              f"{timer.format_rate(completed)}", flush=True)

    evaluate_documents(documents(), adapter, args.batch_size, commit)


if __name__ == "__main__":
    main()
