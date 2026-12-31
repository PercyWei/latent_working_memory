"""同一基座上不同校准信号选出半数层，比较软记忆读者实际生成的答案。"""

import argparse
import json
from pathlib import Path
import time

import torch

from .runtime import finish, plan_run
from .soft import evaluate, paired_batches
from .statistics import completed, pair


def rankings(model, n, calibration, controls):
    order = {}
    for path, study, prefix, fields in (
        (calibration, "single-layer-alignment", "shift_", ("js", "mass_loss", "flip")),
        (
            controls,
            "layer-controls",
            "",
            ("shift_v", "relative", "no_attention", "noise_010", "direct_kl", "answer_nll"),
        ),
    ):
        plan = json.loads((path / "plan.json").read_text())
        fit = json.loads((path / "summary.json").read_text())
        if (plan["study"], plan["model"], plan["seed"], plan["budget"], fit["pairs"]) != (
            study,
            model,
            91301,
            64,
            256,
        ):
            raise ValueError(f"需要对应基座相同样本的冻结校准 {path}")
        for field in fields:
            scores = [fit["means"][prefix + str(i)][field] for i in range(n)]
            order[field] = sorted(range(n), key=scores.__getitem__, reverse=True)
    pair(completed(calibration), completed(controls))
    return order


@torch.inference_mode()
def main():
    start = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads((args.reference / "plan.json").read_text())
    if plan["study"] != "soft-depth" or plan["subset"] == "train":
        raise ValueError("需要完整的软记忆评估")
    paired = completed(args.reference)
    count = plan["questions"]
    ranks = rankings(plan["model"], 36, args.calibration, args.controls)
    if ranks["js"][:18] != plan["raw_layers"]["head_js"]:
        raise ValueError("原基座 JS 排序已改变")
    settings = {k: v[:18] for k, v in ranks.items() if k != "mass_loss"}
    plan_run(
        args.output,
        dict(
            study="soft-alternatives",
            model=plan["model"],
            checkpoint=plan["checkpoint"],
            raw_layers=settings,
            calibration=str(args.calibration.resolve()),
            controls=str(args.controls.resolve()),
            subset=plan["subset"],
            questions=count,
            reference=str(args.reference.resolve()),
            reference_commit=plan["commit"],
            batch=plan["batch"],
            max_new_tokens=32,
        ),
    )
    path = args.output / "details.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    pair(rows, paired[: len(rows)])
    with path.open("a") as out:
        for model, tokenizer, memories, _, refs, items, prompts, prompt, views in paired_batches(
            plan, paired, len(rows)
        ):
            evaluate(model, tokenizer, prompt, views, items, settings)
            del views, prompts, prompt, memories
            for r, ref in zip(items, refs, strict=True):
                for key in ("prediction", "done", "slots"):
                    if r["results"]["js"][key] != ref["results"]["head_js"][key]:
                        raise ValueError(f"同批次基座 JS 答案或预算不同 {r['id']} {key}")
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
            out.flush()
            rows.extend(items)
            print(f"{len(rows)}/{count} questions, {time.monotonic() - start:.1f}s", flush=True)
    finish(args.output, rows, count, start)


if __name__ == "__main__":
    main()
