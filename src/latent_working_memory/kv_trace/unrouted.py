"""按头选择全文原文和软槽，使用固定分配，构造缓存时不需要目标问题。"""

import argparse
import json
from pathlib import Path
import time

import torch

from .runtime import finish, plan_run
from .soft import evaluate, paired_batches
from .soft_heads import check, evaluate_heads
from .soft_tokens import candidates, score_policies, select_view
from .static import system_view
from .statistics import completed, pair


def assess(model, tokenizer, memories, chosen, prompt, views, items, policies, first):
    full, soft = views[True], views[False]
    reader = (
        model.decoder,
        model.lm_head,
        torch.tensor(sorted(model._stop_token_ids()), device=prompt.device),
    )
    if first:
        check(*reader, prompt, views, 36, 8)
    evaluate(model, tokenizer, prompt, views, items, {"full": list(range(36)), "soft": []})
    evaluate_heads(*reader, tokenizer, prompt, views, items, policies)
    valid, eligible, qm, raw, score = candidates(model, memories, chosen, full, prompt)
    del raw
    kept = [sum(kv[0][0].size(2) for kv in m.system_kv) for m in memories]
    empty = system_view(kept, soft, qm)
    stride = select_view(full, soft[1], qm, valid, eligible, "stride", list(range(36)))
    for suffix, low in (("empty", empty), ("stride", stride)):
        settings = {name + "_" + suffix: policies[name] for name in ("global", "quarter")}
        evaluate_heads(*reader, tokenizer, prompt, {True: full, False: low}, items, settings)
    del empty, stride, low
    # 只有此对照使用真实问题在全原文上的注意力来选位。
    score_policies(
        model,
        tokenizer,
        prompt,
        views,
        items,
        valid,
        eligible,
        qm,
        [("head_pool", score, list(range(1, 36, 2)))],
    )


@torch.inference_mode()
def main():
    t0 = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ref, selection = (
        json.loads((p / "plan.json").read_text()) for p in (args.reference, args.selection)
    )
    if (ref["study"], selection["study"], ref["subset"], ref["checkpoint"]) != (
        "static-memory",
        "soft-heads",
        selection["subset"],
        selection["checkpoint"],
    ) or ref["subset"] == "train":
        raise ValueError("需要同一读者同一评估集的逐层和逐头结果")
    source_path = Path(ref["reference"])
    plan = json.loads((source_path / "plan.json").read_text())
    original, static, routed = map(completed, (source_path, args.reference, args.selection))
    pair(original, static)
    pair(original, routed)
    policies = {
        k: v for k, v in selection["policies"].items() if k not in ("three_quarters", "local")
    }
    count = len(original)
    plan_run(
        args.output,
        dict(
            study="unrouted",
            model=plan["model"],
            checkpoint=plan["checkpoint"],
            subset=plan["subset"],
            questions=count,
            batch=plan["batch"],
            max_new_tokens=32,
            reference=str(args.reference.resolve()),
            selection=str(args.selection.resolve()),
            policies=policies,
            reference_commit=ref["commit"],
            selection_commit=selection["commit"],
        ),
    )
    path = args.output / "details.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    pair(rows, original[: len(rows)])
    first = True
    with path.open("a") as out:
        for (
            model,
            tokenizer,
            memories,
            chosen,
            refs,
            items,
            prompts,
            prompt,
            views,
        ) in paired_batches(plan, original, len(rows), expand_all=True):
            assess(model, tokenizer, memories, chosen, prompt, views, items, policies, first)
            first = False
            for j, (item, src, all_blocks) in enumerate(
                zip(items, refs, chosen, strict=True), len(rows)
            ):
                item["chunks"] = len(all_blocks)
                for k in ("soft", "full"):
                    for field in ("prediction", "done", "slots"):
                        if item["results"][k][field] != static[j]["results"][k][field]:
                            raise ValueError(f"全文端点与逐层实验不符 {item['id']} {k} {field}")
                if len(src["expanded"]) == len(all_blocks):
                    for k in policies:
                        if (
                            item["results"][k]["prediction"]
                            != routed[j]["results"][k]["prediction"]
                        ):
                            raise ValueError(f"原路由展开全部块时答案不符 {item['id']} {k}")
                out.write(json.dumps(item, ensure_ascii=False) + "\n")
            out.flush()
            rows.extend(items)
            del memories, prompts, prompt, views
            print(f"{len(rows)}/{count} questions, {time.monotonic() - t0:.1f}s", flush=True)
    finish(args.output, rows, count, t0)


if __name__ == "__main__":
    main()
