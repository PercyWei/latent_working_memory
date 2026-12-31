"""检验冻结基座的选位排序能否转移给不同的连续记忆编码器。"""

import argparse
from contextlib import nullcontext
from functools import partial
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, DynamicCache

from benchmarks.locomo.reader import _join_prefixes
from benchmarks.musique.data import QUESTION_FORMAT, SYSTEM_PROMPT, official_context
from reproductions.icae.evaluation.model import load_adapter
from reproductions.latentpress.evaluation.locomo_adapter import (
    LatentPressLoCoMo,
    latentpress_input_format,
)
from reproductions.latentpress.modeling import LatentPressCompressor, load_decoder
from .alternatives import rankings
from .decoding import encode_prefix, padded, position_ids
from .localize import js_divergence
from .musique import SHORT, examples, record
from .runtime import finish, plan_run
from .soft import read_layers
from .soft_heads import (
    calibrate,
    check as check_heads,
    evaluate_heads,
    schedules,
    pair_policies,
    factor_policies,
)
from .soft_tokens import select_view
from .static import system_view


def policies(ranks, n):
    js = ranks["js"]
    half = n // 2
    return {
        "full": list(range(n)),
        "soft": [],
        **{k: v[:half] for k, v in ranks.items() if k != "mass_loss"},
        "complement": js[half:],
        "mass": ranks["mass_loss"][:half],
        "last": list(range(half, n)),
        "middle": list(range(half // 2, half + half // 2)),
        "even": list(range(0, n, 2)),
        "quarter": js[: n // 4],
        "three_quarters": js[: 3 * n // 4],
    }


def inputs(data, reader, tok, icae):
    items = []
    for row in data:
        context, _ = official_context(row["paragraphs"])
        text = QUESTION_FORMAT.format(question=row["question"]) + SHORT
        raw = reader.prefix_ids + tok.encode(context, add_special_tokens=False)
        q = reader.question_ids(text) if icae else reader.question_ids(len(raw), text, 32)
        if len(raw) + len(q) + 32 > reader.decoder.config.max_position_embeddings:
            raise ValueError(f"超过原生窗口 {row['id']}")
        item = {
            "id": row["id"],
            "question": row["question"],
            "references": [row["answer"], *row["answer_aliases"]],
            "results": {},
        }
        items.append((item, context, raw, q))
    return sorted(items, key=lambda x: len(x[2]))


def prefix_view(cache, valid, qm):
    length = valid.size(1)
    positions = torch.arange(length, length + qm.size(1), device=qm.device)
    lengths = valid.sum(1)
    ids = lengths[:, None] + position_ids(qm)
    return cache, lengths.tolist(), torch.cat((valid, qm), 1), positions, ids


def compare_native(model, prompt, view, vocab, tokens):
    past, _, mask, _, ids = view
    logits = model(
        inputs_embeds=prompt,
        attention_mask=mask,
        position_ids=ids,
        past_key_values=DynamicCache(past),
        use_cache=True,
        logits_to_keep=1,
    ).logits[:, -1, :vocab]
    if not torch.equal(logits.argmax(-1), tokens[:, 0]):
        raise ValueError("与纯视图原生首次预测不符")


def fit_heads(decoder, output, stops, prompt, views, rows):
    calibrate(decoder, output, stops, prompt, views, rows)
    levels = set(range(len(decoder.layers)))
    reference = read_layers(decoder, output, stops, prompt, views, levels, 1)[0]
    for i in range(len(decoder.layers)):
        changed = read_layers(decoder, output, stops, prompt, views, levels - {i}, 1)[0]
        for row, value in zip(rows, js_divergence(reference, changed).tolist(), strict=True):
            row["results"][str(i)] = {"damage": value}


def head_settings(args, model, n):
    plan = json.loads((args.calibration / "plan.json").read_text())
    fit = json.loads((args.calibration / "summary.json").read_text())
    if (plan["study"], plan["model"], plan["seed"], fit["pairs"], plan["checkpoint"]) != (
        "reader-head-calibration",
        model,
        91301,
        256,
        str(args.checkpoint.resolve()),
    ):
        raise ValueError("逐头校准与当前压缩器不符")
    scores = fit["means"]
    out = schedules(scores, n, 8)
    del out["eighth"]
    selected = sorted(range(n), key=lambda i: -scores[str(i)]["damage"])[: n // 2]
    out["layer"] = [list(range(8)) if i in selected else [] for i in range(n)]
    out["full"] = [list(range(8)) for _ in range(n)]
    out["soft"] = [[] for _ in range(n)]
    if args.reader == "latentpress":
        other = json.loads((args.transfer / "plan.json").read_text())
        data = json.loads((args.transfer / "summary.json").read_text())
        if (other["study"], other["model"], other["subset"], data["pairs"]) != (
            "soft-heads",
            model,
            "train",
            256,
        ):
            raise ValueError("需要 #23 的基座同源逐头校准")
        out["transfer"] = schedules(data["means"], n, 8)["global"]
    return out


def run_batch(reader, tok, icae, batch, settings, check, study):
    rows, texts, raw, queries = zip(*batch, strict=True)
    model = reader.decoder
    d = model.model
    enc = reader.encode_histories(texts)
    caches, lengths = zip(*(state for state, _ in enc), strict=True)
    combined = _join_prefixes(caches, lengths)
    soft = [(c.keys, c.values) for c in combined.layers]
    del combined, caches, enc
    ids, valid = padded(raw)
    q, qm = padded(queries)
    device = ids.device
    width = max(lengths)
    soft_valid = (
        torch.arange(width, device=device)[None]
        >= width - torch.tensor(lengths, device=device)[:, None]
    ).long()
    small = prefix_view(soft, soft_valid, qm)
    if icae:
        # 编码时启用 ICAE LoRA，解码时直接读取原基座，只允许原词表参与生成。
        vocab = reader.model.pad_token_id
        output = partial(F.linear, weight=model.lm_head.weight[:vocab])
        prompt = reader.model.tokens_to_embeddings(q)
        scope = reader.model.icae.disable_adapter()
    else:
        vocab = model.config.vocab_size
        output = model.lm_head
        prompt = d.embed_tokens(q)
        scope = nullcontext()
    eos = model.generation_config.eos_token_id
    stops = torch.tensor(eos if isinstance(eos, list) else [eos], device=device)
    with scope:
        full = prefix_view(encode_prefix(model, ids, valid, position_ids(valid)), valid, qm)
        views = {True: full, False: small}
        if check and study != "layers":
            check_heads(d, output, stops, prompt, views, len(d.layers), 8)
        if study == "fit":
            fit_heads(d, output, stops, prompt, views, rows)
            return rows
        if study == "pairs":
            evaluate_heads(d, output, stops, tok, prompt, views, rows, settings)
            return rows
        header = len(reader.prefix_ids)
        empty = system_view([header] * len(rows), small, qm)
        eligible = valid.cumsum(1) > header
        levels = settings["complement"] if study == "layers" else list(range(len(d.layers)))
        stride = select_view(full, small[1], qm, valid.bool(), eligible, "stride", levels)
        if study == "heads":
            evaluate_heads(d, output, stops, tok, prompt, views, rows, settings)
            for key, low in (("empty", empty), ("stride", stride)):
                evaluate_heads(
                    d,
                    output,
                    stops,
                    tok,
                    prompt,
                    {True: full, False: low},
                    rows,
                    {key: settings["global"]},
                )
            return rows
        for name, chosen in (
            settings | {"empty": settings["js"], "stride": settings["js"]}
        ).items():
            low = {"empty": empty, "stride": stride}.get(name, small)
            _, tokens, done = read_layers(
                d, output, stops, prompt, {True: full, False: low}, set(chosen), 32
            )
            if check and name in ("full", "soft"):
                compare_native(model, prompt, full if name == "full" else small, vocab, tokens)
            pred = tok.batch_decode(tokens.tolist(), skip_special_tokens=True)
            sizes = [
                (a * (len(d.layers) - len(chosen)) + b * len(chosen)) / len(d.layers)
                for a, b in zip(low[1], full[1], strict=True)
            ]
            record(rows, name, [x.strip() for x in pred], done.tolist(), sizes)
        if check:
            print("纯原文与纯软记忆的首次预测均与原生模型一致", flush=True)
    return rows


@torch.inference_mode()
def main():
    t0 = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--reader", choices=("latentpress", "icae"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--study", choices=("layers", "fit", "heads", "pairs"), default="layers")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--controls", type=Path)
    parser.add_argument("--transfer", type=Path)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "dev"), required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    icae = args.reader == "icae"
    model = "Mistral-7B-Instruct-v0.2" if icae else "Qwen3-4B-Instruct-2507"
    n = 32 if icae else 36
    meta = {}
    if args.study == "layers":
        if not args.calibration or not args.controls:
            parser.error("按层排序需要 --calibration 和 --controls")
        settings = policies(rankings(model, n, args.calibration, args.controls), n)
        seed = 100315 if args.split == "train" else None
        meta.update(
            study="reader-transfer",
            raw_layers=settings,
            calibration=str(args.calibration.resolve()),
            controls=str(args.controls.resolve()),
        )
    elif args.study == "fit":
        if args.split != "train":
            parser.error("校准仅可使用训练题")
        settings = {}
        seed = 91301
        meta.update(study="reader-head-calibration")
    elif args.study == "pairs":
        if args.split != "dev" or not args.calibration:
            parser.error("基座逐头迁移需要完整 dev 与 --calibration")
        settings = pair_policies(args.calibration, model, n)
        factor = args.calibration.parents[1] / "factor-fit" / model
        settings.update(factor_policies(factor, model, n))
        seed = None
        meta.update(
            study="reader-pairs",
            policies=settings,
            calibration=str(args.calibration.resolve()),
            factor=str(factor.resolve()),
        )
    else:
        if args.split != "dev" or not args.calibration or (not icae and not args.transfer):
            parser.error("逐头读出需要完整 dev、--calibration，LatentPress 还需 --transfer")
        settings = head_settings(args, model, n)
        seed = None
        meta.update(
            study="reader-heads",
            policies=settings,
            calibration=str(args.calibration.resolve()),
            random_seed=190903,
        )
        if args.transfer:
            meta.update(transfer=str(args.transfer.resolve()))
    data = examples(args.source, args.split, seed, 256 if seed else None)
    base = plan_run(
        args.output,
        dict(
            **meta,
            model=model,
            reader=args.reader,
            checkpoint=str(args.checkpoint.resolve()),
            source=str(args.source.resolve()),
            seed=seed,
            questions=len(data),
            split=args.split,
            batch=args.batch,
            limit=1 if args.study == "fit" else 32,
            compression=8,
        ),
    )
    if icae:
        reader = load_adapter(base, args.checkpoint, "finetuned", 8, 128, SYSTEM_PROMPT)
        tok = reader.model.tokenizer
    else:
        tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
        decoder = load_decoder(base, torch.device("cuda:0"))
        compressor = LatentPressCompressor.load_checkpoint(args.checkpoint, decoder).eval()
        if compressor.factor != 8:
            raise ValueError("需要 CR8 压缩器")
        reader = LatentPressLoCoMo(
            compressor, tok, latentpress_input_format(tok), system_prompt=SYSTEM_PROMPT
        )
    items = inputs(data, reader, tok, icae)
    path = args.output / "details.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    if [r["id"] for r in rows] != [item[0]["id"] for item in items[: len(rows)]]:
        raise ValueError("续跑题目的排列不同")
    offset = len(rows)
    with path.open("a") as out:
        for start in range(offset, len(items), args.batch):
            records = run_batch(
                reader,
                tok,
                icae,
                items[start : start + args.batch],
                settings,
                start == offset,
                args.study,
            )
            for row in records:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            rows.extend(records)
            print(f"{len(rows)}/{len(items)} questions, {time.monotonic() - t0:.1f}s", flush=True)
    finish(args.output, rows, len(items), t0)


if __name__ == "__main__":
    main()
