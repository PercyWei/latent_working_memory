"""在训练期 dev 上固定 Stage B 读取端，交叉替换 Stage B 与 Stage C Full 的 M1 和 M3。"""

import argparse
from copy import deepcopy
from dataclasses import replace
from functools import partial
from pathlib import Path
import time

import torch
import torch.distributed as dist

from benchmarks.qa_extension import atomic_output, read_qa_rows, write_row
from latent_working_memory.v3_1_1.io import write_json

from ..config import config_from_dict
from ..losses import answer_nll, coarse_diagnostics
from ..scoring import score_answer
from ..training.pools import load_pools
from ..training.samples import lm_chunks, pack_qa
from ._common import (
    add_common_arguments, base_summary, load_eval_model, mean, prepare_output_dir,
    resolve_checkpoint, run_distributed_evaluation,
)


def _zero_expand(model, sample, coarse, references):
    memory = model.prefill_memory(sample["chunks"], sample["system_ids"], coarse=coarse)
    view = model._view(memory, set())
    prefix = model._question(sample["question_ids"])
    targets = sample["answer_ids"]
    nll = answer_nll(model._predict(view, prefix, targets), model._ids(targets)) / len(targets)
    ids = model._generate(view, prefix, model.config.training.dev.max_new_tokens)
    prediction = model.tokenizer.decode(ids, skip_special_tokens=True)
    f1, em = score_answer(prediction, references)
    return {"prediction": prediction, "zero_expand_em": em, "zero_expand_f1": f1, "zero_expand_nll": float(nll)}


@torch.inference_mode()
def _measure(model, full_m3, kind, row, index):
    config, tokenizer = model.config, model.tokenizer
    cap = config.training.data.max_context_tokens
    if kind == "qa":
        sample = pack_qa(row, tokenizer, config, cap, index, config.seed)
        chunks = sample["chunks"]
        references = [row["answer"], *row.get("answer_aliases", [])]
    else:
        chunks = lm_chunks(row, tokenizer, config, min(cap, 8192))
    # 复用同一份 M2 输出，每种编码器只跑一次。两种投影均按原编码批次计算。
    pooled = []
    coarse_b = model.encode_chunks(chunks, pooled=pooled)
    coarse_full = torch.cat([full_m3(x) for x in pooled])
    result = {"pre_m3": coarse_diagnostics(torch.cat(pooled))}
    for name, coarse in (("m3_b", coarse_b), ("m3_full", coarse_full)):
        result[name] = {"post_m3": coarse_diagnostics(coarse)}
        if kind == "qa":
            result[name].update(_zero_expand(model, sample, coarse, references))
    item = {
        "kind": kind, "index": index, "id": row["id"], "source": row["source"], "num_chunks": len(chunks),
    }
    if kind == "qa":
        item.update(question=row["question"], references=references)
    return item, result


def _summarize(rows):
    def geometry(values):
        weighted = [
            {**value, "num_chunks": item["num_chunks"]} for value, item in zip(values, rows, strict=True)
        ]
        return {
            k: mean(weighted, k, None if k == "inter_chunk_cos" else "num_chunks") for k in values[0]
        }

    overall = {}
    for encoder in ("m1_b", "m1_full"):
        result = {"pre_m3": geometry([row[encoder]["pre_m3"] for row in rows])}
        for projector in ("m3_b", "m3_full"):
            outputs = [row[encoder][projector] for row in rows]
            result[projector] = {
                "post_m3": geometry([out["post_m3"] for out in outputs]),
                **{k: mean(outputs, k) for k in ("zero_expand_em", "zero_expand_f1", "zero_expand_nll")},
            }
        overall[encoder] = result
    return overall


def _install_full_m1(model, state):
    # 只切换一次 M1，保持 B 的 M3 和全部读取端参数不变。
    params = model._method_parameters()
    m1 = set(model.module_parameters()["m1"])
    weights = {k: state[k] for k, p in params.items() if p in m1}
    model.load_trainable_state_dict(weights, allowed_missing_keys=params.keys() - weights.keys())


def _evaluate(args, checkpoint, stage_b, output, output_id, device, full, config):
    started = time.perf_counter()
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    model, _, base, step = load_eval_model(stage_b, device, allowed_stages=("stage_b",))
    if (
        base.model_name_or_path != config.model_name_or_path
        or base.model.encoding != config.model.encoding
        or base.model.lora.target_modules != config.model.lora.target_modules
        or replace(base.model.lora.encoder, dropout=config.model.lora.encoder.dropout) != config.model.lora.encoder
    ):
        raise ValueError("Stage B and Full must share backbone, encoding and M1 architecture")
    full_m3 = deepcopy(model.m3)
    full_m3.load_state_dict({k.removeprefix("m3."): v for k, v in full["model"].items() if k.startswith("m3.")})
    data = replace(base.training.data, dev_instruct_path=None)
    pools = load_pools(
        replace(base, training=replace(base.training, data=data)), dev=True, tokenizer=model.tokenizer,
    )
    if "qa" not in pools:
        raise ValueError("Stage B dev QA data is required for writer swap")
    paths = [p.path for p in pools.values()]
    if data.dev_qa_gain_path:
        paths.append(Path(data.dev_qa_gain_path).expanduser())
    if rank == 0:
        prepare_output_dir(output, [checkpoint, stage_b, *paths], args.overwrite)
        print(f"[writer-swap] B={stage_b} Full={checkpoint} ranks={world} -> {output}", flush=True)
    if world > 1:
        dist.barrier()
    parts = [output / f"details.rank{i}.jsonl" for i in range(world)]
    try:
        with parts[rank].open("x", encoding="utf-8") as stream:
            for encoder in ("m1_b", "m1_full"):
                if encoder == "m1_full":
                    _install_full_m1(model, full["model"])
                for kind, pool in pools.items():
                    for index in range(rank, len(pool.offsets), world):
                        item, result = _measure(model, full_m3, kind, pool[index], index)
                        write_row(stream, {**item, encoder: result})
                        stream.flush()
                    if rank == 0:
                        elapsed = time.perf_counter() - started
                        print(f"[writer-swap] {encoder} {kind} elapsed={elapsed:.1f}s", flush=True)
    finally:
        for pool in pools.values():
            pool.close()
    if world > 1:
        dist.barrier()
    if rank:
        return

    paired = {}
    for part in parts:
        for item in read_qa_rows(part):
            paired.setdefault((item["kind"], item["index"]), {}).update(item)
    rows = [paired[kind, i] for kind, pool in pools.items() for i in range(len(pool.offsets))]
    summary = base_summary("writer_swap", output_id, checkpoint, full["step"], config, model, {
        "stage_b": {"path": str(stage_b), "step": step},
        "max_new_tokens": base.training.dev.max_new_tokens,
        "max_tokens": data.max_context_tokens,
        "seed": base.seed,
        "pools": {
            k: {"path": str(p.path), "identity": p.identity, "count": len(p.offsets)} for k, p in pools.items()
        },
    })
    summary["overall"] = _summarize(rows)
    with atomic_output(output / "details.jsonl") as stream:
        for row in rows:
            write_row(stream, row)
    for part in parts:
        part.unlink()
    write_json(output / "summary.json", summary)
    print(f"[writer-swap] done samples={len(rows)} saved={output}", flush=True)


def main(argv=None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.set_defaults(output_id="writer-swap")
    args = parser.parse_args(argv)
    checkpoint = resolve_checkpoint(args.checkpoint)
    full = torch.load(checkpoint, weights_only=False, map_location="cpu", mmap=True)
    config = config_from_dict(full["config"])
    if config.stage != "stage_c" or config.training.objective.attribution_control != "full":
        parser.error("--checkpoint must point to Stage C Full")
    if config.model.encoding.pooling_type != "mean_pool" or not config.training.run.init_checkpoint:
        parser.error("writer swap requires mean pooling and the original Stage B checkpoint")
    stage_b = resolve_checkpoint(config.training.run.init_checkpoint)
    return run_distributed_evaluation(
        args, f"{__package__}.writer_swap", argv, checkpoint, stage_b, args.output_id,
        partial(_evaluate, full=full, config=config),
    )


if __name__ == "__main__":
    main()
