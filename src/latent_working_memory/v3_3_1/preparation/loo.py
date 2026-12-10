"""冻结教师的原生段落 Pure-LOO，复用完整上下文中未受屏蔽影响的前缀 KV。"""

import argparse
from collections import Counter
from itertools import accumulate, combinations, pairwise
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch
import torch.distributed as dist
from transformers import AutoTokenizer, DynamicCache, Qwen3ForCausalLM

from latent_working_memory.devices import visible_devices
from latent_working_memory.runtime import initialize_device
from latent_working_memory.v3_1_1.io import write_json
from latent_working_memory.v4_1.execution import run_lock

from ..config import DEFAULT_MODEL_PATH
from ..training.samples import chat_prompt
from .bm25 import normalized
from .records import atomic_output, paragraph_text


def short_context(tokenizer, row, min_tokens, max_tokens, prefer_native=True):
    if not 0 < min_tokens <= max_tokens:
        raise ValueError("invalid teacher context-length window")
    paragraphs, total = [], 0
    native = row["native_paragraph_count"]
    for i, p in enumerate(row["paragraphs"]):
        ids = tokenizer.encode(paragraph_text(p), add_special_tokens=False)
        if total + len(ids) > max_tokens:
            if i < native:
                return []
            break
        paragraphs.append(ids)
        total += len(ids)
        if prefer_native and i + 1 >= native and total >= min_tokens:
            break
    return paragraphs if total >= min_tokens else []


def _prefix(cache, length):
    # 后续层的 KV 已间接读取了被删除段，只有首个屏蔽位置之前的 KV 能精确复用。
    return DynamicCache(
        (layer.keys[:, :, :length], layer.values[:, :, :length]) for layer in cache.layers
    )


def _screen(teacher, question, answer, cache, boundaries):
    backend = teacher.config._attn_implementation
    try:
        teacher.set_attn_implementation("eager")
        attentions = teacher.model(
            input_ids=torch.tensor([question + answer[:-1]], device=teacher.device),
            past_key_values=_prefix(cache, boundaries[-1]),
            use_cache=True,
            output_attentions=True,
        ).attentions
    finally:
        teacher.set_attn_implementation(backend)

    masses = []
    for attention in attentions[len(attentions) // 2 :]:
        rows = attention[0, :, :, : boundaries[-1]]
        paragraph_mass = [
            rows[..., a:b].sum(-1, dtype=torch.float32) for a, b in pairwise(boundaries)
        ]
        masses.append(torch.stack(paragraph_mass, dim=-1))
    masses = torch.cat(masses)
    density = masses / masses.new_tensor(boundaries).diff()
    num_heads = max(1, density.shape[0] // 4)

    def position_scores(positions):
        peaks = positions.amax(dim=1)
        return peaks.topk(num_heads, dim=0).values.mean(dim=0)

    q_scores = position_scores(density[:, : len(question), :])
    a_scores = position_scores(density[:, len(question) - 1 :, :])
    q_order = q_scores.argsort(descending=True, stable=True).tolist()
    a_order = a_scores.argsort(descending=True, stable=True).tolist()
    screened = dict.fromkeys(j for pair in zip(q_order, a_order, strict=True) for j in pair)
    return list(screened), q_scores.tolist()


def _order_hops(row, evidence, q_scores, num_parts):
    paragraphs = row["paragraphs"][:num_parts]
    titles = [normalized(p["title"]) for p in paragraphs]
    texts = [f"{title} {normalized(p['text'])}".strip() for title, p in zip(titles, paragraphs)]
    terms = [set(text.split()) for text in texts]
    doc_freq = Counter(term for part in terms for term in part)
    idf = {
        term: math.log1p((num_parts - count + 0.5) / (count + 0.5))
        for term, count in doc_freq.items()
    }
    acc_text = f" {normalized(row['question'])} "
    acc_terms = set(acc_text.split())

    def title_hit(j):
        return bool(titles[j]) and f" {titles[j]} " in acc_text

    def overlap(j):
        return math.fsum(idf[term] for term in terms[j] & acc_terms)

    first = max(evidence, key=lambda j: (q_scores[j], title_hit(j), overlap(j), -j))
    order = [first]
    remaining = evidence - {first}
    while remaining:
        previous = order[-1]
        acc_text += f"{texts[previous]} "
        acc_terms.update(terms[previous])
        j = max(
            remaining,
            key=lambda j: (
                title_hit(j), overlap(j) / math.sqrt(max(len(terms[j]), 1)), q_scores[j], -j,
            ),
        )
        order.append(j)
        remaining.remove(j)
    return order


@torch.inference_mode()
def attribute_sample(
    teacher,
    tokenizer,
    row,
    min_tokens=2048,
    max_tokens=16384,
    top_m=16,
    pair_top_k=6,
    delta_ev=0.1,
    normalize_by_length=True,
):
    if type(top_m) is not int or top_m < 1:
        raise ValueError("top_m must be an integer >= 1")
    if type(pair_top_k) is not int or pair_top_k < 0:
        raise ValueError("pair_top_k must be an integer >= 0")
    if not isinstance(normalize_by_length, bool):
        raise ValueError("normalize_by_length must be a bool")
    teacher.eval()
    parts = short_context(tokenizer, row, min_tokens, max_tokens)
    if not parts:
        raise ValueError(f"{row['id']}: native QA and distractors cannot fit teacher window")
    answer = tokenizer.encode(row["answer"], add_special_tokens=False)
    if not row["question"].strip() or not row["answer"].strip() or not answer:
        raise ValueError("LOO requires a nonempty question and answer")
    prompt = chat_prompt(tokenizer, row["question"])
    system, question = prompt["system_ids"], prompt["question_ids"]
    boundaries = list(accumulate(map(len, parts), initial=len(system)))
    device = teacher.device
    context = [token for part in parts for token in part]
    prefix = torch.tensor([system + context], device=device)
    cache = teacher.model(prefix, use_cache=True).past_key_values
    targets = torch.tensor(answer, device=device)
    screened_order, q_scores = _screen(teacher, question, answer, cache, boundaries)
    candidates = list(range(len(parts))) if len(parts) <= top_m else screened_order[:top_m]

    def likelihood(removed):
        first = min(removed, default=len(parts))
        tail = [token for j in range(first, len(parts)) if j not in removed for token in parts[j]]
        suffix = tail + question + answer[:-1]
        hidden = teacher.model(
            targets.new_tensor([suffix]),
            past_key_values=_prefix(cache, boundaries[first]),
            use_cache=True,
        ).last_hidden_state[0, -len(answer) :]
        logp = teacher.lm_head(hidden).float().log_softmax(-1)
        token_logp = logp.gather(1, targets[:, None])
        return (token_logp.mean() if normalize_by_length else token_logp.sum()).item()

    baseline = likelihood(())
    scores = [0.0] * len(row["paragraphs"])
    for j in candidates:
        scores[j] = baseline - likelihood((j,))
    evidence = {j for j in candidates if scores[j] > delta_ev}
    unselected = set(candidates) - evidence
    pair_candidates = [j for j in screened_order if j in unselected][:pair_top_k]
    pairs = []
    for i, j in combinations(pair_candidates, 2):
        joint = baseline - likelihood((i, j))
        if joint > max(delta_ev, max(scores[i], 0) + max(scores[j], 0)):
            pairs.append({"indices": [i, j], "score": joint})
            evidence.update((i, j))
    if not evidence:
        return None
    result = {k: v for k, v in row.items() if k not in ("bucket", "actions")}
    return dict(
        result,
        loo_scores=scores,
        loo_pairs=pairs,
        supporting_indices=sorted(evidence),
        hop_order=_order_hops(row, evidence, q_scores, len(parts)),
    )


def run_loo(input_path, output_path, teacher, tokenizer, shard_index=0, num_shards=1, **options):
    if not 0 <= shard_index < num_shards:
        raise ValueError("shard_index must be in [0,num_shards)")
    source, output = Path(input_path).resolve(), Path(output_path).resolve()
    if source == output:
        raise ValueError("LOO requires a separate output file")
    if num_shards > 1:
        output = output.with_name(
            f"{output.stem}.{shard_index:05d}-of-{num_shards:05d}{output.suffix}"
        )
    if source == output:
        raise ValueError("LOO requires a separate output file")
    output.parent.mkdir(parents=True, exist_ok=True)
    progress = output.with_suffix(".progress.json")
    partial = output.with_suffix(".partial")
    identity = {
        "input": str(source),
        "input_mtime_ns": source.stat().st_mtime_ns,
        "teacher": teacher.config.name_or_path,
        "tokenizer": getattr(tokenizer, "name_or_path", None),
        "num_shards": num_shards,
        "shard_index": shard_index,
        "options": options,
    }
    with run_lock(output, exclusive=True):
        state = {"identity": identity, "line": 0, "bytes": 0, "complete": False}
        if progress.exists():
            state = json.loads(progress.read_text(encoding="utf-8"))
            if state["identity"] != identity:
                raise ValueError("existing LOO progress belongs to different inputs or settings")
            if state["complete"]:
                if not output.exists():
                    partial.replace(output)
                return output
        elif output.exists():
            raise FileExistsError(f"output already exists without matching progress: {output}")
        with partial.open("ab+") as dest, source.open(encoding="utf-8") as stream:
            if dest.tell() < state["bytes"]:
                raise ValueError("committed LOO output is incomplete")
            dest.seek(state["bytes"])
            dest.truncate()
            for index, line in enumerate(stream):
                if index < state["line"] or index % num_shards != shard_index:
                    continue
                result = attribute_sample(teacher, tokenizer, json.loads(line), **options)
                if result is not None:
                    dest.write(
                        (json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n").encode()
                    )
                dest.flush()
                os.fsync(dest.fileno())
                state.update(line=index + 1, bytes=dest.tell())
                write_json(progress, state)
        state["complete"] = True
        write_json(progress, state)
        partial.replace(output)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="准备好的 QA JSONL 文件")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--top-m", type=int, default=16)
    parser.add_argument("--pair-top-k", type=int, default=6)
    parser.add_argument("--delta-ev", type=float, default=0.1)
    parser.add_argument(
        "--no-normalize-by-length", action="store_false", dest="normalize_by_length", default=True
    )
    parser.add_argument("--min-tokens", type=int, default=2048)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    args = parser.parse_args(argv)
    if torch.device(args.device).type == "cuda":
        devices = visible_devices()
        allowed = {
            v.strip() for v in os.environ.get("LWM_ALLOWED_PHYSICAL_GPUS", "0,1").split(",")
            if v.strip()
        }
        if not set(devices) <= allowed:
            raise ValueError(f"use physical GPUs from {sorted(allowed)} for this project")
        if (
            os.environ.get("WORLD_SIZE") is None
            and (args.shard_index, args.num_shards) == (0, 1)
            and len(devices) > 1
        ):
            forwarded = sys.argv[1:] if argv is None else list(argv)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nnodes=1",
                    f"--nproc-per-node={len(devices)}",
                    "-m",
                    "latent_working_memory.v3_3_1.preparation.loo",
                    *forwarded,
                ],
                check=True,
            )
            return Path(args.output).resolve()

    started = time.perf_counter()
    device = initialize_device(args.device)
    distributed = dist.is_initialized() and dist.get_world_size() > 1
    index, count = args.shard_index, args.num_shards
    if distributed:
        if (index, count) != (0, 1):
            raise ValueError("torchrun sets the LOO rank and world size")
        index, count = dist.get_rank(), dist.get_world_size()
    if index == 0:
        print(f"[loo] start: {args.input} -> {args.output} shards={count}", flush=True)
    model_path = str(Path(args.model_path).expanduser())
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    teacher = (
        Qwen3ForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            device_map={"": device},
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            attn_implementation="flash_attention_2" if device.type == "cuda" else "sdpa",
        )
        .eval()
        .requires_grad_(False)
    )
    path = run_loo(
        args.input,
        args.output,
        teacher,
        tokenizer,
        index,
        count,
        min_tokens=args.min_tokens,
        max_tokens=args.max_tokens,
        top_m=args.top_m,
        pair_top_k=args.pair_top_k,
        delta_ev=args.delta_ev,
        normalize_by_length=args.normalize_by_length,
    )
    if distributed:
        paths = [None] * count
        dist.all_gather_object(paths, str(path))
        if index == 0:
            with atomic_output(args.output) as stream:
                for filename in paths:
                    with Path(filename).open(encoding="utf-8") as part:
                        shutil.copyfileobj(part, stream)
        dist.barrier()
        dist.destroy_process_group()
        path = Path(args.output).resolve()
    if index == 0:
        elapsed = time.perf_counter() - started
        print(f"[loo] done: saved={path} shards={count} ({elapsed:.1f}s)", flush=True)
    return path


if __name__ == "__main__":
    main()
