"""冻结教师的原生段落 Pure-LOO，复用完整上下文中未受屏蔽影响的前缀 KV。"""

import argparse
from itertools import accumulate, combinations, pairwise
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch
import torch.distributed as dist
from transformers import AutoTokenizer, DynamicCache, Qwen3ForCausalLM

from latent_working_memory.devices import visible_devices
from latent_working_memory.runtime import initialize_device
from latent_working_memory.v3_1_1.io import write_json
from latent_working_memory.v4_1.execution import run_lock

from ..config import ModelConfig
from ..training.samples import qa_ids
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


def _screen(teacher, last_query, cache, boundaries, top_m):
    backend = teacher.config._attn_implementation
    try:
        teacher.set_attn_implementation("eager")
        attentions = teacher.model(
            input_ids=last_query,
            past_key_values=_prefix(cache, cache.get_seq_length()),
            use_cache=True,
            output_attentions=True,
        ).attentions
    finally:
        teacher.set_attn_implementation(backend)
    # 仅最后一个查询位置产生注意力行。中深层各头按最大段落注意力密度选检索头。
    rows = torch.cat([a[0, :, 0] for a in attentions[len(attentions) // 2 :]]).float()
    masses = torch.stack([rows[:, a:b].sum(-1) for a, b in pairwise(boundaries)], -1)
    lengths = masses.new_tensor(boundaries).diff()
    density = masses / lengths
    heads = density.amax(-1).topk(max(1, len(rows) // 4)).indices
    return density[heads].mean(0).argsort(descending=True, stable=True)[:top_m].tolist()


@torch.inference_mode()
def attribute_sample(
    teacher, tokenizer, row, min_tokens=2048, max_tokens=16384, top_m=8, delta_ev=0.01
):
    if not 6 <= top_m <= 8:
        raise ValueError("top_m must be 6, 7 or 8")
    teacher.eval()
    parts = short_context(tokenizer, row, min_tokens, max_tokens)
    if not parts:
        raise ValueError(f"{row['id']}: native QA and distractors cannot fit teacher window")
    prompt = qa_ids(row, tokenizer)
    system, question, answer = prompt["system_ids"], prompt["question_ids"], prompt["answer_ids"]
    if not row["question"].strip() or not row["answer"].strip() or not answer:
        raise ValueError("LOO requires a nonempty question and answer")
    # 使用训练目标中的答案及 EOS；系统、文档和查询都只作为条件。
    boundaries = list(accumulate(map(len, parts), initial=len(system)))
    device = teacher.device
    context = [token for part in parts for token in part]
    prefix = torch.tensor([system + context + question[:-1]], device=device)
    cache = teacher.model(prefix, use_cache=True).past_key_values
    targets = torch.tensor(answer, device=device)
    candidates = _screen(teacher, targets.new_tensor([[question[-1]]]), cache, boundaries, top_m)

    def likelihood(removed):
        if removed:
            first = min(removed)
            offset = boundaries[first]
            tail = [
                token for j in range(first, len(parts)) if j not in removed for token in parts[j]
            ]
            suffix = tail + question + answer[:-1]
        else:
            offset = cache.get_seq_length()
            suffix = question[-1:] + answer[:-1]
        hidden = teacher.model(
            targets.new_tensor([suffix]),
            past_key_values=_prefix(cache, offset),
            use_cache=True,
        ).last_hidden_state[0, -len(answer) :]
        logp = teacher.lm_head(hidden).float().log_softmax(-1)
        return logp.gather(1, targets[:, None]).sum().item()

    baseline = likelihood(())
    scores = [0.0] * len(row["paragraphs"])
    for j in candidates:
        scores[j] = baseline - likelihood((j,))
    evidence = {j for j in candidates if scores[j] > delta_ev}
    pairs = []
    for i, j in combinations([j for j in candidates if j not in evidence], 2):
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
        hop_order=[],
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
    parser.add_argument("--input", required=True, help="准备好的 qa.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--top-m", type=int, choices=(6, 7, 8), default=8)
    parser.add_argument("--delta-ev", type=float, default=0.01)
    parser.add_argument("--min-tokens", type=int, default=2048)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--model-path", default=ModelConfig().model_name_or_path)
    args = parser.parse_args(argv)
    if torch.device(args.device).type == "cuda":
        devices = visible_devices()
        if not set(devices) <= {"0", "1"}:
            raise ValueError("use physical GPU 0 and/or 1 for this project")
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

    device = initialize_device(args.device)
    distributed = dist.is_initialized() and dist.get_world_size() > 1
    index, count = args.shard_index, args.num_shards
    if distributed:
        if (index, count) != (0, 1):
            raise ValueError("torchrun sets the LOO rank and world size")
        index, count = dist.get_rank(), dist.get_world_size()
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
        delta_ev=args.delta_ev,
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
        return Path(args.output).resolve()
    return path


if __name__ == "__main__":
    main()
