"""使用冻结基座合成并验证 E-CoT 动作轨迹。"""

import argparse
from contextlib import ExitStack
import heapq
import json
from pathlib import Path
import random
import re
import time

import torch
import torch.distributed as dist
from transformers import AutoTokenizer, Qwen3ForCausalLM

from benchmarks.qa_extension import (
    atomic_output, paragraph_text, read_qa_rows, separate_output, write_row,
)
from latent_working_memory.runtime import initialize_device

from ..config import config_from_dict
from ..scoring import score_answer
from ._distributed import launch_shards, merge_distributed_shards, shard_output, shard_rank
from .loo import short_context


_ACTION = re.compile(
    r"\s*(?:<think>([^<>]+)</think>\s*)?"
    r"(?:<expand>\s*(\d+)\s*</expand>|<answer>([^<>]+)</answer>)",
    re.DOTALL,
)


def verify_actions(text, supporting_indices, answers, max_rounds=5):
    actions, expanded, offset = [], set(), 0
    has_reason = False
    text = text.strip()
    while offset < len(text) and len(actions) < max_rounds:
        match = _ACTION.match(text, offset)
        if match is None:
            return None
        has_reason |= bool(match[1] and match[1].strip())
        actions.append(match[0].strip())
        offset = match.end()
        if match[3] is not None:
            if (
                offset == len(text)
                and expanded == set(supporting_indices)
                and (not expanded or has_reason)
            ):
                if score_answer(match[3], answers)[1]:
                    return actions
            return None
        idx = int(match[2]) - 1
        if idx not in supporting_indices or idx in expanded:
            return None
        expanded.add(idx)
    return None


@torch.inference_mode()
def synthesize_actions(
    teacher, tokenizer, row, min_tokens=4096, max_tokens=16384, max_rounds=5, max_new_tokens=256,
):
    parts = short_context(tokenizer, row, min_tokens, max_tokens, prefer_native=False)
    supports = set(row["supporting_indices"])
    if not parts or len(supports) + 1 > max_rounds or any(i >= len(parts) for i in supports):
        return None
    order = list(range(len(parts)))
    random.Random(row["id"]).shuffle(order)
    passages = "".join(f"Passage {j + 1}: " + paragraph_text(row["paragraphs"][j]) for j in order)
    prompt = (
        "<|im_start|>user\nRead these numbered passages. Select each passage needed for the "
        "question once. For each selection write <think>one short reason</think><expand>k</expand> "
        "using its 1-based number. Finish with <answer>short answer</answer>. Output only actions."
        f"\n\n{passages}Question: {row['question']}<|im_end|>\n<|im_start|>assistant\n"
    )
    ids = torch.tensor([tokenizer.encode(prompt, add_special_tokens=False)], device=teacher.device)
    teacher.eval()
    generated = teacher.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        do_sample=False,
        max_new_tokens=max_new_tokens,
    )
    output_ids = generated[0, ids.size(1) :].tolist()
    eos = teacher.generation_config.eos_token_id
    if output_ids and output_ids[-1] in (eos if isinstance(eos, list) else [eos]):
        output_ids.pop()
    # 教师 tokenizer 可把 <think> 定义为特殊词元，保留它用于轨迹校验。
    text = tokenizer.decode(output_ids, skip_special_tokens=False)
    return verify_actions(
        text, supports, [row["answer"], *row.get("answer_aliases", [])], max_rounds,
    )


def synthesize_ecot_file(
    teacher, tokenizer, input_path, output_path, min_tokens=4096, max_tokens=16384, max_rounds=5,
    shard_index=0, num_shards=1,
):
    if max_rounds < 1:
        raise ValueError("max_rounds must be at least 1")
    output = shard_output(input_path, output_path, shard_index, num_shards)
    with atomic_output(output) as stream:
        for index, row in enumerate(read_qa_rows(input_path)):
            if index % num_shards != shard_index:
                continue
            actions = synthesize_actions(teacher, tokenizer, row, min_tokens, max_tokens, max_rounds)
            if actions is not None:
                result = {**row, "actions": actions}
                write_row(stream, (index, result) if num_shards > 1 else result)
    return output


def _merge_shards(paths, output):
    separate_output(output, paths)
    with ExitStack() as stack, atomic_output(output) as stream:
        shards = [stack.enter_context(Path(path).open(encoding="utf-8")) for path in paths]
        for _, row in heapq.merge(*(map(json.loads, shard) for shard in shards), key=lambda item: item[0]):
            write_row(stream, row)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path, help="基座模型目录或含 state.pt 的 checkpoint")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--min-tokens", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--max-rounds", type=int, default=5)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args(argv)
    if args.max_rounds < 1:
        parser.error("--max-rounds must be at least 1")
    if not 0 < args.min_tokens <= args.max_tokens:
        parser.error("--min-tokens must be positive and at most --max-tokens")
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("--shard-index must be in [0, --num-shards)")
    checkpoint = args.checkpoint.expanduser()
    state_path = checkpoint if checkpoint.is_file() else checkpoint / "state.pt"
    output = args.output.resolve()
    separate_output(output, [args.input, state_path])
    if launch_shards(args, f"{__package__}.ecot", argv):
        return output

    started = time.perf_counter()
    model_path = str(checkpoint)
    if state_path.is_file():
        state = torch.load(state_path, weights_only=False, map_location="cpu")
        model_path = config_from_dict(state["config"]).model_name_or_path
        del state
    device = initialize_device(args.device)
    try:
        index, count, distributed = shard_rank(args)
        if index == 0:
            print(f"[ecot] start {args.input} -> {output} shards={count}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        teacher = Qwen3ForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            device_map={"": device},
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            attn_implementation="flash_attention_2" if device.type == "cuda" else "sdpa",
        ).eval().requires_grad_(False)
        path = synthesize_ecot_file(
            teacher, tokenizer, args.input, output, args.min_tokens, args.max_tokens,
            args.max_rounds, index, count,
        )
        if distributed:
            path = merge_distributed_shards(path, output, index, count, device, _merge_shards)
        if index == 0:
            print(f"[ecot] done elapsed={time.perf_counter() - started:.1f}s saved={path}", flush=True)
        return path
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
