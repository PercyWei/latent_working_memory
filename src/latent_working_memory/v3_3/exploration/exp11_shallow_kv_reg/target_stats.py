"""从训练集的唯一正文估计冻结解码器各浅层 KV 头的明文统计量。"""

import argparse
from collections.abc import Sequence
from contextlib import ExitStack
import json
from pathlib import Path
import random
from time import perf_counter

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModel, AutoTokenizer


def parse_layers(reg_layers: str | Sequence[int]) -> list[int]:
    """将闭区间（如 0-6）或升序层号解析为统计张量的第一维顺序。"""
    if isinstance(reg_layers, str):
        start, sep, end = reg_layers.partition("-")
        layers = list(range(int(start), int(end) + 1)) if sep else [int(start)]
    else:
        layers = list(reg_layers)
    if (
        not layers
        or any(type(i) is not int or i < 0 for i in layers)
        or layers != sorted(set(layers))
    ):
        raise ValueError("reg_layers must be nonempty, nonnegative and strictly increasing")
    return layers


def kv_modules(attention: nn.Module) -> tuple[nn.Module, nn.Module]:
    """Qwen3 取归一化后的 K，Mistral 直接取投影，两者均在 RoPE 前。"""
    return getattr(attention, "k_norm", attention.k_proj), attention.v_proj


def _sample_documents(path: Path, count: int, seed: int) -> list[str]:
    documents = {}
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or any(
                not isinstance(row.get(field), str) or not row[field].strip()
                for field in ("input", "prompt", "answer")
            ):
                raise ValueError(f"{path}:{line_no}: input, prompt and answer require text")
            documents[row["input"]] = None
    if len(documents) < count:
        raise ValueError(f"{path}: requested {count} documents, found {len(documents)} distinct")
    return random.Random(seed).sample(list(documents), count)


@torch.no_grad()
@torch.autocast("cuda", enabled=False)
def compute_target_stats(
    model_path: str | Path,
    train_file: str | Path,
    output_path: str | Path,
    num_docs: int = 256,
    max_doc_tokens: int = 1024,
    reg_layers: str | Sequence[int] = "0-6",
    batch_size: int = 1,
    seed: int = 42,
) -> dict:
    """逐 token 累计 FP64 矩，保存原始向量 RMS 与中心化 K 的前四主成分方差占比。"""
    started = perf_counter()
    if min(num_docs, max_doc_tokens, batch_size) < 1:
        raise ValueError("num_docs, max_doc_tokens and batch_size must be positive")
    layers = parse_layers(reg_layers)
    documents = _sample_documents(Path(train_file).expanduser(), num_docs, seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = Path(model_path).expanduser()
    print(f"明文统计 | {num_docs} 篇 | {train_file} | 加载 {model_path}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    decoder = (
        AutoModel.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            attn_implementation="flash_attention_2" if device.type == "cuda" else "sdpa",
        )
        .requires_grad_(False)
        .eval()
    )
    if layers[-1] >= len(decoder.layers):
        raise ValueError(f"L{layers[-1]} exceeds model depth {len(decoder.layers)}")
    # 后续层不影响浅层统计量，避免转移或计算无关层。
    decoder.layers = decoder.layers[: layers[-1] + 1]
    decoder.to(device)
    heads = decoder.config.num_key_value_heads
    dim = decoder.layers[0].self_attn.head_dim
    shape = (len(layers), heads, dim)
    k_sum = torch.zeros(shape, dtype=torch.float64, device=device)
    v_sum = torch.zeros_like(k_sum)
    k_gram = k_sum.new_zeros(*shape, dim)
    v_energy = k_sum.new_zeros(len(layers), heads)

    def accumulate(index: int, is_key: bool):
        def hook(module, inputs, output):
            x = output.reshape(-1, heads, dim).index_select(0, positions).transpose(0, 1).double()
            if is_key:
                k_sum[index].add_(x.sum(dim=1))
                k_gram[index].baddbmm_(x.mT, x)
            else:
                v_sum[index].add_(x.sum(dim=1))
                v_energy[index].add_(x.square().sum(dim=(1, 2)))

        return hook

    token_count = 0
    with ExitStack() as hooks:
        for index, layer in enumerate(layers):
            key, value = kv_modules(decoder.layers[layer].self_attn)
            hooks.enter_context(key.register_forward_hook(accumulate(index, True)))
            hooks.enter_context(value.register_forward_hook(accumulate(index, False)))
        for start in range(0, num_docs, batch_size):
            rows = [
                torch.tensor(
                    tokenizer.encode(
                        doc,
                        add_special_tokens=False,
                        truncation=True,
                        max_length=max_doc_tokens,
                    )
                )
                for doc in documents[start : start + batch_size]
            ]
            lengths = torch.tensor([len(row) for row in rows])
            if not lengths.all():
                raise ValueError("training document produced zero tokens")
            ids = pad_sequence(rows, batch_first=True)
            mask = torch.arange(ids.size(1)) < lengths[:, None]
            positions = mask.flatten().nonzero(as_tuple=True)[0].to(device)
            token_count += positions.numel()
            decoder(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False)

    k_mean = k_sum / token_count
    second = k_gram / token_count
    cov = second - k_mean.unsqueeze(-1) * k_mean.unsqueeze(-2)
    eigenvalues = torch.linalg.eigh(cov.cpu()).eigenvalues.clamp_min(0)
    floor = eigenvalues[..., -4:].sum(-1) / eigenvalues.sum(-1).clamp_min(1e-30)
    stats = {
        "layers": layers,
        "model_type": decoder.config.model_type,
        "num_docs": num_docs,
        "token_count": token_count,
        "k_mean_target": k_mean.float().cpu(),
        "v_mean_target": (v_sum / token_count).float().cpu(),
        "k_rms_target": second.diagonal(dim1=-2, dim2=-1).sum(-1).sqrt().float().cpu(),
        "v_rms_target": (v_energy / token_count).sqrt().float().cpu(),
        "k_top4_floor": floor.float(),
    }
    output_path = Path(output_path).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(stats, output_path)
    print(
        f"完成 | {token_count} tokens | {perf_counter() - started:.1f}s | {output_path}", flush=True
    )
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--num-docs", type=int, default=256)
    parser.add_argument("--max-doc-tokens", type=int, default=1024)
    parser.add_argument("--reg-layers", default="0-6")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    compute_target_stats(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
