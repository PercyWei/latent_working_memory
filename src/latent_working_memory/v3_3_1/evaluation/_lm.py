"""Stage 0 长文几何、冻结基座续写与重构诊断。"""

import math
import random
import re

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import DynamicCache

from ..attention import forward_decoder_layers
from ..losses import chunked_cross_entropy, coarse_effective_rank, inter_chunk_cosine_similarity
from ..scoring import score_answer
from ..training.samples import lm_chunks, reconstruction_sample


def loss_metrics(ntp_loss, ntp_raw_loss, ntp_no_ctx_loss, ae_loss, ntp_share):
    losses = {"ntp": ntp_loss, "ntp_raw": ntp_raw_loss, "ntp_no_ctx": ntp_no_ctx_loss, "ae": ae_loss}
    metrics = {}
    for key, loss in losses.items():
        metrics[f"{key}_loss"] = loss
        metrics[f"{key}_ppl"] = math.exp(loss) if loss is not None else None
    metrics["ntp_delta_vs_raw"] = ntp_loss - ntp_raw_loss if ntp_loss is not None else None
    metrics["ntp_recovery"] = (
        (ntp_no_ctx_loss - ntp_loss) / (ntp_no_ctx_loss - ntp_raw_loss)
        if ntp_loss is not None and ntp_no_ctx_loss > ntp_raw_loss else None
    )
    metrics["stage0_loss"] = (
        ntp_share * ntp_loss + (1 - ntp_share) * ae_loss
        if ntp_loss is not None and ae_loss is not None else None
    )
    return metrics


def _intra_chunk_cosine(coarse):
    m = coarse.size(1)
    if m < 2:
        return None
    vectors = F.normalize(coarse.float(), dim=-1)
    off_diagonal = vectors.sum(1).square().sum(-1) - vectors.square().sum((1, 2))
    return float(off_diagonal.mean() / (m * (m - 1)))


def _ntp_losses(model, sample, coarse, tokenizer, ntp_tokens):
    x, labels = model._stage0_inputs(sample, coarse[0::2])
    target = labels[1:]
    valid = target != -100
    h = forward_decoder_layers(model.decoder, x[None, :-1])
    compressed = chunked_cross_entropy(h[0, valid], target[valid], model.lm_head)

    chunks = sample["chunks"]
    ids = list(sample.get("system_ids", ()))
    labels = [-100] * len(ids)
    for i, chunk in enumerate(chunks):
        ids.extend(chunk.token_ids)
        labels.extend(chunk.token_ids if i % 2 else [-100] * len(chunk.token_ids))
    target = model._ids(labels)[1:]
    valid = target != -100
    h = model.decoder(input_ids=model._ids(ids)[None, :-1], use_cache=False).last_hidden_state
    raw = chunked_cross_entropy(h[0, valid], target[valid], model.lm_head)

    sep = tokenizer.encode("\n\n", add_special_tokens=False) or [tokenizer.eos_token_id]
    odd_chunks = chunks[1::2]
    prefixes = [model._ids([*sep, *chunk.token_ids[:-1]]) for chunk in odd_chunks]
    padded = pad_sequence(prefixes, batch_first=True, padding_value=0)
    lengths = model._ids([len(prefix) for prefix in prefixes])
    mask = torch.arange(padded.size(1), device=padded.device)[None] < lengths[:, None]
    h = model.decoder(input_ids=padded, attention_mask=mask, use_cache=False).last_hidden_state
    start = len(sep) - 1
    no_ctx = 0.0
    for hidden, chunk in zip(h, odd_chunks, strict=True):
        target = model._ids(chunk.token_ids)
        no_ctx += chunked_cross_entropy(
            hidden[start : start + len(target)], target, model.lm_head, reduction="sum"
        )
    return float(compressed), float(raw), float(no_ctx / ntp_tokens)


def _ae_teacher_forcing(model, x, labels, count):
    h = forward_decoder_layers(model.decoder, x[None, :-1])[0, -count:]
    targets = labels[-count:]
    loss, correct = 0.0, 0
    for hidden, target in zip(h.split(512), targets.split(512), strict=True):
        logits = model.lm_head(hidden).float()
        loss += F.cross_entropy(logits, target, reduction="sum")
        correct += (logits.argmax(dim=-1) == target).sum()
    return float(loss / count), float(correct / count)


def _greedy_tokens(model, prompt, max_new_tokens):
    eos = model.backbone.get_base_model().generation_config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos])
    stops.add(model.tokenizer.eos_token_id)
    tokens = []
    cache = DynamicCache()
    inputs = {"inputs_embeds": prompt[None]}
    for _ in range(max_new_tokens):
        h = model.decoder(**inputs, past_key_values=cache, use_cache=True).last_hidden_state
        token = int(model.lm_head(h[0, -1]).argmax())
        if token in stops:
            break
        tokens.append(token)
        inputs = {"input_ids": model._ids([[token]])}
    return tokens


def _greedy_tokens_batch(model, prompts, max_new_tokens) -> list[list[int]]:
    if not prompts:
        return []
    if len(prompts) == 1:
        limit = max_new_tokens if isinstance(max_new_tokens, int) else max_new_tokens[0]
        return [_greedy_tokens(model, prompts[0], limit)]
    eos = model.backbone.get_base_model().generation_config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos])
    stops.add(model.tokenizer.eos_token_id)
    generated = model._greedy_decode_batch(
        prompts, max_new_tokens, stops, DynamicCache(), [0] * len(prompts),
    )
    return [ids[:-1] if ids and ids[-1] in stops else ids for ids, _, _ in generated]


def causal_generate(model, sample, coarse, max_new_tokens):
    """以 Stage 0 的因果粗记忆提示生成，返回终止标记前的词元。"""
    prompt, _ = model._stage0_inputs(dict(sample, kind="ae", answer_ids=[]), coarse)
    try:
        with model.backbone.disable_adapter():
            return _greedy_tokens(model, prompt, max_new_tokens)
    finally:
        model._restore_adapter_grads()


def causal_generate_batch(model, samples, coarse_list, max_new_tokens) -> list[list[int]]:
    prompts = [
        model._stage0_inputs(dict(sample, kind="ae", answer_ids=[]), coarse)[0]
        for sample, coarse in zip(samples, coarse_list, strict=True)
    ]
    try:
        with model.backbone.disable_adapter():
            return _greedy_tokens_batch(model, prompts, max_new_tokens)
    finally:
        model._restore_adapter_grads()


def _rouge_l(prediction, reference):
    pred, ref = prediction.lower().split(), reference.lower().split()
    if len(ref) > len(pred):
        pred, ref = ref, pred
    lcs = [0] * (len(ref) + 1)
    for word in pred:
        diagonal = 0
        for i, other in enumerate(ref, 1):
            previous = lcs[i]
            lcs[i] = diagonal + 1 if word == other else max(lcs[i - 1], previous)
            diagonal = previous
    size = len(pred) + len(ref)
    return 2 * lcs[-1] / size if size else 1.0


def _numbers(text):
    return {n.replace(",", "") for n in re.findall(r"\d+(?:[.,]\d+)*", text)}


def _ae_generation_metrics(tokenizer, prediction_ids, reference_ids):
    prediction = tokenizer.decode(prediction_ids, skip_special_tokens=True)
    reference = tokenizer.decode(reference_ids, skip_special_tokens=True)
    numbers = _numbers(reference)
    special = set(tokenizer.all_special_ids)
    return {
        "ae_prediction": prediction,
        "ae_reference": reference,
        "ae_gen_rouge_l": _rouge_l(prediction, reference),
        "ae_gen_token_f1": score_answer(prediction, [reference])[0],
        "ae_gen_number_recall": (
            len(numbers & _numbers(prediction)) / len(numbers) if numbers else None
        ),
        "ae_gen_len_ratio": sum(i not in special for i in prediction_ids) / max(1, len(reference_ids)),
    }


def _evaluate_lm_item(model, row, tokenizer, config, index, chunks, coarse):
    ntp = {"kind": "ntp", "chunks": chunks}
    ntp_tokens = model.stage0_token_count(ntp)
    ae = reconstruction_sample(chunks, tokenizer, random.Random(config.seed + index))
    ae_tokens = model.stage0_token_count(ae)
    start = next(i for i, chunk in enumerate(chunks) if chunk is ae["chunks"][0])
    x, labels = model._stage0_inputs(ae, coarse[start : start + len(ae["chunks"])])
    ntp_losses = (
        _ntp_losses(model, ntp, coarse, tokenizer, ntp_tokens)
        if ntp_tokens else (None, None, None)
    )
    ae_loss, ae_acc = _ae_teacher_forcing(model, x, labels, ae_tokens)
    result = {
        "index": index,
        "id": row["id"],
        "source": row["source"],
        "title": row.get("title"),
        "num_chunks": len(chunks),
        "ntp_tokens": ntp_tokens,
        "ae_tokens": ae_tokens,
        "coarse_effective_rank": float(coarse_effective_rank(coarse)),
        "inter_chunk_cos": float(inter_chunk_cosine_similarity(coarse)) if len(coarse) > 1 else None,
        "intra_chunk_cos": _intra_chunk_cosine(coarse),
        "coarse_norm": float(coarse.float().norm(dim=-1).mean()),
        "ae_token_acc": ae_acc,
        **loss_metrics(*ntp_losses, ae_loss, config.training.objective.ntp_token_share),
    }
    return result, x[:-ae_tokens], ae["answer_ids"]


def evaluate_lm_row(model, row, tokenizer, config, max_tokens, index, generate):
    chunks = lm_chunks(row, tokenizer, config, max_tokens)
    coarse = model.encode_chunks(chunks)
    try:
        with model.backbone.disable_adapter():
            result, prompt, reference_ids = _evaluate_lm_item(
                model, row, tokenizer, config, index, chunks, coarse,
            )
            if generate:
                prediction_ids = _greedy_tokens(model, prompt, min(len(reference_ids) + 16, 1024))
    finally:
        model._restore_adapter_grads()
    if generate:
        result.update(_ae_generation_metrics(tokenizer, prediction_ids, reference_ids))
    return result


def evaluate_lm_batch(model, batch_items, tokenizer, config, max_tokens):
    """以已按 max_tokens 切分的样本批量编码粗记忆和生成重构。"""
    coarse_list = model.encode_chunks_batch([chunks for _, _, _, chunks in batch_items])
    results, generation = [], []
    try:
        with model.backbone.disable_adapter():
            for (index, row, generate, chunks), coarse in zip(batch_items, coarse_list, strict=True):
                result, prompt, reference_ids = _evaluate_lm_item(
                    model, row, tokenizer, config, index, chunks, coarse,
                )
                results.append(result)
                if generate:
                    generation.append((result, prompt, reference_ids))
            predictions = _greedy_tokens_batch(
                model, [prompt for _, prompt, _ in generation],
                [min(len(ref) + 16, 1024) for _, _, ref in generation],
            )
    finally:
        model._restore_adapter_grads()
    for (result, _, reference_ids), prediction_ids in zip(generation, predictions, strict=True):
        result.update(_ae_generation_metrics(tokenizer, prediction_ids, reference_ids))
    return results
