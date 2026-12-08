"""按会话内容排除跨折重叠，拟合 soft token 的静态 FP64 基底。"""

from dataclasses import replace
from hashlib import sha1
import json
from pathlib import Path
from statistics import fmean

import torch

from benchmarks.io import write_json
from benchmarks.longmemeval.data import format_history, format_question

from ..exp3_soft_token_geometry.probe import (
    SpaceAccumulator,
    assign_disjoint_session_spans,
    inverse_prefix_rope,
    mean_cosine,
)
from ..exp3_soft_token_geometry.run import _session_hash
from ..probe import _lm, prefill


def split_two_folds(answerable_ids, guard_ids, session_hashes_by_qid):
    """在完整题目清单上固定折号，并找出跨折重复的会话内容。"""
    if len(answerable_ids) < 2:
        raise ValueError("expected at least two answerable questions")
    answerable_folds = [list(answerable_ids[::2]), list(answerable_ids[1::2])]
    guard_folds = [list(guard_ids[::2]), list(guard_ids[1::2])]
    question_to_fold = {
        qid: fold for fold in range(2) for qid in answerable_folds[fold] + guard_folds[fold]
    }
    if len(question_to_fold) != len(answerable_ids) + len(guard_ids):
        raise ValueError("answerable and guard question IDs must be unique")
    fold_hashes = [set(), set()]
    for qid, fold in question_to_fold.items():
        fold_hashes[fold].update(session_hashes_by_qid[qid])
    return answerable_folds, guard_folds, fold_hashes[0] & fold_hashes[1], question_to_fold


def basis_split(subset, checkpoint, assemble, basis_max_questions=None):
    """记录完整划分和输入来源，使缓存重用无需重新运行模型。"""
    if basis_max_questions is not None and basis_max_questions < 1:
        raise ValueError("basis_max_questions must be positive")
    answerable_ids, guard_ids = subset["answerable"][checkpoint], subset["guards"]
    for qids in (answerable_ids, guard_ids):
        if not isinstance(qids, list):
            raise ValueError("expected lists of answerable and guard question IDs")
    session_hashes_by_qid = {}
    fingerprint = sha1()
    for qid in answerable_ids + guard_ids:
        item, order = assemble(qid, "all")
        hashes = {idx: _session_hash(session)
                  for idx, session in zip(order, item.sessions, strict=True)}
        session_hashes_by_qid[qid] = hashes
        sessions = [(idx, session.date, hashes[idx])
                    for idx, session in zip(order, item.sessions, strict=True)]
        fingerprint.update(json.dumps(
            (qid, subset["questions"][qid]["core"], sessions), ensure_ascii=False,
        ).encode())
    answerable_folds, guard_folds, overlap, question_to_fold = split_two_folds(
        answerable_ids, guard_ids, {qid: hashes.values() for qid, hashes in session_hashes_by_qid.items()},
    )
    return {
        "answerable_folds": answerable_folds,
        "guard_folds": guard_folds,
        "fit_ids": [fold[:basis_max_questions] for fold in answerable_folds],
        "basis_max_questions": basis_max_questions,
        "overlap_hashes": sorted(overlap),
        "session_fingerprint": fingerprint.hexdigest(),
    }, question_to_fold, session_hashes_by_qid


@torch.inference_mode()
def prepare_question(backend, item, order, core, cache, ratio, max_new_tokens):
    texts = {idx: format_history(replace(item, sessions=(session,)))
             for idx, session in zip(order, item.sessions, strict=True)}
    history = backend.encode(texts, order, core, cache, ratio)
    embedding = backend.decoder.get_input_embeddings().weight
    history = replace(history, slots=history.slots.to(embedding))
    return history, *backend.prepare(history, format_question(item), max_new_tokens)


def basis_metadata(backend, method, model, checkpoint, compression, clock):
    lm = _lm(backend.decoder)
    return {
        "method": method, "model": model, "checkpoint": checkpoint,
        "compression": compression, "clock": clock,
        "num_layers": len(lm.model.layers),
        "num_kv_heads": lm.config.num_key_value_heads,
        "head_dim": lm.model.layers[0].self_attn.head_dim,
        "hidden_size": lm.config.hidden_size,
    }


def _fit_fold(backend, questions, lm, metadata, slot_period, chunk_size, fold):
    work_device = lm.get_input_embeddings().weight.device
    hidden = metadata["hidden_size"]
    layers = metadata["num_layers"]
    kv_shape = (metadata["num_kv_heads"], metadata["head_dim"])
    k_acc, v_acc = (SpaceAccumulator(layers, kv_shape, device=work_device, gram=True) for _ in range(2))
    h0_sum = torch.zeros(hidden, device=work_device, dtype=torch.float64)
    h0_norm_sum = h0_sum.new_zeros(())
    h0_count = 0
    if slot_period is not None:
        h0_pos_sum = h0_sum.new_zeros((slot_period, hidden))
        h0_pos_count = h0_sum.new_zeros((slot_period,))

    for history, prefix, regions, order, core, allowed_sessions in questions:
        spans = assign_disjoint_session_spans(history, order, core, regions)
        selected = [spans[idx] for idx in order if idx in allowed_sessions and len(spans[idx].positions)]
        if not selected:
            continue
        positions = torch.cat([span.positions for span in selected]).to(work_device)
        h0 = prefix.index_select(0, positions).double()
        h0_count += len(h0)
        h0_sum += h0.sum(dim=0)
        h0_norm_sum += h0.norm(dim=-1).sum()
        if slot_period is not None:
            pos_idx = torch.cat([span.pos_idx for span in selected]).to(work_device) % slot_period
            h0_pos_sum.index_add_(0, pos_idx, h0)
            h0_pos_count += torch.bincount(pos_idx, minlength=slot_period)
        del h0

        with backend.read_mode():
            cache = prefill(backend.decoder, prefix, chunk_size=chunk_size)
        rotary = lm.model.rotary_emb(prefix, torch.arange(len(prefix), device=work_device)[None])
        rotary = tuple(x.index_select(1, positions) for x in rotary)
        for layer, (keys, values) in enumerate(cache):
            k_pre = inverse_prefix_rope(keys.index_select(2, positions), rotary)[0]
            k_acc.update(layer, k_pre.transpose(0, 1))
            v_acc.update(layer, values[0].index_select(1, positions).transpose(0, 1))
        del cache, keys, values, k_pre

    if not h0_count:
        raise ValueError(f"fold {fold} has no non-overlapping soft tokens")
    h0_mean = h0_sum / h0_count
    h0_template = None
    if slot_period is not None:
        counts = h0_pos_count[:, None]
        h0_template = torch.where(counts > 0, h0_pos_sum / counts.clamp_min(1), h0_mean).cpu()
    result = {
        "h0_mean": h0_mean.cpu(),
        "h0_mean_norm": float(h0_norm_sum / h0_count),
        "h0_slot_template": h0_template,
    }
    for space, acc in (("k", k_acc), ("v", v_acc)):
        means, directions = zip(*(
            acc.centered_basis(layer, min(4, kv_shape[-1]), eigen_device=work_device)
            for layer in range(layers)
        ), strict=True)
        result[f"{space}_mean"] = torch.stack(means).cpu()
        result[f"{space}_top4"] = torch.stack(directions).cpu()
    return result, h0_count


def _fit_questions(backend, subset, assemble, qids, hashes_by_qid, overlap, ratio):
    for qid in qids:
        allowed = {idx for idx, digest in hashes_by_qid[qid].items() if digest not in overlap}
        item, order = assemble(qid, "all")
        core = set(subset["questions"][qid]["core"])
        history, prefix, _, regions = prepare_question(backend, item, order, core, {}, ratio, 0)
        yield history, prefix, regions, order, core, allowed


def _stability(first, second):
    result = {
        field: mean_cosine(first[field], second[field])
        for field in ("h0_mean", "h0_slot_template")
    }
    for field in ("k_mean", "v_mean"):
        scores = [mean_cosine(a, b) for a, b in zip(first[field], second[field], strict=True)]
        valid = [score for score in scores if score is not None]
        result[field] = {"per_layer": scores, "mean": fmean(valid) if valid else None}
    return result


@torch.inference_mode()
def fit_basis(backend, subset, assemble, method, model, checkpoint, compression, clock,
              ratio=None, basis_max_questions=None, chunk_size=8192):
    """仅拟合每个训练折允许使用的 soft token，所有会话区域共用一组统计量。"""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    metadata = basis_metadata(backend, method, model, checkpoint, compression, clock)
    summary, question_to_fold, hashes_by_qid = basis_split(
        subset, checkpoint, assemble, basis_max_questions,
    )
    overlap = set(summary["overlap_hashes"])
    lm = _lm(backend.decoder)
    slot_period = getattr(getattr(backend, "model", None), "mem_size", 128) if method == "icae" else None
    folds, counts = [], []
    for fold, qids in enumerate(summary["fit_ids"]):
        questions = _fit_questions(backend, subset, assemble, qids, hashes_by_qid, overlap, ratio)
        result, count = _fit_fold(backend, questions, lm, metadata, slot_period, chunk_size, fold)
        folds.append(result)
        counts.append(count)
    embed = lm.get_input_embeddings()
    vocab_mean_norm = float(embed.weight[:backend.vocab_size].detach().float().norm(dim=-1).mean())
    return {
        "format_version": 1, **metadata, "slot_period": slot_period,
        "vocab_mean_norm": vocab_mean_norm, "question_to_fold": question_to_fold, "folds": folds,
        "summary": {**summary, "fold_soft_token_counts": counts, "stability": _stability(*folds)},
    }


def save_basis(path, bundle):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(bundle, temporary)
    temporary.replace(path)
    metadata = {k: v for k, v in bundle.items() if k not in {"folds", "question_to_fold", "summary"}}
    write_json(path.with_name("basis_summary.json"), {**metadata, **bundle["summary"]})


def load_basis(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def validate_basis_bundle(bundle, *, method, model, checkpoint, compression, clock,
                          num_layers, num_kv_heads, head_dim, hidden_size):
    expected = {
        "format_version": 1, "method": method, "model": model, "checkpoint": checkpoint,
        "compression": compression, "clock": clock, "num_layers": num_layers,
        "num_kv_heads": num_kv_heads, "head_dim": head_dim, "hidden_size": hidden_size,
    }
    for field, value in expected.items():
        actual = bundle.get(field)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"basis metadata mismatch for {field}: expected {value!r}, got {actual!r}")


def basis_for_question(bundle, qid):
    return bundle["folds"][1 - bundle["question_to_fold"][qid]]
