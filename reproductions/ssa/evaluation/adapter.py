"""同一文档共享只读 SSA 前缀，逐题分叉 KV 并统计实际访问的文档位置。"""

from contextlib import contextmanager
from dataclasses import dataclass
from statistics import fmean
from threading import Lock
import time

import torch
from transformers import DynamicCache

from benchmarks.documents import PreparedConversation, document_id, skipped_answer
from benchmarks.locomo.reader import _slice_cache
from latent_working_memory.baselines.reader import context_ecr, ecr_metrics, generation_metrics
from latent_working_memory.baselines.vanilla.locomo import _encode_document
from latent_working_memory.prompts import QA_SYSTEM_PROMPT, QAInputBuilder
from ..source.ssa.attn_candidate import reset_attention_caches
from ..source.ssa.gist_utils import Global_data
from ..source.ssa.src.data import gist


_RUNTIME_LOCK = Lock()
_SINK_SIZE = 3
_QWEN_DEFAULT_SYSTEM = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"


@dataclass(frozen=True)
class DocumentState:
    cache: DynamicCache
    ids: torch.Tensor
    raw: torch.Tensor
    suffix_mask: torch.Tensor
    chunk_extras: torch.Tensor
    raw_length: int
    visible_raw: int
    visible_gists: int


class KVAccess:
    """每个输出 token 只计其预测行。先按 KV 组去重，再对组、层和步取均值。"""

    def __init__(self, state):
        self.state = state
        self.raw_counts = []

    def record_mask(self, mask):
        # prefill 末行和 ref decode 的 mask 已对组内各头取并集并广播。
        raw = self.state.raw
        self.raw_counts.append((mask[0, :, -1, :raw.numel()] & raw).sum(-1).float().mean())

    def record_chunks(self, selected):
        # CUDA 内核接收每组的并集。只加上基础 mask 尚未覆盖的原文位置。
        counts = self.state.chunk_extras
        extra = (selected[:, :counts.numel()] * counts).sum(-1)
        self.raw_counts.append(extra.float().mean() + self.state.visible_raw)

    def metrics(self, layers, steps, selective):
        state = self.state
        # 上游第 0 层及关闭 selective 的所有层直接使用 gist mask。
        selected_layers = layers - 1 if selective else 0
        if len(self.raw_counts) != steps * selected_layers:
            raise RuntimeError("missing SSA attention accounting for a prediction row")
        base_layers = layers - selected_layers
        scored = state.ids.size(1) - state.raw_length
        gists = (base_layers * state.visible_gists + selected_layers * scored) / layers
        raw = base_layers * state.visible_raw
        if self.raw_counts:
            raw += torch.stack(self.raw_counts).double().sum().item() / steps
        raw /= layers
        return {
            "accessed_gist_kv_tokens": gists, "accessed_raw_kv_tokens": raw,
            "total_accessed_kv_tokens": gists + raw,
        }


class SSAAdapter:
    def __init__(self, model, tokenizer, settings):
        self.model = model
        self.tokenizer = tokenizer
        self.device = model.device
        self.window = settings["max_positions"]
        self.options = {key: settings[key] for key in (
            "chunk_size", "meta_gist", "selective", "decode_select", "attn_impl", "prefill_kernel",
        )}
        self.chunks = settings["chunk_size"]
        self.gist_ids = settings["gist_token_ids"][:len(self.chunks)]
        self.reserved = set(settings["gist_token_ids"])
        self.suppressed = torch.tensor(settings["gist_token_ids"], device=self.device)
        eos = model.generation_config.eos_token_id
        self.eos = {eos} if isinstance(eos, int) else set(eos)
        self.prompt = QAInputBuilder(
            tokenizer, settings["input_format"], settings.get("system_prompt", QA_SYSTEM_PROMPT),
        )
        self.runtime = {
            "gist_token_id": self.gist_ids, "chunk_size": self.chunks,
            "pad_token_id": tokenizer.pad_token_id, "sink_size": _SINK_SIZE,
            "num_previous_chunks": 1, "use_nsa_gqa": True, "top_p": 0.0,
            "top_k_override": settings["top_k"], "last_pos": None,
            "decode_select": settings["decode_select"], "attn_impl": settings["attn_impl"],
            "prefill_kernel": settings["prefill_kernel"],
        }

    @contextmanager
    def _runtime(self):
        # 上游按进程缓存当前序列。串行保护整次预填或回答，异常退出也释放引用。
        with _RUNTIME_LOCK, torch.autocast(self.device.type, enabled=False):
            previous = {key: getattr(Global_data, key) for key in self.runtime}
            for key, value in self.runtime.items():
                setattr(Global_data, key, value)
            reset_attention_caches(self.model)
            try:
                yield
            finally:
                self.model.tmp_ids = None
                reset_attention_caches(self.model)
                for key, value in previous.items():
                    setattr(Global_data, key, value)

    def _insert_gists(self, prefix):
        if len(self.chunks) == 1:
            return gist.insert_gist_tokens_word_aware(
                prefix, self.gist_ids, self.chunks[0], self.tokenizer, _SINK_SIZE,
            )
        return gist.insert_hierarchical_gist_tokens(
            prefix, self.gist_ids, *self.chunks, self.tokenizer, _SINK_SIZE,
        )

    def _prefill(self, prefix, raw_length):
        # 多构造一个普通位置，保留其对正文的可见列。所有问题/答案行共用这些列。
        ids = torch.tensor([prefix + [-1]], device=self.device)
        make_mask = (gist.make_gist_mask if len(self.chunks) == 1
                     else gist.make_hierarchical_gist_mask_greedy)
        mask = make_mask(
            ids, self.gist_ids, self.chunks[0], attention_sink_size=_SINK_SIZE,
            num_previous_chunks=1, pad_token=self.tokenizer.pad_token_id,
        )
        ids = ids[:, :-1]
        suffix_mask = mask[0, 0, -1, :-1].clone()
        cache = self.model(
            input_ids=ids, attention_mask_gist=mask[:, :, :-1, :-1],
            use_cache=True, logits_to_keep=1,
        ).past_key_values
        raw = ~torch.isin(ids[0], self.suppressed)
        chunk_ids = (ids[0] == self.gist_ids[0]).cumsum(0)
        extras = torch.bincount(
            chunk_ids[raw & ~suffix_mask], minlength=prefix.count(self.gist_ids[0]),
        )
        visible_raw, visible_gists = torch.stack((
            (raw & suffix_mask).sum(), (~raw & suffix_mask).sum(),
        )).tolist()
        return DocumentState(cache, ids, raw, suffix_mask, extras, raw_length,
                             visible_raw, visible_gists)

    @torch.inference_mode()
    def prepare_contexts(self, documents):
        prepared = []
        for history, questions in documents:
            context_tokens = len(self.tokenizer.encode(history, add_special_tokens=False))
            prefix, turns = _encode_document(history, questions, self.prompt)
            if self.prompt.system_prompt is None:
                # Qwen2 即使只传 user 消息也会自动补上默认 system。
                default = self.tokenizer.encode(_QWEN_DEFAULT_SYSTEM, add_special_tokens=False)
                if prefix[:len(default)] == default:
                    prefix = prefix[len(default):]
            if not self.reserved.isdisjoint(prefix) or any(
                not self.reserved.isdisjoint(turn.inputs) for turn in turns
            ):
                raise ValueError("SSA input contains reserved gist tokens")
            augmented = self._insert_gists(prefix)
            gist_tokens = len(augmented) - len(prefix)
            active = False
            for turn in turns:
                length = len(augmented) + len(turn.inputs)
                if length + turn.sample.max_new_tokens > self.window:
                    turn.inputs = skipped_answer(
                        "model_window_exceeded", prompt_tokens=length,
                        context_tokens=context_tokens, gist_tokens=gist_tokens,
                        model_window=self.window,
                        max_new_tokens=turn.sample.max_new_tokens,
                    )
                else:
                    active = True
            state = None
            if active:
                with self._runtime():
                    state = self._prefill(augmented, len(prefix))
            # 续评可能只剩超窗题。前缀所需的 KV 布局只由文档决定，汇总时排除整篇跳过。
            stats = {
                **self.options, "document_id": document_id(history),
                "context_tokens": context_tokens,
                "gist_tokens": gist_tokens, "raw_kv_tokens": len(prefix),
                "total_stored_kv_tokens": len(augmented),
            }
            prepared.append(PreparedConversation(state, turns, stats))
        return prepared

    def _answer(self, state, question):
        started = time.perf_counter()
        # DynamicLayer.update 用 cat 写回新张量。仅分叉可变容器，各题只读原 KV。
        cache = _slice_cache(state.cache, slice(None))
        self.model.tmp_ids = state.ids
        Global_data.last_pos = state.ids.new_full((1, 1), state.raw_length - 1)
        access = KVAccess(state)
        ids = torch.tensor([question.inputs], device=self.device)
        positions = torch.arange(state.raw_length, state.raw_length + ids.size(1),
                                 device=self.device)[None, :]
        prompt_length = state.ids.size(1) + ids.size(1)
        budget = question.sample.max_new_tokens
        mask = torch.ones(1, prompt_length + budget, dtype=torch.bool, device=self.device)
        gist_mask = mask.clone()
        gist_mask[0, :state.ids.size(1)] = state.suffix_mask
        tokens = []
        reason = "max_new_tokens"
        for step in range(budget):
            length = prompt_length + step
            outputs = self.model(
                input_ids=ids, past_key_values=cache, use_cache=True, position_ids=positions,
                attention_mask=mask[:, :length],
                attention_mask_gist=gist_mask[:, None, None, :length],
                logits_to_keep=1, kv_access=access,
            )
            scores = outputs.logits[0, -1]
            scores.index_fill_(0, self.suppressed, -torch.inf)
            ids = scores.argmax().view(1, 1)
            tokens.append(ids.item())
            if tokens[-1] in self.eos:
                reason = "eos"
                break
            positions = None  # 单步 RoPE 从上游 last_pos 递增。
        elapsed = time.perf_counter() - started
        layers = self.model.config.num_hidden_layers
        return {
            **access.metrics(layers, len(tokens), self.model.selective),
            "prediction": self.tokenizer.decode(tokens, skip_special_tokens=True).strip(),
            "prompt_tokens": prompt_length, "generated_token_ids": tokens,
            "generated_tokens": len(tokens), "stop_reason": reason,
            "generation_seconds": elapsed, "decode_batch_size": 1,
        }

    @torch.inference_mode()
    def answer_batch(self, states, questions, complete):
        for state, question in zip(states, questions, strict=True):
            if isinstance(question.inputs, dict):
                complete(question, question.inputs)
                continue
            with self._runtime():
                answer = self._answer(state, question)
            complete(question, answer)


def summarize_metrics(records, conversations):
    metrics = generation_metrics(
        records, ("accessed_gist_kv_tokens", "accessed_raw_kv_tokens", "total_accessed_kv_tokens"),
    )
    if not metrics:
        return {}
    metrics.update(ecr_metrics(
        records, lambda row: context_ecr(row, row.get("total_accessed_kv_tokens")),
    ))
    skipped, answered = set(), set()
    for row in records:
        if "context" in row:
            group = skipped if row.get("status") == "skipped" else answered
            group.add(row["context"]["document_id"])
    skipped_only = skipped - answered
    stored = [s for s in conversations.values()
              if s.get("total_stored_kv_tokens") and s.get("document_id") not in skipped_only]
    if stored:
        for field in ("gist_tokens", "raw_kv_tokens", "total_stored_kv_tokens"):
            metrics[f"mean_{field}"] = fmean(s[field] for s in stored)
    return metrics
