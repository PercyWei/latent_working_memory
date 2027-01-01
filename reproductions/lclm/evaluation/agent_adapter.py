"""LCLM-Agent 的分段记忆与原生 expand 协议，按轮批量执行 HF 贪心解码。"""

from copy import deepcopy
from dataclasses import dataclass, field
import json
import math
import re

import torch
from transformers import DynamicCache

from benchmarks.documents import PreparedConversation, PreparedQuestion, skipped_answer
from benchmarks.locomo.reader import prefill_prefixes, read_prefixes
from latent_working_memory.prompts import QA_SYSTEM_PROMPT
from reproductions.lclm.source.lclm.agent.tool_tasks import TOOLS
from .locomo_adapter import LCLMLoCoMo, MEMORY_END, MEMORY_PLACEHOLDER, MEMORY_START


SEGMENT_TOKENS = 1024
DEFAULT_MAX_CALLS = 16
DEFAULT_TURN_MAX_TOKENS = 512
EXPAND_TOOL = deepcopy(TOOLS["expand"])

# 上游 ruler_tools 和 tool_eval 依赖顶层 agent 包。以下定义与固定提交逐字对齐，
# 避免在评估进程中改写 sys.path 或注入同名模块。
STOP_RULES = (
    '\nUse expand selectively to verify the exact values requested in the question. '
    'Issue at most one tool call per assistant turn. Read each result before choosing another action. '
    'Do not scan every segment or expand segments in numerical order. '
    'Do not expand the same segment again. Only use segment IDs shown in the context. '
    'After each result, check whether you can answer the question; once you have the needed '
    'evidence, give the final answer immediately. If a value is cut off at a segment boundary, '
    'read the adjacent segment before copying that value. '
    'You have at most {max_calls} calls in total. After the {ordinal} call, give your best supported final '
    'answer with the values you found; do not request another call or invent missing values. '
    'A final answer must contain the requested values, not a plan to look for them.'
)
FINAL_NOTICE = ('Expansion is now disabled. Answer the original question using the original '
                'context and the tool results already available. Return only the requested '
                'answer values you can support. Do not call tools, describe a plan, or invent '
                'missing values. Give your final answer now.')
_ORDINALS = {8: 'eighth', 16: 'sixteenth', 32: 'thirty-second'}


def ordinal(n):
    if n in _ORDINALS:
        return _ORDINALS[n]
    suffix = 'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')
    return f'{n}{suffix}'


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate JSON key: {key}')
        result[key] = value
    return result


def strict_json(text):
    def reject(value):
        raise ValueError(f'nonfinite JSON constant: {value}')
    return json.loads(text, object_pairs_hook=_unique_object, parse_constant=reject)


def parse_tool_calls(text):
    """No regex-to-JSON repair, coercion, Python eval or forced tool decoding."""
    if '<think>' in text or '</think>' in text:
        raise ValueError('unexpected_thinking_tags')
    if any(marker in text for marker in ('<|memory_start|>', '<|memory_end|>', '<|memory|>', '<|im_start|>')):
        raise ValueError('unexpected_control_tokens')
    matches = list(re.finditer(r'<tool_call>\s*(.*?)\s*</tool_call>', text, re.S))
    outside = re.sub(r'<tool_call>.*?</tool_call>', '', text, flags=re.S)
    if '<tool_call' in outside or '</tool_call' in outside:
        raise ValueError('malformed_tool_call_delimiters')
    calls = []
    for match in matches:
        value = strict_json(match.group(1))
        if not isinstance(value, dict) or set(value) != {'name', 'arguments'}:
            raise ValueError('invalid_tool_call_envelope')
        if not isinstance(value['name'], str) or not value['name']:
            raise ValueError('invalid_tool_name')
        calls.append(value)
    return calls


def execute_expand(call, segments, enabled):
    args = call['arguments']
    valid = (enabled and call['name'] == 'expand' and isinstance(args, dict)
             and set(args) == {'segment_id'} and isinstance(args['segment_id'], str)
             and re.fullmatch(r'seg_[1-9][0-9]*', args['segment_id']) is not None)
    if not valid:
        return {'error': 'invalid_tool_or_arguments'}, False, False
    if args['segment_id'] not in segments:
        return {'error': 'unknown_segment_id'}, True, False
    return segments[args['segment_id']], True, True


def segment_text(text, tokenizer, chunk_tokens=SEGMENT_TOKENS):
    """按字符无损切段。只对切点附近的窗口分词，避免反复复制和编码整段剩余正文。"""
    if chunk_tokens < 2 or not text:
        raise ValueError("Need nonempty text and at least two tokens per segment")
    segments = []
    cursor = 0
    while cursor < len(text):
        win = 4 * chunk_tokens + 512
        while True:
            remaining = text[cursor:cursor + win]
            encoded = tokenizer(remaining, add_special_tokens=False, return_offsets_mapping=True)
            ids = encoded["input_ids"]
            if cursor + win >= len(text):
                break
            # 留出右侧上下文，避免窗口恰好截断切点处的 BPE 合并。
            if len(ids) > chunk_tokens and encoded["offset_mapping"][chunk_tokens][0] <= win - 256:
                break
            win *= 2

        if len(ids) <= chunk_tokens:
            cut = len(remaining)
        else:
            cut = encoded["offset_mapping"][chunk_tokens][0]
            if cut <= 0:
                raise ValueError("Tokenizer cannot supply a safe character boundary")
            newline = remaining.rfind("\n", max(1, cut - 256), cut)
            if newline >= 0:
                cut = newline + 1
            ids = tokenizer.encode(remaining[:cut], add_special_tokens=False)
            while cut > 0 and len(ids) > chunk_tokens:
                cut -= 1
                ids = tokenizer.encode(remaining[:cut], add_special_tokens=False)
        if cut <= 0:
            raise ValueError("Unable to make progress while segmenting")
        segments.append(dict(segment_id=f"seg_{len(segments) + 1}", text=remaining[:cut],
                             char_start=cursor, char_end=cursor + cut, encoder_tokens=len(ids)))
        cursor += cut
    assert "".join(s["text"] for s in segments) == text
    assert all(0 < s["encoder_tokens"] <= chunk_tokens for s in segments)
    return segments


def _system_text(system_prompt, max_calls):
    instruction = (
        "The context below is split into numbered segments in its original order. "
        "Answer the question using that context. Return only the requested answer values, "
        "without repeating the context. You may call expand to read the exact original text of a selected segment. "
        f"Use at most {max_calls} calls, then give your answer. "
        "Select segments based on their content; only expand what you need."
    )
    return (
        (system_prompt + "\n" if system_prompt else "") + instruction
        + STOP_RULES.format(max_calls=max_calls, ordinal=ordinal(max_calls))
        + f"\nExpansion budget remaining: {max_calls} of {max_calls}. You may answer now without expanding."
    )


@dataclass
class _Document:
    segments: dict[str, str]
    seg_tokens: dict[str, int]
    seg_memory_tokens: list[int]
    blocks_placeholder_str: str
    system_text: str
    prefix_ids: list[int]
    prefix_cache: object = None
    seg_latents: list[torch.Tensor] = field(default_factory=list)

    @property
    def prefix_len(self):
        return len(self.prefix_ids)

    def messages(self, suffix):
        return [{"role": "system", "content": self.system_text},
                {"role": "user", "content": self.blocks_placeholder_str + suffix}]


@dataclass
class _Episode:
    state: _Document
    question: PreparedQuestion
    budget: int
    messages: list[dict]
    events: list[dict] = field(default_factory=list)
    prompt_lengths: list[int] = field(default_factory=list)
    generated_tokens: int = 0
    finalization_trigger: str | None = None

    def result(self, reason, batch_size, prediction=""):
        successful = [e["arguments"]["segment_id"] for e in self.events if e["success"]]
        expanded = sorted(set(successful))
        return dict(
            prediction=prediction, generated_tokens=self.generated_tokens,
            stop_reason="max_new_tokens" if reason == "output_cap" else "eos",
            decode_batch_size=batch_size, prompt_tokens=self.prompt_lengths[0],
            first_prompt_positions=self.prompt_lengths[0], total_prompt_positions=sum(self.prompt_lengths),
            agent_stop_reason=reason, agent_turns=len(self.prompt_lengths), tool_calls=len(self.events),
            schema_valid_calls=sum(e["schema_valid"] for e in self.events),
            successful_tool_calls=len(successful), invalid_tool_calls=len(self.events) - len(successful),
            duplicate_expand_calls=len(successful) - len(expanded), expanded_segments=expanded,
            expanded_tokens=sum(self.state.seg_tokens[sid] for sid in expanded),
            forced_final=self.finalization_trigger is not None, finalization_trigger=self.finalization_trigger,
            tool_events=self.events,
        )

    def append_calls(self, text, calls, max_calls):
        if len(self.events) + len(calls) > max_calls:
            self.finalization_trigger = "over_budget_batch_rejected"
        else:
            turn = len(self.prompt_lengths) - 1
            native = [dict(id=f"call_{turn}_{i}", type="function", function=c) for i, c in enumerate(calls)]
            prose = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S).strip()
            self.messages.append(dict(role="assistant", content=prose, tool_calls=native))
            for item in native:
                call = item["function"]
                result, valid, success = execute_expand(call, self.state.segments, True)
                self.events.append(dict(**call, schema_valid=valid, success=success,
                                        error=None if success else result["error"]))
                self.messages.append(dict(role="tool", name=call["name"], tool_call_id=item["id"],
                                          content=result if success else json.dumps(result)))
            if len(self.events) == max_calls:
                self.finalization_trigger = "budget_exhausted"
        remaining = max_calls - len(self.events)
        notice = FINAL_NOTICE if self.finalization_trigger else (
            f"Expansion budget remaining: {remaining} of {max_calls}. "
            "Answer the original question now if you have enough evidence. "
            "Otherwise select only the next needed segment."
        )
        self.messages.append(dict(role="user", content=notice))


class LCLMAgentLoCoMo(LCLMLoCoMo):
    mode = "agent"

    def __init__(self, model, decoder_tokenizer, embed_tokenizer, input_format, prefill_chunk_size=4096,
                 system_prompt=QA_SYSTEM_PROMPT, max_calls=DEFAULT_MAX_CALLS, segment_tokens=SEGMENT_TOKENS,
                 turn_max_tokens=DEFAULT_TURN_MAX_TOKENS):
        super().__init__(model, decoder_tokenizer, embed_tokenizer, input_format, prefill_chunk_size, system_prompt)
        self.max_calls = max_calls
        self.segment_tokens = segment_tokens
        self.turn_max_tokens = turn_max_tokens

    def _render_ids(self, messages, tools):
        rendered = self.decoder_tokenizer.apply_chat_template(
            messages, tools=tools or None, tokenize=False, chat_template=self.prompt.input_format["chat_template"],
            add_generation_prompt=True,
        )
        assert "<think>" not in rendered and "</think>" not in rendered
        return self.decoder_tokenizer.encode(rendered, add_special_tokens=False)

    def _prefix(self, state, tools):
        # 探针仅包含初始分段，问题和后续工具返回的原文都不能贡献占位符。
        ids = self._render_ids(state.messages(""), tools)
        last_end = max(i for i, token in enumerate(ids) if token == self.end_id)
        prefix = ids[:last_end + 1]
        start_id = self.prompt.input_format["memory_start_id"]
        placeholder = self.prompt.input_format["memory_placeholder_id"]
        starts = [i + 1 for i, token in enumerate(prefix) if token == start_id]
        if (len(starts) != len(state.seg_memory_tokens) or prefix.count(self.end_id) != len(starts)
                or prefix.count(placeholder) != sum(state.seg_memory_tokens)):
            raise ValueError("LCLM segment count or memory token count changed in chat template")
        spans = []
        for start, size in zip(starts, state.seg_memory_tokens, strict=True):
            end = start + size
            if prefix[start:end + 1] != [placeholder] * size + [self.end_id]:
                raise ValueError("LCLM segment memory tokens must form one contiguous run")
            spans.append((start, end))
        return prefix, spans

    def _splice(self, ids, spans, latents):
        embeds = self.decoder.get_input_embeddings()(torch.tensor(ids, device=self.decoder.device))
        for (start, end), slots in zip(spans, latents, strict=True):
            embeds[start:end] = slots.to(embeds)
        return embeds

    def _plan_document(self, history, questions):
        if not history:
            raise ValueError("LCLM requires a nonempty history")
        segments = segment_text(history, self.embed_tokenizer, self.segment_tokens)
        blocks = []
        for segment in segments:
            sid = segment["segment_id"]
            size = max(1, math.ceil(segment["encoder_tokens"] / self.compression_ratio))
            segment["memory_tokens"] = size
            body = MEMORY_START + MEMORY_PLACEHOLDER * size + MEMORY_END
            blocks.append(f"[Segment {sid}]\n{body}\n[/Segment {sid}]")
        state = _Document(
            segments={s["segment_id"]: s["text"] for s in segments},
            seg_tokens={s["segment_id"]: s["encoder_tokens"] for s in segments},
            seg_memory_tokens=[s["memory_tokens"] for s in segments],
            blocks_placeholder_str="\n".join(blocks),
            system_text=_system_text(self.prompt.system_prompt, self.max_calls),
            prefix_ids=[],
        )
        state.prefix_ids, spans = self._prefix(state, [EXPAND_TOOL])
        total_enc = sum(state.seg_tokens.values())
        total_mem = sum(state.seg_memory_tokens)
        stats = dict(context_tokens=total_enc, encoder_tokens=total_enc, memory_tokens=total_mem,
                     compression_factor=self.compression_ratio, num_segments=len(segments))
        context = PreparedConversation(None, [], stats)
        window = self.decoder.config.max_position_embeddings
        for q in questions:
            suffix = q.prompt.removeprefix(history)
            ids = self._render_ids(state.messages(suffix), [EXPAND_TOOL])
            if ids[:state.prefix_len] != state.prefix_ids:
                raise ValueError("question changes LCLM agent memory prefix")
            budget = max(self.turn_max_tokens, q.max_new_tokens)
            if len(ids) + budget > window:
                inputs = skipped_answer("model_window_exceeded", prompt_tokens=len(ids), context_tokens=total_enc,
                                        memory_tokens=total_mem, model_window=window, max_new_tokens=budget)
            else:
                context.state = state
                inputs = suffix
            context.questions.append(PreparedQuestion(q, inputs))
        return context, spans

    @torch.inference_mode()
    def prepare_contexts(self, documents):
        contexts, active, encoder_ids = [], [], []
        for history, questions in documents:
            context, spans = self._plan_document(history, questions)
            contexts.append(context)
            if context.state is not None:
                active.append((context.state, spans))
                encoder_ids.extend(self.embed_tokenizer.encode(text, add_special_tokens=False)
                                   for text in context.state.segments.values())
        if not active:
            return contexts

        projected = iter(self.encode_token_ids(encoder_ids))
        prefixes = []
        for state, spans in active:
            latents = [next(projected) for _ in spans]
            prefixes.append(self._splice(state.prefix_ids, spans, latents))
            state.seg_latents = [x.detach().to(device="cpu", dtype=torch.bfloat16) for x in latents]
        caches = prefill_prefixes(self.decoder, prefixes, chunk_size=self.prefill_chunk_size)
        for (state, _), cache in zip(active, caches, strict=True):
            state.prefix_cache = cache
        return contexts

    def _advance(self, episode, generation, batch_size):
        tokens = generation["generated_token_ids"]
        episode.generated_tokens += len(tokens)
        if generation["stop_reason"] == "max_new_tokens":
            return episode.result("output_cap", batch_size)
        # read_prefixes 将命中的终止 token 一并返回。保留其他特殊 token 供严格解析。
        if generation["stop_reason"] == "eos" and tokens[-1] == self.decoder_tokenizer.eos_token_id:
            tokens = tokens[:-1]
        text = self.decoder_tokenizer.decode(tokens, skip_special_tokens=False)
        try:
            calls = parse_tool_calls(text)
        except (ValueError, TypeError) as exc:
            return episode.result(f"protocol_error:{exc}", batch_size)
        if not calls:
            return episode.result("final", batch_size, text.strip())
        if episode.finalization_trigger:
            return episode.result("tool_unavailable", batch_size)
        episode.append_calls(text, calls, self.max_calls)
        return None

    def _read_turn(self, active, batch_size, complete):
        batch, caches, lengths, tails = [], [], [], []
        forced_prefixes = {}
        embed = self.decoder.get_input_embeddings()
        window = self.decoder.config.max_position_embeddings
        for episode in active:
            state = episode.state
            forced = episode.finalization_trigger is not None
            ids = self._render_ids(episode.messages, [] if forced else [EXPAND_TOOL])
            if not forced and ids[:state.prefix_len] != state.prefix_ids:
                raise ValueError("tool turn changes LCLM agent memory prefix")
            if len(ids) + episode.budget > window:
                complete(episode.question, episode.result("context_window_exceeded", batch_size))
                continue
            episode.prompt_lengths.append(len(ids))
            if forced:
                # 移除工具声明会改变系统消息和全部 KV。仅重用分段投影，重新预填至最后一个位置前。
                prefix, spans = self._prefix(state, [])
                if ids[:len(prefix)] != prefix:
                    raise ValueError("forced final turn changes LCLM agent memory prefix")
                embeds = self._splice(ids, spans, state.seg_latents)
                if len(embeds) == 1:
                    read_prefixes(self.decoder, [DynamicCache()], [0], [embeds], [episode.budget],
                                  self.decoder_tokenizer.eos_token_id,
                                  lambda _, row: complete(episode.question, self._advance(episode, row, batch_size)),
                                  vocab_size=self.vocab_size)
                    continue
                forced_prefixes[len(batch)] = embeds[:-1]
                caches.append(None)
                lengths.append(len(embeds) - 1)
                tails.append(embeds[-1:])
            else:
                caches.append(state.prefix_cache)
                lengths.append(state.prefix_len)
                tails.append(embed(torch.tensor(ids[state.prefix_len:], device=self.decoder.device)))
            batch.append(episode)

        if not batch:
            return []
        if forced_prefixes:
            fresh = prefill_prefixes(self.decoder, list(forced_prefixes.values()), chunk_size=self.prefill_chunk_size)
            for i, cache in zip(forced_prefixes, fresh, strict=True):
                caches[i] = cache

        # 解码完成顺序随各题长度而变化，下一轮仍按原题序组批。
        pending = [False] * len(batch)

        def decoded(index, generation):
            episode = batch[index]
            answer = self._advance(episode, generation, batch_size)
            if answer is None:
                pending[index] = True
            else:
                complete(episode.question, answer)

        read_prefixes(self.decoder, caches, lengths, tails, [ep.budget for ep in batch],
                      self.decoder_tokenizer.eos_token_id, decoded, vocab_size=self.vocab_size)
        return [ep for ep, keep in zip(batch, pending, strict=True) if keep]

    @torch.inference_mode()
    def answer_batch(self, states, questions, complete):
        active = []
        for state, question in zip(states, questions, strict=True):
            if isinstance(question.inputs, dict):
                complete(question, question.inputs)
            else:
                budget = max(self.turn_max_tokens, question.sample.max_new_tokens)
                active.append(_Episode(state, question, budget, state.messages(question.inputs)))
        batch_size = len(active)
        while active:
            active = self._read_turn(active, batch_size, complete)
