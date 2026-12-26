"""复用模型的编码、预填和决策计算，执行单条与批量贪心解码。"""

from itertools import islice
import re

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import DynamicCache

from .attention import prefill_units, prepare_context_kv, suffix_forward
from .memory import BLOCK_PREFILL_STAGE_ERROR, ContextMemory, MemoryView
from .modules import InnerAttentionRouter, SimilarityRouter


ACTION_PATTERN = re.compile(
    r"\s*(?:<think>.*?</think>\s*)?(?:<expand>\s*(\d+)\s*</expand>|<answer>(.*?)</answer>)\s*",
    re.DOTALL,
)


class GenerationMixin:
    """隐式展开、显式动作与停机诊断共用的推理方法，不持有参数。"""

    def _stop_token_ids(self) -> set[int]:
        eos = self.backbone.get_base_model().generation_config.eos_token_id
        stops = eos if isinstance(eos, (list, tuple)) else (eos,)
        return {
            token for token in (*stops, getattr(self.tokenizer, "eos_token_id", None))
            if isinstance(token, int)
        }

    def _generate(self, view, prefix, max_new_tokens, action=False) -> list[int]:
        return self._generate_with_scores(view, prefix, max_new_tokens, action, score=False)[0]

    def _generate_with_scores(
        self, view, prefix, max_new_tokens, action=False, score=True,
    ) -> tuple[list[int], list[float], list[float]]:
        self._activate("decoder")
        if torch.is_grad_enabled():
            rotated_kv = prepare_context_kv(self.decoder, view.units)
        else:
            if view.rotated_kv is None:
                view.rotated_kv = prepare_context_kv(self.decoder, view.units)
            rotated_kv = view.rotated_kv
        cache = DynamicCache(rotated_kv) if rotated_kv else DynamicCache()
        ctx_len = rotated_kv[0][0].size(2) if rotated_kv else 0
        return self._greedy_decode_batch(
            [prefix], max_new_tokens, self._stop_token_ids(), cache, [ctx_len],
            score=score, action=action,
        )[0]

    def _pad_prompts(self, prompts, ctx_lens):
        dtype = self.decoder.embed_tokens.weight.dtype
        if len(prompts) == 1:
            return prompts[0][None].to(dtype), None
        prompt = pad_sequence(prompts, batch_first=True, padding_side="left").to(dtype)
        ctx_max, q_max = max(ctx_lens), prompt.size(1)
        ctx_lengths = self._ids(ctx_lens)[:, None]
        q_lengths = self._ids([len(row) for row in prompts])[:, None]
        query_mask = torch.arange(q_max, device=self.device) >= q_max - q_lengths
        context_mask = torch.arange(ctx_max, device=self.device) >= ctx_max - ctx_lengths
        return prompt, torch.cat((context_mask, query_mask), dim=1)

    def _greedy_decode_batch(
        self, prompts, max_new_tokens, eos, cache, ctx_lens, score=False, action=False,
    ):
        batch_size = len(prompts)
        budgets = [max_new_tokens] * batch_size if isinstance(max_new_tokens, int) else max_new_tokens
        prompt, attention_mask = self._pad_prompts(prompts, ctx_lens)
        ctx_max = max(ctx_lens)
        cache_position = torch.arange(ctx_max, ctx_max + prompt.size(1), device=self.device)
        if attention_mask is None:
            position_ids = cache_position[None]
        else:
            position_ids = (attention_mask.long().cumsum(-1)[:, ctx_max:] - 1).clamp_min(0)

        inputs = {"inputs_embeds": prompt}
        tokens = [[] for _ in prompts]
        finished = [budget <= 0 for budget in budgets]
        scores = []
        for step in range(max(budgets)):
            h = self.decoder(
                **inputs, attention_mask=attention_mask, position_ids=position_ids,
                cache_position=cache_position, past_key_values=cache, use_cache=True,
            ).last_hidden_state
            logits = self.lm_head(h[:, -1]).detach()
            next_ids = logits.argmax(-1, keepdim=True)
            if score:
                logp = logits.float().log_softmax(-1)
                top2 = logp.topk(2).values.exp()
                scores.append(torch.stack(
                    (logp.gather(-1, next_ids)[:, 0], top2[:, 0] - top2[:, 1]), dim=-1,
                ))
            for row, token in enumerate(next_ids[:, 0].tolist()):
                if not finished[row]:
                    tokens[row].append(token)
                    finished[row] = (
                        token in eos
                        or bool(action and ACTION_PATTERN.fullmatch(
                            self.tokenizer.decode(tokens[row], skip_special_tokens=False)
                        ))
                        or step + 1 == budgets[row]
                    )
            if all(finished):
                break
            inputs = {"input_ids": next_ids}
            if attention_mask is not None:
                attention_mask = torch.cat(
                    (attention_mask, attention_mask.new_ones((batch_size, 1))), dim=1,
                )
            position_ids = position_ids[:, -1:] + 1
            cache_position = cache_position[-1:] + 1

        histories = torch.stack(scores, dim=1).tolist() if scores else [()] * batch_size
        results = []
        for row_tokens, history in zip(tokens, histories, strict=True):
            history = history[: len(row_tokens)]
            results.append((row_tokens, [p for p, _ in history], [m for _, m in history]))
        return results

    @torch.inference_mode()
    def causal_generate_batch(
        self, samples, coarse_list, max_new_tokens=32, *, expanded_sets=None, score=True,
    ) -> list[tuple[list[int], list[float], list[float]]]:
        if not samples:
            return []
        if max_new_tokens < 1:
            return [([], [], []) for _ in samples]
        if expanded_sets is None:
            expanded_sets = [()] * len(samples)
        prompts = [
            self._stage0_inputs(dict(sample, kind="ae", answer_ids=[]), coarse, expanded)[0]
            for sample, coarse, expanded in zip(samples, coarse_list, expanded_sets, strict=True)
        ]
        with self.without_adapters():
            return self._greedy_decode_batch(
                prompts, max_new_tokens, self._stop_token_ids(), DynamicCache(),
                [0] * len(prompts), score=score,
            )

    @torch.inference_mode()
    def prefill_generate_batch(
        self, samples, coarse_list, max_new_tokens=32, expanded_sets=None,
    ) -> list[tuple[list[int], list[float], list[float]]]:
        if self.config.stage == "stage0":
            raise ValueError(BLOCK_PREFILL_STAGE_ERROR)
        if not samples:
            return []
        if max_new_tokens < 1:
            return [([], [], []) for _ in samples]
        expanded_list = (
            [set() for _ in samples] if expanded_sets is None else [set(indices) for indices in expanded_sets]
        )
        if len(expanded_list) != len(samples):
            raise ValueError("expanded_sets must contain one set per sample")
        if any(
            not 0 <= j < len(sample["chunks"])
            for sample, expanded in zip(samples, expanded_list, strict=True)
            for j in expanded
        ):
            raise ValueError("expanded chunk index out of range")
        if len(samples) == 1:
            sample, = samples
            coarse, = coarse_list
            expanded = expanded_list[0]
            memory = self.prefill_memory(sample["chunks"], sample.get("system_ids", ()), coarse)
            return [self._generate_with_scores(
                self._view(memory, expanded), self._question(sample["question_ids"]), max_new_tokens,
            )]

        return self.generate_from_memories(
            self.prefill_memory_batch(samples, coarse_list, skip_sets=expanded_list),
            samples, max_new_tokens, expanded_list,
        )

    @torch.inference_mode()
    def prefill_memory_batch(self, samples, coarse, skip_sets=None, keep_coarse=False):
        """批量预填系统提示和粗块，多种读取方式共享同一份 Pre-RoPE KV。"""
        self._activate("decoder")
        coarse_kv = [[None] * len(sample["chunks"]) for sample in samples]
        coarse_slots = (
            (i, j, slot)
            for i, slots in enumerate(coarse)
            for j, slot in enumerate(slots)
            if skip_sets is None or j not in skip_sets[i]
        )
        while batch := list(islice(coarse_slots, 256)):
            caches = prefill_units(
                self.decoder, [self.m4.coarse(c) for _, _, c in batch],
                [self.m4.coarse_drop_prefix] * len(batch),
            )
            for (i, j, _), cache in zip(batch, caches, strict=True):
                coarse_kv[i][j] = cache

        systems = [tuple(sample.get("system_ids", ())) for sample in samples]
        system_kv = {}
        for sys_ids in dict.fromkeys(systems):
            if self.m4.wrap_memory or sys_ids:
                system = self._embed(sys_ids)
                if self.m4.wrap_memory:
                    system = torch.cat((system, self.m4.mem_start))
                system_kv[sys_ids] = prefill_units(self.decoder, [system])

        return [
            ContextMemory(
                tuple(torch.tensor(c.token_ids, dtype=torch.int32, device="cpu") for c in sample["chunks"]),
                system_kv.get(sys_ids, []), caches,
                slots if keep_coarse or isinstance(self.m8, SimilarityRouter) else None,
                (0,) * len(caches), False,
            )
            for sample, sys_ids, slots, caches in zip(samples, systems, coarse, coarse_kv, strict=True)
        ]

    def _prefill_views(self, memories, expanded_sets, mode=None):
        """跨样本合批预填新增块。链式预填必须在同一批内处理一条样本的整个后缀。"""
        self._activate("decoder")
        mode = mode or self._answer_prefill_mode()
        batch, size = [], 0
        for memory, expanded in zip(memories, expanded_sets, strict=True):
            if memory.expanded_with_grad and not torch.is_grad_enabled():
                memory.clear_expanded()
            missing = self._plan_expanded(memory, sorted(expanded), mode, torch.is_grad_enabled())
            if mode != "s_chain":
                for j in memory.expanded_kv.keys() - expanded:
                    del memory.expanded_kv[j]
            elif batch and size + len(missing) > 32:
                self._prefill_fine_batch(batch, mode)
                batch, size = [], 0
            while missing:
                width = len(missing) if mode == "s_chain" else 32 - size
                group, missing = missing[:width], missing[width:]
                batch.append((memory, group))
                size += len(group)
                if size >= 32:
                    self._prefill_fine_batch(batch, mode)
                    batch, size = [], 0
        if batch:
            self._prefill_fine_batch(batch, mode)
        return [
            self._view(memory, expanded, mode=mode)
            for memory, expanded in zip(memories, expanded_sets, strict=True)
        ]

    def _pad_contexts(self, views):
        ctx_lens = [sum(unit[0][0].size(2) for unit in view.units) for view in views]
        ctx_max = max(ctx_lens)
        padded_kv = []
        for row, (view, length) in enumerate(zip(views, ctx_lens, strict=True)):
            if not length:
                continue
            rotated_kv = prepare_context_kv(self.decoder, view.units)
            view.units.clear()
            if len(views) == 1:
                return list(rotated_kv), ctx_lens
            if not padded_kv:
                padded_kv = [
                    (
                        k.new_zeros((len(views), k.size(1), ctx_max, k.size(3))),
                        v.new_zeros((len(views), v.size(1), ctx_max, v.size(3))),
                    )
                    for k, v in rotated_kv
                ]
            for (dst_k, dst_v), (k, v) in zip(padded_kv, rotated_kv, strict=True):
                dst_k[row, :, -length:] = k[0]
                dst_v[row, :, -length:] = v[0]
            del rotated_kv, k, v
        return padded_kv, ctx_lens

    def _decode_contexts(self, padded_kv, ctx_lens, prompts, max_new_tokens):
        # DynamicCache 初始化时会拷贝每层 KV，逐层移交以免同时保留两份完整上下文。
        cache = DynamicCache(padded_kv.pop(0) for _ in range(len(padded_kv)))
        return self._greedy_decode_batch(
            prompts, max_new_tokens, self._stop_token_ids(), cache, ctx_lens, score=True,
        )

    @torch.inference_mode()
    def generate_from_memories(self, memories, samples, max_new_tokens, expanded_sets=None):
        expanded = [set() for _ in samples] if expanded_sets is None else expanded_sets
        views = self._prefill_views(memories, expanded)
        del memories
        prompts = [self._question(sample["question_ids"]) for sample in samples]
        return self._decode_contexts(*self._pad_contexts(views), prompts, max_new_tokens)

    @torch.inference_mode()
    def first_halt_probs_batch(self, memories, samples, chunk_counts):
        """在预填好的粗块前缀上只计算首轮 M9，各长度按实际可见块数施加 RoPE。"""
        self._activate("decoder")
        views = [
            MemoryView([*memory.system_kv, *memory.coarse_kv[:count]], [], [], None)
            for memory, count in zip(memories, chunk_counts, strict=True)
        ]
        prefixes = [self._latent_prefix(self._question(sample["question_ids"]), None) for sample in samples]
        return self.m9(self._latent_states_batch(views, prefixes)).sigmoid().cpu()

    def _latent_states_batch(self, views, prefixes):
        kv, ctx_lens = self._pad_contexts(views)
        prompts, mask = self._pad_prompts(prefixes, ctx_lens)
        hidden, _ = suffix_forward(self.decoder, (), prompts, rotated_kv=kv, attention_mask=mask)
        return hidden[:, -self.config.model.expansion.num_latent_tokens:]

    def _replay_prefixes(self, memories, samples, traces):
        """按已保存的原始轨迹重建作答前缀，不再调用 M8/M9。"""
        self._activate("decoder")
        prefixes = [self._latent_prefix(self._question(s["question_ids"]), None) for s in samples]
        expanded = [set() for _ in traces]
        for r in range(max(map(len, traces))):
            active = [i for i, trace in enumerate(traces) if r < len(trace)]
            views = self._prefill_views(
                [memories[i] for i in active], [expanded[i] for i in active], mode=self._loop_prefill_mode(),
            )
            z = self._latent_states_batch(views, [prefixes[i] for i in active])
            for k, i in enumerate(active):
                prefixes[i] = self._latent_prefix(prefixes[i], z[k:k + 1])
                expanded[i].update(traces[i][r])
            del z, views
        return prefixes, expanded

    @torch.inference_mode()
    def replay_prefix_batch(self, memories, samples, traces, max_new_tokens):
        """在各题的目标轮作答。"""
        prefixes, expanded = self._replay_prefixes(memories, samples, traces)
        views = self._prefill_views(memories, expanded)
        decoded = self._decode_contexts(*self._pad_contexts(views), prefixes, max_new_tokens)
        return [
            (answer, self._ecr(memory, selected))
            for answer, memory, selected in zip(decoded, memories, expanded, strict=True)
        ]

    @torch.inference_mode()
    def answer_ablation_batch(self, memories, samples, traces, max_new_tokens):
        """两次作答共享同一条自主轨迹的预填结果，只改变最后一次读取。"""
        prefixes, expanded = self._replay_prefixes(memories, samples, traces)
        # B 读所有已选块，只接问题。C 复用原 latent，额外块退回粗表示。
        b = self.generate_from_memories(memories, samples, max_new_tokens, expanded)
        gold = [set(sample["evidence"]) for sample in samples]
        views = self._prefill_views(memories, gold)
        c = self._decode_contexts(*self._pad_contexts(views), prefixes, max_new_tokens)
        return zip(b, c, strict=True)

    def _decision_batch(self, memories, expanded_sets, prefixes, answer_tokens=None, *, answer_memories=None):
        loop_mode = self._loop_prefill_mode()
        views = self._prefill_views(memories, expanded_sets, mode=loop_mode)
        padded_kv, ctx_lens = self._pad_contexts(views)
        prompts, mask = self._pad_prompts(prefixes, ctx_lens)
        expansion = self.config.model.expansion
        k = expansion.num_latent_tokens
        rows = k if expansion.latent_readout != "last_token" else 1
        # 粗块内容列随左填充右移。补齐的列只用于并行计算，选块前按实际块数截断。
        ctx_max = max(ctx_lens)
        columns = pad_sequence([
            self._ids(view.columns) + (ctx_max - length)
            for view, length in zip(views, ctx_lens, strict=True)
        ], batch_first=True)
        hidden, slices = suffix_forward(
            self.decoder, (), prompts, self.router_layers,
            torch.arange(prompts.size(1) - rows, prompts.size(1), device=self.device),
            columns, rotated_kv=padded_kv, attention_mask=mask,
            router_logits=isinstance(self.m8, InnerAttentionRouter) and self.m8.aggregation == "logsumexp",
        )
        # 仅当两种策略产生相同视图时，诊断作答才接管决策的上下文。
        decoded = None
        if answer_tokens is not None:
            if loop_mode != self._answer_prefill_mode() and any(expanded_sets):
                del padded_kv
                if answer_memories is None:
                    answer_memories = [m.without_expanded() for m in memories]
                padded_kv, ctx_lens = self._pad_contexts(self._prefill_views(answer_memories, expanded_sets))
            decoded = self._decode_contexts(padded_kv, ctx_lens, prefixes, answer_tokens)
        del padded_kv
        z = hidden[:, -k:]
        if isinstance(self.m8, InnerAttentionRouter):
            scores = self.m8(slices, max(len(view.remaining) for view in views))
        else:
            scores = [
                self.m8(z[i:i + 1], memory.coarse[view.remaining])[0]
                for i, (memory, view) in enumerate(zip(memories, views, strict=True))
            ]
        full_scores = []
        for score, view, memory in zip(scores, views, memories, strict=True):
            full = score.new_full((len(memory.token_ids),), -torch.inf)
            full[self._ids(view.remaining)] = score[:len(view.remaining)]
            full_scores.append(full)
        return z, full_scores, self.m9(z).sigmoid().cpu(), decoded

    @torch.inference_mode()
    def read_loop_batch(self, memories, samples, max_new_tokens=32, ignore_halt_rounds=0, collect_rounds=False):
        """前 ignore_halt_rounds 轮忽略 M9。collect_rounds 沿完整轨迹在每个可达状态作答。"""
        if not self._has_latent_controller:
            raise RuntimeError("read_loop_batch requires a latent controller")
        prefixes = [self._question(sample["question_ids"]) for sample in samples]
        previous = [None] * len(samples)
        expanded = [set() for _ in samples]
        traces = [[] for _ in samples]
        halt_probs = [[] for _ in samples]
        stop_reasons = ["round_limit"] * len(samples)
        answers = [[] for _ in samples]
        answer_memories = None
        if collect_rounds and self._loop_prefill_mode() != self._answer_prefill_mode():
            answer_memories = [m.without_expanded() for m in memories]
        active = list(range(len(samples)))
        expansion = self.config.model.expansion
        for r in range(expansion.max_rounds):
            for i in active:
                prefixes[i] = self._latent_prefix(prefixes[i], previous[i])
            # 终轮和已展开全部块的样本不再选块，作答前向会重读最后的前缀。
            active = [i for i in active if len(expanded[i]) < len(memories[i].token_ids)]
            if not active or r + 1 == expansion.max_rounds:
                break
            z, scores, probs, decoded = self._decision_batch(
                [memories[i] for i in active], [expanded[i] for i in active],
                [prefixes[i] for i in active], max_new_tokens if collect_rounds else None,
                answer_memories=[answer_memories[i] for i in active] if answer_memories is not None else None,
            )
            stopped = (probs >= expansion.halt_threshold).tolist()
            continuing = []
            for row, (i, prob) in enumerate(zip(active, probs.tolist(), strict=True)):
                halt_probs[i].append(prob)
                if collect_rounds:
                    answers[i].append((decoded[row], self._ecr(memories[i], expanded[i])))
                elif r >= ignore_halt_rounds and stopped[row]:
                    # 已受硬预算限制时没有真实选择，即使 M9 也预测停机，仍按被迫终止计。
                    possible = any(
                        self._permitted(memories[i], expanded[i], j)
                        for j in range(len(memories[i].token_ids))
                    )
                    stop_reasons[i] = "m9" if possible else "no_selection"
                    continue
                added = self._select(memories[i], expanded[i], scores[row])
                if not added:
                    stop_reasons[i] = "no_selection"
                    continue
                expanded[i].update(added)
                traces[i].append(added)
                previous[i] = z[row:row + 1]
                continuing.append(i)
            active = continuing
        # 轨迹中 no_selection 的终态已经随决策作答。读完全部块或达到上限的终态无需决策。
        pending = [i for i, reason in enumerate(stop_reasons) if not collect_rounds or reason != "no_selection"]
        if pending:
            final_memories = answer_memories if answer_memories is not None else memories
            views = self._prefill_views([final_memories[i] for i in pending], [expanded[i] for i in pending])
            decoded = self._decode_contexts(
                *self._pad_contexts(views), [prefixes[i] for i in pending], max_new_tokens,
            )
            for i, answer in zip(pending, decoded, strict=True):
                answers[i].append((answer, self._ecr(memories[i], expanded[i])))
        results = []
        for i, memory in enumerate(memories):
            result = {
                "expansions": tuple(traces[i]), "halt_probs": halt_probs[i],
                "stop_reason": "all_expanded" if len(expanded[i]) == len(memory.token_ids) else stop_reasons[i],
            }
            if collect_rounds:
                result["answers"] = answers[i]
            else:
                (ids, logps, margins), ecr = answers[i][0]
                result.update(token_ids=ids, logps=logps, margins=margins, ecr=ecr)
            results.append(result)
        return results

    @torch.no_grad()
    def read_loop(self, memory, question_ids, max_new_tokens=32):
        if not self._has_latent_controller:
            raise RuntimeError("read_loop requires a latent controller")
        if memory.explicit or max_new_tokens < 1:
            raise ValueError(
                "implicit reading requires ordinary memory and a positive token budget"
            )
        first = self._decision(memory, set(), self._question(question_ids), None)
        return self._read_from_decision(memory, first, max_new_tokens)

    def _read_from_decision(self, memory, first, max_new_tokens):
        prefix, z, scores, halt = first
        expanded, trace = set(), []
        expansion = self.config.model.expansion
        for r in range(expansion.max_rounds):
            if (
                halt.sigmoid() >= expansion.halt_threshold
                or r + 1 == expansion.max_rounds
                or len(expanded) == len(memory.token_ids)
            ):
                break
            added = self._select(memory, expanded, scores)
            if not added:
                break
            trace.append(added)
            expanded.update(added)
            prefix, z, scores, halt = self._decision(memory, expanded, prefix, z)
        ids = self._generate(self._view(memory, expanded), prefix, max_new_tokens)
        return {"token_ids": ids, "expansions": tuple(trace), "ecr": self._ecr(memory, expanded)}

    @torch.no_grad()
    def explicit_read_loop(self, memory, question_ids, max_new_tokens=64):
        expansion = self.config.model.expansion
        if expansion is None:
            raise RuntimeError("explicit_read_loop requires model.expansion")
        if not memory.explicit or max_new_tokens < 1:
            raise ValueError(
                "explicit reading requires numbered memory and a positive token budget"
            )
        prefix = self._question(question_ids)
        ids = self._generate(self._view(memory, set()), prefix, max_new_tokens, action=True)
        return self._read_from_action(memory, prefix, ids, max_new_tokens)

    def _read_from_action(self, memory, prefix, ids, max_new_tokens):
        expanded, trace = set(), []
        answer, status = None, "round_limit"
        max_rounds = self.config.model.expansion.max_rounds
        for r in range(max_rounds):
            action = ACTION_PATTERN.fullmatch(self.tokenizer.decode(ids, skip_special_tokens=False))
            if action is None:
                status = "invalid_action"
                break
            if action[2] is not None:
                answer, status = action[2].strip(), "answer"
                break
            if r + 1 == max_rounds:
                break
            j = int(action[1]) - 1
            if not self._permitted(memory, expanded, j):
                status = "invalid_expansion"
                break
            expanded.add(j)
            trace.append((j,))
            prefix = torch.cat((prefix, self._embed(ids)))
            ids = self._generate(self._view(memory, expanded), prefix, max_new_tokens, action=True)
        return {
            "answer": answer,
            "status": status,
            "token_ids": ids,
            "expansions": tuple(trace),
            "ecr": self._ecr(memory, expanded),
        }
