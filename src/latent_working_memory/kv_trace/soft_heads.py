"""在冻结的 Qwen3 和 Mistral 读者中，每个 KV 头独立选择原文或软槽。"""

import argparse
import json
from pathlib import Path
import random
import time

import torch
from transformers import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from .localize import js_divergence
from .musique import record
from .runtime import finish, plan_run
from .short_read import attention_bounds, capture_step, compact_indices, step_attention
from .soft import paired_batches, read_layers
from .statistics import completed


def project(layer, hidden):
    a = layer.self_attn
    x = layer.input_layernorm(hidden)
    shape = (*hidden.shape[:2], -1, a.head_dim)
    q = a.q_proj(x).view(shape)
    k = a.k_proj(x).view(shape)
    if a.config.model_type == "qwen3":
        q, k = a.q_norm(q), a.k_norm(k)
    elif a.config.model_type != "mistral":
        raise ValueError("逐头读出只支持 Qwen3 和 Mistral")
    v = a.v_proj(x).view(shape)
    return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)


def attend(layer, projections, past, inputs):
    q, k, v = projections
    mask, rotary = inputs
    q, k = apply_rotary_pos_emb(q, k, *rotary)
    k = torch.cat((past[0], k), 2)
    v = torch.cat((past[1], v), 2)
    a = layer.self_attn
    output, _ = ALL_ATTENTION_FUNCTIONS["flash_attention_2"](
        a,
        q,
        k,
        v,
        mask,
        dropout=0.0,
        scaling=a.scaling,
        sliding_window=a.config.sliding_window
        if a.config.model_type == "mistral"
        else a.sliding_window,
    )
    return output, (k, v)


def finish_layer(layer, hidden, output):
    residual = hidden + layer.self_attn.o_proj(output.flatten(2).contiguous())
    return residual + layer.mlp(layer.post_attention_layernorm(residual))


def calibrate(decoder, lm_head, eos, prompt, views, items):
    """同一隐状态分别算两种注意力。替换一组输出后，重新前向所有剩余层。"""
    full = views[True][0]
    g = decoder.layers[0].self_attn.num_key_value_groups
    inputs = {raw: (v[2], decoder.rotary_emb(prompt, v[4])) for raw, v in views.items()}
    mask = inputs[True][0]
    valid = (
        mask[:, -prompt.size(1) :]
        if mask is not None
        else prompt.new_ones(prompt.shape[:2], dtype=torch.bool)
    )
    reference = read_layers(decoder, lm_head, eos, prompt, views, set(range(len(full))), 1)[0]
    hidden = prompt
    measurements = []
    for i, layer in enumerate(decoder.layers):
        qkv = project(layer, hidden)
        raw, soft = (attend(layer, qkv, views[b][0][i], inputs[b])[0] for b in (True, False))
        local = (
            (raw.float() - soft.float())
            .square()
            .view(len(prompt), prompt.size(1), -1, g, raw.size(-1))
            .mean((3, 4))
        )
        rms = ((local * valid[:, :, None]).sum(1) / valid.sum(1)[:, None]).sqrt()
        divergence = []
        for h in range(full[i][0].size(1)):
            part = slice(h * g, (h + 1) * g)
            output = raw.clone()
            output[:, :, part] = soft[:, :, part]
            x = finish_layer(layer, hidden, output)
            past = DynamicCache(full)
            for later in decoder.layers[i + 1 :]:
                x = later(
                    x,
                    attention_mask=mask,
                    past_key_values=past,
                    use_cache=True,
                    position_ids=views[True][4],
                    cache_position=views[True][3],
                    position_embeddings=inputs[True][1],
                )
            logp = lm_head(decoder.norm(x)[:, -1]).float().log_softmax(-1)
            divergence.append(js_divergence(reference, logp))
            del past
        measurements.append(torch.stack((torch.stack(divergence, 1), rms), dim=-1))
        hidden = finish_layer(layer, hidden, raw)
    baseline = lm_head(decoder.norm(hidden)[:, -1]).float().log_softmax(-1)
    if not torch.equal(baseline, reference):
        raise ValueError("逐头干预的全原文起点与逐层实现不同")
    records = torch.stack(measurements, 1)
    if not torch.isfinite(records).all():
        raise ValueError("非有限的校准数据")
    for row, values in zip(items, records.tolist(), strict=True):
        for i, layer in enumerate(values):
            for h, (damage, local) in enumerate(layer):
                row["results"][f"{i}_{h}"] = {"damage": damage, "local": local}


def schedules(scores, layers, heads):
    pairs = [(i, h) for i in range(layers) for h in range(heads)]
    rank = sorted(pairs, key=lambda x: -scores[f"{x[0]}_{x[1]}"]["damage"])
    local = sorted(pairs, key=lambda x: -scores[f"{x[0]}_{x[1]}"]["local"])
    n = len(rank)
    half = n // 2
    best = set(rank[:half])
    within, opposite, mirror, randomized = [], [], [], []
    rng = random.Random(190903)
    for i in range(layers):
        same = [x for x in rank if x[0] == i]
        count = sum(x in best for x in same)
        within.extend(same[: heads // 2])
        opposite.extend(same[heads // 2 :])
        mirror.extend(same[heads - count :])
        randomized.extend(rng.sample(same, count))
    return {
        name: [[h for j, h in sorted(chosen) if i == j] for i in range(layers)]
        for name, chosen in {
            "global": best,
            "mirror": mirror,
            "random": randomized,
            "local": local[:half],
            "within": within,
            "opposite": opposite,
            "eighth": rank[: n // 8],
            "quarter": rank[: n // 4],
            "three_quarters": rank[: 3 * n // 4],
        }.items()
    }


def pair_policies(path, model, layers):
    plan = json.loads((path / "plan.json").read_text())
    result = json.loads((path / "summary.json").read_text())
    if (plan["study"], plan["model"], plan["budget"], result["pairs"]) != (
        "pair-calibration",
        model,
        64,
        128,
    ):
        raise ValueError("需要相同基座的逐层成对交换校准")
    scores = result["means"]
    masks = schedules(scores, layers, 8)
    out = {k: masks[k] for k in ("global", "mirror", "local", "within", "opposite", "quarter")}
    ids = [(i, h) for i in range(layers) for h in range(8)]
    chosen = sorted(ids, key=lambda x: -scores[f"{x[0]}_{x[1]}"]["mass"])[: 4 * layers]
    out["mass"] = [[h for j, h in sorted(chosen) if j == i] for i in range(layers)]
    return out


def factor_policies(path, model, layers):
    """整体轮换估计一层的总分，逐头局部输出误差分配这一层的分数。"""
    plan = json.loads((path / "plan.json").read_text())
    fit = json.loads((path / "summary.json").read_text())
    if (plan["study"], plan["model"], plan["budget"], fit["pairs"]) != (
        "factor-calibration",
        model,
        64,
        128,
    ):
        raise ValueError("需要相同基座的逐层轮换与逐头局部误差校准")
    scores = fit["means"]
    ranking = {}
    for i in range(layers):
        energy = [scores[f"{i}_{h}"]["local"] for h in range(8)]
        total = sum(energy)
        js = scores[str(i)]["js"]
        if total <= 0 or js <= 0:
            raise ValueError(f"第 {i} 层没有正的局部误差或 JS")
        for h, e in enumerate(energy):
            ranking[f"{i}_{h}"] = {"damage": js * e / total, "local": e}
    masks = schedules(ranking, layers, 8)
    out = {"factor_" + k: masks[k] for k in ("global", "mirror", "quarter", "within")}
    by_mass = []
    for i, active in enumerate(masks["global"]):
        ordered = sorted(range(8), key=lambda h: -scores[f"{i}_{h}"]["mass"])
        by_mass.append(sorted(ordered[: len(active)]))
    out["factor_mass"] = by_mass
    selected = sorted(range(layers), key=lambda i: -scores[str(i)]["js"])[: layers // 2]
    out["factor_layer"] = [list(range(8)) if i in selected else [] for i in range(layers)]
    return out


def matched_policies(path, calibration, source):
    """先固定每层原文头数，再改变选哪些头。每个名单对所有题和任务相同。"""
    layers, heads = 36, 8
    depth = json.loads((path / "plan.json").read_text())
    base = json.loads((calibration / "plan.json").read_text())
    if (depth["study"], depth["checkpoint"], depth["subset"]) != (
        "soft-heads",
        source["checkpoint"],
        "train",
    ) or (base["study"], base["model"], base["budget"]) != (
        "pair-calibration",
        source["model"],
        64,
    ):
        raise ValueError("需要相同读者的单头替换与相同基座的成对交换校准")
    trained = json.loads((path / "summary.json").read_text())
    pairs = json.loads((calibration / "summary.json").read_text())
    if (trained["pairs"], pairs["pairs"]) != (256, 128):
        raise ValueError("两个校准集均须完整")
    best = schedules(trained["means"], layers, heads)["global"]
    counts = list(map(len, best))
    rng = random.Random(412701)
    policies = {"global": best}
    for j in range(24):
        policies[f"draw_{j}"] = [sorted(rng.sample(range(heads), k)) for k in counts]
    few = rng.sample(completed(path), 16)
    small = {
        f"{i}_{h}": {"damage": sum(d["results"][f"{i}_{h}"]["damage"] for d in few) / len(few)}
        for i in range(layers)
        for h in range(heads)
    }
    for key, scores, field in (
        ("local", trained["means"], "local"),
        ("transfer", pairs["means"], "damage"),
        ("mass", pairs["means"], "mass"),
        ("base_local", pairs["means"], "local"),
        ("few", small, "damage"),
    ):
        chosen = []
        for i, count in enumerate(counts):
            ordered = sorted(range(heads), key=lambda h: -scores[f"{i}_{h}"][field])
            chosen.append(sorted(ordered[:count]))
        policies[key] = chosen
    return policies, [d["id"] for d in few]


def pack(views, chosen, g):
    """每层按实际需要的头物化两个子缓存，顺序由查询头编号还原。"""
    cache = []
    count = 0
    padded = 0
    heads = views[True][0][0][0].size(1)
    for i, active in enumerate(chosen):
        layer = []
        for raw in (True, False):
            ids = [h for h in range(heads) if (h in active) == raw]
            if not ids:
                continue
            source = views[raw][0][i]
            idx = torch.tensor(ids, device=source[0].device)
            queries = (idx[:, None] * g + torch.arange(g, device=idx.device)).flatten()
            if raw:
                count += len(ids)
            past = tuple(s.index_select(1, idx) for s in source)
            padded += sum(z.numel() * z.element_size() for z in past)
            layer.append([raw, idx, queries, past])
        cache.append(layer)
    if count != sum(map(len, chosen)):
        raise ValueError("选择器包含重复或无效的头号")
    total = len(cache) * heads
    sizes = [
        (a * (total - count) + b * count) / total
        for a, b in zip(views[False][1], views[True][1], strict=True)
    ]
    return cache, sizes, padded


class MatchedReplay:
    """每层各组的头数固定。不同名单仅重写索引、首词和选中的两组 KV。"""

    def __init__(self, decoder, lm_head, eos, batch, counts, capacity):
        self.decoder, self.lm_head, self.eos = decoder, lm_head, eos
        self.batch, self.capacity = batch, capacity
        self.ids = torch.zeros((batch, 32), device="cuda", dtype=torch.long)
        self.done = torch.zeros(batch, device="cuda", dtype=torch.bool)
        self.step = torch.zeros(1, device="cuda", dtype=torch.long)
        self.ends = {}
        self.columns = {}
        self.pos = {}
        self.slot = {}
        for raw, width in capacity.items():
            self.ends[raw] = torch.arange(batch + 1, device="cuda", dtype=torch.int32).repeat(31, 1)
            self.columns[raw] = torch.arange(batch * width, device="cuda").repeat(31, 1)
            self.pos[raw] = torch.zeros((batch, 1), device="cuda", dtype=torch.long)
            self.slot[raw] = torch.zeros_like(self.step)

        a = decoder.layers[0].self_attn
        self.buffer = []
        for count in counts:
            groups = []
            for raw, n in ((True, count), (False, decoder.config.num_key_value_heads - count)):
                if not n:
                    continue
                offset = 0 if raw else count
                h = torch.arange(offset, offset + n, device="cuda")
                q = torch.arange(
                    offset * a.num_key_value_groups,
                    (offset + n) * a.num_key_value_groups,
                    device="cuda",
                )
                kv = torch.zeros(
                    (2, batch, capacity[raw], n, a.head_dim), device="cuda", dtype=torch.bfloat16
                )
                groups.append((raw, h, q, kv))
            self.buffer.append(groups)
        self.graphs = {}

    def advance(self, bounds):
        hidden = self.decoder.embed_tokens(self.ids.index_select(1, self.step))
        cu_q = torch.arange(self.batch + 1, device="cuda", dtype=torch.int32)
        schedule = {}
        for raw in self.capacity:
            idx = self.columns[raw].index_select(0, self.step)[0]
            cu_k = self.ends[raw].index_select(0, self.step)[0]
            rotary = self.decoder.rotary_emb(hidden, self.pos[raw])
            schedule[raw] = idx, cu_k, rotary
        for layer, groups in zip(self.decoder.layers, self.buffer, strict=True):
            q, k, v = project(layer, hidden)
            out = torch.empty_like(q.transpose(1, 2), memory_format=torch.contiguous_format)
            for raw, h, queries, kv in groups:
                idx, cu_k, rotary = schedule[raw]
                query, key = apply_rotary_pos_emb(
                    q.index_select(1, queries), k.index_select(1, h), *rotary
                )
                read = step_attention(
                    query,
                    key,
                    v.index_select(1, h),
                    kv,
                    self.slot[raw],
                    idx,
                    cu_q,
                    cu_k,
                    layer.self_attn.scaling,
                    bounds[int(raw)],
                )
                out.index_copy_(2, queries, read)
            hidden = finish_layer(layer, hidden, out)
        logits = self.lm_head(self.decoder.norm(hidden)[:, -1])
        token = torch.where(self.done, self.eos[0], logits.argmax(-1))
        self.done.logical_or_((token[:, None] == self.eos).any(1))
        self.step.add_(1)
        self.ids.index_copy_(1, self.step, token[:, None])
        for raw in self.capacity:
            self.slot[raw].add_(1)
            self.pos[raw].add_(1)

    def prepare(self, views, prompt):
        self.start = {}
        masks = {}
        for raw, (past, _, visible, _, positions) in views.items():
            n = past[0][0].size(2) + prompt.size(1)
            if visible is None:
                visible = torch.ones((self.batch, n), device="cuda", dtype=torch.bool)
            masks[raw] = visible
            self.start[raw] = n, positions[:, -1:] + 1
        self.limits = list(
            zip(attention_bounds(masks[False], 32), attention_bounds(masks[True], 32), strict=True)
        )
        # 同一批里的所有名单共用这几张图。每个视图至多跨过一次键分块边界。
        self.graphs = {k: g for k, g in self.graphs.items() if k in self.limits}
        for bounds in dict.fromkeys(self.limits):
            if bounds in self.graphs:
                continue
            self.step.zero_()
            for raw in self.capacity:
                self.slot[raw].zero_()
                self.ends[raw].copy_(torch.arange(self.batch + 1, device="cuda", dtype=torch.int32))
            self.graphs[bounds] = capture_step(lambda: self.advance(bounds))
        for raw, visible in masks.items():
            self.ends[raw][:, 1:], self.columns[raw][:] = compact_indices(
                visible, self.capacity[raw], 32
            )

    def complete(self, cache, token, done):
        for incoming, fixed in zip(cache, self.buffer, strict=True):
            for (raw, heads, queries, past), (target, h, q, kv) in zip(
                incoming, fixed, strict=True
            ):
                if raw != target or h.shape != heads.shape:
                    raise ValueError("重放时每层的原文与软槽配额必须固定")
                h.copy_(heads)
                q.copy_(queries)
                n = self.start[raw][0]
                kv[0, :, :n].copy_(past[0].transpose(1, 2))
                kv[1, :, :n].copy_(past[1].transpose(1, 2))
        for raw, (n, pos) in self.start.items():
            self.slot[raw].fill_(n)
            self.pos[raw].copy_(pos)
        self.step.zero_()
        self.ids[:, 0].copy_(token)
        self.done.copy_(done)
        for length, bounds in enumerate(self.limits, 1):
            if self.done.all():
                return self.ids[:, :length], self.done
            self.graphs[bounds].replay()
        return self.ids, self.done


def mixed_read(decoder, lm_head, eos, prompt, views, chosen, limit, verify=False, replay=None):
    g = decoder.layers[0].self_attn.num_key_value_groups
    cache, sizes, padded = pack(views, chosen, g)
    state = {raw: (v[2], v[4]) for raw, v in views.items()}
    generated = []
    done = torch.zeros(len(prompt), device=prompt.device, dtype=torch.bool)
    hidden = prompt
    for step in range(limit):
        inputs = {}
        for raw, (mask, ids) in state.items():
            if step:
                if mask is not None:
                    mask = torch.cat((mask, torch.ones_like(mask[:, :1])), 1)
                ids = ids[:, -1:] + 1
                state[raw] = (mask, ids)
            inputs[raw] = (mask, decoder.rotary_emb(hidden, ids))
        for i, (layer, groups) in enumerate(zip(decoder.layers, cache, strict=True)):
            q, k, v = project(layer, hidden)
            assembled = torch.empty_like(q.transpose(1, 2), memory_format=torch.contiguous_format)
            for group in groups:
                raw, ids, queries, past = group
                projections = (
                    q.index_select(1, queries),
                    k.index_select(1, ids),
                    v.index_select(1, ids),
                )
                output, group[3] = attend(layer, projections, past, inputs[raw])
                if verify and step == 0:
                    # 全头参照和分组路径必须在输出投影之前一致。
                    dense = attend(layer, (q, k, v), views[raw][0][i], inputs[raw])[0]
                    if not torch.equal(output, dense.index_select(2, queries)):
                        raise ValueError(f"分组 FA2 与全头参照不符，层 {i}")
                assembled.index_copy_(2, queries, output)
            hidden = finish_layer(layer, hidden, assembled)
        logits = lm_head(decoder.norm(hidden)[:, -1])
        nxt = logits.argmax(-1).masked_fill(done, eos[0])
        generated.append(nxt)
        done |= torch.isin(nxt, eos)
        if replay is not None:
            tokens, ended = replay.complete(cache, nxt, done)
            return tokens, ended, sizes, padded
        if done.all():
            break
        hidden = decoder.embed_tokens(nxt[:, None])
    return torch.stack(generated, 1), done, sizes, padded


def check(decoder, lm_head, eos, prompt, views, layers, heads):
    for raw in (False, True):
        choice = [list(range(heads)) if raw else [] for _ in range(layers)]
        tokens, ended, sizes, _ = mixed_read(decoder, lm_head, eos, prompt, views, choice, 8)
        _, reference, done = read_layers(
            decoder, lm_head, eos, prompt, views, range(layers) if raw else (), 8
        )
        if (
            not torch.equal(tokens, reference)
            or not torch.equal(ended, done)
            or sizes != views[raw][1]
        ):
            raise ValueError(f"单一前缀端点不一致 {raw}")
    groups = [list(range(heads // 2)) for _ in range(layers)]
    mixed_read(decoder, lm_head, eos, prompt, views, groups, 1, True)
    print("同批次两端点和逐层分组注意力一致", flush=True)


def evaluate_heads(
    decoder, lm_head, eos, tokenizer, prompt, views, items, policies, replay=None, compare=False
):
    k = views[True][0][0][0]
    unit_mib = 2 * len(decoder.layers) * k.size(1) * k.size(-1) * k.element_size() / 2**20
    del k
    if replay is not None:
        replay.prepare(views, prompt)
    standard_s, graph_s = 0.0, 0.0
    for name, chosen in policies.items():
        args = decoder, lm_head, eos, prompt, views, chosen, 32
        if compare:
            torch.cuda.synchronize()
            begin = time.monotonic()
            native = mixed_read(*args)
            torch.cuda.synchronize()
            mid = time.monotonic()
        tokens, done, sizes, padded = mixed_read(*args, replay=replay)
        if compare:
            torch.cuda.synchronize()
            standard_s += mid - begin
            graph_s += time.monotonic() - mid
            if (
                not torch.equal(native[0], tokens)
                or not torch.equal(native[1], done)
                or native[2:] != (sizes, padded)
            ):
                raise ValueError(f"同配额解码与原生路径不一致 {name}")
        pred = tokenizer.batch_decode(tokens.tolist(), skip_special_tokens=True)
        record(items, name, [x.strip() for x in pred], done.tolist(), sizes)
        for row, size in zip(items, sizes, strict=True):
            row["results"][name].update(
                prefix_mib=unit_mib * size, padded_mib=padded / len(items) / 2**20
            )
    if compare:
        print(
            f"首批 {len(items)} 题 × {len(policies)} 条件一致，原生 {standard_s:.3f}s，重放 {graph_s:.3f}s",
            flush=True,
        )


@torch.inference_mode()
def main():
    t0 = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pairs", choices=("routed", "full"))
    mode.add_argument("--matched", action="store_true")
    args = parser.parse_args()
    source = json.loads((args.reference / "plan.json").read_text())
    train = source["subset"] == "train"
    if source["study"] != "soft-depth" or train != (args.calibration is None):
        raise ValueError("逐头实验需要同一套逐层输入，正式评估必须加载校准文件")
    reference = completed(args.reference)
    layers, heads = 36, 8
    plan = {k: source[k] for k in ("model", "subset", "checkpoint", "batch", "questions")}
    plan.update(
        study="soft-heads",
        reference=str(args.reference.resolve()),
        reference_commit=source["commit"],
        layers=layers,
        heads=heads,
        max_new_tokens=1 if train else 32,
    )
    if args.matched:
        if train:
            parser.error("同配额选头只在完整评估集运行")
        capacity = (
            {True: 6144, False: 1024}
            if source["subset"] == "musique_dev"
            else {True: 8192, False: 2688}
        )
        anchor = completed(args.reference.parent / ("heads-" + source["subset"]))
        path = args.reference.parent / "heads-train"
        policies, few = matched_policies(path, args.calibration, source)
        plan.update(
            study="matched-heads",
            graph_capacity={"raw": capacity[True], "soft": capacity[False]},
            calibration=str(args.calibration.resolve()),
            adapted=str(path.resolve()),
            few=few,
            policies=policies,
            seed=412701,
        )
    elif args.pairs:
        if train:
            parser.error("成对交换只在完整评估集迁移")
        policies = pair_policies(args.calibration, source["model"], layers)
        factor = args.calibration.parents[1] / "factor-fit" / source["model"]
        policies.update(factor_policies(factor, source["model"], layers))
        if args.pairs == "full":
            chosen = source["raw_layers"]["head_js"]
            policies["base_js"] = [list(range(heads)) if i in chosen else [] for i in range(layers)]
        plan.update(
            study="soft-pairs",
            factor=str(factor.resolve()),
            expansion=args.pairs,
            calibration=str(args.calibration.resolve()),
            policies=policies,
        )
    elif not train:
        fit = json.loads((args.calibration / "plan.json").read_text())
        stats = json.loads((args.calibration / "summary.json").read_text())
        if (fit["study"], fit["checkpoint"], fit["subset"], stats["pairs"]) != (
            "soft-heads",
            source["checkpoint"],
            "train",
            256,
        ):
            raise ValueError("校准条件错误")
        policies = schedules(stats["means"], layers, heads)
        plan.update(calibration=str(args.calibration.resolve()), policies=policies, seed=190903)
    plan_run(args.output, plan)
    path = args.output / "details.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    if [r["id"] for r in rows] != [r["id"] for r in reference[: len(rows)]]:
        raise ValueError("续跑样本顺序不同")
    first = True
    replay = None
    with path.open("a") as out:
        for model, tokenizer, memories, _, _, items, prompts, prompt, views in paired_batches(
            source, reference, len(rows), expand_all=args.pairs == "full"
        ):
            reader = (
                model.decoder,
                model.lm_head,
                torch.tensor(sorted(model._stop_token_ids()), device=prompt.device),
            )
            if first:
                check(*reader, prompt, views, layers, heads)
            if train:
                calibrate(*reader, prompt, views, items)
            else:
                if args.matched and (replay is None or replay.batch != len(items)):
                    replay = MatchedReplay(
                        *reader, len(items), map(len, policies["global"]), capacity
                    )
                evaluate_heads(
                    *reader,
                    tokenizer,
                    prompt,
                    views,
                    items,
                    policies,
                    replay,
                    first and args.matched,
                )
                if args.matched:
                    for item, previous in zip(
                        items, anchor[len(rows) : len(rows) + len(items)], strict=True
                    ):
                        if (
                            item["id"] != previous["id"]
                            or item["results"]["global"] != previous["results"]["global"]
                        ):
                            raise ValueError(f"同配额的锚点与旧结果不同 {item['id']}")
            first = False
            del views, memories, prompts, prompt
            for row in items:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            rows.extend(items)
            print(
                f"{len(rows)}/{len(reference)} questions, {time.monotonic() - t0:.1f}s", flush=True
            )
    finish(args.output, rows, len(reference), t0)


if __name__ == "__main__":
    main()
