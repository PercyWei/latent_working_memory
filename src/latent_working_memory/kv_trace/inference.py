"""对齐干预的分簇估计。MuSiQue 的任意重复子问题保持在同一个簇中。"""

import argparse
from collections import Counter
from itertools import permutations, product
import json
from pathlib import Path

import numpy as np

from benchmarks.vendor.musique import normalize_answer
from .statistics import MODELS, bootstrap, compare, completed, pair, values


def clusters(rows):
    if "longbench_subset" in rows[0]:
        return [r["document_id"] for r in rows]
    parent = {}

    def root(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    parts = [r["id"].split("__")[1].split("_") for r in rows]
    for sub in parts:
        for other in sub[1:]:
            parent[root(other)] = root(sub[0])
    return [root(sub[0]) for sub in parts]


def sign_test(diff, groups):
    """簇独立、零假设下簇内差值可整体反号时的双侧随机化检验。"""
    bins = np.unique(groups, return_inverse=True)[1]
    block = np.bincount(bins, weights=diff)
    observed = abs(block.sum())
    rng = np.random.default_rng(77333)
    ge = 0
    for _ in range(100):
        sign = rng.integers(0, 2, (1000, len(block)), dtype=np.int8) * 2 - 1
        ge += np.count_nonzero(abs((sign * block).sum(1)) >= observed - 1e-10)
    return float((ge + 1) / 100001)


def holm(measures):
    ranks = sorted(measures, key=lambda d: d["p"])
    prev = 0.0
    for i, measure in enumerate(ranks):
        prev = min(1.0, max(prev, measure["p"] * (len(ranks) - i)))
        measure["holm"] = prev


def add_diagnostics(measure, rows, a, b, x, y, groups):
    done_a = values(rows, a, "done").astype(bool)
    done_b = values(rows, b, "done").astype(bool)
    completed_pair = done_a & done_b
    # 对每个触及输出上限的答案，允许后续任意生成导致其 F1 取 [0,1] 中任意值。
    worst = np.where(done_a, x, 0.0) - np.where(done_b, y, 1.0)
    best = np.where(done_a, x, 1.0) - np.where(done_b, y, 0.0)
    measure["cap_bounds"] = {
        "left_hit_limit": int((~done_a).sum()),
        "right_hit_limit": int((~done_b).sum()),
        "worst": bootstrap(worst, groups)[0],
        "best": bootstrap(best, groups)[0],
    }
    if completed_pair.any():
        measure["both_ended"] = compare(
            x[completed_pair], y[completed_pair], np.array(groups)[completed_pair]
        )
    measure["em"] = compare(values(rows, a, "em"), values(rows, b, "em"), groups)


def continuation_ceiling(row, policy, discard):
    result = row["results"][policy]
    if result["done"]:
        return result["f1"]
    # 保留末尾可能不完整的片段之前的词。允许之后任意补充未命中的参考词。
    words = normalize_answer(" ".join(result["prediction"].split()[:-discard])).split()
    fixed = Counter(words)
    ceiling = 0.0
    for reference in row["references"]:
        target = normalize_answer(reference).split()
        n = len(target)
        if n == 0:
            bound = float(not words and "longbench_subset" not in row)
        else:
            overlap = (fixed & Counter(target)).total()
            bound = 2 * n / (len(words) + 2 * n - overlap)
        ceiling = max(ceiling, bound)
    if ceiling + 1e-12 < result["f1"]:
        raise ValueError("保留前缀的上界低于已实现分数")
    return ceiling


def analyze(path):
    rows = completed(path)
    groups = clusters(rows)
    sizes = Counter(groups)
    out = {
        "questions": len(rows),
        "clusters": len(sizes),
        "largest_cluster": max(sizes.values()),
    }
    sensitive, control = "head_swap_sensitive", "head_swap_control"
    for label, a, b in [
        ("H1", "head", "head_swap"),
        ("H2", control, sensitive),
        ("restore", "head_restore_sensitive", "head_restore_control"),
        ("head_to_full", "head", "full"),
        ("head_to_layer", "head", "layer"),
        ("reverse", "head", "head_reverse"),
        ("shift", "head", "head_shift"),
        ("share_js_mass", "share_js", "share_mass"),
        ("share_js_middle", "share_js", "share_middle"),
    ]:
        x, y = values(rows, a, "f1"), values(rows, b, "f1")
        measure = compare(x, y, groups)
        if label in ("H1", "H2"):
            measure["p"] = sign_test(x - y, groups)
            measure["unclustered"] = bootstrap(x - y)[0]
            add_diagnostics(measure, rows, a, b, x, y, groups)
            for discard in (1, 3):
                lo = np.where(values(rows, a, "done"), x, 0)
                hi = np.where(values(rows, b, "done"), y, 0)
                measure["cap_bounds"][f"prefix_{discard}"] = {
                    "worst": bootstrap(
                        lo - np.array([continuation_ceiling(r, b, discard) for r in rows]), groups
                    )[0],
                    "best": bootstrap(
                        np.array([continuation_ceiling(r, a, discard) for r in rows]) - hi, groups
                    )[0],
                }
            measure["by_hops"] = {}
            if "longbench_subset" not in rows[0]:
                hops = np.array([int(r["id"][0]) for r in rows])
                for k in (2, 3, 4):
                    use = hops == k
                    if use.any():
                        measure["by_hops"][k] = compare(x[use], y[use], np.asarray(groups)[use])
        out[label] = measure
    harder = np.ones(len(rows), dtype=bool)
    meets = harder.copy()
    for key in ("attention", "score_mass", "changed"):
        baseline = 0.0 if key == "changed" else values(rows, "head", key)
        factor = 1 if key == "changed" else -1
        x, y = [factor * (values(rows, policy, key) - baseline) for policy in (control, sensitive)]
        threshold = 1.02 if key == "changed" else 1.10
        out[key] = {
            "cost": compare(x, y, groups),
            "above_threshold": bootstrap(x - y * threshold, groups)[0],
        }
        harder &= x > y
        meets &= x >= y * threshold
    for name, mask in (("costlier", harder), ("threshold", meets)):
        if mask.any():
            out[name] = compare(
                values(rows, control, "f1")[mask],
                values(rows, sensitive, "f1")[mask],
                np.asarray(groups)[mask],
            )
    return out


def likelihood_effects(path):
    rows = completed(path)
    original = completed(path.parents[1] / "alignment-dev64" / path.name)
    pair(rows, original)
    groups = clusters(rows)
    out = {"questions": len(rows), "clusters": len(set(groups))}
    for r, y in zip(rows, original, strict=True):
        references = {normalize_answer(a) for a in y["references"]} - {""}
        for name, resp in r["results"].items():
            words = normalize_answer(y["results"][name]["prediction"])
            resp["prefix"] = any((words + " ").startswith(ref + " ") for ref in references)
            resp["contains"] = any(f" {ref} " in f" {words} " for ref in references)
    for key, left, right in [
        ("H1", "head", "head_swap"),
        ("H2", "head_swap_control", "head_swap_sensitive"),
    ]:
        x, y = values(rows, left, "mean_logp"), values(rows, right, "mean_logp")
        out[key] = compare(x, y, groups)
        out[key]["p"] = sign_test(x - y, groups)
        for field in ("first_logp", "first_correct", "prefix", "contains"):
            out[key][field] = compare(values(rows, left, field), values(rows, right, field), groups)
    for kind, measure in (("raw", "attention"), ("pooled", "score_mass")):
        for role in ("control", "sensitive"):
            observed = values(rows, "full", role + "_" + kind)
            expected = values(original, "head", measure) - values(
                original, "head_swap_" + role, measure
            )
            if not np.allclose(observed, expected, atol=1e-6, rtol=0):
                raise ValueError(f"完整查询轨迹没有复现选位损失 {kind} {role}")
        for name, c, s in [
            ("full", "full", "full"),
            ("native", "head", "head"),
            ("intervened", "head_swap_control", "head_swap_sensitive"),
        ]:
            out[name + "_" + kind] = compare(
                values(rows, c, "control_" + kind), values(rows, s, "sensitive_" + kind), groups
            )
    for part in ("removed", "question", "template", "last"):
        out["native_" + part] = compare(
            values(rows, "head", "control_" + part),
            values(rows, "head", "sensitive_" + part),
            groups,
        )
    return out


def recipient_effects(path, subset, orientation=False):
    rows = completed(path)
    groups = clusters(rows)
    reference = {"train": "cycle-train", "dev": "alignment-dev64"}.get(
        subset, f"longbench-{subset}256"
    )
    original = completed(path.parents[1] / reference / path.name)
    pair(rows, original)
    if any(
        a["results"]["head"]["prediction"] != b["results"]["head"]["prediction"]
        for a, b in zip(rows, original, strict=True)
    ):
        raise ValueError("复验原生读出与相同条件的基线不一致")
    out = {
        "questions": len(rows),
        "clusters": len(set(groups)),
        "native": float(values(rows, "head", "f1").mean()),
    }
    if orientation:
        var = np.asarray([r["variance"] for r in rows])
        residual = np.asarray([r["residual"] for r in rows])
        out["unexplained"] = float(residual.sum() / var.sum())
        out["by_layer"] = (residual.sum(0) / var.sum(0)).tolist()
        out["per_question"] = bootstrap(residual.sum(1) / var.sum(1), groups)[0]
    for key in ("free", "tight", "strict") if orientation else ("free", "strict"):
        a, b = key + "_control", key + "_sensitive"
        x, y = values(rows, a, "f1"), values(rows, b, "f1")
        effect = compare(x, y, groups)
        if not orientation or key == "strict":
            effect["p"] = sign_test(x - y, groups)
        add_diagnostics(effect, rows, a, b, x, y, groups)
        moved = values(rows, a, "changed")
        if not np.array_equal(moved, values(rows, b, "changed")):
            raise ValueError("实际改动量未配平")
        active = np.array([sum(g is not None for g in r[key]) for r in rows])
        effect.update(
            no_change=int((active == 0).sum()),
            active=float(active.mean()),
            moved=float(moved.mean()),
            changed_strings=sum(
                r["results"][a]["prediction"] != r["results"][b]["prediction"] for r in rows
            ),
        )
        for field in ("attention", "score_mass"):
            base = values(rows, "head", field)
            loss_a, loss_b = base - values(rows, a, field), base - values(rows, b, field)
            if (
                key == "tight"
                and (abs(loss_a - loss_b) > 0.02 * np.minimum(loss_a, loss_b) + 1e-6).any()
            ):
                raise ValueError("两种逆置换的成本差超过规定范围")
            if key == "strict" and (loss_a + 1e-6 < 1.02 * loss_b).any():
                raise ValueError("受试头对照的损失方向不符合计划")
            effect[field] = compare(loss_a, loss_b, groups)
        if orientation:
            left, right = values(rows, a, "local"), values(rows, b, "local")
            if (left > right).any():
                raise ValueError("局部误差方向与受试方向不符")
            effect["local"] = compare(left, right, groups)
        out[key] = effect
    return out


def noninferiority_bounds(rows, groups, effects, family_size):
    bins = np.unique(groups, return_inverse=True)[1]
    n = np.bincount(bins)
    rng = np.random.default_rng(73191)
    idx = rng.integers(0, len(n), size=(10000, len(n)))
    denom = n[idx].sum(1)
    for effect, name in effects:
        delta = values(rows, name, "f1") - values(rows, "free", "f1")
        draw = np.bincount(bins, weights=delta)[idx].sum(1) / denom
        effect["lower"] = float(np.quantile(draw, 0.05))
        effect["family_lower"] = float(np.quantile(draw, 0.05 / family_size))


def coverage_effects(path):
    rows = completed(path)
    split = json.loads((path / "plan.json").read_text())["split"]
    reference = completed(path.parents[1] / ("spare-" + split) / path.name)
    pair(rows, reference)
    groups = clusters(rows)
    for r, ref in zip(rows, reference, strict=True):
        base = ref["results"]
        d = r["results"]
        if any(
            d["free"][k] != base["free"][k] for k in ("prediction", "done", "slots", "kv_bytes")
        ):
            raise ValueError("未复现逐头独立选取")
        if (
            abs(d["free"]["retained"] - base["free"]["question_fraction"]) > 1e-5
            or r["store_kv_bytes"] != ref["store_kv_bytes"]
        ):
            raise ValueError("自由选择的目标或候选空间不符")
        if d["drop0"]["retained"] + 1e-5 < base["support"]["question_fraction"]:
            raise ValueError("允许补入新位置后最优值下降")
        if any(v["kv_bytes"] != base["RR"]["kv_bytes"] for v in d.values()):
            raise ValueError("作答 KV 张量大小不同")
        if abs(ref["native_union"] - r["old_union"]) > 1e-4:
            raise ValueError("原位置并集不一致")
        prev = 1
        extra = d["free"]["extra"]
        for name, b in (
            ("free", 100),
            ("drop20", 20),
            ("drop10", 10),
            ("drop5", 5),
            ("drop0", 0),
            ("anchor", 0),
        ):
            v = d[name]
            if v["retained"] > prev + 1e-5 or v["worst"] > b / 100 + 1e-7:
                raise ValueError(f"分数或最低覆盖率核验失败 {name}")
            if name != "anchor" and v["extra"] > extra:
                raise ValueError("收紧覆盖要求后新增的并集外位置数上升")
            extra = v["extra"]
            prev = v["retained"]
        r["results"]["RR"] = base["RR"]
        r["results"]["support"] = base["support"]
    out = {"questions": len(rows), "clusters": len(set(groups)), "means": {}}
    for field in (
        "store_kv_bytes",
        "index_bytes",
        "store_seconds",
        "score_seconds",
        "path_seconds",
        "anchor_seconds",
        "old_union",
    ):
        out[field] = float(np.mean([r[field] for r in rows]))
    for name in rows[0]["results"]:
        fields = ["f1", "em", "done", "kv_bytes"]
        if name not in ("RR", "support"):
            fields += ["loss", "worst", "extra", "retained", "changed"]
        out["means"][name] = {k: float(values(rows, name, k).mean()) for k in fields}
    for label, a, b in (
        ("anchor", "drop0", "anchor"),
        ("static", "drop0", "RR"),
        ("free", "drop0", "free"),
        ("relax", "drop10", "free"),
        ("free_five", "drop5", "free"),
        ("free_twenty", "drop20", "free"),
        ("novel", "drop0", "support"),
    ):
        x, y = values(rows, a, "f1"), values(rows, b, "f1")
        d = compare(x, y, groups)
        if label in ("anchor", "static", "free", "relax"):
            d["p"] = sign_test(x - y, groups)
            add_diagnostics(d, rows, a, b, x, y, groups)
        out[label] = d
    noninferiority_bounds(rows, groups, ((out["free"], "drop0"), (out["relax"], "drop10")), 8)
    return out


def spare_effects(path):
    rows = completed(path)
    plan = json.loads((path / "plan.json").read_text())
    anchor = completed(path.parents[1] / ("candidate-" + plan["split"]) / path.name)
    pair(rows, anchor)
    groups = clusters(rows)
    for row, ref in zip(rows, anchor, strict=True):
        r = row["results"]
        cmp = ref["results"]
        for key, original in (("RR", "RR"), ("free", "solo")):
            if key == "free" and row["changed_store"]:
                continue
            if any(
                r[key][f] != cmp[original][f] for f in ("prediction", "slots", "done", "em", "f1")
            ):
                raise ValueError("独立预存未复现原读取")
        if row["store_kv_bytes"] != ref["candidate_bytes"]["solo_kv"] or any(
            v["kv_bytes"] != cmp["RR"]["kv_bytes"] for v in r.values()
        ):
            raise ValueError("实存 KV 预算不一致")
        if (
            not max(r[k]["changed"] for k in ("fixed", "raw"))
            <= r["far"]["changed"]
            <= row["reachable"]
            <= row["alternative"]
            <= 1
        ):
            raise ValueError("改动量与投影可达性矛盾")
        if (
            any(r[k]["moved"] for k in ("RR", "fixed", "raw", "far"))
            or r["RR"]["unique"] != r["support"]["unique"]
        ):
            raise ValueError("分配改变了指定的副本或位置集合")
        for left, right in (
            ("RR", "fixed"),
            ("fixed", "support"),
            ("support", "free"),
            ("raw", "fixed"),
            ("far", "fixed"),
        ):
            if r[left]["question_fraction"] > r[right]["question_fraction"] + 1e-5:
                raise ValueError("扩大分配集合后目标值下降")
    out = {
        "questions": len(rows),
        "clusters": len(set(groups)),
        "changed_store": sum(r["changed_store"] for r in rows),
        "means": {},
    }
    for key in (
        "alternative",
        "reachable",
        "native_union",
        "store_kv_bytes",
        "positions_bytes",
        "membership_bytes",
        "store_seconds",
        "score_seconds",
        "assign_seconds",
    ):
        out[key] = float(np.mean([row[key] for row in rows]))
    for name in rows[0]["results"]:
        out["means"][name] = {
            key: float(values(rows, name, key).mean())
            for key in (
                "f1",
                "em",
                "done",
                "attention",
                "question_fraction",
                "changed",
                "moved",
                "unique",
                "kv_bytes",
            )
        }
    parts = []
    for key, a, b in (
        ("assignment", "fixed", "RR"),
        ("counts", "support", "fixed"),
        ("positions", "free", "support"),
        ("total", "free", "RR"),
        ("residual", "free", "fixed"),
        ("raw", "fixed", "raw"),
        ("far", "fixed", "far"),
    ):
        x = values(rows, a, "f1")
        y = values(rows, b, "f1")
        d = compare(x, y, groups)
        if key in ("assignment", "counts", "positions"):
            parts.append(x - y)
            d["p"] = sign_test(x - y, groups)
            add_diagnostics(d, rows, a, b, x, y, groups)
        out[key] = d
    if (
        np.max(
            np.abs(np.sum(parts, axis=0) - (values(rows, "free", "f1") - values(rows, "RR", "f1")))
        )
        > 1e-12
    ):
        raise ValueError("独立预存分解的总差不符")
    for key, a, b in (
        ("paired", "fixed", "paired"),
        ("union", "support", "free_union"),
        ("joint", "free", "free"),
    ):
        out[key] = compare(values(rows, a, "f1"), values(anchor, b, "f1"), groups)
    return out


def visibility_effects(path):
    rows = completed(path)
    plan = json.loads((path / "plan.json").read_text())
    reference = completed(path.parents[1] / ("candidate-" + plan["split"]) / path.name)
    original = completed(path.parents[1] / ("budgets-" + plan["split"]) / path.name)
    pair(rows, reference)
    pair(rows, original)
    groups = clusters(rows)
    for row, small, full in zip(rows, reference, original, strict=True):
        rec = row["results"]
        other = small["results"]
        orig = full["results"]
        for key, anchor in (
            ("RR", other["RR"]),
            ("S", other["paired"]),
            ("QQ", orig["question_256_head"]),
            ("A", orig["replay_256_cross"]),
        ):
            if any(rec[key][f] != anchor[f] for f in ("prediction", "slots", "done", "f1", "em")):
                raise ValueError("路径未复现锚点")
        if row["attention_l1"][0] or any(
            v["kv_bytes"] != other["RR"]["kv_bytes"] for v in rec.values()
        ):
            raise ValueError("首层对照或解码预算异常")
        for key in ("S", "H", "N", "F"):
            if (
                rec[key]["moved"]
                or rec[key]["question_fraction"] > rec["F"]["question_fraction"] + 1e-5
            ):
                raise ValueError("配对副本或受限最优值不符")
        if rec["F"]["question_fraction"] > rec["A"]["question_fraction"] + 1e-5:
            raise ValueError("完整头分配劣于配对")
    out = {"questions": len(rows), "clusters": len(set(groups)), "means": {}}
    out["attention_l1"] = np.mean([row["attention_l1"] for row in rows], axis=0).tolist()
    for name in rows[0]["results"]:
        out["means"][name] = {
            key: float(values(rows, name, key).mean())
            for key in (
                "f1",
                "em",
                "done",
                "kv_bytes",
                "question_fraction",
                "changed",
                "moved",
                "step_changed",
            )
        }
    parts = []
    for name, a, b in (
        ("state", "H", "S"),
        ("norm", "N", "H"),
        ("pool", "F", "N"),
        ("scope", "A", "F"),
        ("visible", "F", "S"),
        ("total", "A", "S"),
        ("small", "S", "RR"),
        ("pair", "F", "RR"),
    ):
        x, y = values(rows, a, "f1"), values(rows, b, "f1")
        d = compare(x, y, groups)
        if name in ("state", "norm", "pool", "scope"):
            parts.append(x - y)
            d["p"] = sign_test(x - y, groups)
            add_diagnostics(d, rows, a, b, x, y, groups)
        out[name] = d
    if (
        np.max(np.abs(np.sum(parts, axis=0) - (values(rows, "A", "f1") - values(rows, "S", "f1"))))
        > 1e-12
    ):
        raise ValueError("分解不能逐题加回总差")
    for name in ("free", "solo"):
        out[name] = compare(values(rows, name, "f1"), values(reference, name, "f1"), groups)
    out["interaction"] = compare(
        values(rows, "free", "f1") - values(rows, "solo", "f1"),
        values(reference, "free", "f1") - values(reference, "solo", "f1"),
        groups,
    )
    return out


def partition_effects(path):
    rows = completed(path)
    plan = json.loads((path / "plan.json").read_text())
    base = path.parents[1]
    factors = completed(base / ("factors-" + plan["split"]) / path.name)
    budgets = completed(base / ("budgets-" + plan["split"]) / path.name)
    pair(rows, factors)
    pair(rows, budgets)
    groups = clusters(rows)
    out = {"questions": len(rows), "clusters": len(set(groups))}
    ratios = []
    for r, ref in zip(rows, factors, strict=True):
        if any(r[k] != ref[k] for k in ("donor_id", "donor_length", "query_tokens")):
            raise ValueError("供题不同")
        n, h, s = r["document"], r["heads"], r["header"]
        if r["length"] != n + s or r["effective_bytes"] > r["allocated_bytes"]:
            raise ValueError("原文长度或物理字节记录异常")
        ratios.append((s + n / h) / (s + n))
        for name, d in r["results"].items():
            if d["slots"] != s + n / h or not 0 < d["fraction"] <= 1:
                raise ValueError("行长度或每层覆盖不符")
            if not name.startswith("free_"):
                if any(
                    d[k] != 1 for k in ("fraction", "support_layer", "support_union", "all_support")
                ):
                    raise ValueError("全文存在空缺")
                for native, score in (("R", "replay"), ("D", "donor"), ("Q", "question")):
                    best = r["results"][native][score]
                    if (
                        d[score] > best + 1e-5
                        or best > r["results"]["free_" + native][score] + 1e-5
                    ):
                        raise ValueError("评分顺序违反约束")
    out["header"] = rows[0]["header"]
    out["heads"] = rows[0]["heads"]
    out["bodies"] = float(np.mean([r["document"] for r in rows]))
    out["unequal"] = sum(r["document"] % r["heads"] != 0 for r in rows)
    out["prefix_ratio"] = float(np.mean(ratios))
    for field in ("effective_bytes", "allocated_bytes"):
        out[field] = float(np.mean([r[field] for r in rows]))
    out["cells"] = {
        k: {
            f: float(values(rows, k, f).mean())
            for f in (
                "f1",
                "em",
                "done",
                "attention",
                "replay",
                "donor",
                "question",
                "fraction",
                "support_layer",
                "support_union",
                "all_support",
                "changed",
            )
        }
        for k in rows[0]["results"]
    }
    out["full"] = float(values(budgets, "full", "f1").mean())
    for label, left, right in (
        ("donor", "Q", "D"),
        ("replay", "Q", "R"),
        ("free_Q", "free_Q", "Q"),
        ("free_R", "free_R", "R"),
        ("free_D", "free_D", "D"),
        ("block", "Q", "block"),
        ("stripe", "Q", "stripe"),
        ("random", "Q", "random"),
        ("natural", "free_Q", "free_D"),
        ("relative", "R", "D"),
    ):
        x, y = values(rows, left, "f1"), values(rows, right, "f1")
        d = compare(x, y, groups)
        if label in ("donor", "replay", "free_Q", "free_R"):
            add_diagnostics(d, rows, left, right, x, y, groups)
            d["p"] = sign_test(x - y, groups)
        out[label] = d
    return out


def candidate_effects(path):
    rows = completed(path)
    plan = json.loads((path / "plan.json").read_text())
    anchor = completed(path.parents[1] / ("budgets-" + plan["split"]) / path.name)
    pair(rows, anchor)
    groups = clusters(rows)
    for row, orig in zip(rows, anchor, strict=True):
        rec = row["results"]
        ref = orig["results"]
        memory = row["candidate_bytes"]
        if (
            memory["solo_kv"] != memory["joint_kv"]
            or memory["solo_index"] != 2 * memory["joint_index"]
            or memory["joint_index"] != 4 * memory["joint_mask"]
        ):
            raise ValueError("候选存储字节与约定不一致")
        native = rec["RR"]
        for name, r in rec.items():
            large = name.endswith("_all")
            width = row["starts"][0] + (512 if large else 256)
            if (
                r["slots"] != width
                or r["kv_bytes"] * rec["joint_all"]["slots"] != width * memory["joint_kv"]
            ):
                raise ValueError("实际解码预算不符")
            if name in ("RR", "raw", "paired") and (r["moved"] or r["unique"] != native["unique"]):
                raise ValueError("原配的副本发生变化")
        if (
            rec["cover"]["unique"] != 512
            or native["changed"]
            or rec["paired"]["question_fraction"] < native["question_fraction"] - 1e-5
            or rec["free"]["question_fraction"] < rec["paired"]["question_fraction"] - 1e-5
        ):
            raise ValueError("候选分配目标异常")
        for a, b in (("RR", "replay_256_head"), ("solo_all", "replay_512_head")):
            if a == "solo_all" and plan["split"] == "train":
                continue
            if any(rec[a][f] != ref[b][f] for f in ("prediction", "done", "f1", "em", "slots")):
                raise ValueError(f"候选未复现复述预测 {row['id']}")
    out = {"questions": len(rows), "clusters": len(set(groups)), "means": {}}
    for field in ("selection_seconds", "candidate_bytes"):
        out[field] = {
            key: float(np.mean([row[field][key] for row in rows])) for key in rows[0][field]
        }
    for name in rows[0]["results"]:
        out["means"][name] = {
            key: float(values(rows, name, key).mean())
            for key in (
                "f1",
                "em",
                "done",
                "kv_bytes",
                "attention",
                "question_fraction",
                "changed",
                "unique",
                "moved",
                "gather_seconds",
                "answer_seconds",
            )
        }
    for key, a, b in (
        ("fixed", "paired", "RR"),
        ("pool", "free", "solo"),
        ("constraint", "paired", "free_union"),
        ("raw", "raw", "RR"),
        ("smooth", "paired", "raw"),
        ("cover", "free", "cover"),
        ("fill", "free", "free_union"),
        ("matched", "paired", "solo"),
        ("solo", "solo", "RR"),
        ("gain", "free", "RR"),
        ("store", "joint_all", "solo_all"),
        ("cost", "free", "joint_all"),
        ("pair_read", "paired", "joint_all"),
        ("solo_read", "solo", "solo_all"),
    ):
        x, y = values(rows, a, "f1"), values(rows, b, "f1")
        d = compare(x, y, groups)
        if key in ("fixed", "pool", "constraint"):
            d["p"] = sign_test(x - y, groups)
            add_diagnostics(d, rows, a, b, x, y, groups)
        out[key] = d
    for key, name in (("RQ", "replay_256_cross"), ("QQ", "question_256_head"), ("full", "full")):
        out["means"][key] = {
            met: float(values(anchor, name, met).mean()) for met in ("f1", "em", "done")
        }
        out[key] = compare(values(rows, "paired", "f1"), values(anchor, name, "f1"), groups)
    return out


def template_effects(path):
    rows = completed(path)
    plan = json.loads((path / "plan.json").read_text())
    anchor = completed(path.parents[1] / ("budgets-" + plan["split"]) / path.name)
    pair(rows, anchor)
    groups = clusters(rows)
    sizes = set()
    lengths = set()
    for row, orig in zip(rows, anchor, strict=True):
        rec = row["results"]
        lengths.add(row["probe_length"])
        same = orig["results"]["replay_256_head"]
        if any(rec["RR"][k] != same[k] for k in ("prediction", "slots", "done", "f1", "em")):
            raise ValueError(f"复述原配未复现 {row['id']}")
        for name, r in rec.items():
            sizes.add(r["kv_bytes"])
            if (
                r["slots"] != same["slots"]
                or r["replay"] > rec["RR"]["replay"] + 1e-5
                or r["template"] > rec["TT"]["template"] + 1e-5
            ):
                raise ValueError("原配目标或配额异常")
            if name not in ("TT", "mix") and r["template"] > rec["RT"]["template"] + 1e-5:
                raise ValueError("重分配超过给定副本下的目标最优值")
    if len(sizes) != 1 or len(lengths) != 1:
        raise ValueError("作答缓存开销或模板长度随问题变化")
    out = {
        "questions": len(rows),
        "clusters": len(set(groups)),
        "probe_length": lengths.pop(),
        "kv_bytes": sizes.pop(),
        "means": {},
    }
    out["seconds"] = {
        k: sum(r["selection_seconds"][k] for r in rows) for k in rows[0]["selection_seconds"]
    }
    for name in rows[0]["results"]:
        out["means"][name] = {
            k: float(values(rows, name, k).mean())
            for k in ("f1", "em", "done", "replay", "template", "changed")
        }
    a = values(rows, "RT", "f1")
    for name in ("RR", "TT", "mix", "raw", "smooth", "rank", "minimax"):
        b = values(rows, name, "f1")
        d = compare(a, b, groups)
        add_diagnostics(d, rows, "RT", name, a, b, groups)
        if name in ("RR", "TT", "mix"):
            d["p"] = sign_test(a - b, groups)
        out[name] = d
    for title, key in (("RQ", "replay_256_cross"), ("QQ", "question_256_head"), ("full", "full")):
        out[title] = compare(a, values(anchor, key, "f1"), groups)
        out["means"][title] = {
            k: float(values(anchor, key, k).mean()) for k in ("f1", "em", "done")
        }
    return out


def minimax_effects(path):
    rows = completed(path)
    plan = json.loads((path / "plan.json").read_text())
    stage = plan["split"]
    root = path.parents[1]
    native = completed(root / ("factors-" + stage) / path.name)
    pair(rows, native)
    if stage == "dev":
        anchor = completed(root / "factors-rank" / path.name)
        pair(rows, anchor)
        for current, old in zip(rows, anchor, strict=True):
            for side in ("DDQ", "QQD"):
                a = current["results"]["rank_" + side]
                b = old["results"][side]
                if current["donor_id"] != old["donor_id"] or any(
                    a[k] != b[k] for k in ("prediction", "done", "attention", "slots")
                ):
                    raise ValueError("排名分配没有复现")
                original = old["margins"][side[:2]]["regret"]
                if any(
                    q[2] != r[1] or q[0] != r[0]
                    for q, r in zip(original, current[side]["regret"], strict=True)
                ):
                    raise ValueError("原始亏空与按排名的记录不一致")
    if any(a["donor_id"] != b["donor_id"] for a, b in zip(rows, native, strict=True)):
        raise ValueError("供体变化")
    groups = clusters(rows)
    info = {"questions": len(rows), "clusters": len(set(groups)), "means": {}}
    for side in ("DDQ", "QQD"):
        layers = np.array([row[side]["regret"] for row in rows])
        k, before, after = np.moveaxis(layers, 2, 0)
        if (after < 0).any() or (after > before).any() or (before > k).any():
            raise ValueError("最小亏空超出排名解给出的可行上界")
        vals = [x.mean(1) for x in (k, before, after, before - after, after < before, after > 0)]
        vals.append(np.array([r[side]["changed"] for r in rows]))
        keys = ("quota", "before", "after", "decrease", "improved", "conflict", "swaps")
        info[side] = dict(zip(keys, bootstrap(np.column_stack(vals), groups), strict=True))
        info[side]["solver_seconds"] = sum(r[side]["solver_seconds"] for r in rows)
        for policy in ("rank_", "minimax_"):
            name = policy + side
            info["means"][name] = {
                k: float(values(rows, name, k).mean())
                for k in ("f1", "em", "done", "attention", "score")
            }
    for code in ("DDD", "DDQ", "QQD", "QQQ"):
        info["means"][code] = {
            k: float(values(native, code, k).mean()) for k in ("f1", "em", "done", "attention")
        }
    x = values(rows, "minimax_DDQ", "f1")
    y = values(rows, "minimax_QQD", "f1")
    for key, a, b in (
        ("rank", x, values(rows, "rank_DDQ", "f1")),
        ("pooled", x, values(native, "DDQ", "f1")),
        ("donor", x, values(native, "DDD", "f1")),
        ("question", values(native, "QQQ", "f1"), y),
        ("rank_reverse", y, values(rows, "rank_QQD", "f1")),
        (
            "assignment",
            (x + values(native, "QQQ", "f1")) / 2,
            (y + values(native, "DDD", "f1")) / 2,
        ),
    ):
        info[key] = compare(a, b, groups)
        if key in ("rank", "pooled"):
            info[key]["p"] = sign_test(a - b, groups)
    return info


def answer_turnover(rows, z, groups):
    """把首个词元变化、最终文字差异和分数改变分别计数。F1 增益与损失均按全体题平均。"""
    base = z["native"]
    result = {}
    series = {}
    finished = base["done"].astype(bool)
    active = np.array([r["results"]["bounded"]["swap"] is not None for r in rows])
    for name in ("bounded", "heavy"):
        s = z[name]
        delta = s["f1"] - base["f1"]
        gain = delta > 1e-12
        loss = delta < -1e-12
        flip = s["flip"].astype(bool)
        changed = s["changed"].astype(bool)
        different = np.array(
            [
                normalize_answer(r["results"][name]["prediction"])
                != normalize_answer(r["results"]["native"]["prediction"])
                for r in rows
            ]
        )
        if np.any((gain | loss) & ~different):
            raise ValueError("规范化后的答案相同但 F1 改变")
        sub = {
            "identical": ~changed,
            "format": changed & ~different,
            "equal_score": different & ~(gain | loss),
            "improved": gain,
            "worse": loss,
        }
        parts = {k: int((flip & v).sum()) for k, v in sub.items()}
        if sum(parts.values()) != int(flip.sum()):
            raise ValueError("首个词元变化未完整分类")
        series[name] = dict(
            absolute=np.abs(delta),
            increase=delta.clip(min=0),
            decrease=(-delta).clip(min=0),
            first_and_score=(flip & (gain | loss)).astype(float),
            later=(~flip & (gain | loss)).astype(float),
            score=(gain | loss).astype(float),
        )
        result[name] = dict(
            first=int(flip.sum()),
            parts=parts,
            both_zero=int((flip & sub["equal_score"] & (base["f1"] == 0)).sum()),
            later=int((~flip & (gain | loss)).sum()),
            em_gains=int((s["em"] > base["em"]).sum()),
            em_losses=int((s["em"] < base["em"]).sum()),
            gains=int(gain.sum()),
            losses=int(loss.sum()),
            means={k: float(v.mean()) for k, v in series[name].items()},
        )
        finished &= s["done"].astype(bool)
    common = finished & active
    result["both_ended"] = int(common.sum())
    for k in series["bounded"]:
        left, right = series["bounded"][k], series["heavy"][k]
        result[k] = compare(left, right, groups)
        if common.any():
            result[k]["finished"] = compare(left[common], right[common], np.asarray(groups)[common])
    if (
        abs(
            result["increase"]["mean"]
            - result["decrease"]["mean"]
            - float(np.mean(z["bounded"]["f1"] - z["heavy"]["f1"]))
        )
        > 1e-12
    ):
        raise ValueError("单题损益没有还原平均差")
    return result


def margin_effects(path):
    rows = completed(path)
    plan = json.loads((path / "plan.json").read_text())
    reference, key = {
        "train": ("budgets-train", "question_64_head"),
        "dev": ("alignment-dev64", "head"),
        "test": ("longbench-" + str(plan.get("subset")) + "256", "head"),
    }[plan["split"]]
    anchor = completed(path.parents[1] / reference / path.name)
    pair(rows, anchor)
    groups = clusters(rows)
    sizes = []
    ratios = []
    for row, base in zip(rows, anchor, strict=True):
        rec = row["results"]
        n = rec["native"]
        if (
            n["flip"]
            or n["gap"] < 0
            or any(n[k] != base["results"][key][k] for k in ("prediction", "done", "slots"))
        ):
            raise ValueError("首词或原配条件与预期不符")
        for result in rec.values():
            move = result["swap"]
            if result["slots"] != n["slots"] or (result["gap"] < 0 and not result["flip"]):
                raise ValueError("缓存长度或间距错误")
            if move is None:
                if result != n:
                    raise ValueError("未交换的条件应保持原配")
                continue
            _, a, b, i, j = move["move"]
            if a >= b or i == j or min(i, j) < row["starts"][0] or max(i, j) >= row["length"]:
                raise ValueError("交换的头对或位置非法")
        low, heavy, rnd, free, largest = (
            rec[k]["swap"] for k in ("bounded", "heavy", "random", "margin", "mass")
        )
        if (free is None) != (largest is None):
            raise ValueError("两个无约束策略的可行性不同")
        if low is None:
            if heavy is not None or rnd is not None:
                raise ValueError("同头对的条件必须同时激活")
            continue
        if (
            low["candidates"] < 1
            or low["move"][:3] != heavy["move"][:3]
            or low["move"][:3] != rnd["move"][:3]
        ):
            raise ValueError("交换不在同层同头对")
        low_loss, heavy_loss, random_loss = (np.asarray(m["loss"]) for m in (low, heavy, rnd))
        if not (
            heavy_loss.min() >= np.float32(1e-6)
            and (low_loss <= heavy_loss / 2).all()
            and (random_loss <= heavy_loss / 2).all()
            and np.min(largest["loss"]) >= heavy_loss.min()
            and free["predicted"] <= low["predicted"] <= rnd["predicted"]
        ):
            raise ValueError("未满足分量约束或排序要求")
        sizes.append(low["candidates"])
        ratios.append(float((low_loss / heavy_loss).max()))
    out = dict(questions=len(rows), clusters=len(set(groups)), active=len(sizes), means={})
    if sizes:
        out["median_options"] = float(np.median(sizes))
        out["largest_ratio"] = max(ratios)
    z = {}
    for k in rows[0]["results"]:
        d = {f: values(rows, k, f) for f in ("f1", "em", "done", "flip", "gap")}
        d["changed"] = np.array(
            [r["results"][k]["prediction"] != r["results"]["native"]["prediction"] for r in rows],
            dtype=float,
        )
        d["score"] = (abs(d["f1"] - values(rows, "native", "f1")) > 1e-12).astype(float)
        z[k] = d
        record = {f: float(arr.mean()) for f, arr in d.items()}
        active = [r["results"][k]["swap"] for r in rows if r["results"][k]["swap"] is not None]
        record["active"] = len(active)
        if active:
            loss = np.asarray([r["loss"] for r in active])
            record.update(
                predicted=float(np.mean([r["predicted"] for r in active])),
                raw_drop=float(loss[:, :, 0].mean()),
                pooled_drop=float(loss[:, :, 1].mean()),
                common_drop=float(loss[:, :, 2:].mean()),
                min_drop=float(loss.min((1, 2)).mean()),
                positive_all=int((loss.min((1, 2)) > 0).sum()),
            )
        out["means"][k] = record
    for label, a, b, field in (
        ("f1", "heavy", "bounded", "f1"),
        ("flip", "bounded", "heavy", "flip"),
        ("change", "bounded", "heavy", "changed"),
        ("score", "bounded", "heavy", "score"),
        ("random", "random", "bounded", "f1"),
        ("random_flip", "bounded", "random", "flip"),
        ("global", "mass", "margin", "f1"),
        ("global_flip", "margin", "mass", "flip"),
        ("bounded", "native", "bounded", "f1"),
        ("heavy", "native", "heavy", "f1"),
    ):
        x, y = z[a][field], z[b][field]
        effect = compare(x, y, groups)
        if field == "f1":
            add_diagnostics(effect, rows, a, b, x, y, groups)
        if label in ("f1", "flip"):
            effect["p"] = sign_test(x - y, groups)
        out[label] = effect
    out["turnover"] = answer_turnover(rows, z, groups)
    return out


def first_token_effects(path):
    rows = completed(path)
    base = completed(path.parents[1] / "alignment-dev64" / path.name)
    switches = completed(path.parents[1] / "edits-dev" / path.name)
    pair(rows, base)
    pair(rows, switches)
    groups = clusters(rows)
    codes = [a + b for a in "FNR" for b in "FNR"]
    for row, source, edit in zip(rows, base, switches, strict=True):
        outputs = row["results"]
        for name, key in (("FF", "full"), ("NN", "head"), ("RR", "head_swap"), ("FN", "first")):
            other = (edit if name == "FN" else source)["results"][key]
            if any(outputs[name][k] != other[k] for k in ("prediction", "done", "slots")):
                raise ValueError(f"已知条件未复现 {row['id']} {name}")
        for a, b in codes:
            if row["first"][a] == row["first"][b] and outputs[a + b] != outputs[b + b]:
                raise ValueError("首词 ID 相同、后续读者相同却得到不同结果")
    scores, em, done = [
        np.column_stack([values(rows, x, k) for x in codes]) for k in ("f1", "em", "done")
    ]
    out = {"questions": len(rows), "clusters": len(set(groups))}
    out["means"] = {
        x: {
            "f1": float(scores[:, i].mean()),
            "em": float(em[:, i].mean()),
            "done": float(done[:, i].mean()),
        }
        for i, x in enumerate(codes)
    }
    eye = dict(zip(codes, np.eye(len(codes)), strict=True))
    terms = {}
    for a in "FNR":
        terms[a + "_fixed"] = eye[a + "N"] - eye[a + "R"]
    for a, b in ("RN", "NF", "RF"):
        equal = np.array([r["first"][a] == r["first"][b] for r in rows])
        delta = values(rows, b + b, "f1") - values(rows, a + a, "f1")
        out[a + b + "_agreement"] = dict(
            n=int(equal.sum()),
            same=bootstrap(equal * delta, groups)[0],
            different=bootstrap((~equal) * delta, groups)[0],
        )
        terms[a + b + "_first"] = (eye[b + a] - eye[a + a] + eye[b + b] - eye[a + b]) / 2
        terms[a + b + "_reader"] = (eye[a + b] - eye[a + a] + eye[b + b] - eye[b + a]) / 2
        terms[a + b + "_total"] = eye[b + b] - eye[a + a]
        terms[a + b + "_interaction"] = eye[b + b] - eye[a + b] - eye[b + a] + eye[a + a]
    weight = np.column_stack(list(terms.values()))
    delta, lower, upper = bounded_contrasts(scores, done, weight)
    for a, b in ("RN", "NF", "RF"):
        if not np.array_equal(
            terms[a + b + "_first"] + terms[a + b + "_reader"], terms[a + b + "_total"]
        ):
            raise ValueError("首词贡献与读者贡献之和不符")
    info = bootstrap(np.column_stack((delta, em @ weight, lower, upper)), groups)
    n = len(terms)
    for j, k in enumerate(terms):
        out[k] = info[j] | dict(em=info[n + j], worst=info[2 * n + j], best=info[3 * n + j])
        if k in ("N_fixed", "F_fixed"):
            out[k]["p"] = sign_test(delta[:, j], groups)
    return out


def phase_effects(path):
    rows = completed(path)
    groups = clusters(rows)
    plan = json.loads((path / "plan.json").read_text())
    out = {"questions": len(rows), "clusters": len(set(groups))}
    if plan["split"] == "dev":
        original = completed(path.parents[1] / "alignment-dev64" / path.name)
        pair(rows, original)
        out["matched"] = {
            early: sum(
                x["results"][early]["prediction"] == y["results"][late]["prediction"]
                for x, y in zip(rows, original, strict=True)
            )
            for early, late in [("NNN", "head"), ("RRR", "head_swap"), ("FFF", "full")]
        }
    out["answers"] = {
        name: {
            field: float(values(rows, name, field).mean())
            for field in ("f1", "em", "done", "slots")
        }
        for name in rows[0]["results"]
    }
    for metric in ("f1", "em"):
        scores = {name: values(rows, name, metric) for name in out["answers"]}
        by_stage = np.zeros((len(rows), 3))
        for order in permutations(range(3)):
            key = list("RRR")
            before = scores["RRR"]
            for j in order:
                key[j] = "N"
                after = scores["".join(key)]
                by_stage[:, j] += (after - before) / 6
                before = after
        total = scores["NNN"] - scores["RRR"]
        if not np.allclose(by_stage.sum(1), total, atol=1e-12, rtol=0):
            raise ValueError("阶段贡献没有加和到总差")
        early = by_stage[:, 0] + by_stage[:, 1]
        data = np.column_stack(
            [
                by_stage,
                total,
                early,
                early - by_stage[:, 2],
                total - scores["NRR"] - scores["RNR"] - scores["RRN"] + 3 * scores["RRR"],
                scores["NNN"]
                - scores["NNR"]
                - scores["NRN"]
                - scores["RNN"]
                + scores["NRR"]
                + scores["RNR"]
                + scores["RRN"]
                - scores["RRR"],
            ]
        )
        out[metric] = dict(
            zip(
                (
                    "question",
                    "instruction",
                    "answer",
                    "total",
                    "early",
                    "early_minus_answer",
                    "nonadditive",
                    "three_way",
                ),
                bootstrap(data, groups),
                strict=True,
            )
        )
        if metric == "f1":
            out["early_minus_answer"] = out[metric]["early_minus_answer"]
            out["early_minus_answer"]["p"] = sign_test(early - by_stage[:, 2], groups)
    for x, y in [
        ("NNN", "RRR"),
        ("NNN", "NNR"),
        ("RRN", "RRR"),
        ("FFN", "FFR"),
        ("FFF", "FFZ"),
        ("FFZ", "ZZZ"),
        ("FFZ_instruction", "FFZ_question"),
        ("FZZ", "ZFZ"),
        ("NNZ", "RRZ"),
    ]:
        effect = compare(values(rows, x, "f1"), values(rows, y, "f1"), groups)
        effect["first_change"] = float(
            (values(rows, x, "first_id") != values(rows, y, "first_id")).mean()
        )
        out[x + "-" + y] = effect
    return out


def two_factor_weights(alternative, assignment, counts):
    # 依次为替代规则原配、仅换分配、仅换副本数、实际问题原配。
    return {
        alternative: [-1, 1, 0, 0],
        "on_question": [0, 0, -1, 1],
        assignment: [-0.5, 0.5, -0.5, 0.5],
        counts: [-0.5, -0.5, 0.5, 0.5],
        "interaction": [1, -1, -1, 1],
        "total": [-1, 0, 0, 1],
    }


def bounded_contrasts(scores, done, weight):
    # 最不利与最有利延长按每项对比中每个条件的系数符号分别确定。
    current = scores @ weight
    fixed = (done * scores) @ weight
    low = fixed + (1 - done) @ np.minimum(weight, 0)
    high = fixed + (1 - done) @ np.maximum(weight, 0)
    return current, low, high


def crossed_effects(rows, groups, k):
    # 第一位决定每个位置分给几个头，第二位决定目标分数。Q 为实际问题，R 为复述。
    keys = {
        "RR": f"replay_{k}_head",
        "RQ": f"replay_{k}_cross",
        "QR": f"question_{k}_cross",
        "QQ": f"question_{k}_head",
    }
    scores = np.stack([values(rows, name, "f1") for name in keys.values()], 1)
    em = np.stack([values(rows, name, "em") for name in keys.values()], 1)
    done = np.stack([values(rows, name, "done") for name in keys.values()], 1)
    coefficients = two_factor_weights("on_replay", "allocation", "multiplicity")
    weight = np.asarray(list(coefficients.values())).T
    delta, low, high = bounded_contrasts(scores, done, weight)
    if not np.allclose(delta[:, 2] + delta[:, 3], delta[:, 5], atol=1e-12, rtol=0):
        raise ValueError("副本和分配的贡献无法还原原生差")
    measures = np.column_stack((delta, em @ weight, low, high))
    stats = bootstrap(measures, groups)
    n = len(coefficients)
    out = {}
    for i, name in enumerate(coefficients):
        out[name] = stats[i] | {
            "em": stats[n + i],
            "worst": stats[2 * n + i],
            "best": stats[3 * n + i],
        }
        if k == 64 and name in ("on_replay", "allocation"):
            out[name]["p"] = sign_test(delta[:, i], groups)
    for name, key in keys.items():
        out[name] = {
            field: float(values(rows, key, field).mean())
            for field in ("f1", "em", "done", "question_fraction", "replay_fraction", "attention")
        }
        if name[0] != name[1]:
            out[name]["changed"] = float(values(rows, key, "changed").mean())
    for a, b in (("RQ", "RR"), ("QQ", "QR")):
        for field, left, right in (("question_fraction", a, b), ("replay_fraction", b, a)):
            if (values(rows, keys[left], field) + 1e-5 < values(rows, keys[right], field)).any():
                raise ValueError(f"交叉分配分数方向不一致 {field}, {a}, {b}")
    return out


def dominance_effects(path):
    rows = completed(path)
    plan = json.loads((path / "plan.json").read_text())
    stage, policy = (
        ("alignment-dev64", "head")
        if plan["split"] == "dev"
        else ("budgets-train", "question_64_head")
    )
    original = completed(path.parents[1] / stage / path.name)
    pair(rows, original)
    groups = np.asarray(clusters(rows))
    for row, ref in zip(rows, original, strict=True):
        r = row["results"]
        if any(
            r["native"][k] != ref["results"][policy][k] for k in ("prediction", "slots", "done")
        ):
            raise ValueError(f"原配与之前的读出不一致 {row['id']}")
        best, rnd = (r[key]["swap"] for key in ("heads", "random"))
        if (best is None) != (rnd is None):
            raise ValueError("随机对照触发错误")
        if best and (
            best["move"][:3] != rnd["move"][:3]
            or best["candidates"] != rnd["candidates"]
            or best["predicted"] > rnd["predicted"] + 1e-6
        ):
            raise ValueError("随机对照的头对、候选集或估计值有误")
        previous = -np.inf
        for key in ("joint", "heads", "rows", "random"):
            change = r[key]["swap"]
            if change is None:
                if r[key] != r["native"]:
                    raise ValueError("未交换时必须保留原配")
                previous = 0.0
                continue
            if key != "random":
                if not previous <= change["predicted"] < 0:
                    raise ValueError("收紧约束后预测的改善变大")
                previous = change["predicted"]
            if min(change[k] for k in ("raw_drop", "pooled_drop", "common_drop")) < 1e-6:
                raise ValueError("逐 KV 头的概率约束不成立")
            if key != "joint" and change["group_drop"] < 1e-7:
                raise ValueError("分组中的查询头约束不成立")
            if key == "rows" and change["logit_drop"] < 1e-4:
                raise ValueError("逐行约束不成立")
    out = {"questions": len(rows), "clusters": len(set(groups)), "means": {}}
    for name in rows[0]["results"]:
        out["means"][name] = {
            k: float(values(rows, name, k).mean()) for k in ("f1", "em", "kl", "done")
        }
    for name, a, b in (
        ("joint", "joint", "native"),
        ("heads", "heads", "native"),
        ("rows", "rows", "native"),
        ("random", "random", "native"),
        ("heads_random", "heads", "random"),
    ):
        x, y = values(rows, a, "f1"), values(rows, b, "f1")
        d = compare(x, y, groups)
        add_diagnostics(d, rows, a, b, x, y, groups)
        d["kl"] = compare(values(rows, a, "kl"), values(rows, b, "kl"), groups)
        if name in ("heads", "heads_random"):
            d["p"] = sign_test(x - y, groups)
        swaps = [r["results"][a]["swap"] for r in rows]
        active = np.array([s is not None for s in swaps])
        d["swaps"] = int(active.sum())
        d["same"] = sum(
            r["results"][a]["prediction"] == r["results"][b]["prediction"] for r in rows
        )
        d["gains"] = int((x > y).sum())
        d["losses"] = int((x < y).sum())
        if active.any():
            d["conditional"] = compare(x[active], y[active], groups[active])
            d["conditional"]["em"] = compare(
                values(rows, a, "em")[active], values(rows, b, "em")[active], groups[active]
            )
            keys = [
                "raw_drop",
                "pooled_drop",
                "common_drop",
                "group_drop",
                "logit_drop",
                "predicted",
            ]
            if a in ("heads", "random"):
                keys.append("candidates")
            d["moves"] = {}
            for key in keys:
                m = np.array([s[key] for s in swaps if s is not None])
                d["moves"][key] = dict(
                    min=float(m.min()), mean=float(m.mean()), median=float(np.median(m))
                )
        out[name] = d
    return out


def edit_effects(path):
    rows = completed(path)
    plan = json.loads((path / "plan.json").read_text())
    stage, policy = (
        ("alignment-dev64", "head")
        if plan["split"] == "dev"
        else ("budgets-train", "question_64_head")
    )
    original = completed(path.parents[1] / stage / path.name)
    pair(rows, original)
    groups = clusters(rows)
    for row, prior in zip(rows, original, strict=True):
        all_results = row["results"]
        native = all_results["native"]
        if any(native[k] != prior["results"][policy][k] for k in ("prediction", "done", "slots")):
            raise ValueError(f"原配与原始读出不一致 {row['id']}")
        for key, count in (("one", 1), ("four", 4), ("sixteen", 16)):
            record = all_results[key]
            if len(record["moves"]) > count or record["changed"] != 2 * len(record["moves"]):
                raise ValueError("实际改动条目数与交换次数不符")
            if record["predicted"] > 0:
                raise ValueError("应略过预测没有下降的层")
            if count > 4:
                continue
            for tag in ("_high", "_random"):
                other = all_results[key + tag]
                if [x[:3] for x in record["moves"]] != [x[:3] for x in other["moves"]]:
                    raise ValueError("没有在相同层的相同头对比较")
                if other["predicted"] + 1e-6 < record["predicted"]:
                    raise ValueError("同头对中存在更优干预")
        best = min(("native", "one", "four", "sixteen"), key=lambda k: all_results[k]["kl"])
        if all_results["selected"] != dict(all_results[best], policy=best):
            raise ValueError("多候选的选择依据不符")
    out = {
        "questions": len(rows),
        "clusters": len(set(groups)),
        "policies": dict(Counter(r["results"]["selected"]["policy"] for r in rows)),
        "means": {},
    }
    for key in rows[0]["results"]:
        fields = ["f1", "em", "done"]
        if key != "first":
            fields += [
                "kl",
                "js",
                "attention",
                "predicted",
                "same_full",
                "same_native",
                "changed",
                "tangent",
                "curvature",
            ]
        out["means"][key] = {f: float(values(rows, key, f).mean()) for f in fields}
    contrasts = {k: (k, "native") for k in out["means"] if k != "native"}
    for name in ("one", "four"):
        contrasts[name + "_vs_high"] = name, name + "_high"
        contrasts[name + "_vs_random"] = name, name + "_random"
    contrasts["selected_vs_first"] = "selected", "first"
    for name, (a, b) in contrasts.items():
        x, y = values(rows, a, "f1"), values(rows, b, "f1")
        d = compare(x, y, groups)
        add_diagnostics(d, rows, a, b, x, y, groups)
        d["same"] = sum(
            r["results"][a]["prediction"] == r["results"][b]["prediction"] for r in rows
        )
        if name in ("one_vs_random", "selected"):
            d["p"] = sign_test(x - y, groups)
        if "first" not in (a, b):
            for k in ("kl", "js", "same_full", "attention"):
                d[k] = compare(values(rows, a, k), values(rows, b, k), groups)
        if name in ("one", "four", "sixteen"):
            t = values(rows, a, "tangent")
            active = values(rows, a, "changed") > 0
            gain = values(rows, a, "kl") < values(rows, b, "kl")
            d["finite_response"] = {
                "active": int(active.sum()),
                "wrong_direction": int((active & (t >= 0) & ~gain).sum()),
                "overshoot": int((active & (t < 0) & ~gain).sum()),
                "improved": int((active & gain).sum()),
                "residual": bootstrap(t - values(rows, a, "predicted"), groups)[0],
            }
        out[name] = d
    return out


def donor_reweighting(rows, groups, effects):
    donors = clusters([{"id": r["donor_id"]} for r in rows])
    combined = clusters(
        [{"id": r["id"] + "_D" + r["donor_id"].split("__")[1].replace("_", "_D")} for r in rows]
    )
    rng = np.random.default_rng(620311)
    target, supply = [np.unique(items, return_inverse=True)[1] for items in (groups, donors)]

    def weights(index):
        count = int(index.max()) + 1
        return rng.multinomial(count, np.full(count, 1 / count), size=100)[:, index]

    values = np.column_stack(list(effects.values()))
    samples = []
    for _ in range(100):
        w = weights(target) * weights(supply)
        samples.append(w @ values / w.sum(1, keepdims=True))
    bounds = np.quantile(np.concatenate(samples), [0.025, 0.975], axis=0).T
    out = {
        "groups": len(set(donors)),
        "largest": max(Counter(donors).values()),
        "joint_groups": len(set(combined)),
        "largest_joint": max(Counter(combined).values()),
    }
    for k, (lo, hi) in zip(effects, bounds, strict=True):
        out[k] = {"mean": float(effects[k].mean()), "lo": float(lo), "hi": float(hi)}
    return out


def decision_weights(first, second):
    cells = ["".join(name) for name in product((first, second), repeat=3)]
    eye = dict(zip(cells, np.eye(8), strict=True))
    marginal = np.zeros((3, 8))
    for order in permutations(range(3)):
        mask = [first] * 3
        old = eye[first * 3]
        for j in order:
            mask[j] = second
            new = eye["".join(mask)]
            marginal[j] += (new - old) / 6
            old = new
    effects = dict(zip(("support", "copies", "assignment"), marginal, strict=True))
    effects["total"] = eye[second * 3] - eye[first * 3]
    return eye, effects


def scoring_effects(path):
    plan = json.loads((path / "plan.json").read_text())
    removal = plan["study"] == "removal"
    rows = completed(path)
    anchor = completed(path.parents[1] / ("factors-" + plan["split"]) / path.name)
    pair(rows, anchor)
    groups = clusters(rows)
    out = {"questions": len(rows), "clusters": len(set(groups))}
    cell_names = list(rows[0]["results"])
    for row, ref in zip(rows, anchor, strict=True):
        scores = row["results"]
        if any(
            scores["PPP"][k] != ref["results"]["QQQ"][k]
            for k in ("prediction", "done", "slots", "f1", "attention", "support")
        ):
            raise ValueError(f"问题平滑端点与三因素实验不同 {row['id']}")
        for key, d in scores.items():
            if d["slots"] != scores["PPP"]["slots"] or any(
                d[k] != scores[key[0] * 3][k] for k in ("support", "support_union", "all_support")
            ):
                raise ValueError(f"改变了头配额或原文覆盖 {row['id']} {key}")
    fields = (
        "f1",
        "em",
        "done",
        "attention",
        "pooled",
        *(("removal", "error") if removal else ("forward",)),
        "support",
        "support_union",
        "all_support",
        "changed",
        "swaps",
    )
    out["cells"] = {
        name: {k: float(values(rows, name, k).mean()) for k in fields} for name in cell_names
    }
    objective = {"A": "attention", "P": "pooled", "F": "forward", "V": "removal"}
    for a, b in ("PV",) if removal else ("AP", "PF"):
        eye, weights = decision_weights(a, b)
        for left, right in ((a, b), (b, a)):
            score = objective[right]
            for prefix in (left + left, left + right):
                best = values(rows, prefix + right, score)
                if (best + 1e-5 < values(rows, prefix + left, score)).any():
                    raise ValueError(f"按列数分配后分数下降 {prefix + right}")
                weights["on_" + prefix] = eye[prefix + b] - eye[prefix + a]
            if (
                values(rows, left + right + right, score) + 1e-5
                < values(rows, left + left + right, score)
            ).any():
                raise ValueError("放开列配额后最优值下降")
        weights["before"] = eye[b + b + a] - eye[a * 3]
        weights["after"] = eye[b + b + a] - eye[b * 3]
        f1, done, em = [
            np.column_stack([values(rows, name, key) for name in eye])
            for key in ("f1", "done", "em")
        ]
        coeff = np.array(list(weights.values())).T
        delta, low, high = bounded_contrasts(f1, done, coeff)
        if not np.allclose(delta[:, :3].sum(1), delta[:, 3], rtol=0, atol=1e-12):
            raise ValueError("平滑的三项变化与总效应不符")
        stats = bootstrap(np.column_stack((delta, low, high, em @ coeff)), groups)
        n = len(weights)
        for i, key in enumerate(weights):
            measure = stats[i] | dict(
                worst=stats[n + i], best=stats[2 * n + i], em=stats[3 * n + i]
            )
            if key in (("on_PP", "on_VV") if removal else ("before", "after")):
                measure["p"] = sign_test(delta[:, i], groups)
            out[a + b + "_" + key] = measure
        if removal:
            error = np.column_stack([values(rows, name, "error") for name in eye])
            decreases = -error @ coeff
            for i, (key, summary) in enumerate(
                zip(weights, bootstrap(decreases, groups), strict=True)
            ):
                if key in ("on_PP", "on_VV"):
                    summary["p"] = sign_test(decreases[:, i], groups)
                out["reduction_" + key] = summary
    return out


def factor_effects(path):
    rows = completed(path)
    plan = json.loads((path / "plan.json").read_text())
    groups = clusters(rows)
    extend = plan["study"] == "extended-factors"
    ranked = plan["study"] == "rank-factors"
    scale = plan["study"] == "scale"
    wide = plan["study"] == "wide-factors"
    if scale:
        stage = "factors-" + plan["split"]
    elif extend or ranked or wide:
        stage = f"factors-{plan['subset']}" if plan["split"] == "test" else "factors-dev"
    elif plan["split"] == "test":
        stage, check = f"longbench-{plan['subset']}256", "head"
    elif plan["split"] == "dev":
        stage, check = "alignment-dev64", "head"
    else:
        stage, check = "budgets-train", "question_64_head"
    anchor = completed(path.parents[1] / stage / (MODELS[0] if scale else path.name))
    pair(rows, anchor)
    if wide:
        large = completed(path.parents[1] / "budgets-dev" / path.name)
        pair(rows, large)
        for a, b in zip(rows, large, strict=True):
            if any(
                a["results"]["QQQ"][k] != b["results"]["question_256_head"][k]
                for k in ("prediction", "done", "slots", "attention", "f1")
            ):
                raise ValueError("256 槽的原配与预算评估不一致")
    if len({r["donor_id"] for r in rows}) != len(rows):
        raise ValueError("重复使用替代问题")
    for a, b in zip(rows, anchor, strict=True):
        if wide:
            if any(a[k] != b[k] for k in ("donor_id", "donor_length", "query_tokens")) or any(
                a["results"][cell]["slots"] - b["results"][cell]["slots"] != 192
                for cell in a["results"]
            ):
                raise ValueError("更改预算时供题不同或每头新增槽数有误")
            continue
        if scale:
            if a["donor_id"] != b["donor_id"] or any(
                a["results"]["QQQ"][k] != a["results"]["repeat"][k]
                for k in ("prediction", "done", "slots")
            ):
                raise ValueError("32B 供体与 4B 不符或重复作答不一致")
            continue
        if ranked:
            if a["donor_id"] != b["donor_id"] or any(
                a["results"][key][field] != b["results"][key][field]
                for key in ("DDD", "QQQ")
                for field in ("prediction", "done", "slots", "support", "attention", "f1")
            ):
                raise ValueError(f"按排名重分配时供体或端点变化 {a['id']}")
            continue
        if extend:
            if a["donor_id"] != b["donor_id"]:
                raise ValueError("延长回答更换了替代题")
            for name, current in a["results"].items():
                old = b["results"][name]
                if (
                    current["short"] != old["prediction"]
                    or current["short_done"] != old["done"]
                    or (
                        old["done"]
                        and (current["prediction"] != old["prediction"] or not current["done"])
                    )
                    or any(
                        current[k] != old[k]
                        for k in (
                            "slots",
                            "support",
                            "changed",
                            "copies_changed",
                            "attention",
                            "q_score",
                            "d_score",
                        )
                    )
                ):
                    raise ValueError(f"延长前的选择或生成与 32 词元记录不同 {a['id']} {name}")
            continue
        if any(
            a["results"]["QQQ"][f] != b["results"][check][f]
            for f in ("prediction", "done", "slots")
        ):
            raise ValueError(f"原问题的完整分配端点出现变化 {a['id']}")
    exact = np.array([r["donor_length"] == r["query_tokens"] for r in rows])
    out = {"questions": len(rows), "clusters": len(set(groups)), "equal_length": int(exact.sum())}
    eye, coefficients = decision_weights("D", "Q")
    cells = list(eye)
    out["cells"] = {
        n: {
            f: float(values(rows, n, f).mean())
            for f in (
                "f1",
                "em",
                "done",
                "attention",
                "q_score",
                "d_score",
                "support",
                "changed",
                "copies_changed",
            )
        }
        for n in cells
    }
    for a, b in ("DQ", "QD"):
        # 同一集合时 b 的最优值在放松列约束后不会下降。
        for first, last in [(a + a + b, a + b + b), (a + a + a, a + a + b), (a + b + a, a + b + b)]:
            score = b.lower() + "_score"
            if (values(rows, first, score) > values(rows, last, score) + 1e-5).any():
                raise ValueError(f"分配求解结果不满足目标方向 {first}, {last}")
        for first, last in [(a + a + a, a + a + b), (a + b + a, a + b + b)]:
            score = a.lower() + "_score"
            if (values(rows, first, score) + 1e-5 < values(rows, last, score)).any():
                raise ValueError("交叉副本在原生目标下超过最优值")
    factors = ("support", "copies", "assignment")
    out["margins"] = {}
    for start in ("DD", "DQ", "QD", "QQ"):
        coefficients["on_" + start] = eye[start + "Q"] - eye[start + "D"]
        random_score, random_change, change = np.array(
            [
                [r["margins"][start][k] for k in ("random_score", "random_change", "change")]
                for r in rows
            ]
        ).T
        q = values(rows, start + "Q", "q_score")
        d = values(rows, start + "D", "q_score")
        if (q + 1e-5 < np.maximum(random_score, d)).any():
            raise ValueError("固定配额下的问题分数低于随机重排或替代分配")
        if (change > 2 * random_change + 1e-6).any():
            raise ValueError("实际改动条目数超过固定配额下的几何上界")
        out["margins"][start] = dict(
            random_score=float(random_score.mean()),
            q_advantage=float((q - random_score).mean()),
            d_advantage=float((d - random_score).mean()),
            d_fraction=float((d - random_score).sum() / (q - random_score).sum()),
            random_change=float(random_change.mean()),
            change=float(change.mean()),
        )
    if ranked:
        for side in ("DD", "QQ"):
            data = np.array([r["margins"][side]["regret"] for r in rows])
            k, before, after = np.moveaxis(data, 2, 0)
            names = ("quota", "original", "matched", "variable", "conflict")
            metrics = bootstrap(
                np.column_stack([x.mean(1) for x in (k, before, after, k > 0, after > 0)]), groups
            )
            out["margins"][side]["regret"] = dict(zip(names, metrics, strict=True))
    for subset in ((0, 1), (0, 2), (1, 2), (0, 1, 2)):
        name = "_".join(factors[i] for i in subset)
        coefficients[name] = np.array(
            [(-1) ** sum(cell[i] == "D" for i in subset) for cell in cells]
        ) / (2 ** (3 - len(subset)))
    coefficients["interaction_gap"] = coefficients["on_QD"] - coefficients["on_DQ"]
    coefficients["on_support"] = eye["QDQ"] - eye["QQD"]
    if wide:
        coefficients["gap"] = coefficients["on_DD"] - coefficients["on_QQ"]
    weight = np.array(list(coefficients.values())).T
    scores, em, done = [
        np.column_stack([values(rows, x, k) for x in cells]) for k in ("f1", "em", "done")
    ]
    delta, lower, upper = bounded_contrasts(scores, done, weight)
    if not np.allclose(delta[:, :3].sum(1), delta[:, 3], rtol=0, atol=1e-12):
        raise ValueError("三项边际贡献不等于总差")
    if plan["split"] == "dev" and not extend:
        out["donor_reweighting"] = donor_reweighting(
            rows, groups, {k: scores @ coefficients[k] for k in ("assignment", "on_DD", "on_QQ")}
        )
    # 对负权重的触顶答案按可保留前缀的最高分计，对正权重的触顶答案取零。
    bounds = []
    for discard in (1, 3):
        ceiling = np.array([[continuation_ceiling(row, k, discard) for k in cells] for row in rows])
        bounds.append((scores * done) @ weight + ((1 - done) * ceiling) @ np.minimum(weight, 0))
    metrics = bootstrap(np.column_stack((delta, em @ weight, lower, upper, *bounds)), groups)
    if extend or ranked or wide:
        before = np.column_stack([values(anchor, x, "f1") for x in cells])
        change = bootstrap((scores - before) @ weight, groups)
    same = bootstrap(delta[exact], np.asarray(groups)[exact])
    n = len(coefficients)
    for j, key in enumerate(coefficients):
        out[key] = metrics[j] | dict(
            em=metrics[n + j],
            worst=metrics[2 * n + j],
            best=metrics[3 * n + j],
            same=same[j],
            preserve_one=metrics[4 * n + j],
            preserve_three=metrics[5 * n + j],
        )
        if extend or ranked or wide:
            out[key]["change"] = change[j]
        if (ranked and key == "assignment") or (wide and key in ("on_DD", "gap")):
            out[key]["change"]["p"] = sign_test((scores - before) @ coefficients[key], groups)
        if not wide and key in ("assignment", "on_DD"):
            out[key]["p"] = sign_test(delta[:, j], groups)
    if scale:
        for name, a, b in (
            ("rotation", "QQQ", "question_rotation"),
            ("donor_rotation", "DDD", "donor_rotation"),
            ("full", "QQQ", "full"),
        ):
            x, y = values(rows, a, "f1"), values(rows, b, "f1")
            d = compare(x, y, groups)
            add_diagnostics(d, rows, a, b, x, y, groups)
            if name == "rotation":
                d["p"] = sign_test(x - y, groups)
            out[name] = d
        holm([out["assignment"], out["rotation"]])
    return out


def budget_effects(path):
    rows = completed(path)
    plan = json.loads((path / "plan.json").read_text())
    if plan["split"] == "dev":
        original = completed(path.parents[1] / "alignment-dev64" / path.name)
        pair(rows, original)
        for left, right in [
            ("full", "full"),
            ("question_64_head", "head"),
            ("question_64_swap", "head_swap"),
        ]:
            if any(
                a["results"][left]["prediction"] != b["results"][right]["prediction"]
                for a, b in zip(rows, original, strict=True)
            ):
                raise ValueError(f"预算实验未复现主实验 {left}")
    groups = clusters(rows)
    out = {
        "questions": len(rows),
        "clusters": len(set(groups)),
        "full": float(values(rows, "full", "f1").mean()),
    }
    body = np.asarray([r["length"] - r["starts"][0] for r in rows])
    for mode in ("question", "replay"):
        for k in plan["budgets"]:
            label = f"{mode}_{k}"
            head = label + "_head"
            swap = label + "_swap"
            x, y = values(rows, head, "f1"), values(rows, swap, "f1")
            effect = compare(x, y, groups)
            add_diagnostics(effect, rows, head, swap, x, y, groups)
            effect["coverage"] = {
                field: float(values(rows, head, field).mean())
                for field in ("support_union", "all_support", "first_union", "last_union")
            }
            effect["coverage"]["body"] = float((values(rows, head, "unique") / body).mean())
            effect["attention_loss"] = float(
                (values(rows, head, "attention") - values(rows, swap, "attention")).mean()
            )
            if k <= 256:
                effect["random"] = compare(x, values(rows, label + "_random", "f1"), groups)
            if k == 256:
                effect["p"] = sign_test(x - y, groups)
                effect["H2"] = compare(
                    values(rows, label + "_control", "f1"),
                    values(rows, label + "_sensitive", "f1"),
                    groups,
                )
            out[label] = effect
    for k in (64, 256):
        out[f"cross_{k}"] = crossed_effects(rows, groups, k)
    return out


def cycle_effects(path):
    rows = completed(path)
    groups = clusters(rows)
    active = np.array([row["active"] for row in rows])
    out = {
        "clusters": len(set(groups)),
        "questions": len(rows),
        "mean_active": float(active.mean()),
        "no_change": int(sum(active == 0)),
    }
    for key in ("f1", "em", "done", "attention", "score_mass", "changed"):
        left = values(rows, "head_control", key)
        right = values(rows, "head_sensitive", key)
        if key == "changed" and (left != right).any():
            raise ValueError("轮换位置数未匹配")
        if key in ("attention", "score_mass"):
            baseline = values(rows, "head", key)
            if (baseline - left + 1.0e-6 < 1.02 * (baseline - right)).any():
                raise ValueError("轮换损失的顺序与预设不一致")
        out[key] = compare(left, right, groups)
        if key == "f1":
            out[key]["p"] = sign_test(left - right, groups)
    return out


def paragraph_effects(path):
    rows = completed(path)
    groups = clusters(rows)
    plan = json.loads((path / "plan.json").read_text())
    base = values(rows, "head", "f1")
    if plan["split"] == "dev":
        original = completed(path.parents[1] / "alignment-dev64" / plan["model"])
        pair(rows, original)
        if any(
            x["results"]["head"]["prediction"] != y["results"]["head"]["prediction"]
            for x, y in zip(rows, original, strict=True)
        ):
            raise ValueError("段内置换基线与主实验读出不同")
    result = {"questions": len(rows), "clusters": len(set(groups))}
    for name in ("within", "support", "rest", "protected", "matched_support", "matched_rest"):
        y = values(rows, name, "f1")
        stats = compare(base, y, groups)
        if name in ("within", "protected"):
            stats["p"] = sign_test(base - y, groups)
        moved = values(rows, name, "changed")
        stats.update(
            changed=float(moved.mean()),
            unchanged=int((moved == 0).sum()),
            mass_loss=float(values(rows, name, "loss").mean()),
            strings_changed=sum(
                r["results"][name]["prediction"] != r["results"]["head"]["prediction"] for r in rows
            ),
        )
        result[name] = stats
    if not np.array_equal(
        values(rows, "matched_support", "changed"), values(rows, "matched_rest", "changed")
    ):
        raise ValueError("等量置换不匹配")
    result["matched_difference"] = compare(
        values(rows, "matched_rest", "f1"), values(rows, "matched_support", "f1"), groups
    )
    interaction = (
        values(rows, "support", "f1")
        + values(rows, "rest", "f1")
        - base
        - values(rows, "within", "f1")
    )
    result["damage_interaction"] = bootstrap(interaction, groups)[0]
    return result


def reuse_success(rows):
    by_paper = {}
    for r in rows:
        if r["group"] == "answerable":
            by_paper.setdefault(r["document_id"], []).append(r)
    papers = [p for p in by_paper.values() if len(p) >= 2]
    selected = [r for p in papers for r in p]
    sizes = np.array([len(p) for p in papers])
    start = np.cumsum(sizes) - sizes
    full = values(selected, "full", "f1")
    hybrid = values(selected, "global", "f1")
    out = dict(
        papers=len(papers),
        questions=len(selected),
        paper_f1=bootstrap(np.add.reduceat(hybrid - full, start) / sizes)[0],
    )
    for threshold in (1.0, 0.5):
        a = full >= threshold
        b = hybrid >= threshold
        loss = a & ~b
        gain = ~a & b
        with_success = np.logical_or.reduceat(a, start)
        lost = np.logical_or.reduceat(loss, start)
        gained = np.logical_or.reduceat(gain, start)
        out[str(threshold)] = dict(
            retained=int((a & b).sum()),
            lost=int(loss.sum()),
            gained=int(gain.sum()),
            neither=int((~a & ~b).sum()),
            to_abstain=int(values(selected, "global", "abstain")[loss].sum()),
            to_cap=int(loss.sum() - values(selected, "global", "done")[loss].sum()),
            loss_only=int((lost & ~gained).sum()),
            gain_only=int((gained & ~lost).sum()),
            both=int((lost & gained).sum()),
            unchanged=int((~lost & ~gained).sum()),
            any_loss=bootstrap(lost)[0],
            any_gain=bootstrap(gained)[0],
            eligible=int(with_success.sum()),
            preserved=bootstrap(~lost[with_success])[0],
            all_success=compare(
                np.logical_and.reduceat(b, start), np.logical_and.reduceat(a, start)
            ),
        )
    return out


def paper_effects(path):
    rows = completed(path)
    study = json.loads((path / "plan.json").read_text())["study"]
    groups = np.asarray([r["document_id"] for r in rows])
    docs, first, counts = np.unique(groups, return_index=True, return_counts=True)
    if (len(rows), len(docs)) != (1451, 416) or any(
        rows[j]["questions"] != n for j, n in zip(first, counts, strict=True)
    ):
        raise ValueError("需要 QASPER test 的完整文档分组")
    out = {"questions": len(rows), "papers": len(docs), "means": {}, "groups": {}}
    out["reuse_success"] = reuse_success(rows)
    target = values(rows, "global", "f1")
    matched = ("layer", "local", "mirror", "transfer", "stride", "short_replay", "short_swap")
    tests = {
        "papers": ("mirror", "local", "layer"),
        "cascade": (),
        "paper-hard": ("short_replay", "even_replay"),
    }[study]
    for k in rows[0]["results"]:
        y = values(rows, k, "f1")
        cost = {f: values(rows, k, f) for f in ("prefix_mib", "stored_mib", "private_mib")}
        if k in matched and any(
            not np.array_equal(x, values(rows, "global", f)) for f, x in cost.items()
        ):
            raise ValueError(f"逐篇共享预算不匹配 {k}")
        if (cost["stored_mib"] > cost["private_mib"]).any() or (
            cost["prefix_mib"] > cost["stored_mib"]
        ).any():
            raise ValueError("共享页存储统计有误")
        out["means"][k] = dict(
            f1=float(y.mean()),
            abstain=float(values(rows, k, "abstain").mean()),
            capped=int(len(rows) - values(rows, k, "done").sum()),
            **{f: float(x[first].mean()) for f, x in cost.items()},
        )
        if k != "global":
            out[k] = compare(target, y, groups)
            if k in tests:
                out[k]["p"] = sign_test(target - y, groups)
    holm(out[k] for k in tests)
    if study == "paper-hard":
        original = completed(path.parent / "papers")
        pair(rows, original)
        for row, prior in zip(rows, original, strict=True):
            if any(row["results"][k] != prior["results"][k] for k in ("global", "full")):
                raise ValueError(f"原文对照与主读出不一致 {row['id']}")
        out["rotations"] = {}
        for length in ("short", "even"):
            native, shift = length + "_replay", length + "_swap"
            if any(
                not np.array_equal(
                    values(rows, k, "prefix_mib"), values(rows, "global", "prefix_mib")
                )
                for k in (native, shift)
            ) or not np.array_equal(
                values(rows, native, "stored_mib"), values(rows, shift, "stored_mib")
            ):
                raise ValueError("复述对照预算不一致")
            x, y = values(rows, native, "f1"), values(rows, shift, "f1")
            out["rotations"][length] = compare(x, y, groups) | {"p": sign_test(x - y, groups)}
        holm(out["rotations"].values())
    for kind in ("answerable", "unanswerable", "mixed"):
        subset = [r for r in rows if r["group"] == kind]
        g = [r["document_id"] for r in subset]
        record = out["groups"][kind] = {"questions": len(g), "papers": len(set(g))}
        for k in out["means"]:
            record[k] = {f: float(values(subset, k, f).mean()) for f in ("f1", "abstain", "done")}
        for f in ("f1", "abstain"):
            record["vs_full_" + f] = compare(
                values(subset, "global", f), values(subset, "full", f), g
            )
    out["within_two_f1"] = out["full"]["lo"] > -0.02
    rng = np.random.default_rng(401201)
    sample = rng.integers(0, len(first), size=(10000, len(first)))
    if study == "cascade":
        original = completed(path.parent / "papers")
        pair(rows, original)
        out["kernels"] = {}
        for key in ("global", "full"):
            if not np.array_equal(
                values(rows, key, "prefix_mib"), values(original, key, "prefix_mib")
            ):
                raise ValueError("两段读出与分页读出的有效前缀不同")
            x = values(rows, key, "stored_mib")[first]
            y = values(original, key, "stored_mib")[first]
            lo, hi = np.quantile(1 - x[sample].sum(1) / y[sample].sum(1), [0.025, 0.975])
            out["kernels"][key] = dict(
                f1=compare(values(rows, key, "f1"), values(original, key, "f1"), groups),
                strings=sum(
                    a["results"][key]["prediction"] == b["results"][key]["prediction"]
                    for a, b in zip(rows, original, strict=True)
                ),
                stops=int((values(rows, key, "done") == values(original, key, "done")).sum()),
                stored=compare(x, y),
                savings=dict(mean=float(1 - x.sum() / y.sum()), lo=float(lo), hi=float(hi)),
            )
    for field, a, b, other in (
        ("prefix", "global", "full", "prefix_mib"),
        ("physical", "global", "full", "stored_mib"),
        ("reuse", "global", "global", "private_mib"),
    ):
        x = values(rows, a, "stored_mib" if field == "reuse" else other)[first]
        y = values(rows, b, other)[first]
        savings = 1 - x[sample].sum(1) / y[sample].sum(1)
        lo, hi = np.quantile(savings, [0.025, 0.975])
        out[field + "_savings"] = {
            "mean": float(1 - x.sum() / y.sum()),
            "lo": float(lo),
            "hi": float(hi),
        }
    return out


def same_paper_effects(path):
    rows = completed(path)
    lookup = {r["id"]: r for r in rows}
    paired = []
    for r in rows:
        if r["donor_id"] is None:
            continue
        d = lookup[r["donor_id"]]
        if (
            d["document_id"] != r["document_id"]
            or d["question"].strip().casefold() == r["question"].strip().casefold()
            or d["query_tokens"] != r["donor_length"]
        ):
            raise ValueError("供体不属于同篇、题面相同或记录长度有误")
        pair_result = r["results"] | r["exchange"]
        for a, b in (("DQ", "DD"), ("QQ", "QD")):
            if pair_result[a]["score"] + 1e-5 < pair_result[b]["score"]:
                raise ValueError("分配后的问题分数不满足最优性")
        paired.append(r | {"results": pair_result})
    groups = np.array([r["document_id"] for r in paired])
    if (
        len(paired) != 1419
        or len(set(groups)) != 384
        or sorted(r["donor_id"] for r in paired) != sorted(r["id"] for r in paired)
    ):
        raise ValueError("同篇问题应当一一配对")
    all_docs = [r["document_id"] for r in rows]
    out = {
        "questions": len(paired),
        "documents": len(set(groups)),
        "all": compare(values(rows, "QQ", "f1"), values(rows, "full", "f1"), all_docs),
    }
    labels = ("DD", "DQ", "QD", "QQ")
    exact = np.array([r["query_tokens"] == r["donor_length"] for r in paired])
    out["equal_length"] = int(exact.sum())
    out["means"] = {}
    for key in ("full", *labels):
        rec = {
            field: float(values(paired, key, field).mean()) for field in ("f1", "done", "abstain")
        }
        if key != "full":
            rec.update(
                {
                    field: float(values(paired, key, field).mean())
                    for field in ("attention", "changed")
                }
            )
        rec["kinds"] = dict(Counter(r["results"][key]["kind"] for r in paired))
        out["means"][key] = rec
    scores = np.column_stack([values(paired, k, "f1") for k in labels])
    done = np.column_stack([values(paired, k, "done") for k in labels])
    terms = two_factor_weights("on_donor", "assignment", "counts")
    weight = np.asarray(list(terms.values())).T
    delta, lower, upper = bounded_contrasts(scores, done, weight)
    report = bootstrap(np.column_stack((delta, lower, upper)), groups)
    same = bootstrap(delta[exact], groups[exact])
    for i, label in enumerate(terms):
        out[label] = report[i] | dict(
            worst=report[i + len(terms)], best=report[i + 2 * len(terms)], same=same[i]
        )
        if label in ("on_donor", "assignment"):
            out[label]["p"] = sign_test(delta[:, i], groups)
    out["answerability"] = {}
    for label in ("answerable", "unanswerable", "mixed"):
        part = [r for r in paired if r["group"] == label]
        out["answerability"][label] = compare(
            values(part, "DQ", "f1"), values(part, "DD", "f1"), [r["document_id"] for r in part]
        )
    return out


def two_question_rows(path, labels, additional):
    rows = completed(path)
    refs = {r["id"]: r for r in completed(path.parents[1] / "same-paper" / path.name)}
    all_docs = {r["document_id"] for r in rows}
    if len(rows) != 1451 or len(all_docs) != 416 or refs.keys() != {r["id"] for r in rows}:
        raise ValueError("应当覆盖完整 QASPER test")
    fields = ("f1", "done", "abstain")
    for r in rows:
        ref = refs[r["id"]]
        q = r["results"]
        if (
            any(
                r[k] != ref[k]
                for k in (
                    "document_id",
                    "question",
                    "references",
                    "group",
                    "length",
                    "query_tokens",
                )
            )
            or r["next_id"] != ref["donor_id"]
            or bool(r["later"]) != (r["next_id"] is not None)
        ):
            raise ValueError("题目、后问匹配或标注与原文参考不一致")
        if r["later"] and any(q["static"][k] != v for k, v in r["later"]["static"].items()):
            raise ValueError("静态复述在首问和后问的同一道题上答案不同")
        if (
            len({q[k]["kv_bytes"] for k in labels}) != 1
            or q["static"]["kv_bytes"] >= r["store_bytes"]
        ):
            raise ValueError("各条件 KV 字节不匹配")
        q["full"] = ref["results"]["full"]
    first = [r for r in rows if r["later"]]
    # 同一个目标题的后问记录已还原到该题所在行。首问和后问各自只用一次。
    later = [dict(results=r["later"] | {"full": r["results"]["full"]}) for r in first]
    docs = np.array([r["document_id"] for r in first])
    if (
        len(first) != 1419
        or len(set(docs)) != 384
        or sorted(r["next_id"] for r in first) != sorted(r["id"] for r in first)
    ):
        raise ValueError("后问必须是 384 篇多题论文内的置换")
    all_keys = (*labels, "full")
    out = dict(
        questions=len(first),
        documents=len(set(docs)),
        all_questions=len(rows),
        store_bytes=float(np.mean([r["store_bytes"] for r in first])),
        read_bytes=float(values(first, "static", "kv_bytes").mean()),
        choices={
            k: {
                f: float(values(first, k, f).mean())
                for f in ("loss", "extra", "retained", *additional)
            }
            for k in labels
        },
    )
    for tag, subset in (("all", rows), ("first", first), ("later", later)):
        out[tag] = {k: {f: float(values(subset, k, f).mean()) for f in fields} for k in all_keys}
    out["groups"] = {}
    for label in ("answerable", "unanswerable", "mixed"):
        idx = np.array([r["group"] == label for r in first])
        out["groups"][label] = dict(
            questions=int(idx.sum()),
            documents=len(set(docs[idx])),
            later={
                k: {f: float(values(later, k, f)[idx].mean()) for f in fields} for k in all_keys
            },
        )
    return rows, first, later, docs, out


def request_contrast(part, docs, a, b, targets):
    x, y = values(part, a, "f1"), values(part, b, "f1")
    da, db = [values(part, k, "done").astype(bool) for k in (a, b)]
    effect = compare(x, y, docs)
    effect["p"] = sign_test(x - y, docs)
    effect["adverse"] = bootstrap(np.where(da, x, 0) - np.where(db, y, 1), docs)[0]
    effect["abstain"] = compare(values(part, a, "abstain"), values(part, b, "abstain"), docs)
    if targets is not None:
        for group in ("answerable", "unanswerable", "mixed"):
            idx = np.array([r["group"] == group for r in targets])
            effect[group] = compare(x[idx], y[idx], docs[idx])
    return effect


def projection_effects(path):
    labels = ("static", "drop0", "matched", "earlier", "home", "quarter", "equal")
    rows, first, later, docs, out = two_question_rows(
        path, labels, ("original", "changed", "replay")
    )
    repeats = {r["id"]: r for r in completed(path.parents[1] / "future" / path.name)}
    for r in rows:
        ref = repeats[r["id"]]
        if ref["next_id"] != r["next_id"] or ref["store_bytes"] != r["store_bytes"]:
            raise ValueError("题对或候选库大小不一致")
        q = r["results"]
        for k in ("static", "drop0"):
            if any(q[k][f] != v for f, v in ref["results"][k].items()) or (
                r["later"] and r["later"][k] != ref["later"][k]
            ):
                raise ValueError(f"复测与原作答不符 {r['id']} {k}")
        z = q["drop0"]
        if (
            z["changed"]
            or q["home"]["loss"]
            or q["home"]["extra"] != z["extra"]
            or q["home"]["original"] < z["original"] - 1e-6
            or q["home"]["retained"] > z["retained"] + 1e-5
            or q["matched"]["retained"] < z["retained"] - 1e-5
            or any(abs(q[k]["original"] - z["original"]) > 1e-6 for k in ("matched", "earlier"))
        ):
            raise ValueError("匹配的原投影数、保留的旧位置或选位分数不符合约束")
    out["replay_bytes"] = first[0]["results"]["static"]["replay_bytes"]
    out["total"] = {}
    row = {q["id"]: i for i, q in enumerate(first)}
    following = [row[q["next_id"]] for q in first]
    for k in ("matched", "home", "earlier", "quarter", "equal"):
        x = values(first, k, "f1") - values(first, "drop0", "f1")
        y = values(later, k, "f1") - values(later, "drop0", "f1")
        out["total"][k] = bootstrap(x + y[following], docs)[0]
        for label, part in (("first", first), ("later", later)):
            effect = request_contrast(part, docs, k, "drop0", first if label == "later" else None)
            out[f"{label}_{k}"] = effect
    return out


def response_shift(left, right, docs, targets):
    """同一目标下左侧减右侧。分母为全部目标题数，不按各响应组频数归一化。"""
    x, y = [np.array([v["f1"] for v in side]) for side in (left, right)]
    a, b = [np.array([v["abstain"] for v in side], dtype=bool) for side in (left, right)]
    cells = {"both": ~a & ~b, "opened": ~a & b, "closed": a & ~b, "neither": a & b}
    parts = (x - y)[:, None] * np.stack(list(cells.values()), axis=1)
    if not np.array_equal(parts.sum(1), x - y):
        raise ValueError("按弃答分组后的变化未还原总分差")
    out = {}
    for name, idx in (
        ("all", np.ones(len(x), dtype=bool)),
        ("answerable", np.array([r["group"] == "answerable" for r in targets])),
    ):
        bounds = bootstrap(parts[idx], docs[idx])
        opened = x[cells["opened"] & idx]
        out[name] = dict(
            questions=int(idx.sum()),
            documents=len(set(docs[idx])),
            zero=int((opened == 0).sum()),
            perfect=int((opened == 1).sum()),
            **{
                k: interval | dict(count=int((mask & idx).sum()))
                for (k, mask), interval in zip(cells.items(), bounds, strict=True)
            },
        )
    return out


def joint_request_analysis(folder, stats):
    holm(d for result in stats.values() for d in result["relative"]["free"].values())
    holm(
        term
        for result in stats.values()
        for policy in result["utility"].values()
        for term in policy["terms"].values()
    )
    # 两模型的问题置换允许不同。每篇论文的抽取次数和每个被评分问题的权重必须相同。
    ids = None
    differences = []
    for model, result in stats.items():
        records = sorted(
            (r for r in completed(folder / model) if r["later"]),
            key=lambda r: (r["document_id"], r["id"]),
        )
        pairs = [(r["document_id"], r["id"]) for r in records]
        if ids is not None and pairs != ids:
            raise ValueError("模型间的测试文档或问题不一致")
        ids = pairs
        for p, policy in result["utility"].items():
            for k, term in policy["terms"].items():
                start = values(records, p, "f1") - values(records, k, "f1")
                end = start + np.array([r["later"][p]["f1"] - r["later"][k]["f1"] for r in records])
                if not np.allclose(
                    [start.mean(), end.mean()], [term["start"], term["mean"]], atol=1e-12, rtol=0
                ):
                    raise ValueError("两次作答的总分与边界不符")
                differences.extend([start, end])
    group, count = np.unique([doc for doc, _ in ids], return_inverse=True)[1], len(ids)
    n = np.bincount(group)
    block = np.stack([np.bincount(group, weights=d) for d in differences], axis=1)
    mean = block.sum(0) / count
    rng = np.random.default_rng(73191)
    maxima = []
    for _ in range(50):
        idx = rng.integers(len(n), size=(200, len(n)))
        draws = block[idx].sum(1) / n[idx].sum(1)[:, None]
        maxima.extend(np.max(np.abs(draws - mean), axis=1))
    width = float(np.quantile(maxima, 0.95))
    for result in stats.values():
        result["simultaneous_width"] = width


def future_effects(path):
    labels = ("static", "free", "half", "anchor", "drop10", "drop0")
    rows, first, later, docs, out = two_question_rows(path, labels, ())
    for r in rows:
        q = r["results"]
        a, b, c, d = [q[k]["retained"] for k in ("free", "drop10", "drop0", "anchor")]
        if b > a + 1e-5 or c > b + 1e-5 or max(d, q["static"]["retained"]) > c + 1e-5:
            raise ValueError("预存候选上的选位分数不满足最优性")
        if q["drop10"]["loss"] > 0.100001 or any(
            q[k]["loss"] for k in ("static", "anchor", "drop0")
        ):
            raise ValueError("旧位置丢失超限")
        if not q["free"]["extra"] >= q["drop10"]["extra"] >= q["drop0"]["extra"]:
            raise ValueError("同一条最优路径上的并集外位置数上升")
    for key, part, a, b in (
        ("first0", first, "drop0", "free"),
        ("first10", first, "drop10", "free"),
        ("later0", later, "drop0", "free"),
        ("later10", later, "drop10", "free"),
        ("anchor", later, "drop0", "anchor"),
    ):
        out[key] = request_contrast(part, docs, a, b, first if part is later else None)
    noninferiority_bounds(first, docs, ((out["first0"], "drop0"), (out["first10"], "drop10")), 4)

    selected = [r["results"]["free"] for r in first]
    transferred = [r["later"]["free"] for r in first]
    out["decisions"] = {
        "transfer": response_shift(transferred, [r["later"]["static"] for r in first], docs, first),
        "protection": response_shift(
            [r["later"]["drop0"] for r in first], transferred, docs, first
        ),
        "specific": response_shift(selected, transferred, docs, first),
    }
    out["relative"] = {}
    for k in ("free", "half", "anchor", "drop0", "drop10"):
        # 两列按被回答的同一问题对齐，静态缓存在两个角色的输出已经逐题核对。
        same_target = [
            dict(
                results={
                    "self": q["results"][k],
                    "other": q["later"][k],
                    "static": q["results"]["static"],
                }
            )
            for q in first
        ]
        out["relative"][k] = {
            role: request_contrast(same_target, docs, left, right, first)
            for role, left, right in (
                ("adapt", "self", "static"),
                ("transfer", "other", "static"),
                ("specific", "self", "other"),
            )
        }

    # 每篇论文内后问题号构成一个置换。只在整篇重抽，不按还原后的行计算逐题胜负。
    out["utility"] = {}
    for policy in ("drop0", "drop10"):
        lo, hi = 0.0, 1.0
        terms = {}
        for baseline in ("free", "static", "half", "anchor"):
            x = values(first, policy, "f1") - values(first, baseline, "f1")
            y = values(later, policy, "f1") - values(later, baseline, "f1")
            start, slope = float(x.mean()), float(y.mean())
            if slope > 0:
                lo = max(lo, -start / slope)
            elif slope < 0:
                hi = min(hi, -start / slope)
            elif start <= 0:
                lo = 1.0
            terms[baseline] = bootstrap(x + y, docs)[0] | dict(
                p=sign_test(x + y, docs), start=start, half=start + 0.5 * slope, slope=slope
            )
        out["utility"][policy] = dict(terms=terms, interval=[lo, hi] if lo < hi else None)
    return out


def first_token_effects_on_requests(rows, docs, groups, plan):
    # 只减小一个 logit，首词只有原来的选择和排除此词后的选择两种可能。
    marker = plan["blocked_token"]
    curve = {}
    blocked = {}
    for key in ("RR", "TT", "UU", "DD", "QQ"):
        items = [r["results"][key] for r in rows]
        first = values(rows, key, "first")
        alt = values(rows, key, "alternative")
        gap = values(rows, key, "margin")
        abstain = values(rows, key, "abstain").astype(bool)
        if (alt == marker).any() or not np.array_equal(
            first == marker, (gap > 0) | ((gap == 0) & (alt > marker))
        ):
            raise ValueError("首步 logit 差与原始选择矛盾")
        for v in items:
            if v["first"] != marker and any(v[k] != x for k, x in v["blocked"].items()):
                raise ValueError("原首词不受限制时生成结果改变")
        record = dict(
            marker=int((first == marker).sum()),
            abstain=int(abstain.sum()),
            false_positive=int(((first == marker) & ~abstain).sum()),
            missed=int(((first != marker) & abstain).sum()),
            curve={},
        )
        metrics = ("f1", "abstain", "done")
        original = np.column_stack([values(rows, key, f) for f in metrics])
        blocked[key] = np.array([[v["blocked"][f] for f in metrics] for v in items])
        for p in (*plan["penalties"], float("inf")):
            take = (gap < p) | ((gap == p) & (alt < marker))
            y = np.where(take[:, None], blocked[key], original)
            record["curve"][str(p)] = {
                name: dict(zip(metrics, y[ix].mean(0).tolist(), strict=True))
                for name, ix in groups.items()
            }
        curve[key] = record
    before = values(rows, "DD", "f1") - values(rows, "RR", "f1")
    after = blocked["DD"][:, 0] - blocked["RR"][:, 0]
    target = blocked["QQ"][:, 0] - blocked["DD"][:, 0]
    tests = {}
    for key, x in (("transfer", after), ("specific", target), ("attenuation", before - after)):
        by_group = {name: bootstrap(x[ix], docs[ix])[0] for name, ix in groups.items()}
        chosen = groups["answerable"]
        by_group["answerable"]["p"] = sign_test(x[chosen], docs[chosen])
        tests[key] = by_group
    return dict(policies=curve, effects=tests)


def external_effects(path):
    plan = json.loads((path / "plan.json").read_text())
    rows = completed(path)
    docs = np.array([r["document_id"] for r in rows])
    lookup = {r["id"]: r for r in rows}
    prior = {r["id"]: r for r in completed(path.parents[1] / "future" / path.name) if r["later"]}
    if (
        (len(rows), len(set(docs))) != (1419, 384)
        or prior.keys() != lookup.keys()
        or any({r[field] for r in rows} != lookup.keys() for field in ("first_id", "external_id"))
    ):
        raise ValueError("外篇对照必须沿用全部多题论文和两套一一匹配")
    for r in rows:
        d = lookup[r["first_id"]]
        u = lookup[r["external_id"]]
        ref = prior[r["id"]]
        if (
            prior[d["id"]]["next_id"] != r["id"]
            or u["document_id"] == d["document_id"]
            or d["document_id"] != r["document_id"]
            or u["question"].strip().casefold() == d["question"].strip().casefold()
            or r["first_length"] != d["query_tokens"]
            or r["external_length"] != u["query_tokens"]
            or any(
                r[k] != ref[k]
                for k in (
                    "references",
                    "group",
                    "question",
                    "length",
                    "query_tokens",
                    "document_id",
                    "store_bytes",
                )
            )
        ):
            raise ValueError("外篇问题、首问或真实目标题的配对错误")
        scores = r["results"]
        if scores["store"]["kv_bytes"] != r["store_bytes"] or any(
            s["kv_bytes"] != ref["results"]["free"]["kv_bytes"]
            for k, s in scores.items()
            if k != "store"
        ):
            raise ValueError("实际作答 KV 预算不匹配")
        for k, old in (
            ("QQ", ref["results"]["free"]),
            ("DD", ref["later"]["free"]),
            ("RR", ref["later"]["static"]),
        ):
            if any(scores[k][f] != old[f] for f in ("prediction", "f1", "kind", "abstain", "done")):
                raise ValueError("未复现两次请求基线")
    exact = np.array([r["first_length"] == r["external_length"] for r in rows])
    groups = {"all": np.ones(len(rows), dtype=bool), "equal_length": exact}
    for g in ("answerable", "unanswerable", "mixed"):
        groups[g] = np.array([r["group"] == g for r in rows])
    out = dict(
        questions=len(rows),
        documents=len(set(docs)),
        equal_length=int(exact.sum()),
        length_gap=sum(abs(r["first_length"] - r["external_length"]) for r in rows),
        duplicate_target=sum(
            r["question"].strip().casefold()
            == lookup[r["external_id"]]["question"].strip().casefold()
            for r in rows
        ),
        replay_bytes=rows[0]["replay_bytes"],
        means={},
        decisions={},
    )
    for k in rows[0]["results"]:
        out["means"][k] = {
            f: float(values(rows, k, f).mean()) for f in ("f1", "abstain", "done", "kv_bytes")
        }
        if k in ("RT", "TR", "UD", "DU"):
            out["means"][k]["changed"] = float(values(rows, k, "changed").mean())
    for name, a, b in (
        ("task", "TT", "RR"),
        ("question", "UU", "TT"),
        ("paper", "DD", "UU"),
        ("specific", "QQ", "DD"),
    ):
        out[name] = request_contrast(rows, docs, a, b, rows)
        out[name]["equal_length"] = compare(
            values(rows, a, "f1")[exact], values(rows, b, "f1")[exact], docs[exact]
        )
        if name != "specific":
            out["decisions"][name] = response_shift(
                [r["results"][a] for r in rows], [r["results"][b] for r in rows], docs, rows
            )
    total = values(rows, "QQ", "f1") - values(rows, "RR", "f1")
    if (
        abs(sum(out[k]["mean"] for k in ("task", "question", "paper", "specific")) - total.mean())
        > 1e-12
    ):
        raise ValueError("四段变化无法还原总变化")
    terms = two_factor_weights("on_initial", "assignment", "counts")
    w = np.array(list(terms.values())).T
    for label, keys in (
        ("template", ("RR", "RT", "TR", "TT")),
        ("document", ("UU", "UD", "DU", "DD")),
    ):
        scores, done, abstain = [
            np.column_stack([values(rows, k, f) for k in keys]) for f in ("f1", "done", "abstain")
        ]
        delta, low, _ = bounded_contrasts(scores, done, w)
        if not np.allclose(delta[:, 2] + delta[:, 3], delta[:, 5], rtol=0, atol=1e-12):
            raise ValueError("分配与份数不能还原总差")
        for i, k in enumerate(terms):
            m = bootstrap(delta[:, i], docs)[0]
            if k == "assignment":
                m["p"] = sign_test(delta[:, i], docs)
                m["adverse"] = bootstrap(low[:, i], docs)[0]
                m["abstain"] = bootstrap(abstain @ w[:, i], docs)[0]
                for g, part in groups.items():
                    if g != "all":
                        m[g] = bootstrap(delta[part, i], docs[part])[0]
            out[label + "_" + k] = m
    out["intervention"] = first_token_effects_on_requests(rows, docs, groups, plan)
    return out


def mutual_rows(rows):
    idx = {r["id"]: i for i, r in enumerate(rows)}
    partner = np.array([idx[r["donor_id"]] for r in rows])
    docs = np.array([r["document_id"] for r in rows])
    ids = np.arange(len(rows))
    if (
        len(rows) != 840
        or len(set(docs)) != 263
        or (partner == ids).any()
        or (partner[partner] != ids).any()
        or (docs[partner] != docs).any()
    ):
        raise ValueError("同篇联合选位需要 420 个完整二元环")
    return partner, docs


def joint_effects(path):
    rows = completed(path)
    original = completed(path.parents[1] / "same-paper" / path.name)
    anchor = {r["id"]: r for r in original}
    partner, docs = mutual_rows(rows)
    previous = []
    for i, r in enumerate(rows):
        a = anchor[r["id"]]
        if (r["document_id"], r["donor_id"], r["references"]) != (
            a["document_id"],
            a["donor_id"],
            a["references"],
        ) or r["bounds"] != rows[partner[i]]["bounds"]:
            raise ValueError("题对或证书未配对")
        for key in ("prediction", "f1", "done"):
            if r["results"]["native"][key] != a["results"]["QQ"][key]:
                raise ValueError("原配答案改变")
        previous.append({"results": a["results"] | a["exchange"]})
    labels = ("QQ", "QD", "DQ", "DD")
    old = np.column_stack([values(previous, k, "f1") for k in labels])
    mass = np.column_stack([values(previous, k, "score") for k in labels])
    deficit = mass.max(1, keepdims=True) - mass
    cost = np.maximum(deficit, deficit[partner, ::-1])
    pick = cost == cost.min(1, keepdims=True)
    current = {k: values(rows, k, "f1") for k in rows[0]["results"]}
    current["menu"] = (old * pick).sum(1) / pick.sum(1)
    current["random"] = (old[:, 0] + old[:, 3]) / 2
    bounds = {
        k: np.array([row["bounds"][k] for row in rows])
        for k in ("lower", "upper", "depth", "weight")
    }
    gap = bounds["upper"] - bounds["lower"]
    if gap.min() < -1e-11:
        raise ValueError("亏空的下界大于上界")
    out = dict(
        questions=len(rows),
        documents=len(set(docs)),
        pairs=len(rows) // 2,
        mean_gap=float(gap.mean()),
        max_gap=float(gap.max()),
        mean_depth=float(bounds["depth"].mean()),
        mean_weight_gap=float(abs(bounds["weight"] - 0.5).mean()),
        means={},
    )
    for k in rows[0]["results"]:
        fields = {
            f: values(rows, k, f)
            for f in (
                "f1",
                "done",
                "abstain",
                "attention",
                "score",
                "loss",
                "union",
                "change",
                "quota",
            )
        }
        worst = np.maximum(fields["loss"], fields["loss"][partner])
        if k == "fair" and not np.allclose(worst, bounds["upper"], atol=1e-11, rtol=0):
            raise ValueError("实际分配的亏空和上界不同")
        if k in ("sum", "fair", "max", "ranks") and (
            np.any(fields["union"] != 1) or np.any(worst < bounds["lower"] - 1e-11)
        ):
            raise ValueError("共享掩码的存储或亏空下界不成立")
        out["means"][k] = {name: float(v.mean()) for name, v in fields.items()} | {
            "worst": float(worst.mean())
        }
    out["menu_f1"] = float(current["menu"].mean())
    out["random_f1"] = float(current["random"].mean())
    contrasts = {
        "fair": ("fair", "sum"),
        "split": ("sum", "split"),
        "ranks": ("ranks", "sum"),
        "max": ("max", "sum"),
        "native": ("sum", "native"),
        "individual": ("individual", "sum"),
        "recovery": ("individual", "native"),
        "menu": ("sum", "menu"),
        "random": ("sum", "random"),
    }
    for name, (a, b) in contrasts.items():
        effect = compare(current[a], current[b], docs)
        if name in ("fair", "split"):
            effect["p"] = sign_test(current[a] - current[b], docs)
        if b in rows[0]["results"]:
            da, db = [values(rows, k, "done").astype(bool) for k in (a, b)]
            effect["adverse"] = bootstrap(
                np.where(da, current[a], 0) - np.where(db, current[b], 1), docs
            )[0]
        out[name] = effect
    return out


def storage_effects(path):
    rows = completed(path)
    old = completed(path.parents[1] / "joint" / path.name)
    partner, docs = mutual_rows(rows)
    for i, (r, prior) in enumerate(zip(rows, old, strict=True)):
        if any(
            r[k] != prior[k] for k in ("id", "document_id", "donor_id", "references", "question")
        ):
            raise ValueError("同文 420 对问题不匹配")
        if r["bounds"] != rows[partner[i]]["bounds"]:
            raise ValueError("两题的并集预算记录不匹配")
        for key in ("native", "sum"):
            if any(
                r["results"][key][k] != prior["results"][key][k]
                for k in ("prediction", "done", "f1", "union")
            ):
                raise ValueError("两端参考答案未复现")
    out = dict(questions=len(rows), documents=len(set(docs)), pairs=len(rows) // 2, means={})
    out["diagnostics"] = {
        k: float(np.mean([r["bounds"][k] for r in rows])) for k in rows[0]["bounds"]
    }
    losses = {}
    for k in rows[0]["results"]:
        fields = {
            f: values(rows, k, f)
            for f in (
                "f1",
                "done",
                "abstain",
                "loss",
                "change",
                "union",
                "quota",
                "attention",
                "score",
            )
        }
        union = fields["union"]
        if (fields["quota"] != 256).any() or not np.array_equal(union, union[partner]):
            raise ValueError("双题读取数量或并集不符")
        if k not in ("sum", "native") and (union > (1.25 if k.endswith("64") else 1.0625)).any():
            raise ValueError("超出双题存储预算")
        loss = fields["loss"]
        losses[k] = loss + loss[partner]
        out["means"][k] = {name: float(v.mean()) for name, v in fields.items()} | {
            "worst": float(np.maximum(loss, loss[partner]).mean()),
            "max_union": float(union.max()),
        }
    for a, b in [("global64", "global16"), ("uniform64", "uniform16")] + [
        (x + size, y + size if y != "sum" else y)
        for size in ("16", "64")
        for x, y in (
            ("global", "uniform"),
            ("uniform", "sum"),
            ("uniform", "pool"),
            ("uniform", "core"),
        )
    ]:
        if (losses[a] > losses[b] + 1e-10).any():
            raise ValueError(f"并集预算下得分不符合可行关系 {a} 与 {b}")
    for key, left, right in (
        ("shared", "global64", "sum"),
        ("pool", "global64", "pool64"),
        ("uniform", "global64", "uniform64"),
        ("core", "global64", "core64"),
        ("native", "global64", "native"),
        ("small", "global16", "sum"),
        ("size", "global64", "global16"),
        ("small_pool", "global16", "pool16"),
        ("small_uniform", "global16", "uniform16"),
        ("small_core", "global16", "core16"),
        ("local_pool", "uniform64", "pool64"),
        ("local_core", "uniform64", "core64"),
    ):
        a, b = (values(rows, k, "f1") for k in (left, right))
        d = compare(a, b, docs)
        if key in ("shared", "pool", "uniform"):
            d["p"] = sign_test(a - b, docs)
        dl, dr = (values(rows, k, "done").astype(bool) for k in (left, right))
        d["adverse"] = bootstrap(np.where(dl, a, 0) - np.where(dr, b, 1), docs)[0]
        out[key] = d
    out["size_saving"] = compare(
        values(rows, "native", "union"), values(rows, "global64", "union"), docs
    )
    return out


def indexed_effects(path):
    rows = completed(path)
    if len(rows) != 64 or len({r["id"] for r in rows}) != 64:
        raise ValueError("需要 64 篇独立文档的双题实存记录")
    ref = {r["id"]: r for r in completed(path.parents[1] / "storage" / path.name)}
    keys = ("native", "sum", "global16", "global64")
    out = {"pairs": len(rows), "means": {}}
    for row in rows:
        a, b = (ref[q] for q in row["questions"])
        if (
            a["donor_id"] != b["id"]
            or b["donor_id"] != a["id"]
            or a["document_id"] != row["id"]
            or b["document_id"] != row["id"]
        ):
            raise ValueError("实存复核题对不匹配")
        for key in keys:
            x, y = (row["results"][key + "_" + layout] for layout in ("dense", "indexed"))
            if x["tokens"] != y["tokens"] or [seq[0] for seq in y["tokens"]] != [
                q["results"][key]["first_token"] for q in (a, b)
            ]:
                raise ValueError("实存读出没有逐词复现")
            if x["index_bytes"] != 0 or y["index_bytes"] * 128 != x["kv_bytes"]:
                raise ValueError("实存没有使用 32 位索引与 BF16 的两组 128 维投影")
            for v in (x, y):
                if (
                    v["storage_bytes"] != v["kv_bytes"] + v["index_bytes"]
                    or v["resident_bytes"] < v["storage_bytes"]
                    or v["decode_peak_bytes"] < v["resident_bytes"]
                ):
                    raise ValueError("KV 或索引计费错误")
                if (
                    len(v["rounds"]) != 5
                    or np.median(v["rounds"]) != v["ms"]
                    or any(len(seq) != 17 for seq in v["tokens"])
                ):
                    raise ValueError("解码次数、步数或计时中位数不符")
    for key in sorted(rows[0]["results"]):
        out["means"][key] = {
            f: float(values(rows, key, f).mean())
            for f in (
                "ms",
                "kv_bytes",
                "index_bytes",
                "storage_bytes",
                "resident_bytes",
                "capture_peak_bytes",
                "decode_peak_bytes",
            )
        }
    for label, denom, numer in (
        ("storage", "native_indexed", "global64_indexed"),
        ("dense", "native_dense", "global64_indexed"),
        ("layout", "global64_dense", "global64_indexed"),
        ("small", "native_indexed", "global16_indexed"),
        ("sum", "native_indexed", "sum_indexed"),
    ):
        out[label] = {}
        for field in ("storage_bytes", "resident_bytes", "decode_peak_bytes", "ms"):
            savings = 1 - values(rows, numer, field) / values(rows, denom, field)
            out[label][field] = bootstrap(savings)[0]
    return out


def capacity_effects(path):
    plan = json.loads((path / "plan.json").read_text())
    records = completed(path)
    small = completed(path.parent / ("graph-" + plan["subset"]))

    def through_stop(tokens):
        # 固定读者 Qwen3-4B-Instruct-2507 的 generation_config。
        for i, t in enumerate(tokens):
            if t in (151645, 151643):
                return tokens[: i + 1]
        return tokens

    out = {}
    for row in records:
        name = row["id"]
        entry = out[name] = {}
        for policy, d in row["results"].items():
            control = {
                q: t
                for r in small
                for q, t in zip(r["questions"], r["results"][policy]["tokens"], strict=True)
            }
            seen = {}
            for wave in d["waves"]:
                if (
                    len(wave["timings_ms"]) != plan["repeats"]
                    or np.median(wave["timings_ms"]) != wave["replay_ms"]
                ):
                    raise ValueError("固定步数重复计时与原始记录不符")
                if name == "fixed":
                    if len(wave["questions"]) != plan["fixed_batch"]:
                        raise ValueError("固定并发量改变")
                elif wave["stored_mib"] > int(name.removesuffix("GiB")) * 1024:
                    raise ValueError("页上限超额")
                for q, t in zip(wave["questions"], wave["tokens"], strict=True):
                    if q in seen or t[0] != control[q][0] or len(t) != 1 + plan["steps"]:
                        raise ValueError("重分批后首词或解码长度变化")
                    seen[q] = t
            if (
                list(seen) != list(control)
                or sum(seen[q] == control[q] for q in seen) != d["matched"]
            ):
                raise ValueError("重分批丢失请求或匹配计数有误")
            if sum(w["stored_mib"] for w in d["waves"]) != sum(
                r["results"][policy]["stored_mib"] for r in small
            ):
                raise ValueError("重排时改变实存 KV 数量")
            num = 1000 * len(seen) * plan["steps"]
            for tag, time in (("throughput", "total_ms"), ("one_use_throughput", "one_use_ms")):
                if abs(num / d[time] - d[tag]) > 1e-6:
                    raise ValueError("计时分母不符")
            result = entry[policy] = {k: v for k, v in d.items() if k != "waves"}
            result["through_eos"] = sum(
                through_stop(t) == through_stop(control[q]) for q, t in seen.items()
            )
        entry["ratios"] = {
            k: entry["global"][k] / entry["routed"][k] for k in ("throughput", "one_use_throughput")
        }
        entry["questions"] = len(row["questions"])
    return out


def packed_effects(path):
    rows = completed(path)
    plan = json.loads((path / "plan.json").read_text())
    if len(rows) != 32:
        raise ValueError("需要完整的 32 个配对批次")
    out = {
        "batches": len(rows),
        "questions": sum(len(r["questions"]) for r in rows),
    }
    if plan["study"] == "graph":
        original = completed(path.parent / Path(plan["source"]).name)
        pair(rows, original)
        for a, b in zip(rows, original, strict=True):
            if a["questions"] != b["questions"] or any(
                a["results"][k]["matched"] != len(a["questions"])
                or a["results"][k]["stored_mib"] != b["results"][k]["stored_mib"]
                for k in plan["settings"]
            ):
                raise ValueError("录图重放与逐步解码的批次或页数不同")
        out["eager"] = {
            k: {
                field: compare(values(rows, k, field), values(original, k, field))
                for field in ("decode_ms", "prepare_ms", "prepare_peak_mib")
            }
            for k in plan["settings"]
        }
    elif plan["study"] == "paged":
        original = completed(path.parent / ("packed-" + plan["subset"]))
        pair(rows, original)
        if any(a["questions"] != b["questions"] for a, b in zip(rows, original, strict=True)):
            raise ValueError("分页实测的批次与对照不符")
        out["agreement"] = {
            k: {
                "strings": int(values(rows, k, "matches").sum()),
                "stops": int(values(rows, k, "stops").sum()),
                "f1": compare(values(rows, k, "f1"), values(rows, k, "original_f1")),
            }
            for k in plan["settings"]
        }
        out["padded_comparison"] = {
            k: compare(values(rows, k, "decode_ms"), values(original, k, "decode_ms"))
            for k in ("routed", "sensitive")
        }
    else:
        out["routed_native_ms"] = float(values(rows, "routed", "native_ms").mean())
    samples = np.random.default_rng(73191).integers(0, len(rows), size=(10000, len(rows)))
    more = (
        ("capture_ms", "capture_peak_mib", "first_ms", "replay_ms", "one_use_ms", "cold_decode_ms")
        if plan["study"] == "graph"
        else ()
    )
    for method in plan["settings"]:
        if method == "routed":
            continue
        out[method] = {}
        for field in (
            "effective_mib",
            "stored_mib",
            "ready_mib",
            "prepare_peak_mib",
            "decode_peak_mib",
            "prepare_ms",
            "decode_ms",
            *more,
        ):
            x, y = values(rows, method, field), values(rows, "routed", field)
            r = compare(x, y)
            lo, hi = np.quantile(x[samples].sum(1) / y[samples].sum(1), [0.025, 0.975])
            r.update(ratio=float(x.mean() / y.mean()), ratio_lo=float(lo), ratio_hi=float(hi))
            out[method][field] = r
    return out


def replicated_heads(path):
    plan = json.loads((path / "plan.json").read_text())
    ref = path.parent / ("heads-" + plan["subset"])
    anchor = json.loads((ref / "plan.json").read_text())
    policies = plan["policies"]
    best = anchor["policies"]["global"]
    if best != policies["global"] or plan["checkpoint"] != anchor["checkpoint"]:
        raise ValueError("原始名单或读者不同")
    rows, old = completed(path), completed(ref)
    pair(rows, old)
    for a, b in zip(rows, old, strict=True):
        if a["results"]["global"] != b["results"]["global"] or any(
            d["prefix_mib"] != b["results"]["global"]["prefix_mib"] for d in a["results"].values()
        ):
            raise ValueError("原始答案或各策略的实际缓存预算不同")
    return policies, best, rows


def gate_effects(path):
    policies, best, rows = replicated_heads(path)
    for key, mask in policies.items():
        if key.startswith("fixed_") and list(map(len, mask)) != list(map(len, best)):
            raise ValueError("逐层配额改变")
    groups = clusters(rows)
    out = {"questions": len(rows), "clusters": len(set(groups))}
    contrasts = {k: (k, "global") for k in policies if k != "global"}
    contrasts["four_gold"] = "four", "gold"
    for method in ("js", "fisher"):
        contrasts[method + "_exposure"] = method + "_unseen", method + "_seen"
    for key, (left, right) in contrasts.items():
        x, y = values(rows, left, "f1"), values(rows, right, "f1")
        result = compare(x, y, groups)
        add_diagnostics(result, rows, left, right, x, y, groups)
        result["p"] = sign_test(x - y, groups)
        out[key] = result
    holm(out[k] for k in ("four", "gold", "four_gold"))
    holm(out[k] for k in ("js_exposure", "fisher_exposure"))
    return out


def matched_effects(path):
    policies, best, rows = replicated_heads(path)
    counts = list(map(len, best))
    if any(list(map(len, m)) != counts for m in policies.values()):
        raise ValueError("各层配额不同")
    groups = clusters(rows)
    main = values(rows, "global", "f1")
    draws = np.column_stack([values(rows, f"draw_{j}", "f1") for j in range(24)])
    means = draws.mean(0)
    out = {
        "questions": len(rows),
        "clusters": len(set(groups)),
        "draws": means.tolist(),
        "sd": float(means.std(ddof=1)),
        "better": int((means > main.mean()).sum()),
        "overlap": {
            name: sum(len(set(a).intersection(b)) for a, b in zip(mask, best, strict=True))
            for name, mask in policies.items()
        },
    }
    tests = ("draw_mean", "local", "transfer", "mass", "base_local", "few")
    for key in tests:
        y = draws.mean(1) if key == "draw_mean" else values(rows, key, "f1")
        out[key] = compare(main, y, groups)
        out[key]["p"] = sign_test(main - y, groups)
    holm(out[key] for key in tests)
    # 每次抽一份新题簇样本和一份新名单样本。同一次抽取在另一维上保持配对。
    bins = np.unique(groups, return_inverse=True)[1]
    size = np.bincount(bins)
    n = len(means)
    block = np.zeros((len(size), n))
    np.add.at(block, bins, main[:, None] - draws)
    rng = np.random.default_rng(412711)
    both = []
    for _ in range(100):
        idx = rng.integers(len(size), size=(100, len(size)))
        choices = rng.integers(n, size=(100, n))
        sampled = np.take_along_axis(block[idx].sum(1), choices, axis=1)
        both.extend(sampled.mean(1) / size[idx].sum(1))
    lo, hi = np.quantile(both, [0.025, 0.975])
    out["draw_mean"].update(joint_lo=float(lo), joint_hi=float(hi))
    return out


def pair_effects(path):
    plan = json.loads((path / "plan.json").read_text())
    rows = completed(path)
    if plan["study"] == "reader-pairs":
        model = plan["model"]
        layer = path.parents[1] / "bridge-dev" / model
        heads = path.parents[1] / "bridge-heads" / model
        full, depth = "full", "js"
    elif plan["study"] == "soft-pairs":
        sub = plan["subset"]
        routed = plan["expansion"] == "routed"
        layer = path.parent / (("soft-" if routed else "static-") + sub)
        heads = path.parent / (("heads-" if routed else "unrouted-") + sub)
        full, depth = ("routed", "head_js") if routed else ("full", None)
    else:
        raise ValueError("需要成对交换排序的逐头迁移")
    a, b = completed(layer), completed(heads)
    for other, folder in [(a, layer), (b, heads)]:
        pair(rows, other)
        old = json.loads((folder / "plan.json").read_text())
        if any(plan[k] != old[k] for k in ("model", "batch", "checkpoint")):
            raise ValueError("读者或生成配置不一致")
    for r, raw, tuned in zip(rows, a, b, strict=True):
        d = r["results"]
        d["target"] = tuned["results"]["global"]
        d["target_quarter"] = tuned["results"]["quarter"]
        d["full"] = raw["results"][full]
        if depth:
            d["base_js"] = raw["results"][depth]
    groups = clusters(rows)
    out = {"questions": len(rows), "clusters": len(set(groups))}
    target = values(rows, "target", "slots")
    for name in rows[0]["results"]:
        if name == "full":
            continue
        budget = (
            values(rows, "target_quarter", "slots")
            if name in ("quarter", "target_quarter", "factor_quarter")
            else target
        )
        if not np.array_equal(values(rows, name, "slots"), budget):
            raise ValueError(f"迁移时的逐题预算有误 {name}")
    if list(map(len, plan["policies"]["global"])) != list(map(len, plan["policies"]["mirror"])):
        raise ValueError("层配额不一致")
    effects = {
        k: ("global", k)
        for k in rows[0]["results"]
        if k != "global" and not k.startswith("factor_")
    }
    effects["target_quarter"] = ("quarter", "target_quarter")
    effects["within_opposite"] = ("within", "opposite")
    tests = ("mirror", "mass", "local")
    for name, (i, j) in effects.items():
        x, y = values(rows, i, "f1"), values(rows, j, "f1")
        measure = compare(x, y, groups)
        add_diagnostics(measure, rows, i, j, x, y, groups)
        if name in tests:
            measure["p"] = sign_test(x - y, groups)
        out[name] = measure
    holm(out[name] for name in tests)
    masks = plan["policies"]
    counts = list(map(len, masks["factor_global"]))
    if any(list(map(len, masks[k])) != counts for k in ("factor_mass", "factor_mirror")):
        raise ValueError("层内选头对照的配额不同")
    factor = out["factor"] = {}
    primary = ("mass", "local", "factor_mass")
    for key in (
        *primary,
        "factor_mirror",
        "factor_within",
        "factor_layer",
        "global",
        "target",
        "full",
        "target_quarter",
    ):
        i = "factor_quarter" if key == "target_quarter" else "factor_global"
        x, y = values(rows, i, "f1"), values(rows, key, "f1")
        m = factor[key] = compare(x, y, groups)
        add_diagnostics(m, rows, i, key, x, y, groups)
        if key in primary:
            m["p"] = sign_test(x - y, groups)
    holm(factor[key] for key in primary)
    out["fraction_saved"] = float(1 - target.sum() / values(rows, "full", "slots").sum())
    return out


def hybrid_effects(path):
    plan = json.loads((path / "plan.json").read_text())
    rows = completed(path)
    static = plan["study"] == "unrouted"
    if static:
        ref = completed(path.parent / ("static-" + plan["subset"]))
    else:
        ref = completed(path.parents[1] / "bridge-dev" / plan["model"])
    pair(rows, ref)
    groups = clusters(rows)
    for a, b in zip(rows, ref, strict=True):
        for key in ("full", "soft"):
            for field in ("prediction", "done", "slots"):
                if a["results"][key][field] != b["results"][key][field]:
                    raise ValueError(f"纯视图结果不同 {a['id']} {key} {field}")
    source = values(rows, "full", "slots")
    low = values(rows, "soft", "slots")
    half = (source + low) / 2
    for key in rows[0]["results"]:
        if key.endswith("empty"):
            continue
        fraction = {
            "full": 1.0,
            "soft": 0.0,
            "three_quarters": 0.75,
            "eighth": 0.125,
            "quarter": 0.25,
            "quarter_stride": 0.25,
        }.get(key, 0.5)
        if not np.array_equal(values(rows, key, "slots"), fraction * source + (1 - fraction) * low):
            raise ValueError(f"KV 预算不符 {key}")
    out = {
        "questions": len(rows),
        "clusters": len(set(groups)),
        "fraction_saved": float(1 - half.sum() / source.sum()),
        "means": {
            k: {f: float(values(rows, k, f).mean()) for f in ("f1", "em", "done", "slots")}
            for k in rows[0]["results"]
        },
    }
    # 将同一批次的独立逐层参照放入配对记录，以共用结束与 EM 估计。
    for a, b in zip(rows, ref, strict=True):
        if static:
            a["results"]["layer"] = b["results"]["half"]
            a["results"]["layer_quarter"] = b["results"]["quarter"]
        else:
            a["results"]["base_js"] = b["results"]["js"]
    endpoints = {k: ("global", k) for k in rows[0]["results"] if k != "global"}
    endpoints["within_opposite"] = ("within", "opposite")
    if static:
        endpoints["quarter_stride"] = ("quarter", "quarter_stride")
        endpoints["quarter_empty"] = ("quarter", "quarter_empty")
        endpoints["layer_quarter"] = ("quarter", "layer_quarter")
    tests = (
        ("layer", "mirror", "global_stride", "quarter_stride") if static else ("layer", "mirror")
    )
    for name, (a, b) in endpoints.items():
        x, y = values(rows, a, "f1"), values(rows, b, "f1")
        d = compare(x, y, groups)
        add_diagnostics(d, rows, a, b, x, y, groups)
        if name in tests:
            d["p"] = sign_test(x - y, groups)
        out[name] = d
    if static:
        holm(out[name] for name in tests)
    out["within_two_f1"] = out["full"]["lo"] > -0.02
    return out


def bridge_effects(path):
    plan = json.loads((path / "plan.json").read_text())
    rows = completed(path)
    groups = clusters(rows)
    out = {"questions": len(rows), "clusters": len(set(groups))}
    if plan["study"] == "soft-alternatives":
        reference = completed(path.parent / f"soft-{plan['subset']}")
        pair(rows, reference)
        raw = values(reference, "routed", "slots")
        soft = values(reference, "soft", "slots")
    else:
        raw = values(rows, "full", "slots")
        soft = values(rows, "soft", "slots")
    target = values(rows, "js", "f1")
    layers = plan["raw_layers"]
    controls = ("shift_v", "relative", "flip")
    out["fraction_saved"] = float(1 - values(rows, "js", "slots").sum() / raw.sum())
    for key in rows[0]["results"]:
        if key != "empty":
            share = {"quarter": 0.25, "three_quarters": 0.75, "full": 1.0, "soft": 0.0}.get(
                key, 0.5
            )
            if not np.array_equal(share * raw + (1 - share) * soft, values(rows, key, "slots")):
                raise ValueError(f"实际缓存与预期不一致 {key}")
        if key == "js":
            continue
        y = values(rows, key, "f1")
        d = compare(target, y, groups)
        add_diagnostics(d, rows, "js", key, target, y, groups)
        if key in layers:
            d["overlap"] = len(set(layers[key]) & set(layers["js"]))
        if key in ("complement", "mass", *controls):
            d["p"] = sign_test(target - y, groups)
        out[key] = d
    holm(out[k] for k in controls)
    return out


def static_effects(path, subset):
    rows = completed(path)
    other = path.parent / (("tokens-" if subset == "train" else "soft-") + subset)
    ref = completed(other)
    plan, origin = [json.loads((p / "plan.json").read_text()) for p in (path, other)]
    if any(plan[k] != origin[k] for k in ("model", "checkpoint", "batch")):
        raise ValueError("静态读者或分批不一致")
    pair(rows, ref)
    groups = clusters(rows)
    out = {"questions": len(rows), "clusters": len(set(groups))}
    # s_chain 将同一批的展开块共同预填。单题选块相同仍可能改变内核尺寸。
    batch = plan["batch"]
    out.update(identical_full_batch=0, full_in_mixed=0, mixed_changed=0)
    for i in range(0, len(rows), batch):
        group = list(zip(rows[i : i + batch], ref[i : i + batch], strict=True))
        full = [(a, b) for a, b in group if subset == "train" or len(b["expanded"]) == a["chunks"]]
        for a, b in group:
            if any(
                a["results"]["soft"][k] != b["results"]["soft"][k]
                for k in ("prediction", "done", "slots")
            ):
                raise ValueError("全软视图的相同批次出现变化")
        for a, b in full:
            x, y = a["results"]["full"], b["results"]["routed"]
            if x["slots"] != y["slots"]:
                raise ValueError("相同题目展开相同块时槽数不同")
            changed = x["prediction"] != y["prediction"] or x["done"] != y["done"]
            if len(full) == len(group):
                out["identical_full_batch"] += 1
                if changed:
                    raise ValueError("整批展开块均相同时全原文生成变化")
            else:
                out["full_in_mixed"] += 1
                out["mixed_changed"] += int(changed)
    size = values(rows, "quarter", "slots")
    for key in ("quarter_recent", "quarter_stride", "transfer"):
        if not np.array_equal(size, values(rows, key, "slots")):
            raise ValueError(f"逐题预算不匹配 {key}")
    out["fraction_saved"] = float(1 - size.sum() / values(rows, "full", "slots").sum())
    for key in rows[0]["results"]:
        if key == "quarter":
            continue
        x = values(rows, "half" if key == "half_empty" else "quarter", "f1")
        y = values(rows, key, "f1")
        out[key] = compare(x, y, groups)
        if key in ("quarter_empty", "quarter_stride"):
            out[key]["p"] = sign_test(x - y, groups)
        out[key]["em"] = compare(
            values(rows, "half" if key == "half_empty" else "quarter", "em"),
            values(rows, key, "em"),
            groups,
        )
    holm([out[k] for k in ("quarter_empty", "quarter_stride")])
    return out


def content_effects(path, subset):
    rows = completed(path)
    static = completed(path.parent / ("static-" + subset))
    pair(rows, static)
    groups = clusters(rows)
    out = {"questions": len(rows), "clusters": len(set(groups))}
    for key in rows[0]["results"]:
        prefix = "half" if key.startswith("half") else "quarter"
        if not np.array_equal(values(rows, key, "slots"), values(static, prefix, "slots")):
            raise ValueError(f"软块替代改变了容量 {key}")
        if key == prefix:
            if any(
                r["results"][key]["prediction"] != s["results"][key]["prediction"]
                for r, s in zip(rows, static, strict=True)
            ):
                raise ValueError(f"原文与软槽端点错误 {key}")
            continue
        x = values(rows, prefix, "f1")
        y = values(rows, key, "f1")
        d = compare(x, y, groups)
        add_diagnostics(d, rows, prefix, key, x, y, groups)
        d["over_system"] = compare(y, values(static, prefix + "_empty", "f1"), groups)
        if key in ("mean", "donor"):
            d["p"] = sign_test(x - y, groups)
        out[key] = d
    holm([out[k] for k in ("mean", "donor")])
    own, avg, keys, vals = (
        values(rows, k, "f1") for k in ("quarter", "mean", "mean_value", "mean_key")
    )
    # 相对 K 和 V 都用均值时，两个加入次序的平均边际贡献。
    out["key_share"] = compare((keys + own) / 2, (avg + vals) / 2, groups)
    out["value_share"] = compare((vals + own) / 2, (avg + keys) / 2, groups)
    out["interaction"] = compare(own + avg, keys + vals, groups)
    return out


def token_effects(path, subset):
    token = completed(path)
    soft = token if subset == "train" else completed(path.parent / ("soft-" + subset))
    pair(soft, token)
    groups = clusters(token)
    target = values(soft, "sensitive", "f1")
    size = values(soft, "sensitive", "slots")
    out = {"questions": len(token), "clusters": len(set(groups))}
    for policy in token[0]["results"]:
        if policy == "sensitive":
            continue
        if policy in ("soft", "routed"):
            if any(
                a["results"][policy]["prediction"] != b["results"][policy]["prediction"]
                for a, b in zip(soft, token, strict=True)
            ):
                raise ValueError(f"原生端点不一致 {policy}")
        elif not np.array_equal(size, values(token, policy, "slots")):
            raise ValueError(f"按词控制出现预算偏差 {policy}")
        out[policy] = compare(target, values(token, policy, "f1"), groups)
    return out


def head_effects(path, subset):
    heads = completed(path)
    soft = completed(path.parent / ("soft-" + subset))
    tokens = completed(path.parent / ("tokens-" + subset))
    pair(heads, soft)
    pair(heads, tokens)
    groups = clusters(heads)
    target = values(heads, "global", "f1")
    goal = values(soft, "sensitive", "slots")
    baseline = values(soft, "routed", "slots")
    out = {
        "questions": len(heads),
        "clusters": len(set(groups)),
        "fraction_saved": float(1 - goal.sum() / baseline.sum()),
    }
    for policy in heads[0]["results"]:
        used = values(heads, policy, "slots")
        if policy == "eighth":
            expected = (baseline + 7 * values(soft, "soft", "slots")) / 8
        elif policy in ("quarter", "three_quarters"):
            expected = values(soft, policy, "slots")
        else:
            expected = goal
        if not np.array_equal(used, expected):
            raise ValueError(f"逐头预算偏差 {policy}")
        if policy != "global":
            out[policy] = compare(target, values(heads, policy, "f1"), groups)
        if policy in ("quarter", "three_quarters"):
            out[policy + "_layer"] = compare(
                values(heads, policy, "f1"), values(soft, policy, "f1"), groups
            )
    for policy in ("sensitive", "routed", "soft", "block_matched", "head_js", "head_mass"):
        out[policy] = compare(target, values(soft, policy, "f1"), groups)
    for policy in tokens[0]["results"]:
        if policy in ("soft", "routed"):
            continue
        if not np.array_equal(values(tokens, policy, "slots"), goal):
            raise ValueError("与按词选择预算不一致")
        out[policy] = compare(target, values(tokens, policy, "f1"), groups)
    a, b = values(heads, "within", "f1"), values(heads, "opposite", "f1")
    out["within_opposite"] = compare(a, b, groups)
    out["within_opposite"]["p"] = sign_test(a - b, groups)
    out["sensitive"]["p"] = sign_test(target - values(soft, "sensitive", "f1"), groups)
    out["mirror"]["p"] = sign_test(target - values(heads, "mirror", "f1"), groups)
    holm([out[k] for k in ("sensitive", "mirror", "within_opposite")])
    out["within_two_f1"] = out["routed"]["lo"] > -0.02
    return out


def soft_effects(path):
    rows = completed(path)
    groups = clusters(rows)
    target = values(rows, "sensitive", "f1")
    original = values(rows, "routed", "slots")
    used = values(rows, "sensitive", "slots")
    soft = values(rows, "soft", "slots")
    if not np.array_equal(2 * used, original + soft):
        raise ValueError("半数层的实际预算不符")
    out = {
        "questions": len(rows),
        "clusters": len(set(groups)),
        "fraction_saved": float(1 - used.sum() / original.sum()),
        "logical_prefix_mib": float(values(rows, "sensitive", "prefix_mib").mean()),
        "both_views_s_per_question": float(
            np.mean([r["prepare_both_views_s_per_question"] for r in rows])
        ),
    }
    for policy in rows[0]["results"]:
        if policy == "sensitive":
            continue
        if policy not in (
            "soft",
            "routed",
            "quarter",
            "three_quarters",
            "block_before",
            "block_after",
        ):
            if not np.allclose(used, values(rows, policy, "slots"), rtol=0, atol=1e-6):
                raise ValueError(f"对照超出目标预算 {policy}")
        other = values(rows, policy, "f1")
        out[policy] = compare(target, other, groups)
        if policy in ("control", "block_matched", "routed"):
            out[policy]["p"] = sign_test(target - other, groups)
    out["within_two_f1"] = out["routed"]["lo"] > -0.02
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark", choices=("musique", "longbench", "qasper"), required=True)
    parser.add_argument(
        "--study",
        choices=(
            "alignment",
            "cycles",
            "soft",
            "paragraph",
            "tokens",
            "budgets",
            "factors",
            "rank-factors",
            "wide-factors",
            "partition",
            "smoothing",
            "removal",
            "coverage",
            "template",
            "candidate",
            "visibility-path",
            "spare",
            "scale",
            "minimax",
            "edits",
            "dominated",
            "margin",
            "extended",
            "phases",
            "first-token",
            "recipient",
            "orientation",
            "heads",
            "likelihood",
            "static",
            "content",
            "bridge",
            "bridge-heads",
            "bridge-pairs",
            "soft-pairs",
            "matched",
            "gates",
            "unrouted",
            "alternatives",
            "packed",
            "paged",
            "graph",
            "capacity",
            "papers",
            "cascade",
            "paper-hard",
            "same-paper",
            "future",
            "projection",
            "external",
            "joint",
            "storage",
            "indexed",
        ),
        default="alignment",
    )
    args = parser.parse_args()
    if (
        args.study
        in (
            "papers",
            "cascade",
            "paper-hard",
            "same-paper",
            "future",
            "projection",
            "external",
            "joint",
            "storage",
            "indexed",
        )
    ) != (args.benchmark == "qasper"):
        parser.error("论文级前缀复用使用 QASPER 官方 test")
    models = MODELS.copy()
    if args.benchmark == "longbench":
        models.remove("Meta-Llama-3-8B-Instruct")
    stats = {}
    if args.study in ("bridge", "bridge-heads", "bridge-pairs") or (
        args.study == "extended" and args.benchmark == "musique"
    ):
        models = [MODELS[0], MODELS[3]]
    if args.study in (
        "same-paper",
        "future",
        "projection",
        "external",
        "joint",
        "storage",
        "indexed",
    ):
        models = MODELS[:2]
    if args.study == "scale":
        models = ["Qwen3-32B"]
    single = args.study in (
        "soft",
        "tokens",
        "heads",
        "static",
        "content",
        "packed",
        "paged",
        "graph",
        "capacity",
        "papers",
        "cascade",
        "paper-hard",
        "alternatives",
        "unrouted",
        "soft-pairs",
        "matched",
        "gates",
    )
    if single:
        models = MODELS[:1]
    for model in models:
        path = args.input if single else args.input / model
        plan = json.loads((path / "plan.json").read_text())
        if plan["model"] != model:
            raise ValueError(f"模型或评估集错误 {path}")
        if args.study in (
            "same-paper",
            "future",
            "projection",
            "external",
            "joint",
            "storage",
            "indexed",
        ):
            if plan["study"] != args.study or plan["split"] != "test":
                raise ValueError("须使用 QASPER 同文问题测试")
            stats[model] = {
                "same-paper": same_paper_effects,
                "future": future_effects,
                "projection": projection_effects,
                "external": external_effects,
                "joint": joint_effects,
                "storage": storage_effects,
                "indexed": indexed_effects,
            }[args.study](path)
        elif args.study == "soft":
            if (
                plan["study"] != "soft-depth"
                or plan["subset"] == "train"
                or (plan["subset"] in ("hotpotqa", "2wikimqa")) != (args.benchmark == "longbench")
            ):
                raise ValueError("需要软记忆正式评估结果")
            stats[model] = soft_effects(path)
        elif args.study in ("papers", "cascade", "paper-hard"):
            if plan["study"] != args.study or args.benchmark != "qasper":
                raise ValueError("需要 QASPER test 的论文级前缀结果")
            stats[model] = paper_effects(path)
        elif args.study in ("packed", "paged", "graph", "capacity"):
            if plan["study"] != args.study or (plan["subset"] == "hotpotqa") != (
                args.benchmark == "longbench"
            ):
                raise ValueError("需要单份缓存的实测批次")
            stats[model] = (
                capacity_effects(path) if args.study == "capacity" else packed_effects(path)
            )
        elif args.study == "alternatives":
            if plan["study"] != "soft-alternatives" or (
                plan["subset"] in ("hotpotqa", "2wikimqa")
            ) != (args.benchmark == "longbench"):
                raise ValueError("需要软记忆的同预算校准对照")
            stats[model] = bridge_effects(path)
        elif args.study in ("matched", "gates"):
            expected = "matched-heads" if args.study == "matched" else "gate-heads"
            if plan["study"] != expected or (plan["subset"] in ("hotpotqa", "2wikimqa")) != (
                args.benchmark == "longbench"
            ):
                raise ValueError("需要相同评估集的逐头对照")
            stats[model] = matched_effects(path) if args.study == "matched" else gate_effects(path)
        elif args.study in ("bridge-pairs", "soft-pairs"):
            if (args.study == "bridge-pairs") != (plan["study"] == "reader-pairs") or (
                (plan.get("subset") in ("hotpotqa", "2wikimqa")) != (args.benchmark == "longbench")
            ):
                raise ValueError("迁移评估集或读者不一致")
            stats[model] = pair_effects(path)
        elif args.study == "bridge-heads":
            if plan["study"] != "reader-heads" or args.benchmark != "musique":
                raise ValueError("需要两种压缩器在 MuSiQue 上的逐头答案")
            stats[model] = hybrid_effects(path)
        elif args.study == "unrouted":
            if plan["study"] != "unrouted" or (plan["subset"] in ("hotpotqa", "2wikimqa")) != (
                args.benchmark == "longbench"
            ):
                raise ValueError("无路由的逐头输入不符")
            stats[model] = hybrid_effects(path)
        elif args.study == "bridge":
            if plan["study"] != "reader-transfer" or args.benchmark != "musique":
                raise ValueError("需要两种软压缩器的基座迁移结果")
            stats[model] = bridge_effects(path)
        elif args.study == "static":
            if plan["study"] != "static-memory" or (plan["subset"] in ("hotpotqa", "2wikimqa")) != (
                args.benchmark == "longbench"
            ):
                raise ValueError("全文预填的输入有误")
            stats[model] = static_effects(path, plan["subset"])
        elif args.study == "content":
            if plan["study"] != "soft-content" or (plan["subset"] in ("hotpotqa", "2wikimqa")) != (
                args.benchmark == "longbench"
            ):
                raise ValueError("软记忆内容替代的输入有误")
            stats[model] = content_effects(path, plan["subset"])
        elif args.study == "tokens":
            if plan["study"] != "soft-tokens" or (plan["subset"] in ("hotpotqa", "2wikimqa")) != (
                args.benchmark == "longbench"
            ):
                raise ValueError("按词对照输入有误")
            stats[model] = token_effects(path, plan["subset"])
        elif args.study == "heads":
            if (
                plan["study"] != "soft-heads"
                or plan["subset"] == "train"
                or (plan["subset"] in ("hotpotqa", "2wikimqa")) != (args.benchmark == "longbench")
            ):
                raise ValueError("逐头软记忆实验输入有误")
            stats[model] = head_effects(path, plan["subset"])
        elif args.study == "paragraph":
            if plan["study"] != "paragraph" or args.benchmark != "musique":
                raise ValueError("段内置换需要 MuSiQue")
            stats[model] = paragraph_effects(path)
        elif args.study == "orientation":
            if plan["study"] != "inverse-orientation" or args.benchmark != "musique":
                raise ValueError("需要 MuSiQue 逆置换实验")
            stats[model] = recipient_effects(path, plan["split"], True)
        elif args.study == "recipient":
            if plan["study"] != "recipient" or (plan["subset"] in ("hotpotqa", "2wikimqa")) != (
                args.benchmark == "longbench"
            ):
                raise ValueError("固定进出位置的受试头实验设置不符")
            stats[model] = recipient_effects(path, plan["subset"])
        elif args.study == "likelihood":
            if plan["study"] != "likelihood" or args.benchmark != "musique":
                raise ValueError("参考似然实验输入有误")
            stats[model] = likelihood_effects(path)
        elif args.study == "first-token":
            if (
                plan["study"] != "first-token"
                or plan["split"] != "dev"
                or args.benchmark != "musique"
            ):
                raise ValueError("首词交换需要完整 MuSiQue dev")
            stats[model] = first_token_effects(path)
        elif args.study == "phases":
            if plan["study"] != "phase-assignment" or args.benchmark != "musique":
                raise ValueError("需要阶段选位结果")
            stats[model] = phase_effects(path)
        elif args.study == "margin":
            if plan["study"] != "margin" or (plan["split"] == "test") != (
                args.benchmark == "longbench"
            ):
                raise ValueError("需要同头对分量限制交换的对应输入")
            stats[model] = margin_effects(path)
        elif args.study == "dominated":
            if plan["study"] != "dominated" or args.benchmark != "musique":
                raise ValueError("需要逐头注意力下降的单次交换")
            stats[model] = dominance_effects(path)
        elif args.study == "edits":
            if plan["study"] != "two-position" or args.benchmark != "musique":
                raise ValueError("需要相同模型的两位置交换")
            stats[model] = edit_effects(path)
        elif args.study == "extended":
            if (
                plan["study"] != "extended-factors"
                or plan["limit"] != 128
                or (plan["split"] == "test") != (args.benchmark == "longbench")
            ):
                raise ValueError("128 词元的三项分解需要对应基准的完整读出")
            stats[model] = factor_effects(path)
        elif args.study == "scale":
            if plan["study"] != "scale" or args.benchmark != "musique":
                raise ValueError("需要双卡 32B 复核")
            stats[model] = factor_effects(path)
        elif args.study == "spare":
            if plan["study"] != "spare" or args.benchmark != "musique":
                raise ValueError("需要各头独立预存和释放完整前缀后的重分配")
            stats[model] = spare_effects(path)
        elif args.study == "visibility-path":
            if plan["study"] != "visibility-path" or args.benchmark != "musique":
                raise ValueError("需要有限候选与完整读题的分解")
            stats[model] = visibility_effects(path)
        elif args.study == "partition":
            if plan["study"] != "partition" or args.benchmark != "musique":
                raise ValueError("需要每层一份的完整分配结果")
            stats[model] = partition_effects(path)
        elif args.study == "candidate":
            if plan["study"] != "candidate" or args.benchmark != "musique":
                raise ValueError("需要逐头及成对候选缓存读出")
            stats[model] = candidate_effects(path)
        elif args.study == "template":
            if plan["study"] != "template" or args.benchmark != "musique":
                raise ValueError("需要固定模板评估")
            stats[model] = template_effects(path)
        elif args.study == "minimax":
            if plan["study"] != "minimax" or args.benchmark != "musique":
                raise ValueError("需要最小亏空分配")
            stats[model] = minimax_effects(path)
        elif args.study == "coverage":
            if plan["study"] != "coverage" or args.benchmark != "musique":
                raise ValueError("覆盖约束使用 MuSiQue 配对题")
            stats[model] = coverage_effects(path)
        elif args.study in ("smoothing", "removal"):
            if plan["study"] != args.study or args.benchmark != "musique":
                raise ValueError("需要同题选位评分比较")
            stats[model] = scoring_effects(path)
        elif args.study in ("rank-factors", "wide-factors"):
            if plan["study"] != args.study or args.benchmark != "musique":
                raise ValueError("需要 MuSiQue 头内排名或预算对照")
            stats[model] = factor_effects(path)
        elif args.study == "factors":
            if plan["study"] != "three-factors" or (plan["split"] == "test") != (
                args.benchmark == "longbench"
            ):
                raise ValueError("需要三因素交叉实验")
            stats[model] = factor_effects(path)
        elif args.study == "budgets":
            if plan["study"] != "budget-visibility" or args.benchmark != "musique":
                raise ValueError("需要完整预算实验")
            stats[model] = budget_effects(path)
        elif args.study == "cycles":
            if plan["study"] != "cycle-evaluation" or args.benchmark != "musique":
                raise ValueError("需要三循环评估结果")
            stats[model] = cycle_effects(path)
        else:
            if plan["study"] != (
                "longbench-alignment" if args.benchmark == "longbench" else "alignment"
            ):
                raise ValueError("需要对齐干预结果")
            stats[model] = analyze(path)
    if not single:
        families = {
            "alignment": ("H1", "H2"),
            "likelihood": ("H1", "H2"),
            "bridge": ("complement", "mass"),
            "bridge-heads": ("layer", "mirror"),
            "bridge-pairs": (),
            "cycles": ("f1",),
            "phases": ("early_minus_answer",),
            "first-token": ("N_fixed", "F_fixed"),
            "recipient": ("free", "strict"),
            "orientation": ("strict",),
            "budgets": ("question_256", "replay_256"),
            "factors": ("assignment", "on_DD"),
            "scale": (),
            "rank-factors": ("assignment", "on_DD"),
            "wide-factors": ("on_DD", "gap"),
            "partition": ("donor", "replay", "free_Q", "free_R"),
            "coverage": ("anchor", "static", "free", "relax"),
            "smoothing": ("AP_before", "AP_after", "PF_before", "PF_after"),
            "removal": ("PV_on_PP", "PV_on_VV", "reduction_on_PP", "reduction_on_VV"),
            "template": ("RR", "TT", "mix"),
            "candidate": ("fixed", "pool", "constraint"),
            "visibility-path": ("state", "norm", "pool", "scope"),
            "spare": ("assignment", "counts", "positions"),
            "minimax": ("rank", "pooled"),
            "same-paper": ("assignment", "on_donor"),
            "external": ("task", "question", "paper", "template_assignment", "document_assignment"),
            "projection": ("first_matched", "later_matched", "first_home", "later_home"),
            "future": ("first0", "first10", "later0", "later10", "anchor"),
            "joint": ("fair", "split"),
            "storage": ("shared", "pool", "uniform"),
            "indexed": (),
            "edits": ("one_vs_random", "selected"),
            "dominated": ("heads", "heads_random"),
            "margin": ("f1", "flip"),
            "extended": (),
            "paragraph": ("within", "protected"),
        }
        tests = []
        for key in families[args.study]:
            family = [s[key] for s in stats.values()]
            if args.study == "wide-factors":
                family = [d["change"] for d in family]
            holm(family)
            tests.extend(family)
        if args.study in (
            "wide-factors",
            "partition",
            "template",
            "candidate",
            "visibility-path",
            "spare",
            "storage",
            "smoothing",
            "removal",
            "coverage",
            "future",
            "projection",
            "external",
        ):
            joint = [{"p": d["p"]} for d in tests]
            holm(joint)
            for d, x in zip(tests, joint, strict=True):
                d["all_holm"] = x["holm"]
        if args.study == "future":
            joint_request_analysis(args.input, stats)
        if args.study == "external":
            holm(
                d["answerable"]
                for r in stats.values()
                for d in r["intervention"]["effects"].values()
            )
        if args.study == "rank-factors":
            holm(s["assignment"]["change"] for s in stats.values())
        if args.study == "budgets":
            for key in ("on_replay", "allocation"):
                holm(s["cross_64"][key] for s in stats.values())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n")
    print(args.benchmark, len(stats), "models", args.output)


if __name__ == "__main__":
    main()
