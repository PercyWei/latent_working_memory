"""汇总全部题与各题群的统一探针指标和同题差值。"""

import argparse
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import fmean
from time import perf_counter

import numpy as np

from benchmarks.io import write_json

from .. import REGIONS, run_order_key
from ..runtime import write_markdown_report
from . import EXPERIMENT_ARTIFACT_ROOT


RECORD_COHORTS = ("answerable", "guard")
COHORTS = {"all": "全部", "answerable": "可答题", "guard": "不可答题"}
REGION_PREFIX = {
    "sink_or_system": "sys",
    "evidence_soft": "ev",
    "distractor_soft": "di",
    "question_suffix": "ques",
}
REGION_LABELS = {
    "sink_or_system": "系统区",
    "evidence_soft": "证据区",
    "distractor_soft": "干扰区",
    "question_suffix": "问题区",
}
SLICE_NAMES = ("L0", "L1", "L2", "L4–L6", "L7", "L8+")
QUES_H_METRICS = (
    "ques_h_norm", "ques_h_cosine_vs_d0", "ques_h_norm_ratio_vs_d0",
    "ques_h_attn_delta_cos_vs_d0", "ques_h_mlp_delta_cos_vs_d0",
    "ques_h_attn_delta_norm_ratio_vs_d0", "ques_h_mlp_delta_norm_ratio_vs_d0",
)
CONCENTRATION = (
    "di_c10", "di_r_eff", "di_top10_head_jaccard",
    "di_top10_bias_lift", "di_top10_residual_lift", "di_top10_session_boundary_rate",
    "di_top10_mean_rel_distance",
)


def _mean(values):
    present = [v for v in values if v is not None]
    return fmean(present) if present else None


def _difference(x, y):
    return x - y if x is not None and y is not None else None


def _concentration(di, weights, boundaries, last):
    """头内 Top-k 位置等权，头间按干扰注意力质量加权。"""
    positions = di["top10_position"]

    numerator = denominator = 0.0
    heads = zip(weights.tolist(), map(set, positions), strict=True)
    for (wa, a), (wb, b) in combinations(heads, 2):
        intersection = len(a & b)
        numerator += wa * wb * intersection / (len(a) + len(b) - intersection)
        denominator += wa * wb

    bias_lift = residual_lift = None
    if di["top10_bias_logit"] is not None:
        bias = np.asarray(di["top10_bias_logit"]).mean(axis=1) - di["head_mean_logit_bias_only"]
        total = np.asarray(di["top10_logit"]).mean(axis=1) - di["head_mean_logit"]
        bias_lift = float(weights @ bias)
        residual_lift = float(weights @ (total - bias))
    return {
        "di_c10": float(weights @ di["head_c10"]),
        "di_r_eff": float(weights @ di["head_r_eff"]),
        "di_top10_head_jaccard": numerator / denominator if denominator else None,
        "di_top10_bias_lift": bias_lift,
        "di_top10_residual_lift": residual_lift,
        "di_top10_session_boundary_rate": float(weights @ [
            sum(p in boundaries for p in head) / len(head) for head in positions
        ]),
        "di_top10_mean_rel_distance": float(weights @ (last - np.asarray(positions)).mean(axis=1)),
    }


def _layer_metrics(layer, boundaries, last):
    regions = layer["regions"]
    visible = {
        name: np.asarray(region["head_lse"]) for name, region in regions.items()
        if region["head_lse"] is not None
    }
    # 同一头内先合并四区分母。缺席或全遮蔽区域的质量为零，有效 logit 无定义。
    lse_all = np.logaddexp.reduce(list(visible.values()))
    mass = {name: np.exp(lse - lse_all) for name, lse in visible.items()}
    row = {key: layer[key] for key in (*QUES_H_METRICS, "post_o_norm_all")}
    for name in REGIONS:
        prefix = REGION_PREFIX[name]
        region = regions[name]
        row[f"{prefix}_h_cos_vs_l0"] = region["cos_to_l0"]
        for key in ("v_r_bias_raw", "post_o_norm"):
            row[f"{prefix}_{key}"] = region[key]
        row[f"{prefix}_mass"] = float(mass[name].mean()) if name in visible else 0.0
        eff = mean = gap = None
        if name in visible:
            lse = float(visible[name].mean())
            eff = lse - math.log(region["tokens"])
            mean = fmean(region["head_mean_logit"])
            gap = lse - math.log(region["eligible_tokens"]) - mean
        row[f"{prefix}_eff"] = eff
        row[f"{prefix}_mean_logit"] = mean
        row[f"{prefix}_jensen_gap"] = gap
    row["ev_minus_di_eff"] = _difference(row["ev_eff"], row["di_eff"])
    di = regions["distractor_soft"]
    row["di_v_r_bias_debias_mean"] = di["v_r_bias_debias_mean"]
    row.update(dict.fromkeys(("di_eff_bias_only", "di_mean_logit_bias_only", *CONCENTRATION)))
    if "distractor_soft" in visible:
        if di["head_lse_bias_only"] is not None:
            row["di_eff_bias_only"] = fmean(di["head_lse_bias_only"]) - math.log(di["tokens"])
            row["di_mean_logit_bias_only"] = fmean(di["head_mean_logit_bias_only"])
        a = mass["distractor_soft"]
        if a.sum() > 0:
            row.update(_concentration(di, a / a.sum(), boundaries, last))
    return row


def _read_records(path, expected):
    records = {name: {} for name in RECORD_COHORTS}
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            qid, cohort = row["question_id"], row["cohort"]
            if qid in seen or expected.get(qid) != cohort:
                raise ValueError(f"{path}: duplicate or unplanned question/cohort {qid}/{cohort}")
            seen.add(qid)
            layers = row["layers"]
            if not layers or any(layer["layer"] != i for i, layer in enumerate(layers)):
                raise ValueError(f"{path}: expected consecutive layers starting at L0 for {qid}")
            boundaries = {
                p for spans in row["session_spans"].values() if spans
                for p in (spans[0][0], spans[-1][1] - 1)
            }
            last = row["regions"]["question_suffix"][0][1] - 1
            records[cohort][qid] = [_layer_metrics(layer, boundaries, last) for layer in layers]
    if seen != expected.keys():
        raise ValueError(f"{path}: question IDs disagree with plan.json")
    present = {name: group for name, group in records.items() if group}
    combined = {qid: layers for group in present.values() for qid, layers in group.items()}
    return {"all": combined, **present} if present else {}


def _means(rows):
    return {key: _mean(row[key] for row in rows) for key in rows[0] if key != "layer"}


def _max_ques_h_norm_ratio(means):
    candidates = (row for row in means if row["ques_h_norm_ratio_vs_d0"] is not None)
    peak = max(candidates, key=lambda row: row["ques_h_norm_ratio_vs_d0"], default=None)
    return {"layer": peak["layer"], "value": peak["ques_h_norm_ratio_vs_d0"]} if peak else None


def _cohort(records, geometry=None, baseline=None):
    """同一运行内各条件以同一批题为准。先逐题配对作差，再跨题平均。"""
    observations = []
    for qid, layers in records.items():
        if baseline is not None:
            reference = baseline[qid]
            layers = [
                {key: _difference(value, b[key]) for key, value in a.items()}
                for a, b in zip(layers, reference, strict=True)
            ]
        observations.append(layers)

    means = []
    for i, group in enumerate(zip(*observations, strict=True)):
        row = {"layer": i, **_means(group)}
        if geometry is not None:
            row["ques_last_ln_h_pair_cos"] = geometry["ques_last_ln_h_pair_cos"][str(i)]
            row["ques_last_ln_h_erank_centered"] = geometry["ques_last_ln_h_erank_centered"][str(i)]
            for key in ("k_pre_rope_p_global", "k_pre_rope_erank_centered"):
                for region in REGIONS:
                    row[f"{REGION_PREFIX[region]}_{key}"] = geometry[key][str(i)][region]
            row["di_k_pre_rope_mean_cos_vs_text"] = geometry["k_pre_rope_mean_cos_vs_text"][str(i)]
        means.append(row)
    groups = (means[:1], means[1:2], means[2:3], means[4:7] if len(means) >= 7 else [],
              means[7:8], means[8:])
    stats = {
        "samples": len(records),
        "max_ques_h_norm_ratio": _max_ques_h_norm_ratio(means) if baseline is None else None,
        "layers": means,
        "slices": {label: _means(rows) if rows else None
                   for label, rows in zip(SLICE_NAMES, groups, strict=True)},
    }
    if geometry is not None:
        stats["final_last_ln_h_pair_cos"] = geometry["final_last_ln_h_pair_cos"]
        stats["final_last_ln_h_erank_centered"] = geometry["final_last_ln_h_erank_centered"]
        stats["final_hidden_pairs"] = geometry["final_hidden_pairs"]
    return stats


def _collect_run(root, directory, plan, result):
    run = str(directory.relative_to(root))
    geometry = json.loads((directory / "geometry.json").read_text(encoding="utf-8"))
    result["geometry"][run] = geometry
    lookup, records = {}, {}
    for name, condition in plan["conditions"].items():
        path = directory / name
        key = str(path.relative_to(root))
        lookup[condition["distractors"], condition["variant"]] = key
        records[key] = _read_records(path / "records.jsonl", plan["cohorts"])
        result["conditions"][key] = {
            "condition": condition,
            "cohorts": {
                cohort: _cohort(group, geometry["conditions"][name][cohort])
                for cohort, group in records[key].items()
            },
        }
    target = lookup.get(("all", "full"))
    for contrast, ref in (("full_minus_text", ("all", "text")), ("dall_minus_d0", (0, "full"))):
        if target is None or ref not in lookup:
            continue
        baseline = lookup[ref]
        result["paired"].append({
            "contrast": contrast, "target": target, "baseline": baseline,
            "cohorts": {
                cohort: _cohort(group, baseline=records[baseline][cohort])
                for cohort, group in records[target].items()
            },
        })


def _fmt(value):
    return "—" if value is None else f"{value:.4g}"


def _table(lines, headers, rows):
    lines.extend(("", "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)))
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)


def _label(c):
    return (f"{c['method']} · {c['checkpoint']} · {c['compression']} · {c['source']} "
            f"· D={c['distractors']} {c['variant']}")


def _phase_peak(layers):
    peaks = (
        (lift, i, slot) for i, layer in layers.items()
        for slot, lift in enumerate(layer["phase_lift"]) if lift is not None
    )
    return max(peaks, default=None)


def _geometry_report(lines, geometry):
    _table(lines, ["L0 区域", "token 数", "平均模长", "相对词表模长比", "子空间平均主夹角余弦"],
           ([label, row["tokens"], _fmt(row["mean_norm"]), _fmt(row["norm_ratio_vs_vocab"]),
             _fmt(row["subspace_cos_vs_vocab"])]
            for name, label in REGION_LABELS.items() if (row := geometry["l0_hidden"][name])))
    phase = geometry["distractor_phase_lift"]
    peak = _phase_peak(phase["layers"])
    if peak:
        lift, layer, slot = peak
        lines.extend(("", f"干扰区相位 {phase['phase_kind']} 的周期为 {phase['phase_period']}。"
                          f"最大质量与可见曝光之比为 {_fmt(lift)}，位于 L{layer} 的相位 {slot}。"))


def _report(summary):
    lines = [
        "逐题指标按有效题等权平均，切片内各层等权。破折号表示缺少有效观测。"
        "问题区 H 模长取该区各位置层输入 H_in 的 L2 模长均值。"
        "Attn 和 MLP 的写入量分别为问题区的残差流增量 ΔH_attn 和 ΔH_mlp。"
        "层输入与两项写入量均以同题 D=0 full 为基准，余弦按位置取平均，模长比取两侧平均模长之比。"
        "对各层末位归一化输入 H 和最终归一化后的末位输出 H，分别计算异题平均余弦与中心化有效秩。"
        "两项均排除零向量，有效题少于两题时均留空。余弦按异题对等权平均。"
        "有效秩为中心化协方差谱熵的指数，中心化后能量退化时留空。",
        "",
        "质量取各头平均。eff 为头均 log-sum-exp 减区域总位置数的自然对数，"
        "Jensen 差距则按可见位置数计算并扣除平均 logit。"
        "L0 几何与旋转位置编码（RoPE）前的 K 几何按题群合并全部位置计算。"
        "四区投影共用全序列注意力权重，全序列模长由四区输出向量合成后计算。",
        "",
        "干扰区仅偏置打分与 V 去偏使用排除跨折重复会话后的对侧折均值。"
        "集中度与 Top-10 归因按各头的干扰区质量加权，Jaccard 按两头的质量乘积加权。"
        "距离以 token 计，从问题区末位 T 向前计算。",
    ]
    if not summary["conditions"]:
        lines.extend(("", "尚无已完成的运行。"))
    for key, item in summary["conditions"].items():
        path = Path(key)
        geometry = summary["geometry"][str(path.parent)]
        condition = item["condition"]
        pool = condition.get("pool_checkpoint", condition["checkpoint"])
        lines.extend(("", f"## {_label(condition)}", "",
                      f"模型 `{condition['model']}`，可答题池 `{pool}`，"
                      f"词表平均模长为 {_fmt(geometry['vocab_baseline']['mean_norm'])}。"))
        for name, stats in item["cohorts"].items():
            lines.extend(("", f"### {COHORTS[name]} · {stats['samples']} 题", "",
                          f"最终归一化后的末位 H 中心化有效秩为 {_fmt(stats['final_last_ln_h_erank_centered'])}，"
                          f"异题平均余弦为 {_fmt(stats['final_last_ln_h_pair_cos'])}，"
                          f"共 {stats['final_hidden_pairs']} 个有效异题对。"))
            peak = stats["max_ques_h_norm_ratio"]
            if peak is not None:
                lines.append(f"相对 D=0 的峰值问题区 H 模长比为 {_fmt(peak['value'])}，"
                             f"位于 L{peak['layer']}。")
            _geometry_report(lines, geometry["conditions"][path.name][name])
            slices = [(label, row) for label, row in stats["slices"].items() if row is not None]
            _table(lines, ["层", "问题区 H 模长", "问题区 H 余弦", "问题区 H 模长比",
                           "Attn 写入余弦", "MLP 写入余弦", "Attn 写入模长比", "MLP 写入模长比",
                           "末位归一化输入 H 有效秩", "末位归一化输入 H 异题余弦", "全序列投影模长"],
                   ([label, *[_fmt(row[k]) for k in QUES_H_METRICS],
                     _fmt(row["ques_last_ln_h_erank_centered"]), _fmt(row["ques_last_ln_h_pair_cos"]),
                     _fmt(row["post_o_norm_all"])]
                    for label, row in slices))
            _table(lines, ["层", "区域", "与 L0 余弦", "K 均值能量占比", "K 中心有效秩",
                           "质量", "eff", "平均 logit", "Jensen 差距", "V 偏置比", "投影模长"],
                   ([label, region, *[_fmt(row[f"{REGION_PREFIX[r]}_{k}"]) for k in (
                       "h_cos_vs_l0", "k_pre_rope_p_global", "k_pre_rope_erank_centered",
                       "mass", "eff", "mean_logit", "jensen_gap", "v_r_bias_raw", "post_o_norm",
                   )]] for label, row in slices for r, region in REGION_LABELS.items()))
            if any(row["di_v_r_bias_raw"] is not None for _, row in slices):
                _table(lines, ["层", "证据区减干扰区 eff", "干扰区 K 均值与 text 余弦",
                               "仅偏置 eff", "仅偏置平均 logit", "干扰区 V 去偏比"],
                       ([label, *[_fmt(row[k]) for k in (
                           "ev_minus_di_eff", "di_k_pre_rope_mean_cos_vs_text", "di_eff_bias_only",
                           "di_mean_logit_bias_only", "di_v_r_bias_debias_mean",
                       )]] for label, row in slices))
            if any(row["di_c10"] is not None for _, row in slices):
                _table(lines, ["层", "C10", "有效比例", "Jaccard", "偏置增量", "残差增量",
                               "边界率", "距离"],
                       ([label, *[_fmt(row[k]) for k in CONCENTRATION]] for label, row in slices))

    if summary["paired"]:
        lines.extend(("", "## 同题配对", "", "按同题、同层计算目标减基准，再对有效差值取均值。"))
    for pair in summary["paired"]:
        target = _label(summary["conditions"][pair["target"]]["condition"])
        base = summary["conditions"][pair["baseline"]]["condition"]
        lines.extend(("", f"### {target} − D={base['distractors']} {base['variant']}"))
        _table(lines, ["题群", "配对数", "层", "Δ问题区 H 模长", "Δ问题区 H 余弦",
                       "Δ证据区质量", "Δ干扰区质量", "Δ证据区 eff", "Δ干扰区 eff",
                       "Δ全序列投影模长", "ΔC10"],
               ([COHORTS[name], stats["samples"], label,
                 *[_fmt(row[k]) for k in ("ques_h_norm", "ques_h_cosine_vs_d0", "ev_mass",
                                          "di_mass", "ev_eff", "di_eff", "post_o_norm_all", "di_c10")]]
                for name, stats in pair["cohorts"].items()
                for label, row in stats["slices"].items() if row is not None))

    if summary["incomplete_runs"]:
        lines.extend(("", "## 未完成运行", ""))
        lines.extend(f"- `{name}`" for name in summary["incomplete_runs"])
    return "\n".join(lines) + "\n"


def collect(input_root=EXPERIMENT_ARTIFACT_ROOT) -> dict:
    root = Path(input_root)
    result = {"conditions": {}, "geometry": {}, "paired": [], "incomplete_runs": []}
    directories = {p.parent for file in ("plan.json", "done.json") for p in root.rglob(file)}
    ready = []
    for directory in sorted(directories):
        run = str(directory.relative_to(root))
        if not all((directory / name).is_file() for name in ("plan.json", "done.json", "geometry.json")):
            result["incomplete_runs"].append(run)
            continue
        plan = json.loads((directory / "plan.json").read_text(encoding="utf-8"))
        if not all((directory / name / file).is_file() for name in plan["conditions"]
                   for file in ("condition.json", "records.jsonl")):
            result["incomplete_runs"].append(run)
            continue
        ready.append((directory, plan))
    ready.sort(key=lambda item: run_order_key(
        str(item[0].relative_to(root)),
        next(iter(item[1]["conditions"].values()), item[1]),
    ))
    for directory, plan in ready:
        _collect_run(root, directory, plan, result)
    return result


def summarize(input_root=EXPERIMENT_ARTIFACT_ROOT):
    started = perf_counter()
    root = Path(input_root)
    result = collect(root)
    output = root / "report"
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "summary.json", result)
    write_markdown_report(output / "report.md", "exp7p_四区统一探针诊断", _report(result))
    count = sum(c["cohorts"]["all"]["samples"] for c in result["conditions"].values())
    print(f"统一诊断 {root} | 完成 {len(result['geometry'])} 个运行、{len(result['conditions'])} "
          f"个条件、{count} 条记录 | 未完成 {len(result['incomplete_runs'])} 个运行 | "
          f"{perf_counter() - started:.1f}s | {output}", flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=EXPERIMENT_ARTIFACT_ROOT)
    args = parser.parse_args(argv)
    summarize(args.input_root)


if __name__ == "__main__":
    main()
