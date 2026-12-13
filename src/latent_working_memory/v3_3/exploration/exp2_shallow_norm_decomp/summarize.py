"""汇总逐层几何、同题 full/text 对数归因及 L6 → L7 跳变。"""

import argparse
from collections import defaultdict
from datetime import datetime
import json
import math
from pathlib import Path
from statistics import fmean
from zoneinfo import ZoneInfo

from benchmarks.io import write_json

from .. import REGIONS
from . import EXPERIMENT_ARTIFACT_ROOT


FACTORS = ("b", "g", "c")
REGION_LABELS = ("系统头", "证据", "干扰", "问题后缀")


def _mean(values):
    present = [value for value in values if value is not None]
    return fmean(present) if present else None


def _read_records(path):
    records = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            qid = row["question_id"]
            layers = {layer["layer"]: layer for layer in row["layers"]}
            if qid in records or not layers or len(layers) != len(row["layers"]):
                raise ValueError(f"{path}: duplicate question or missing/duplicate layers for {qid}")
            records[qid] = layers
    if not records:
        raise ValueError(f"{path}: no records")
    return records


def _is_scalar_field(key, value):
    return (key != "layer" and not key.startswith(("head_", "kv_head_"))
            and not isinstance(value, (dict, list)))


def _scalar_means(rows):
    return {key: _mean(row[key] for row in rows) for key, val in rows[0].items()
            if _is_scalar_field(key, val)}


def _layer_mean(layers):
    regions = {}
    for region in REGIONS:
        rows = [layer["regions"][region] for layer in layers if layer["regions"][region] is not None]
        regions[region] = _scalar_means(rows) if rows else None
    return {**_scalar_means(layers), "regions": regions}


def _scalar_delta(a, b):
    return {key: val - b[key] if val is not None and b[key] is not None else None
            for key, val in a.items() if _is_scalar_field(key, val)}


def _layer_delta(a, b):
    regions = {}
    for name in REGIONS:
        x, y = a["regions"][name], b["regions"][name]
        regions[name] = _scalar_delta(x, y) if x is not None and y is not None else None
    return {**_scalar_delta(a, b), "regions": regions}


def _condition_summary(condition, records):
    by_layer = defaultdict(list)
    jumps = []
    for layers in records.values():
        for index, layer in layers.items():
            by_layer[index].append(layer)
        if 6 in layers and 7 in layers:
            jumps.append(_layer_delta(layers[7], layers[6]))
    layers = [{"layer": index, **_layer_mean(group)} for index, group in sorted(by_layer.items())]
    deep = [layer for layer in layers if layer["layer"] >= 8]
    return {
        "condition": condition,
        "samples": len(records),
        "layers": layers,
        "l8_plus": _layer_mean(deep) if deep else None,
        "l6_to_l7": _layer_mean(jumps) if jumps else None,
    }


def _factor_pairs(pairs):
    if not pairs:
        return None
    log_keys = (*FACTORS, "post_o_norm")
    positive = [(a, b) for a, b in pairs if all(a[key] > 0 and b[key] > 0 for key in log_keys)]
    deltas = {key: _mean(math.log(a[key]) - math.log(b[key]) for a, b in positive)
              for key in log_keys}
    return {
        "pairs": len(pairs),
        "positive_pairs": len(positive),
        "post_o_ratio": math.exp(deltas["post_o_norm"]) if positive else None,
        "factor_ratio": math.exp(math.fsum(deltas[key] for key in FACTORS)) if positive else None,
        **{f"delta_ln_{key}": val for key, val in deltas.items()},
        **{f"{share}_{variant}": fmean(pair[side][share] for pair in pairs)
           for share in ("top1_head_share", "top4_head_share")
           for side, variant in enumerate(("full", "text"))},
    }


def _paired_comparisons(conditions, observations):
    lookup = {(Path(name).parent, c["condition"]["distractors"], c["condition"]["variant"]): name
              for name, c in conditions.items()}
    comparisons = []
    for name, result in conditions.items():
        condition = result["condition"]
        if condition["variant"] != "full":
            continue
        other = lookup.get((Path(name).parent, condition["distractors"], "text"))
        if other is None:
            continue
        a, b = observations[name], observations[other]
        by_layer = defaultdict(lambda: defaultdict(list))
        for qid in sorted(a.keys() & b.keys()):
            for index in sorted(a[qid].keys() & b[qid].keys()):
                for region in REGIONS:
                    x = a[qid][index]["regions"][region]
                    y = b[qid][index]["regions"][region]
                    if x is not None and y is not None:
                        by_layer[index][region].append((x, y))
        shallow = (4, 5, 6)
        comparisons.append({
            "full": name,
            "text": other,
            "layers": [{"layer": index, "regions": {name: _factor_pairs(pairs[name])
                                                    for name in REGIONS}}
                       for index, pairs in sorted(by_layer.items())],
            "l4_l6": {"regions": {region: _factor_pairs([pair for i in shallow
                                                        for pair in by_layer[i][region]])
                                  for region in REGIONS}}
            if all(i in by_layer for i in shallow) else None,
        })
    return comparisons


def _fmt(value):
    return "—" if value is None else f"{value:.4g}"


def _table(lines, headers, rows):
    lines.extend(("", "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)))
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")


def _condition_label(c, paired=False):
    label = f"{c['compression']} · {c['source']} · D={c['distractors']}"
    return label if paired else f"{label} · {c['variant']}"


def _region_values(layer, region, *metrics):
    values = layer["regions"][region]
    return "/".join(_fmt(values[key]) for key in metrics) if values is not None else "—"


def _layer_rows(condition, first, last, extra_label, extra_key):
    yield from ((f"L{layer['layer']}", layer) for layer in condition["layers"]
                if first <= layer["layer"] <= last)
    extra = condition[extra_key]
    if extra is not None:
        yield extra_label, extra


def _report(summary):
    lines = [
        "层号从 0 开始。各层对题目取算术均值，L8+ 对 L8 及后续各层等权平均。"
        "破折号表示该指标缺少观测。",
    ]
    groups = defaultdict(dict)
    for path, result in summary["conditions"].items():
        c = result["condition"]
        groups[(c["method"], c["checkpoint"])][path] = result
    if not groups:
        lines.extend(("", "尚无已完成的条件。"))
    for (method, checkpoint), conditions in sorted(groups.items()):
        lines.extend(("", f"## {method} · {checkpoint}", "", "### 逐层关键总览", "",
                      "四区单元格依次为区域残差 L2、注意力占比 A 和区域投影后 L2。"))
        _table(lines, ["条件", "题数", "层", "整体投影前 L2", "整体投影后 L2", *REGION_LABELS,
                       "干扰 S / R", "干扰无权 V 模长 / 方向比"],
               [[_condition_label(item["condition"]), str(item["samples"]), label,
                 _fmt(layer["total_pre_o_norm"]), _fmt(layer["total_post_o_norm"]),
                 *[_region_values(layer, name, "residual_norm", "mass", "post_o_norm")
                   for name in REGIONS],
                 _region_values(layer, "distractor_soft", "s_attn", "r_attn"),
                 _region_values(layer, "distractor_soft", "unweighted_v_norm", "unweighted_r_bias")]
                for item in conditions.values()
                for label, layer in _layer_rows(item, 0, 8, "L8+", "l8_plus")])

        lines.extend(("", "### Full / text 同题因子归因", "",
                      "倍率为投影后 L2 的 full/text 几何均值。对每个同题同层对先计算对数差，"
                      "再对两侧模长和三因子均为正的配对取均值。因子乘积倍率等于三项平均对数差"
                      "之和的指数。L4–L6 行将三层的配对观测合并。头占比按 full/text 顺序显示。"))
        pair_rows = []
        for pair in summary["paired"]:
            if pair["full"] not in conditions:
                continue
            condition = conditions[pair["full"]]["condition"]
            for label, layer in _layer_rows(pair, 4, 7, "L4–L6", "l4_l6"):
                for key, region in zip(REGIONS, REGION_LABELS, strict=True):
                    values = layer["regions"][key]
                    if values is not None:
                        pair_rows.append([
                            _condition_label(condition, paired=True), label, region,
                            f"{values['positive_pairs']}/{values['pairs']}",
                            *[_fmt(values[k]) for k in ("post_o_ratio", "factor_ratio", "delta_ln_b",
                                                        "delta_ln_g", "delta_ln_c")],
                            *["/".join(_fmt(values[f"{k}_head_share_{v}"]) for v in ("full", "text"))
                              for k in ("top1", "top4")],
                        ])
        if pair_rows:
            _table(lines, ["条件", "层", "区域", "有效/全部配对", "输出倍率", "因子乘积倍率",
                           "Δln B", "Δln G", "Δln C", "Top 1", "Top 4"], pair_rows)
        elif all(item["condition"].get("lclm_mode") == "full_context" for item in conditions.values()):
            lines.append("full_context 直接使用原始正文，仅测量 full 条件。")
        else:
            lines.append("目标层暂无同时完成的 full / text 观测。")

        lines.extend(("", "### L6 → L7 跳变与 Q 漂移", "",
                      "四区单元格依次为 LSE 和逐词有效 logit。L7−L6 使用同题两层均可观测的值。"))
        _table(lines, ["条件", "层", "整体 LSE", *REGION_LABELS, "干扰投影 L2", "Q 逐位置漂移余弦",
                       "T 漂移余弦", "Q 模长比", "Q 内部余弦"],
               [[_condition_label(item["condition"]), label, _fmt(layer["lse_all"]),
                 *[_region_values(layer, name, "lse", "eff_per_token_logit") for name in REGIONS],
                 _region_values(layer, "distractor_soft", "post_o_norm"),
                 *[_fmt(layer[key]) for key in ("q_drift_cosine_mean", "q_drift_cosine_last",
                                                "q_norm_ratio_vs_d0", "q_intra_cosine")]]
                for item in conditions.values()
                for label, layer in _layer_rows(item, 4, 8, "L7−L6", "l6_to_l7")])
    if summary["incomplete_conditions"]:
        lines.extend(("", "## 未完成条件", "",
                      "以下条件缺少 condition.json、records.jsonl 或运行级 done.json，已跳过。", ""))
        lines.extend(f"- `{name}`" for name in summary["incomplete_conditions"])
    return "\n".join(lines) + "\n"


def _write_report(path, body):
    now = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d %H:%M:%S Asia/Shanghai")
    title = f"# {now[:8]}_exp2_浅层输出模长与方向同向性分解"
    created = f"创建时间：{now}"
    if path.exists():
        title, created, _, old_body = path.read_text(encoding="utf-8").split("\n\n", 3)
        if body == old_body:
            return
    temporary = path.with_suffix(".md.tmp")
    temporary.write_text(f"{title}\n\n{created}\n\n最后修订时间：{now}\n\n{body}", encoding="utf-8")
    temporary.replace(path)


def summarize(input_root):
    root = Path(input_root)
    directories = {path.parent for path in root.rglob("condition.json")}
    for path in root.rglob("plan.json"):
        plan = json.loads(path.read_text(encoding="utf-8"))
        directories.update(path.parent / name for name in plan["conditions"])
    conditions, observations, incomplete = {}, {}, []
    for directory in sorted(directories):
        name = str(directory.relative_to(root))
        config, records = directory / "condition.json", directory / "records.jsonl"
        if not all(path.is_file() for path in (config, records, directory.parent / "done.json")):
            incomplete.append(name)
            continue
        observations[name] = _read_records(records)
        condition = json.loads(config.read_text(encoding="utf-8"))
        conditions[name] = _condition_summary(condition, observations[name])

    def sweep_order(item):
        name, result = item
        c = result["condition"]
        return Path(name).parent, c["distractors"] == "all", c["distractors"], c["variant"]

    conditions = dict(sorted(conditions.items(), key=sweep_order))
    summary = {"conditions": conditions, "paired": _paired_comparisons(conditions, observations),
               "incomplete_conditions": incomplete}
    output = root / "report"
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "summary.json", summary)
    _write_report(output / "report.md", _report(summary))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=EXPERIMENT_ARTIFACT_ROOT)
    args = parser.parse_args(argv)
    summarize(args.input_root)


if __name__ == "__main__":
    main()
