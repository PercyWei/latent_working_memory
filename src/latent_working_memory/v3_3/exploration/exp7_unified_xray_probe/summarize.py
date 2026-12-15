"""汇总全部题与各题群的统一探针指标和同题差值，可联动 exp1 行为结果。"""

import argparse
from datetime import datetime, timedelta, timezone
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import fmean
from time import perf_counter
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np

from benchmarks.io import write_json

from .. import REGIONS
from . import EXPERIMENT_ARTIFACT_ROOT


RECORD_COHORTS = ("answerable", "guard")
COHORTS = {"all": "全部", "answerable": "可答题", "guard": "不可答题"}
SOFT_REGIONS = {"evidence_soft": "证据", "distractor_soft": "干扰"}
SLICE_NAMES = ("L0", "L1", "L2", "L4–L6", "L7", "L8+")
ARTIFACT_NAMES = ("plan.json", "done.json", "geometry.json", "condition.json", "records.jsonl")
Q_METRICS = (
    "q_norm", "q_drift_cosine_mean", "q_norm_ratio_vs_d0",
    "q_norm_step_ratio", "q_norm_rel_step_ratio",
)
DI_METRICS = ("post_o_norm", "cos_to_l0", "v_r_bias_raw", "v_r_bias_debias_mean")
CONCENTRATION = (
    "c1", "c5", "c10", "delta_lse_drop10", "r_eff", "n_eff", "top10_head_jaccard",
    "top10_bias_lift", "top10_residual_lift", "top10_session_boundary_rate",
    "top10_mean_rel_distance",
)
BEHAVIOR = (
    "samples", "first_eos_rate", "repetition_rate", "delta_eos", "refusal_rate",
    "judge_accuracy", "judged_samples", "local_token_f1",
)


def _mean(values):
    present = [v for v in values if v is not None]
    return fmean(present) if present else None


def _difference(x, y):
    return x - y if x is not None and y is not None else None


def _concentration(di, weights, boundaries, last):
    """头内 Top-k 位置等权，头间按干扰注意力质量加权。"""
    positions = di["top10_position"]
    logit = np.asarray(di["top10_logit"])
    top_p = np.exp(logit - np.asarray(di["head_lse"])[:, None])
    c10 = np.asarray(di["head_c10"])
    r_eff = float(weights @ di["head_r_eff"])

    numerator = denominator = 0.0
    heads = zip(weights.tolist(), map(set, positions), strict=True)
    for (wa, a), (wb, b) in combinations(heads, 2):
        intersection = len(a & b)
        numerator += wa * wb * intersection / (len(a) + len(b) - intersection)
        denominator += wa * wb

    bias_lift = residual_lift = None
    if di["top10_bias_logit"] is not None:
        bias = np.asarray(di["top10_bias_logit"]).mean(axis=1) - di["head_mean_logit_bias_only"]
        total = logit.mean(axis=1) - di["head_mean_logit"]
        bias_lift = float(weights @ bias)
        residual_lift = float(weights @ (total - bias))
    return {
        "c1": float(weights @ top_p[:, 0]),
        "c5": float(weights @ top_p[:, :5].sum(axis=1)),
        "c10": float(weights @ c10),
        "delta_lse_drop10": float(weights @ -np.log(np.maximum(1 - c10, 1e-12))),
        "r_eff": r_eff,
        "n_eff": di["eligible_tokens"] * r_eff,
        "top10_head_jaccard": numerator / denominator if denominator else None,
        "top10_bias_lift": bias_lift,
        "top10_residual_lift": residual_lift,
        "top10_session_boundary_rate": float(weights @ [
            sum(p in boundaries for p in head) / len(head) for head in positions
        ]),
        "top10_mean_rel_distance": float(weights @ (last - np.asarray(positions)).mean(axis=1)),
    }


def _layer_metrics(layer, boundaries, last):
    regions = layer["regions"]
    visible = {
        name: np.asarray(region["head_lse"]) for name, region in regions.items()
        if region is not None and region["head_lse"] is not None
    }
    # 同一头内先合并四区分母。缺席或全遮蔽区域的质量为零，有效 logit 无定义。
    lse_all = np.logaddexp.reduce(list(visible.values()))
    mass = {name: np.exp(lse - lse_all) for name, lse in visible.items()}
    row = {key: layer[key] for key in ("q_norm", "q_drift_cosine_mean", "q_norm_ratio_vs_d0")}
    row["lse_all"] = float(lse_all.mean())
    for name in REGIONS:
        row[f"mass_{name}"] = float(mass[name].mean()) if name in visible else 0.0
        row[f"eff_{name}"] = (
            float(visible[name].mean()) - math.log(regions[name]["tokens"])
            if name in visible else None
        )
    row["core_minus_di_eff"] = _difference(row["eff_evidence_soft"], row["eff_distractor_soft"])
    di = regions["distractor_soft"]
    row.update({key: di[key] if di else None for key in DI_METRICS})
    row.update(dict.fromkeys((
        "mean_logit", "jensen_gap", "di_eff_bias_only", "mean_logit_bias_only", *CONCENTRATION,
    )))
    if "distractor_soft" in visible:
        row["mean_logit"] = fmean(di["head_mean_logit"])
        row["jensen_gap"] = (
            fmean(di["head_lse"]) - math.log(di["eligible_tokens"]) - row["mean_logit"]
        )
        if di["head_lse_bias_only"] is not None:
            row["di_eff_bias_only"] = fmean(di["head_lse_bias_only"]) - math.log(di["tokens"])
            row["mean_logit_bias_only"] = fmean(di["head_mean_logit_bias_only"])
        a = mass["distractor_soft"]
        if a.sum() > 0:
            row.update(_concentration(di, a / a.sum(), boundaries, last))
    return row


def _step_ratios(rows):
    for i, row in enumerate(rows):
        if i == 0:
            row["q_norm_step_ratio"] = None
            row["q_norm_rel_step_ratio"] = None
            continue
        prev = rows[i - 1]
        row["q_norm_step_ratio"] = (
            row["q_norm"] / prev["q_norm"]
            if row["q_norm"] is not None and prev["q_norm"] else None
        )
        row["q_norm_rel_step_ratio"] = (
            row["q_norm_ratio_vs_d0"] / prev["q_norm_ratio_vs_d0"]
            if row["q_norm_ratio_vs_d0"] is not None and prev["q_norm_ratio_vs_d0"] else None
        )
    return rows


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
            records[cohort][qid] = _step_ratios([
                _layer_metrics(layer, boundaries, last) for layer in layers
            ])
    if seen != expected.keys():
        raise ValueError(f"{path}: question IDs disagree with plan.json")
    present = {name: group for name, group in records.items() if group}
    combined = {qid: layers for group in present.values() for qid, layers in group.items()}
    return {"all": combined, **present} if present else {}


def _means(rows):
    return {key: _mean(row[key] for row in rows) for key in rows[0] if key != "layer"}


def _max_rel_step(means):
    candidates = [
        {"layer": row["layer"], "value": row["q_norm_rel_step_ratio"]}
        for row in means[1:] if row["q_norm_rel_step_ratio"] is not None
    ]
    return max(candidates, key=lambda item: item["value"]) if candidates else None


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
            for region, value in geometry["k_pre_rope_p_global"][str(i)].items():
                row[f"k_pre_rope_p_global_{region}"] = value
            for region, value in geometry["k_pre_rope_erank_centered"][str(i)].items():
                row[f"k_pre_rope_erank_centered_{region}"] = value
            row["k_pre_rope_mean_cos_vs_text"] = geometry["k_pre_rope_mean_cos_vs_text"][str(i)]
        means.append(row)
    groups = (means[:1], means[1:2], means[2:3], means[4:7] if len(means) >= 7 else [],
              means[7:8], means[8:])
    return {
        "samples": len(records),
        "max_q_norm_rel_step": _max_rel_step(means) if baseline is None else None,
        "layers": means,
        "slices": {label: _means(rows) if rows else None
                   for label, rows in zip(SLICE_NAMES, groups, strict=True)},
    }


def _collect_run(root, directory, result):
    run = str(directory.relative_to(root))
    if not all((directory / name).is_file() for name in ("plan.json", "done.json", "geometry.json")):
        result["incomplete_runs"].append(run)
        return
    plan = json.loads((directory / "plan.json").read_text(encoding="utf-8"))
    if not all((directory / name / file).is_file() for name in plan["conditions"]
               for file in ("condition.json", "records.jsonl")):
        result["incomplete_runs"].append(run)
        return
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


def _behavior_key(c):
    return (
        c["method"], c["model"], c["checkpoint"], c["compression"], c["ratio"],
        c.get("lclm_mode"), c.get("pool_checkpoint", c["checkpoint"]),
        c["source"], c["distractors"], c["variant"],
    )


def _exp1_behavior(path, conditions):
    matching = {_behavior_key(item["condition"]) for item in conditions.values()}
    behavior = {}
    for name, run in json.loads(Path(path).read_text(encoding="utf-8"))["runs"].items():
        c = run["condition"]
        if (c["benchmark"] != "longmemeval" or c["position"] != "chronological"
                or c["gamma"] != 0 or c["demean"] or _behavior_key(c) not in matching):
            continue
        behavior[name] = {
            "condition": c,
            "cohorts": {
                cohort: {field: stats[field] for field in BEHAVIOR}
                for cohort, stats in run["cohorts"].items() if cohort in RECORD_COHORTS
            },
        }
    return behavior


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
    _table(lines, ["L0 区域", "token 数", "平均模长", "相对词表模长比", "平均主夹角（°）"],
           ([label, row["tokens"], _fmt(row["mean_norm"]), _fmt(row["norm_ratio_vs_vocab"]),
             _fmt(row["subspace_angle_mean_vs_vocab"])]
            for name, label in SOFT_REGIONS.items() if (row := geometry["l0_hidden"][name])))
    phase = geometry["distractor_phase_lift"]
    peak = _phase_peak(phase["layers"])
    if peak:
        lift, layer, slot = peak
        lines.extend(("", f"干扰相位 {phase['phase_kind']} 的周期为 {phase['phase_period']}。"
                          f"最大质量与可见曝光之比为 {_fmt(lift)}，位于 L{layer} 的相位 {slot}。"))


def _report(summary):
    lines = [
        "汇总提供全部题（每题等权）以及可答题、不可答题各自的结果。"
        "逐层按题等权平均，L4–L6 和 L8+ 对相应层等权平均。"
        "破折号表示没有有效观测。Q 漂移余弦和模长比均以同题 D=0 full 为基准。",
        "",
        "四区依次为系统、证据、干扰和问题后缀。质量取各头平均，eff 为头均 LSE 减区域总长度的"
        "自然对数。Jensen 差距的长度仅计入可见位置。RoPE 前 K 几何按题群汇总各区全部 token。"
        "K 中心有效秩为去均值后协方差矩阵的谱熵指数，逐 KV 头平均。干扰区 K 均值余弦"
        "比较 `full` 与同 D 的 `text` 对照，也逐 KV 头平均。"
        "V 去偏与 K 偏置打分使用对侧折排除重叠会话后的均值。",
        "",
        "集中度与位置归因先按各头分给干扰区的注意力质量加权，再跨题平均。Jaccard 用两头"
        "质量的乘积加权。每头取至多 10 个可见高分位置，头内等权。偏置和残差提升均相对该头"
        "可见干扰区均值计算。会话边界指首末位置，距离为问题末位 T 与位置 j 的 token 差 T−j。",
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
            peak = stats.get("max_q_norm_rel_step")
            peak_text = (
                f"相对 D=0 的最大相邻层 Q 模长跳变比为 {_fmt(peak['value'])}，位于 L{peak['layer'] - 1}→L{peak['layer']}。"
                if peak is not None else "相对 D=0 的最大相邻层 Q 模长跳变比为 —。"
            )
            lines.extend(("", f"### {COHORTS[name]} · {stats['samples']} 题", "", peak_text))
            _geometry_report(lines, geometry["conditions"][path.name][name])
            slices = [(label, row) for label, row in stats["slices"].items() if row is not None]
            _table(lines, ["层", "Q 模长", "Q 漂移余弦", "Q 模长比", "Q 邻层比 / 相对跳变",
                           "干扰残差与 L0 余弦", "证据 / 干扰 K 全局占比", "证据 / 干扰 K 中心秩",
                           "干扰 K 均值与 text 余弦", "干扰投影后模长", "V 偏置比 原始 / 去偏"],
                   ([label, *[_fmt(row[k]) for k in ("q_norm", "q_drift_cosine_mean", "q_norm_ratio_vs_d0")],
                     f"{_fmt(row['q_norm_step_ratio'])} / {_fmt(row['q_norm_rel_step_ratio'])}",
                     _fmt(row["cos_to_l0"]),
                     " / ".join(_fmt(row[f"k_pre_rope_p_global_{r}"]) for r in SOFT_REGIONS),
                     " / ".join(_fmt(row[f"k_pre_rope_erank_centered_{r}"]) for r in SOFT_REGIONS),
                     _fmt(row["k_pre_rope_mean_cos_vs_text"]),
                     _fmt(row["post_o_norm"]),
                     f"{_fmt(row['v_r_bias_raw'])} / {_fmt(row['v_r_bias_debias_mean'])}"]
                    for label, row in slices))
            _table(lines, ["层", "四区质量", "四区 eff", "证据减干扰 eff", "干扰平均 logit",
                           "Jensen 差距", "仅偏置 eff", "仅偏置平均 logit"],
                   ([label, *[" / ".join(_fmt(row[f"{key}_{r}"]) for r in REGIONS)
                              for key in ("mass", "eff")],
                     *[_fmt(row[k]) for k in ("core_minus_di_eff", "mean_logit", "jensen_gap",
                                              "di_eff_bias_only", "mean_logit_bias_only")]]
                    for label, row in slices))
            if any(row["c1"] is not None for _, row in slices):
                _table(lines, ["层", "C1", "C5", "C10", "移除前十 ΔLSE", "有效比例", "有效数",
                               "Jaccard", "偏置提升", "残差提升", "边界率", "距离"],
                       ([label, *[_fmt(row[k]) for k in CONCENTRATION]] for label, row in slices))

    if summary["paired"]:
        lines.extend(("", "## 同题配对", "", "各列按同题、同层的目标减基准计算，再对有效差值取均值。"))
    for pair in summary["paired"]:
        target = _label(summary["conditions"][pair["target"]]["condition"])
        base = summary["conditions"][pair["baseline"]]["condition"]
        lines.extend(("", f"### {target} − D={base['distractors']} {base['variant']}"))
        _table(lines, ["题群", "配对数", "层", "ΔQ 模长", "ΔQ 余弦", "Δ证据质量", "Δ干扰质量",
                       "Δ证据 eff", "Δ干扰 eff", "Δ干扰投影后模长", "ΔC10"],
               ([COHORTS[name], stats["samples"], label,
                 *[_fmt(row[k]) for k in ("q_norm", "q_drift_cosine_mean", "mass_evidence_soft",
                                          "mass_distractor_soft", "eff_evidence_soft",
                                          "eff_distractor_soft", "post_o_norm", "c10")]]
                for name, stats in pair["cohorts"].items()
                for label, row in stats["slices"].items() if row is not None))

    if summary["exp1_behavior"]:
        lines.extend(("", "## exp1 行为对照", "",
                      "仅列同题池与同设置下按时间顺序、未经干预的 LongMemEval 条件。"
                      "题数沿用 exp1 各题群的实际统计，未与探针逐题配对。exp1 的 text 按干扰区整体替换。"))
        _table(lines, ["步骤", "条件", "题群", "题数", "空串率", "复读率", "ΔEOS", "模板拒答率",
                       "裁判准确率", "已裁数", "参考 F1"],
               ([run["condition"]["step"], _label(run["condition"]), COHORTS[name],
                 *[_fmt(stats[k]) for k in BEHAVIOR]]
                for run in summary["exp1_behavior"].values()
                for name, stats in run["cohorts"].items()))
    if summary["incomplete_runs"]:
        lines.extend(("", "## 未完成运行", ""))
        lines.extend(f"- `{name}`" for name in summary["incomplete_runs"])
    return "\n".join(lines) + "\n"


def _write_report(path, body):
    try:
        zone = ZoneInfo("Asia/Shanghai")
    except ZoneInfoNotFoundError:
        zone = timezone(timedelta(hours=8))
    now = datetime.now(zone).strftime("%Y%m%d %H:%M:%S Asia/Shanghai")
    title = f"# {now[:8]}_exp7_统一探针诊断"
    created = f"创建时间：{now}"
    if path.exists():
        title, created, _, previous = path.read_text(encoding="utf-8").split("\n\n", 3)
        if body == previous:
            return
    temporary = path.with_suffix(".md.tmp")
    temporary.write_text(f"{title}\n\n{created}\n\n最后修订时间：{now}\n\n{body}", encoding="utf-8")
    temporary.replace(path)


def artifact_paths(root: Path) -> set[Path]:
    if root.suffix == ".json" and not root.is_dir():
        return {root} if root.is_file() else set()
    report = root / "report"
    paths = {
        path for path in root.rglob("*")
        if path.name in ARTIFACT_NAMES and not path.is_relative_to(report) and path.is_file()
    }
    summary = report / "summary.json"
    if summary.is_file():
        paths.add(summary)
    return paths


def collect(input_root=EXPERIMENT_ARTIFACT_ROOT, exp1_summary=None) -> dict:
    root = Path(input_root)
    result = {"conditions": {}, "geometry": {}, "paired": [], "incomplete_runs": [],
              "exp1_behavior": {}}
    directories = {p.parent for file in ("plan.json", "done.json") for p in root.rglob(file)}
    for directory in sorted(directories):
        _collect_run(root, directory, result)
    if exp1_summary is not None:
        result["exp1_behavior"] = _exp1_behavior(exp1_summary, result["conditions"])
    return result


def summarize(input_root=EXPERIMENT_ARTIFACT_ROOT, exp1_summary=None):
    started = perf_counter()
    root = Path(input_root)
    result = collect(root, exp1_summary)
    if exp1_summary is not None:
        print(f"exp1 行为表 {exp1_summary} | 匹配 {len(result['exp1_behavior'])} 个条件", flush=True)
    output = root / "report"
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "summary.json", result)
    _write_report(output / "report.md", _report(result))
    count = sum(group["samples"] for c in result["conditions"].values()
                for name, group in c["cohorts"].items() if name in RECORD_COHORTS)
    print(f"统一诊断 {root} | 完成 {len(result['geometry'])} 个运行、{len(result['conditions'])} "
          f"个条件、{count} 条记录 | 未完成 {len(result['incomplete_runs'])} 个运行 | "
          f"{perf_counter() - started:.1f}s | {output}", flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=EXPERIMENT_ARTIFACT_ROOT)
    parser.add_argument("--exp1-summary", type=Path, help="联动 exp1 的 report/summary.json 行为表")
    args = parser.parse_args(argv)
    summarize(args.input_root, args.exp1_summary)


if __name__ == "__main__":
    main()
