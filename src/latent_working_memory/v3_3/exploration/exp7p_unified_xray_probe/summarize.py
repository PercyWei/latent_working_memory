"""按条件和题群汇总 LongMemEval 上游表示机理。"""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean
from time import perf_counter

import numpy as np

from benchmarks.io import write_json

from .. import run_order_key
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
SHALLOW_METRICS = {
    "di_v_r_bias_raw": "干扰区 V 偏置比",
    "di_post_o_norm": "干扰区 O 模长",
    "ques_h_attn_delta_cos_vs_d0": "Attn 写入余弦",
    "ques_h_mlp_delta_cos_vs_d0": "MLP 写入余弦",
    "ques_h_attn_delta_norm_ratio_vs_d0": "Attn 写入模长比",
    "ques_h_mlp_delta_norm_ratio_vs_d0": "MLP 写入模长比",
}


def _mean(values):
    present = [v for v in values if v is not None]
    return fmean(present) if present else None


def _l0_metrics(row):
    """逐头合并四区 LSE，将干扰区内的 Top-10 占比换算为全序列占比。"""
    visible = {
        name: np.asarray(lse) for name, lse in row["l0_head_lse"].items() if lse is not None
    }
    eff = bias_eff = mass = None
    if "distractor_soft" in visible:
        log_tokens = math.log(row["l0_region_tokens"]["distractor_soft"])
        eff = float(visible["distractor_soft"].mean()) - log_tokens
        if row["l0_di_head_lse_bias_only"] is not None:
            bias_eff = fmean(row["l0_di_head_lse_bias_only"]) - log_tokens
        if row["l0_di_head_c10"] is not None:
            lse_all = np.logaddexp.reduce(list(visible.values()))
            di_mass = np.exp(visible["distractor_soft"] - lse_all)
            top10_full = di_mass * np.asarray(row["l0_di_head_c10"], dtype=float)
            mass = di_mass, top10_full
    return eff, bias_eff, mass


def _read_records(path, expected):
    records = {name: [] for name in RECORD_COHORTS}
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
            records[cohort].append((layers, *_l0_metrics(row)))
    if seen != expected.keys():
        raise ValueError(f"{path}: question IDs disagree with plan.json")
    combined = [record for group in records.values() for record in group]
    return {"all": combined, **{name: group for name, group in records.items() if group}}


def _cohort(records):
    layers, eff, bias_eff, masses = zip(*records, strict=True)
    valid = [mass for mass in masses if mass is not None]
    di_masses, top10s = zip(*valid, strict=True) if valid else ([], [])
    metrics = [f"{prefix}_h_cos_vs_l0" for prefix in REGION_PREFIX.values()] + list(SHALLOW_METRICS)
    return {
        "samples": len(records),
        "layers": [
            {"layer": i, **{k: _mean(row[k] for row in group) for k in metrics}}
            for i, group in enumerate(zip(*layers, strict=True))
        ],
        "l0_di_eff": _mean(eff),
        "l0_di_eff_bias_only": _mean(bias_eff),
        "l0_head_mass": (
            {
                "di_mass": np.mean(di_masses, axis=0).tolist(),
                "top10_full": np.mean(top10s, axis=0).tolist(),
            }
            if di_masses else None
        ),
    }


def _collect_run(root, directory, plan, result):
    run = str(directory.relative_to(root))
    result["geometry"][run] = json.loads((directory / "geometry.json").read_text(encoding="utf-8"))
    for name, condition in plan["conditions"].items():
        path = directory / name
        records = _read_records(path / "records.jsonl", plan["cohorts"])
        result["conditions"][str(path.relative_to(root))] = {
            "condition": condition,
            "cohorts": {cohort: _cohort(group) for cohort, group in records.items()},
        }


def _fmt(value):
    return "—" if value is None else f"{value:.4g}"


def _table(lines, headers, rows):
    lines.extend(("", "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)))
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)


def _label(c):
    return (f"{c['method']} · {c['checkpoint']} · {c['compression']} · {c['source']} "
            f"· D={c['distractors']} {c['variant']}")


def _cohort_report(lines, stats, geometry):
    mass = stats["l0_head_mass"]
    di_share = f"{fmean(mass['di_mass']):.2%}" if mass is not None else "—"
    top10_share = f"{fmean(mass['top10_full']):.2%}" if mass is not None else "—"
    lines.extend(("", f"L0 干扰区有效打分为 {_fmt(stats['l0_di_eff'])}，"
                      f"仅偏置有效打分为 {_fmt(stats['l0_di_eff_bias_only'])}。"
                      f"干扰区平均注意力占比为 {di_share}，Top-10 平均注意力占比为 {top10_share}。"))
    raw = geometry["l0_hidden"]["raw"]
    _table(lines, ["L0 输入 H", "token 数", "平均模长", "相对词表模长比",
                   "与词表的子空间平均主夹角余弦"],
           ([label, raw[r]["tokens"], _fmt(raw[r]["mean_norm"]),
             _fmt(raw[r]["norm_ratio_vs_vocab"]), _fmt(raw[r]["subspace_cos_vs_vocab"])]
            for r, label in REGION_LABELS.items()))

    lines.extend(("", "**L0–L7 干扰区 V/O 与问题区写入的逐题均值**"))
    _table(lines, ["层", *SHALLOW_METRICS.values()],
           ([f"L{row['layer']}", *[_fmt(row[k]) for k in SHALLOW_METRICS]]
            for row in stats["layers"][:8]))

    layers = geometry["layers"]
    lines.extend(("", "**全层 K/V 与问题区 MLP 的逐层等权均值**"))
    _table(lines, ["区域", "K 均值能量占比", "K 中心化有效秩", "K 均值与 text 余弦",
                   "V 均值能量占比", "V 中心化有效秩", "V 均值与 text 余弦"],
           ([label, *[_fmt(_mean(layer[kv][r][metric] for layer in layers))
                      for kv in ("k", "v")
                      for metric in ("p_global", "erank_centered", "mean_cos_vs_text")]]
            for r, label in REGION_LABELS.items()))

    def mlp(metric):
        return _fmt(_mean(layer["ques_mlp"][metric] for layer in layers))

    lines.extend(("", f"问题区 MLP 写入能量为 {mlp('m_energy')}，相对 text 的能量比为 "
                      f"{mlp('m_energy_ratio_vs_text')}。与同题 text 写入的平均余弦为 "
                      f"{mlp('m_all_pos_cos_vs_text_mean')}，"
                      f"末位余弦为 {mlp('m_last_pos_cos_vs_text_mean')}。"))


def _report(summary):
    lines = [
        "逐题指标按有效题等权平均，破折号表示无有效观测。"
        "L0 有效打分为可见位置的头均 log-sum-exp 减区域总位置数的自然对数。"
        "仅偏置打分使用 full 对侧折的干扰区 K 均值。干扰区及其 Top-10 位置的注意力占比"
        "均以全序列为分母，先逐头对有效题等权平均，再对头等权平均。",
        "",
        "Attn 和 MLP 写入均相对同题 D=0 计算方向余弦和模长比。"
        "K 在旋转位置编码前统计。K/V 均值与 text 的余弦先按头计算，再对有效头取平均。",
    ]
    if not summary["conditions"]:
        lines.extend(("", "尚无已完成的运行。"))
    for key, item in summary["conditions"].items():
        path = Path(key)
        geometry = summary["geometry"][str(path.parent)]
        condition = item["condition"]
        pool_kind = {"independent": "独立题池", "common": "共同题池"}[condition["pool_kind"]]
        lines.extend(("", f"## {_label(condition)}", "",
                      f"模型 `{condition['model']}`，{pool_kind} `{condition['pool']}`，"
                      f"词表平均模长为 {_fmt(geometry['vocab_baseline']['mean_norm'])}。"))
        for name, stats in item["cohorts"].items():
            lines.extend(("", f"### {COHORTS[name]} · {stats['samples']} 题"))
            _cohort_report(lines, stats, geometry["conditions"][path.name][name])

    if summary["incomplete_runs"]:
        lines.extend(("", "## 未完成运行", ""))
        lines.extend(f"- `{name}`" for name in summary["incomplete_runs"])
    return "\n".join(lines) + "\n"


def collect(input_root=EXPERIMENT_ARTIFACT_ROOT) -> dict:
    root = Path(input_root)
    result = {"conditions": {}, "geometry": {}, "incomplete_runs": []}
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
    write_markdown_report(output / "report.md", "exp7p_上游表示机理统一探针", _report(result))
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
