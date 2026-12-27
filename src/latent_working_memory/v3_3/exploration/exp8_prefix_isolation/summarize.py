"""汇总 SDCC 前缀隔离实验的生成行为、V 几何与末位注意力。"""

import argparse
from itertools import groupby
import json
from pathlib import Path
from time import perf_counter

import torch

from benchmarks.io import write_json
from benchmarks.judge_pool import load_judgments

from ..exp7p_unified_xray_probe import EXPERIMENT_ARTIFACT_ROOT as EXP7P_ROOT
from ..exp7p_unified_xray_probe.summarize import _fmt, _mean, _table
from ..runtime import write_markdown_report
from . import CONDITIONS, EXPERIMENT_ARTIFACT_ROOT
from .probe import VGeometryAccumulator


EXP7P_SUMMARY = EXP7P_ROOT / "report/summary.json"
COHORTS = {"answerable": "可答题", "guard": "护栏题"}
BEHAVIOR = ("ansAcc", "ansRef", "ansAbn", "ansEOS", "ansRep", "guardAcc", "guardRef", "guardAbn")
SHALLOW, MIDDLE, DEEP = "L0–L6", "L7–L14", "L22–L29"
BANDS = {"L0": range(1), SHALLOW: range(7), MIDDLE: range(7, 15), DEEP: range(22, 30)}
GEOMETRY = {
    "di_V_pG": (SHALLOW, MIDDLE, DEEP), "ev_V_pG": (MIDDLE,),
    "di_v_r_bias": (MIDDLE,), "ev_v_r_bias": (MIDDLE,),
}
ATTENTION = {
    "di_o_norm": (SHALLOW,), "ev_minus_di_eff": ("L0", MIDDLE, DEEP),
    "ev_mass": (DEEP,), "di_mass": (DEEP,),
}


def _reference_key(condition):
    return condition["pool"], condition["checkpoint"], condition["ratio"]


def _text_norms(path):
    norms = {}
    if path.is_file():
        for key, item in json.loads(path.read_text(encoding="utf-8"))["conditions"].items():
            if Path(key).name == "s_dall_text":
                norms[_reference_key(item["condition"])] = {
                    name: _mean(layer["di_post_o_norm"] for layer in group["layers"][:7])
                    for name, group in item["cohorts"].items()
                }
    return norms


def _behavior(directory, records, groups):
    summary = directory / "judge_summary.json"
    if summary.is_file():
        judge = json.loads(summary.read_text(encoding="utf-8"))
        scores = {
            "ansAcc": judge["answerable"]["score"],
            "ansRef": judge["refusal"]["answerable"]["rate"],
            "guardAcc": judge["metrics"]["abstention"]["score"],
            "guardRef": judge["refusal"]["abstention"]["rate"],
        }
    else:
        # score_subset 分批保存的逐题判定文件名为 details.jsonl。
        path = directory / "judgments.jsonl"
        labels = load_judgments(path if path.is_file() else directory / "details.jsonl",
                                [row["question_id"] for row in records])
        scores = {}
        for cohort, prefix in (("answerable", "ans"), ("guard", "guard")):
            rows = [row for i, row in labels.items() if records[i]["cohort"] == cohort]
            scores[prefix + "Acc"] = _mean(row["autoeval_label"]["label"] for row in rows)
            scores[prefix + "Ref"] = _mean(row["refusal_label"]["label"] for row in rows)
    for cohort, prefix in (("answerable", "ans"), ("guard", "guard")):
        scores[prefix + "Abn"] = _mean(
            row["first_eos"] or row["budget_repetition"] for row in groups[cohort]
        )
    scores["ansEOS"] = _mean(row["first_eos"] for row in groups["answerable"])
    scores["ansRep"] = _mean(row["budget_repetition"] for row in groups["answerable"])
    return scores


def _cohort(records, state, text_norm):
    geometry = VGeometryAccumulator()
    geometry.load_state_dict(state)
    layers = {}
    for rows in zip(*(r["layers"] for r in records), strict=True):
        i = rows[0]["layer"]
        layers[i] = {
            "di_V_pG": geometry.p_global("distractor_soft", i),
            "ev_V_pG": geometry.p_global("evidence_soft", i),
            "di_v_r_bias": _mean(r["di_v_r_bias_raw"] for r in rows),
            "ev_v_r_bias": _mean(r["ev_v_r_bias_raw"] for r in rows),
            "di_o_norm": _mean(r["di_post_o_norm"] for r in rows),
            "ev_minus_di_eff": _mean(r["ev_minus_di_eff"] for r in rows),
            "ev_mass": _mean(r["mass"]["evidence_soft"] for r in rows),
            "di_mass": _mean(r["mass"]["distractor_soft"] for r in rows),
        }
    stats = {
        metric: {band: _mean(layers[i][metric] for i in BANDS[band] if i in layers)
                 for band in bands}
        for metric, bands in (GEOMETRY | ATTENTION).items()
    }
    norm = stats["di_o_norm"][SHALLOW]
    return {"samples": len(records), **stats,
            "R1": norm / text_norm if text_norm and norm is not None else None}


def collect(input_root=EXPERIMENT_ARTIFACT_ROOT, exp7p_summary=EXP7P_SUMMARY):
    root = Path(input_root)
    references = _text_norms(Path(exp7p_summary))
    result = {"conditions": {}, "incomplete_runs": []}
    for run in sorted(root.glob("longmemeval/*/*/*/*")):
        if (run / "plan.json").exists() and not (run / "done.json").exists():
            result["incomplete_runs"].append(str(run.relative_to(root)))
            continue
        for name in CONDITIONS:
            directory = run / name
            path = directory / "condition.json"
            if not path.is_file():
                continue
            condition = json.loads(path.read_text(encoding="utf-8"))
            with (directory / "records.jsonl").open(encoding="utf-8") as stream:
                records = list(map(json.loads, stream))
            state = torch.load(directory / "v_geometry.pt", map_location="cpu", weights_only=True)
            ids = {row["question_id"] for row in records}
            if len(ids) != len(records) or ids != set(state["question_ids"]):
                raise ValueError(f"{directory}: records disagree with V geometry or contain duplicates")
            groups = {c: [r for r in records if r["cohort"] == c] for c in COHORTS}
            norms = references.get(_reference_key(condition), {})
            result["conditions"][str(directory.relative_to(root))] = {
                "condition": condition, "behavior": _behavior(directory, records, groups),
                "cohorts": {c: _cohort(rows, state["cohorts"][c], norms.get(c))
                            for c, rows in groups.items() if rows},
            }
    return result


def _report(result):
    lines = [
        "Acc 为官方准确率，Ref 为语义拒答率，Abn 为首步 EOS 或耗尽预算复读的比例。"
        "EOS 和 Rep 分别表示这两类异常。裁判指标只统计已判定的题，缺失值用破折号表示。",
        "",
        "di 和 ev 分别表示干扰区和证据区。V_pG 按题群合并全部位置后计算均值能量占比。"
        "其余逐题指标先对有效题等权平均，再对层等权平均。R1 为浅层干扰区 O 模长"
        "与 exp7p 同题池、权重、倍率和题群的 s_dall_text 对照均值之比。",
    ]
    for run, group in groupby(result["conditions"].items(), key=lambda pair: Path(pair[0]).parent):
        items = [(Path(key).name, item) for key, item in group]
        lines.extend(("", f"## `{run}`"))
        _table(lines, ["条件", *BEHAVIOR],
               ([name, *(_fmt(item["behavior"][k]) for k in BEHAVIOR)] for name, item in items))
        for metrics in (GEOMETRY, ATTENTION):
            cols = [(key, band) for key, bands in metrics.items() for band in bands]
            headers = ["条件", "题群", "题数", *(f"{k} {b}" for k, b in cols)]
            if metrics is ATTENTION:
                headers.append("R1")
            rows = []
            for name, item in items:
                for c, stats in item["cohorts"].items():
                    row = [name, COHORTS[c], stats["samples"], *(_fmt(stats[k][b]) for k, b in cols)]
                    if metrics is ATTENTION:
                        row.append(_fmt(stats["R1"]))
                    rows.append(row)
            _table(lines, headers, rows)
    if result["incomplete_runs"]:
        lines.extend(("", "## 未完成运行", ""))
        lines.extend(f"- `{run}`" for run in result["incomplete_runs"])
    return "\n".join(lines) + "\n"


def summarize(input_root=EXPERIMENT_ARTIFACT_ROOT, exp7p_summary=EXP7P_SUMMARY):
    started = perf_counter()
    result = collect(input_root, exp7p_summary)
    output = Path(input_root) / "report"
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "summary.json", result)
    write_markdown_report(output / "report.md", "exp8_SDCC 前缀会话隔离", _report(result))
    count = sum(s["samples"] for item in result["conditions"].values()
                for s in item["cohorts"].values())
    print(f"汇总 {input_root} | {len(result['conditions'])} 个条件、{count} 条记录 | "
          f"未完成 {len(result['incomplete_runs'])} 个运行 | {perf_counter() - started:.1f}s | {output}")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=EXPERIMENT_ARTIFACT_ROOT)
    parser.add_argument("--exp7p-summary", type=Path, default=EXP7P_SUMMARY)
    args = parser.parse_args(argv)
    summarize(args.input_root, args.exp7p_summary)


if __name__ == "__main__":
    main()
