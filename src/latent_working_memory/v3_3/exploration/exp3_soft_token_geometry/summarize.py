"""汇总全层 soft token 几何与双折去偏诊断。"""

import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
from statistics import fmean
from time import perf_counter
from zoneinfo import ZoneInfo

from benchmarks.io import write_json

from . import EXPERIMENT_ARTIFACT_ROOT


SPACES = ("hidden", "normed", "k_pre_rope", "v")
SOFT_REGIONS = ("evidence_soft", "distractor_soft")
SOFT_LABELS = ("证据区", "干扰区")
SLICE_NAMES = ("L0", "L1", "L2", "L4–L6", "L7", "L8+")
ABLATORS = ("raw", "debias_mean", "debias_top4")
ARTIFACT_NAMES = ("plan.json", "done.json", "geometry.json", "condition.json", "records.jsonl")


def _read_records(path, expected):
    records = {}
    indices = None
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            qid = row["question_id"]
            layers = {layer["layer"]: layer for layer in row["layers"]}
            if qid in records or not layers or len(layers) != len(row["layers"]):
                raise ValueError(f"{path}: duplicate question or missing/duplicate layers for {qid}")
            if indices is not None and layers.keys() != indices:
                raise ValueError(f"{path}: inconsistent layers for {qid}")
            indices = layers.keys()
            records[qid] = layers
    if not records or records.keys() != expected:
        raise ValueError(f"{path}: question IDs disagree with plan.json")
    return records


def _combine(rows):
    present = [row for row in rows if row is not None]
    if not present:
        return None
    first = present[0]
    if isinstance(first, dict):
        keys = dict.fromkeys(key for row in present for key in row if key != "layer")
        return {key: _combine(row.get(key) for row in present) for key in keys}
    if isinstance(first, list):
        return [_combine(items) for items in zip(*present, strict=True)]
    return fmean(present)


def _subtract(full, text):
    if full is None or text is None:
        return None
    if isinstance(full, dict):
        return {key: _subtract(value, text[key]) for key, value in full.items()
                if key != "layer" and key in text}
    if isinstance(full, list):
        return [_subtract(a, b) for a, b in zip(full, text, strict=True)]
    return full - text


def _slices(layers):
    by_index = {row["layer"]: row for row in layers}
    groups = ((0,), (1,), (2,), (4, 5, 6), (7,), tuple(i for i in by_index if i >= 8))
    return {
        label: _combine(by_index[i] for i in indices)
        if indices and all(i in by_index for i in indices) else None
        for label, indices in zip(SLICE_NAMES, groups, strict=True)
    }


def _question_row(row):
    # 汇总独立保存逐题诊断用的标量，完整逐头值仍由原始记录保存。
    return {
        "layer": row["layer"],
        "ev_di_mean_cosine": row["ev_di_mean_cosine"],
        **{key: row[key] for key in row if key.startswith(("ev_minus_di_eff_", "ev_mass_"))},
        "regions": {
            name: ({key: values.get(key) for key in (
                "v_r_bias_raw", "v_r_bias_debias_mean", "v_r_bias_debias_top4",
                "eff_per_token_logit_raw",
            )} if (values := row["regions"][name]) is not None else None)
            for name in SOFT_REGIONS
        },
    }


def _condition_summary(condition, observations, geometry):
    by_layer = defaultdict(list)
    for layers in observations.values():
        for index, row in layers.items():
            by_layer[index].append(row)
    layers = [{"layer": index, **_combine(rows)} for index, rows in sorted(by_layer.items())]
    return {
        "condition": condition,
        "samples": len(observations),
        "layers": layers,
        "slices": _slices(layers),
        "geometry_slices": {space: _slices(geometry[space]) for space in SPACES},
        "questions": {qid: [_question_row(row) for _, row in sorted(layers.items())]
                      for qid, layers in sorted(observations.items())},
    }


def _paired_comparisons(conditions, observations):
    lookup = {(Path(name).parent, item["condition"]["distractors"], item["condition"]["variant"]): name
              for name, item in conditions.items()}
    comparisons = []
    for (directory, distractors, variant), full_name in lookup.items():
        if variant != "full" or (text_name := lookup.get((directory, distractors, "text"))) is None:
            continue
        full, text = observations[full_name], observations[text_name]
        questions = sorted(full.keys() & text.keys())
        by_layer = defaultdict(list)
        for qid in questions:
            for index in sorted(full[qid].keys() & text[qid].keys()):
                by_layer[index].append(_subtract(full[qid][index], text[qid][index]))
        layers = [{"layer": index, **_combine(rows)} for index, rows in sorted(by_layer.items())]
        comparisons.append({
            "full": full_name, "text": text_name, "samples": len(questions),
            "layers": layers, "slices": _slices(layers),
        })
    return comparisons


def artifact_paths(root):
    return {path for name in ARTIFACT_NAMES for path in root.rglob(name) if path.is_file()}


def collect(root):
    paths = artifact_paths(root)
    directories = {
        path.parent.parent if path.name in ("condition.json", "records.jsonl") else path.parent
        for path in paths
    }
    conditions, observations, geometry = {}, {}, {}
    incomplete_runs, incomplete_conditions = [], []
    for directory in sorted(directories):
        run_name = str(directory.relative_to(root))
        plan_path = directory / "plan.json"
        plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path in paths else {}
        names = set(plan.get("conditions", {}))
        names.update(path.parent.name for path in paths
                     if path.name in ("condition.json", "records.jsonl")
                     and path.parent.parent == directory)
        missing = [name for name in sorted(names)
                   if not all(directory / name / file in paths for file in ARTIFACT_NAMES[-2:])]
        if missing or not names or not all(directory / file in paths for file in ARTIFACT_NAMES[:3]):
            incomplete_runs.append(run_name)
            incomplete_conditions.extend(str((directory / name).relative_to(root))
                                         for name in sorted(names))
            continue
        run_geometry = json.loads((directory / "geometry.json").read_text(encoding="utf-8"))
        geometry[run_name] = run_geometry
        expected = set(plan["question_ids"])
        for name in sorted(names):
            path = directory / name
            key = str(path.relative_to(root))
            config = json.loads((path / "condition.json").read_text(encoding="utf-8"))
            observations[key] = _read_records(path / "records.jsonl", expected)
            conditions[key] = _condition_summary(config, observations[key],
                                                 run_geometry["conditions"][name])

    def sweep_order(item):
        c = item[1]["condition"]
        return Path(item[0]).parent, c["distractors"] == "all", c["distractors"], c["variant"]

    conditions = dict(sorted(conditions.items(), key=sweep_order))
    return {
        "conditions": conditions,
        "geometry": geometry,
        "paired": _paired_comparisons(conditions, observations),
        "incomplete_runs": incomplete_runs,
        "incomplete_conditions": incomplete_conditions,
    }


def region_value(row, region, field):
    return ((row or {}).get("regions", {}).get(region) or {}).get(field)


def _fmt(value):
    return "—" if value is None else f"{value:.4g}"


def _table(lines, headers, rows):
    lines.extend(("", "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)))
    lines.extend("| " + " | ".join(row) + " |" for row in rows)


def _condition_label(c):
    return (f"{c['model']} · {c['checkpoint']} · {c['compression']} · {c['source']}"
            f" · D={c['distractors']} · {c['variant']}")


def _report(summary):
    lines = [
        "层号从 L0 开始。记录按题等权平均。L4–L6 与 L8+ 对各自覆盖的层等权平均。"
        "破折号表示该项缺少观测。双折去偏在对侧无重叠会话上拟合。"
        "D=all full 的跨折均值余弦使用排除重叠会话后的两折均值，其余条件使用各折全量均值。",
    ]
    if not summary["conditions"]:
        lines.extend(("", "尚无已完成的运行。"))
    if any(item["condition"].get("lclm_mode") == "full_context" for item in summary["conditions"].values()):
        lines.extend(("", "LCLM full_context 在原始正文上划分证据区与干扰区，仅测量 full 条件，"
                          "与 text 对照相关的几何指标留空。"))
    for item in summary["conditions"].values():
        lines.extend(("", f"## {_condition_label(item['condition'])}", "",
                      f"共 {item['samples']} 题。", "",
                      "### 能量分解与低秩谱", "",
                      "分解列依次为全局、会话间和会话内能量占比。"
                      "段内位置与剩余项适用于 ICAE。有效秩依次为原始二阶矩与中心协方差。"))
        _table(lines,
               ["空间", "区域", "层", "三阶分解", "位置 / 剩余", "SNR", "有效秩", "跨折均值余弦"],
               ([space, region_label, label,
                 " / ".join(_fmt(region_value(row, region, key))
                            for key in ("p_global", "p_between", "p_within")),
                 " / ".join(_fmt(region_value(row, region, key))
                            for key in ("p_pos", "p_residual")),
                 _fmt(region_value(row, region, "snr")),
                 " / ".join(_fmt(region_value(row, region, f"effective_rank_{key}"))
                            for key in ("raw", "centered")),
                 _fmt(region_value(row, region, "fold_mean_cosine"))]
                for space, slices in item["geometry_slices"].items()
                for label, row in slices.items()
                for region, region_label in zip(SOFT_REGIONS, SOFT_LABELS, strict=True)
                if (row or {}).get("regions", {}).get(region) is not None))
        lines.extend(("", "### 静态偏置与证据分度", "",
                      "V 偏置比在各 KV 头统一以原始 V 的平均模长作为分母。"
                      "各组依次为 raw、移除对侧均值方向、移除均值方向与 Top-4 主成分"
                      "张成的子空间。K 打分各组依次为 raw、减去对侧均值向量、"
                      "减去均值再移除 Top-4 主成分。"
                      "Δeff 为证据区减干扰区的逐 token 有效 logit。"))
        _table(lines, ["层", "证据 V 偏置比", "干扰 V 偏置比", "Δeff", "证据 mass"],
               ([label,
                 *[" / ".join(_fmt(region_value(row, region, f"v_r_bias_{mode}"))
                              for mode in ABLATORS) for region in SOFT_REGIONS],
                 *[" / ".join(_fmt(row.get(f"{key}_{mode}")) for mode in ABLATORS)
                   for key in ("ev_minus_di_eff", "ev_mass")]]
                for label, row in item["slices"].items() if row is not None))
    if summary["paired"]:
        lines.extend(("", "## Full / text 同题配对", "",
                      "逐题逐层计算 full−text 后取均值。干扰区为按会话等长替换的普通文本对照。"))
        _table(lines, ["条件", "配对题数", "层", "Δ干扰有效 logit", "Δ证据 mass", "Δ干扰 V 偏置比"],
               ([_condition_label(summary["conditions"][pair["full"]]["condition"]),
                 str(pair["samples"]), label,
                 _fmt(region_value(row, "distractor_soft", "eff_per_token_logit_raw")),
                 _fmt(row.get("ev_mass_raw")),
                 _fmt(region_value(row, "distractor_soft", "v_r_bias_raw"))]
                for pair in summary["paired"] for label, row in pair["slices"].items()
                if row is not None))
    if summary["incomplete_runs"]:
        lines.extend(("", "## 未完成运行", ""))
        lines.extend(f"- `{name}`" for name in summary["incomplete_runs"])
    return "\n".join(lines) + "\n"


def _write_report(path, body):
    now = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d %H:%M:%S Asia/Shanghai")
    title = f"# {now[:8]}_exp3_soft token 几何与模态偏置"
    created = f"创建时间：{now}"
    if path.exists():
        title, created, _, old_body = path.read_text(encoding="utf-8").split("\n\n", 3)
        if old_body == body:
            return
    temporary = path.with_suffix(".md.tmp")
    temporary.write_text(f"{title}\n\n{created}\n\n最后修订时间：{now}\n\n{body}", encoding="utf-8")
    temporary.replace(path)


def summarize(input_root=EXPERIMENT_ARTIFACT_ROOT):
    started = perf_counter()
    root = Path(input_root)
    summary = collect(root)
    output = root / "report"
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "summary.json", summary)
    _write_report(output / "report.md", _report(summary))
    records = sum(item["samples"] for item in summary["conditions"].values())
    print(f"LongMemEval 汇总 {root} | 完成 {len(summary['geometry'])} 个运行、"
          f"{len(summary['conditions'])} 个条件、{records} 条记录 | "
          f"未完成 {len(summary['incomplete_runs'])} 个运行 | "
          f"{perf_counter() - started:.1f}s | {output}", flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=EXPERIMENT_ARTIFACT_ROOT)
    summarize(parser.parse_args(argv).input_root)


if __name__ == "__main__":
    main()
