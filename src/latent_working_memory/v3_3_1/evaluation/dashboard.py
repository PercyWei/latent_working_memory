"""本地比较 v3.3.1 的 LM、QA 独立评估结果及同题 Full Context 基线。"""

import argparse
from colorsys import hls_to_rgb
from hashlib import sha256
import json
from math import isfinite
from os import walk
from pathlib import Path
import re

import streamlit as st

from latent_working_memory.dashboard_charts import (
    GROUPED_BAR_CONFIG,
    dashboard_section,
    grouped_bar_x_encoding,
    grouped_bar_x_offset_encoding,
    interactive_bar_chart_spec,
    interactive_line_chart_spec,
    reference_rule_layer,
    render_vega_chart,
    zero_bar_indicator_layers,
)


DEFAULT_INPUT_ROOT = Path("artifacts/v3-3-1")
FULL_CONTEXT_ROOT = Path("artifacts/baselines/full_context/eval/Qwen3-4B-Instruct-2507")
FULL_CONTEXT_COLORS = {32: "#aaaaaa", 128: "#555555"}
FULL_CONTEXT_VARIANTS = {
    "official": ("musique_dev", "musique"),
    "v331-ext": ("musique-dev-ext", "musique-dev-ext"),
}
PROJECT_ROOT = Path(__file__).resolve().parents[4]
PAGE_TITLE = "v3.3.1 评估看板"
TASK_LABELS = {"lm": "LM 评估", "qa": "QA 评估"}
_CHECKPOINT_STEP = re.compile(r"global_step_\d+")
_SUMMARY_MAPPINGS = ("checkpoint", "config", "inputs", "overall", "by_source")
_MASK_LABELS = {"chunk_independent": "indep", "chunk_contextualized": "ctx"}

LM_QUALITY = {
    "ntp_recovery": "NTP 恢复率",
    "ae_token_acc": "AE 词元准确率",
    "ae_gen_rouge_l": "ROUGE-L",
    "ae_gen_token_f1": "Token F1",
    "ae_gen_number_recall": "Number Recall",
}
LM_LOSSES = {
    "stage0_loss": "总损失",
    "ntp_loss": "NTP",
    "ntp_raw_loss": "NTP Raw",
    "ntp_no_ctx_loss": "NTP No Ctx",
    "ae_loss": "AE",
}
LM_GEOMETRY = (
    ("有效秩", {"coarse_effective_rank": "有效秩"}, ()),
    ("余弦相似度", {"inter_chunk_cos": "块间", "intra_chunk_cos": "块内"}, ()),
    ("粗向量 / 词嵌入范数比", {"coarse_to_embed_norm_ratio": "范数比"}, (1,)),
)
LM_QUALITY_LOSS_TRENDS = (
    ("stage0_loss", "总损失（NLL）", False, ()),
    ("ntp_recovery", LM_QUALITY["ntp_recovery"], True, (0, 1)),
    ("ntp_loss", "NTP 损失（NLL）", False, ()),
    ("ae_loss", "AE 损失（NLL）", False, ()),
    ("ae_token_acc", LM_QUALITY["ae_token_acc"], True, ()),
    ("ae_gen_rouge_l", LM_QUALITY["ae_gen_rouge_l"], True, ()),
    ("ae_gen_token_f1", LM_QUALITY["ae_gen_token_f1"], True, ()),
    ("ae_gen_number_recall", LM_QUALITY["ae_gen_number_recall"], True, ()),
)
LM_GEOMETRY_TRENDS = (
    ("coarse_effective_rank", "有效秩", False, ()),
    ("coarse_to_embed_norm_ratio", "粗向量 / 词嵌入范数比", False, (1,)),
    ("inter_chunk_cos", "块间余弦相似度", False, ()),
    ("intra_chunk_cos", "块内余弦相似度", False, ()),
)
LM_TRENDS = (*LM_QUALITY_LOSS_TRENDS, *LM_GEOMETRY_TRENDS)
QA_VIEWS = {
    "zero_expand": "零展开", "gold_expand": "真值展开", "adaptive_expand": "自主展开",
    "full_context": "全文",
}
QA_SCORES = {"judge_acc": "Judge Acc", "em": "EM", "f1": "F1"}
QA_METRICS = {**QA_SCORES, "ecr": "ECR"}
QA_CONFIDENCE = {"confidence": "Confidence", "margin": "Margin"}
QA_ROUTING = {
    "evidence_recall": "证据召回",
    "evidence_precision": "证据精确率",
    "all_evidence_recall": "全覆盖率",
    "avg_rounds": "平均轮数",
    "avg_expanded_chunks": "平均块数",
    "zero_round_rate": "零轮率",
    "max_round_rate": "达上限率",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, nargs="+", action="extend", default=[], metavar="DIRECTORY",
        help=f"一个或多个产物目录，默认扫描 {DEFAULT_INPUT_ROOT} 和 {FULL_CONTEXT_ROOT}",
    )
    args = parser.parse_args(argv)
    args.input = args.input or [DEFAULT_INPUT_ROOT]
    return args


def _resolve_input(path):
    path = Path(path).expanduser()
    return (path if path.exists() else PROJECT_ROOT / path).resolve()


def _scan_paths(input_paths):
    paths = list(dict.fromkeys(_resolve_input(path) for path in input_paths))
    baseline = _resolve_input(FULL_CONTEXT_ROOT)
    if _resolve_input(DEFAULT_INPUT_ROOT) in paths and baseline.is_dir() and baseline not in paths:
        paths.append(baseline)
    return paths


def natural_key(value):
    parts = re.split(r"([0-9]+)", value)
    return tuple(int(part) if index % 2 else part.casefold() for index, part in enumerate(parts)), value


def _run_name(directory, output_id, checkpoint_path):
    step_dir = directory.parent
    if directory.name == output_id and step_dir.parent.name == "eval":
        if _CHECKPOINT_STEP.fullmatch(step_dir.name):
            return step_dir.parent.parent.name
        return step_dir.name

    checkpoint = Path(checkpoint_path)
    if (
        checkpoint.name == "state.pt" and _CHECKPOINT_STEP.fullmatch(checkpoint.parent.name)
        and checkpoint.parent.parent.name == "checkpoints"
    ):
        run_dir = checkpoint.parents[2]
        if run_dir.name == "train":
            run_dir = run_dir.parent
        if run_dir.name:
            return run_dir.name
    return directory.name


def _encoding_settings(config):
    encoding = config.get("encoding", {})
    chunk_tokens = encoding.get("max_chunk_tokens")
    m = encoding.get("num_coarse_tokens")
    return {
        "pooling": encoding.get("pooling_type"),
        "mask": encoding.get("mask_type"),
        "cr": (
            chunk_tokens / m
            if isinstance(chunk_tokens, int) and isinstance(m, int) and m > 0 else None
        ),
        "m": m,
    }


def _config_tag(config):
    settings = _encoding_settings(config)
    cr, m, mask = settings["cr"], settings["m"], settings["mask"]
    compression = f"{cr:g}× (m={m})" if cr is not None else None
    mask_label = _MASK_LABELS.get(mask, mask) if isinstance(mask, str) else None
    return " · ".join(
        part for part in (settings["pooling"], compression, mask_label) if isinstance(part, str) and part
    )


def _signature(path):
    stat = path.stat()
    return path, stat.st_size, stat.st_mtime_ns


@st.cache_data(show_spinner=False)
def _load_summary(signature):
    path, _, _ = signature
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@st.cache_data(show_spinner=False)
def _file_sha256(signature):
    path, _, _ = signature
    return sha256(path.read_bytes()).hexdigest()


def _full_context_groups(metrics, source):
    """将公共 MuSiQue 的总体与分跳指标映射到独立的全文模式。"""
    def scores(row):
        if metrics["metric"] == "judge_accuracy":
            return {"full_context_judge_acc": row["score"]}
        return {
            "samples": row["samples"], "full_context_em": row["exact_match"],
            "full_context_f1": row["score"], "full_context_ecr": 1.0,
        }

    overall = scores(metrics)
    return {
        "task": "qa", "overall": overall, "by_source": {source: overall},
        "by_hops": {str(row["hops"]): scores(row) for row in metrics["groups"] if row["samples"]},
    }


def _load_judge_summary(directory, has_details, full_context_source=None):
    try:
        summary = _load_summary(_signature(directory / "judge_summary.json"))
    except OSError:
        return None, False
    if full_context_source and isinstance(summary, dict):
        if summary.get("benchmark") != "musique" or summary.get("metrics", {}).get("metric") != "judge_accuracy":
            return None, False
        summary = {**summary, **_full_context_groups(summary["metrics"], full_context_source)}
    if (
        not isinstance(summary, dict) or summary.get("task") != "qa"
        or not isinstance(summary.get("overall"), dict) or not isinstance(summary.get("by_source"), dict)
    ):
        return None, False
    if has_details:
        try:
            digest = _file_sha256(_signature(directory / "details.jsonl"))
        except OSError:
            return None, True
        if summary.get("details_sha256") != digest:
            return None, True
    return summary, False


def discover_eval_entries(input_paths):
    """扫描评估摘要，按逐题产物的哈希验证裁判汇总。"""
    excluded_dirs = {".locks", "backup"}
    directories = set()
    for root in _scan_paths(input_paths):
        if excluded_dirs.intersection(root.parts):
            continue
        for current, children, files in walk(root):
            children[:] = [name for name in children if name not in excluded_dirs]
            if "summary.json" in files:
                directories.add(Path(current).resolve())

    entries = []
    for directory in directories:
        try:
            summary = _load_summary(_signature(directory / "summary.json"))
        except OSError:
            continue
        if not isinstance(summary, dict):
            continue
        has_details = (directory / "details.jsonl").is_file()
        if summary.get("method") == "full-context":
            settings = summary.get("settings", {})
            variant = settings.get("input_variant")
            budget = settings.get("max_new_tokens")
            if (
                summary.get("benchmark") != "musique" or summary.get("split") != "dev"
                or variant not in FULL_CONTEXT_VARIANTS
                or settings.get("seed") != 42 or budget not in FULL_CONTEXT_COLORS
                or Path(settings["model"]["model_name_or_path"]).name != FULL_CONTEXT_ROOT.name
                or summary.get("metrics", {}).get("metric") != "answer_f1"
            ):
                continue
            output_id, source = FULL_CONTEXT_VARIANTS[variant]
            judge_summary, judge_stale = _load_judge_summary(directory, has_details, source)
            entries.append({
                "directory": directory, "task": "qa", "output_id": output_id,
                "run_name": f"Full Context · {budget}", "step": None, "stage": None,
                "full_context_source": source,
                "summary": {
                    "config": settings, "inputs": summary["data"],
                    **_full_context_groups(summary["metrics"], source),
                },
                "has_details": has_details, "judge_summary": judge_summary, "judge_stale": judge_stale,
                "has_judge_details": (directory / "judge_details.jsonl").is_file(),
                "config_tag": FULL_CONTEXT_ROOT.name,
            })
            continue
        if (
            summary.get("task") not in ("lm", "qa")
            or not isinstance(summary.get("output_id"), str)
            or any(not isinstance(summary.get(key), dict) for key in _SUMMARY_MAPPINGS)
            or not isinstance(summary["config"].get("encoding", {}), dict)
        ):
            continue
        if summary["task"] == "qa":
            overall = summary["overall"]
            if (
                summary["output_id"] == "musique_ans_v1.0_dev"
                or not isinstance(overall.get("zero_expand_em"), (int, float))
                or "zero_expand_easy_rate" in overall
                or (
                    "gold_expand_em" in overall
                    and ("gold_expand_confidence" not in overall or "gold_expand_margin" not in overall)
                )
            ):
                continue
        checkpoint = summary["checkpoint"]
        checkpoint_path = checkpoint.get("path") or ""
        if not isinstance(checkpoint_path, str):
            continue
        try:
            step = int(checkpoint["step"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        output_id = summary["output_id"]
        task = summary["task"]
        judge_summary, judge_stale = (
            _load_judge_summary(directory, has_details) if task == "qa" else (None, False)
        )
        entries.append({
            "directory": directory,
            "task": task,
            "output_id": output_id,
            "run_name": _run_name(directory, output_id, checkpoint_path),
            "step": step,
            "stage": checkpoint.get("stage"),
            "summary": summary,
            "has_details": has_details,
            "judge_summary": judge_summary,
            "judge_stale": judge_stale,
            "has_judge_details": task == "qa" and (directory / "judge_details.jsonl").is_file(),
            "config_tag": _config_tag(summary["config"]),
        })
    return sorted(entries, key=lambda entry: (
        entry["task"], entry["output_id"], entry["step"] is not None, natural_key(entry["run_name"]),
        entry["step"], natural_key(str(entry["directory"])),
    ))


@st.cache_data(show_spinner=False)
def _load_details_cached(signature):
    path, _, _ = signature
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_details(directory):
    """按需读取逐条结果，同步更新后的文件使用新的缓存签名。"""
    path = Path(directory).resolve() / "details.jsonl"
    try:
        return _load_details_cached(_signature(path))
    except FileNotFoundError:
        return []


def load_judge_details(directory, full_context_source=None):
    path = Path(directory).resolve() / "judge_details.jsonl"
    try:
        rows = _load_details_cached(_signature(path))
    except FileNotFoundError:
        return {}
    if full_context_source:
        return {
            (full_context_source, row["question_id"]): {
                "full_context_judge_correct": row["correct"], "full_context_judge_reason": row["reason"],
            }
            for row in rows
        }
    return {(row["source"], row["id"]): row for row in rows}


def run_color(run_index: int, lightness: float = 0.46, saturation: float = 0.65) -> str:
    hue = (0.60 + run_index * 0.61803398875) % 1.0
    return "#" + "".join(f"{round(channel * 255):02x}" for channel in hls_to_rgb(hue, lightness, saturation))


def _chart_legend(entries, run_indices):
    # 图例按阶段和池化方式排序，颜色仍按全部运行的固定索引分配。
    pooling_order = {"gist": 0, "mean_pool": 1}

    def order(entry):
        pooling = entry["summary"]["config"].get("encoding", {}).get("pooling_type")
        return (entry["step"] is not None, entry["stage"] or "",
                pooling_order.get(pooling, 2), natural_key(entry["run_name"]))

    groups = {}
    colors = {}
    for entry in sorted(entries, key=order):
        name = entry["run_name"]
        if entry["step"] is None:
            groups.setdefault("full_context", []).append(name)
            colors[name] = FULL_CONTEXT_COLORS[entry["summary"]["config"]["max_new_tokens"]]
        else:
            groups.setdefault(entry["stage"], []).append(name)
            colors[name] = run_color(run_indices[name])
    return {
        "series_field": "run", "colors": colors, "legend_groups": list(groups.values()),
        "legend_max_cols": max(map(len, groups.values())),
        "legend_min_cols": len(groups.get("full_context", ())) or 1,
    }


def _stats(entry, source=None, hops=None):
    key, group = ("by_hops", hops) if hops is not None else ("by_source", source)
    summary = entry["summary"]
    stats = summary["overall"] if group is None else summary[key].get(group, {})
    if judge_summary := entry.get("judge_summary"):
        judge_stats = judge_summary["overall"] if group is None else judge_summary.get(key, {}).get(group)
        if isinstance(judge_stats, dict):
            return {
                **stats,
                **{metric: value for metric, value in judge_stats.items() if metric.endswith("_judge_acc")},
            }
    return stats


def _sources(entries):
    return sorted({source for entry in entries for source in entry["summary"]["by_source"]}, key=natural_key)


def _run_label(entry):
    name = entry["run_name"]
    return name if entry["step"] is None else f"{name} · step {entry['step']}"


def _metric_points(entries, metrics, source=None):
    rows = []
    for entry in entries:
        stats = _stats(entry, source)
        for metric, label in metrics.items():
            value = stats.get(metric)
            if not isinstance(value, (int, float)) or not isfinite(value):
                continue
            rows.append({
                "run": entry["run_name"],
                "step": entry["step"],
                "category": label,
                "metric": metric,
                "source": "Overall" if source is None else source,
                "value": value,
            })
    return rows


def _y_encoding(rows, percent):
    encoding = {"field": "value", "type": "quantitative", "title": None}
    if percent:
        values = [row["value"] for row in rows]
        encoding["axis"] = {"format": ".0%"}
        encoding["scale"] = {
            "domain": [min(0, *values), max(1, *values)],
            "nice": False,
        }
    return encoding


def _metric_tooltip(percent):
    return [
        {"field": "run", "type": "nominal", "title": "运行"},
        {"field": "step", "type": "nominal", "title": "Checkpoint step"},
        {"field": "source", "type": "nominal", "title": "来源"},
        {"field": "metric", "type": "nominal", "title": "指标"},
        {"field": "value", "type": "quantitative", "title": "数值", "format": ".3%" if percent else ".5g"},
    ]


def _bar_chart(title, rows, legend, categories, percent=False, references=(), height=230, compact=False):
    if not compact:
        st.markdown(f"**{title}**")
    if not rows:
        st.caption("当前范围暂无可绘制的指标。")
        return
    x = {
        "field": "category", "type": "nominal", "sort": list(categories),
        "axis": {"title": None, "labelAngle": 0},
    }
    if compact or len(legend["legend_groups"]) > 1:
        render_vega_chart(rows, interactive_bar_chart_spec(
            **legend, x=x, y=_y_encoding(rows, percent), y_references=references,
            tooltip=_metric_tooltip(percent), description=title, height=height,
        ))
        return
    colors = legend["colors"]
    domain = list(colors)
    position = {
        "x": grouped_bar_x_encoding(x),
        "xOffset": grouped_bar_x_offset_encoding({"field": "run", "type": "nominal", "sort": domain}),
        "y": _y_encoding(rows, percent),
    }
    color = {
        "field": "run", "type": "nominal",
        "scale": {"domain": domain, "range": list(colors.values())},
        "legend": {
            "orient": "top", "direction": "horizontal", "title": None,
            "values": domain, "labelLimit": 0,
        },
    }
    tooltip = _metric_tooltip(percent)
    render_vega_chart(rows, {
        "description": title,
        "height": height,
        "padding": {"top": 15},
        "layer": [
            *[reference_rule_layer("y", value) for value in references],
            {"mark": "bar", "encoding": {
                **position,
                "color": color,
                "tooltip": tooltip,
            }},
            *zero_bar_indicator_layers(
                position["x"], position["xOffset"], "value", color, show_label=False, tooltip=tooltip,
            ),
            {"mark": {"type": "text", "dy": -7, "fontSize": 11}, "encoding": {
                **position,
                "text": {"field": "value", "type": "quantitative", "format": ".1%" if percent else ".3g"},
            }},
        ],
        "resolve": {"legend": {"color": "independent"}},
        "config": GROUPED_BAR_CONFIG,
    })


def _trend_chart(title, rows, legend, percent=False, references=()):
    st.markdown(f"**{title}**")
    if not rows:
        st.caption("当前范围暂无可绘制的指标。")
        return
    render_vega_chart(rows, {
        **interactive_line_chart_spec(
            x={"field": "step", "type": "quantitative", "title": "Checkpoint step",
               "scale": {"zero": False}, "axis": {"format": "d", "tickMinStep": 1}},
            y=_y_encoding(rows, percent),
            **legend,
            tooltip=_metric_tooltip(percent),
            y_references=references,
        ),
        "description": title,
    })


def _source_scope(sources, key, label="查看范围"):
    if len(sources) <= 1:
        return None
    return st.selectbox(
        label, [None, *sources],
        format_func=lambda value: "overall" if value is None else value,
        key=key,
    )


def _render_trend_grid(history, specs, legend, *, source=None, columns=2):
    for start in range(0, len(specs), columns):
        for column, (metric, title, percent, references) in zip(
            st.columns(columns), specs[start : start + columns], strict=False
        ):
            with column:
                rows = _metric_points(history, {metric: title}, source=source)
                _trend_chart(title, rows, legend, percent=percent, references=references)


def _render_lm_charts(entries, legend, history):
    sources = _sources(history or entries)
    output_id = entries[0]["output_id"]
    with st.container(border=True):
        st.subheader("质量与损失")
        source = _source_scope(sources, f"lm-quality-source:{output_id}")
        if history:
            _render_trend_grid(history, LM_QUALITY_LOSS_TRENDS, legend, source=source)
        else:
            _bar_chart("恢复率与 AE 质量", _metric_points(entries, LM_QUALITY, source=source),
                       legend, LM_QUALITY.values(), percent=True, references=(0, 1))
            _bar_chart("损失对比（NLL，越低越好）", _metric_points(entries, LM_LOSSES, source=source),
                       legend, LM_LOSSES.values())

    with st.container(border=True):
        st.subheader("写入几何")
        source = _source_scope(sources, f"lm-geometry-source:{output_id}")
        if history:
            _render_trend_grid(history, LM_GEOMETRY_TRENDS, legend, source=source)
        else:
            for column, (title, metrics, references) in zip(st.columns(3), LM_GEOMETRY, strict=True):
                with column:
                    _bar_chart(title, _metric_points(entries, metrics, source=source), legend, metrics.values(),
                               references=references, height=165)


def _render_qa_charts(entries, legend, history):
    displayed = history or entries
    output_id = entries[0]["output_id"]
    present = {metric for entry in displayed for metric in _stats(entry)}
    views = [view for view in reversed(QA_VIEWS) if view != "full_context" and f"{view}_em" in present]
    adaptive = "adaptive_expand" in views
    baselines = [entry for entry in entries if entry["step"] is None]

    def metrics_by_view(labels):
        return [
            {f"{view}_{key}": f"{QA_VIEWS[view]} {label}"
             for key, label in labels.items() if f"{view}_{key}" in present}
            for view in views
        ]

    with dashboard_section("问答质量与诊断"):
        stale = [_run_label(entry) for entry in displayed if entry.get("judge_stale")]
        if stale:
            st.warning(f"details.jsonl 与 Judge Accuracy 汇总不匹配，已跳过对应的裁判结果（{'、'.join(stale)}）。")
        source = _source_scope(_sources(displayed), f"qa-metrics-source:{output_id}")
        has_judge = any(metric.endswith("_judge_acc") for metric in present)
        title = "问答质量（Judge / EM / F1）" if has_judge else "问答 EM / F1"
        if not history and (adaptive or baselines):
            # 展开模式决定横轴分组，全文柱始终读取原始基线指标。
            rows, categories = [], []
            for view in views or [None]:
                prefix = f"{QA_VIEWS[view]} " if view else ""
                modes = ("full_context", view) if view else ("full_context",)
                for key, label in QA_SCORES.items():
                    category = prefix + label.removesuffix(" Acc")
                    metrics = {f"{mode}_{key}": category for mode in modes}
                    if points := _metric_points(entries, metrics, source):
                        categories.append(category)
                        rows.extend(points)
            _bar_chart(title, rows, legend, categories, percent=True, height=220, compact=True)
            return

        scores = metrics_by_view(QA_SCORES)
        confidence = metrics_by_view(QA_CONFIDENCE)
        ecr = {f"{view}_ecr": f"{QA_VIEWS[view]} ECR" for view in QA_VIEWS if f"{view}_ecr" in present}
        if history:
            if adaptive or baselines:
                # 全文结果没有训练步数，只作为同指标的水平参考线。
                metric = st.segmented_control(
                    "趋势指标", [k for k in QA_METRICS if any(f"{v}_{k}" in present for v in views)],
                    format_func=QA_METRICS.__getitem__, default="em", required=True,
                    key=f"qa-trend:{output_id}",
                )
                references = _metric_points(baselines, {f"full_context_{metric}": QA_METRICS[metric]}, source)
                specs = [
                    (f"{v}_{metric}", f"{QA_VIEWS[v]} {QA_METRICS[metric]}", metric != "ecr", ())
                    for v in views if f"{v}_{metric}" in present
                ]
                _render_trend_grid(history, specs, {**legend, "y_reference_rows": references},
                                   source=source, columns=len(specs))
                return
            for metrics in [*scores, *confidence, ecr]:
                if metrics:
                    specs = [(metric, label, metrics is not ecr, ()) for metric, label in metrics.items()]
                    _render_trend_grid(history, specs, legend, source=source, columns=len(metrics))
            return

        scores = {k: v for group in scores for k, v in group.items()}
        confidence = {k: v for group in confidence for k, v in group.items()}
        _bar_chart(title, _metric_points(entries, scores, source=source),
                   legend, scores.values(), percent=True)
        _bar_chart("置信度与边际（Confidence / Margin）", _metric_points(entries, confidence, source=source),
                   legend, confidence.values(), percent=True)
        if ecr:
            _bar_chart("有效压缩率（ECR）", _metric_points(entries, ecr, source=source),
                       legend, ecr.values(), percent=False)


def _select_entries_by_step(runs, *, key_prefix):
    multi_runs = [name for name, by_step in runs.items() if len(by_step) > 1]
    chosen_steps = {}
    for start in range(0, len(multi_runs), 2):
        batch = multi_runs[start : start + 2]
        containers = [st] if len(batch) == 1 else st.columns(len(batch))
        for container, name in zip(containers, batch, strict=True):
            steps = sorted(runs[name])
            chosen_steps[name] = container.selectbox(
                f"{name} · checkpoint step",
                steps,
                index=len(steps) - 1,
                key=f"{key_prefix}:{name}",
            )
    return [
        by_step[chosen_steps[name]] if name in chosen_steps else by_step[max(by_step)]
        for name, by_step in runs.items()
    ]


def _render_qa_tables(entries, source):
    comparisons, routing = [], []
    for entry in entries:
        stats = _stats(entry, source)
        run = {"运行": entry["run_name"], "步数": entry["step"]}
        for view, label in reversed(QA_VIEWS.items()):
            if f"{view}_em" in stats:
                comparisons.append({
                    **run, "模式": label, "题数": stats["samples"],
                    **{name: stats[f"{view}_{key}"]
                       for key, name in (QA_METRICS | QA_CONFIDENCE).items()
                       if f"{view}_{key}" in stats},
                })
        view = "full_context" if entry["step"] is None else "adaptive_expand"
        if f"{view}_em" not in stats:
            continue
        # 分跳汇总跨来源，不能与单一来源的筛选结果混用。
        hops = sorted(entry["summary"].get("by_hops", {})) if source is None else []
        for hop in [None, *hops]:
            values = _stats(entry, source, hop)
            routing.append({
                **run, "范围": f"{hop}-hop" if hop else source or "总体", "题数": values["samples"],
                **{name: values[f"{view}_{key}"]
                   for key, name in (QA_METRICS | QA_ROUTING).items()
                   if f"{view}_{key}" in values},
            })
    columns = {
        label: st.column_config.NumberColumn(format="percent", step=0.0001)
        for label in (QA_SCORES | QA_CONFIDENCE | QA_ROUTING).values()
    }
    columns["ECR"] = st.column_config.NumberColumn(format="%.2f×")
    columns["步数"] = st.column_config.NumberColumn(format="%d")
    columns["证据精确率"] = st.column_config.NumberColumn(
        format="percent", step=0.0001, help="仅统计至少展开过一个块的题目。",
    )
    for column in ("平均轮数", "平均块数"):
        columns[column] = st.column_config.NumberColumn(format="%.2f")
    if all(entry["step"] is None for entry in entries):
        columns["步数"] = None
    st.dataframe(comparisons, hide_index=True, column_config=columns)
    if routing:
        runs = {row["运行"] for row in routing}
        title = "自主展开 · 证据覆盖与停机"
        if any(row["步数"] is None for row in routing):
            title = "全文分跳统计" if all(row["步数"] is None for row in routing) else "分跳对照与自主展开诊断"
        st.markdown(f"**{title}**")
        if len(runs) == 1:
            if routing[0]["步数"] is not None:
                st.caption(f"{routing[0]['运行']} · step {routing[0]['步数']}")
            columns.update({"运行": None, "步数": None})
        st.dataframe(routing, hide_index=True, column_config=columns)


def _render_statistics(runs, *, task, output_id):
    with dashboard_section("汇总统计"):
        entries = _select_entries_by_step(runs, key_prefix=f"stats-step:{task}:{output_id}")
        source = _source_scope(_sources(entries), f"stats-source:{task}:{output_id}")
        if any(entry["step"] is None or "adaptive_expand_em" in entry["summary"]["overall"] for entry in entries):
            _render_qa_tables(entries, source)
        else:
            st.dataframe([
                {
                    "run": entry["run_name"], "step": entry["step"],
                    **_encoding_settings(entry["summary"]["config"]), **_stats(entry, source),
                }
                for entry in entries
            ], hide_index=True)

        with st.expander("评估配置与目录"):
            for entry in entries:
                summary = entry["summary"]
                st.markdown(f"**{_run_label(entry)}**")
                st.text(str(entry["directory"]))
                configuration = {key: summary[key] for key in ("checkpoint", "config", "inputs") if key in summary}
                if judge_summary := entry.get("judge_summary"):
                    configuration["judge"] = {
                        key: value for key, value in judge_summary.items()
                        if key not in (
                            "task", "benchmark", "system_prompt", "details_sha256", "overall", "by_source", "by_hops",
                            "metrics",
                        )
                    }
                st.json(configuration, expanded=False)


def _group_details(entries):
    # 数据筛选或分片顺序可能不同，按来源与样本 ID 对齐各 run。
    groups = {}
    missing = []
    for entry in entries:
        run = entry["run_name"]
        try:
            rows = load_details(entry["directory"]) if entry["has_details"] else []
        except (OSError, ValueError) as error:
            st.warning(f"{run} 的 details.jsonl 读取失败（{error}）。")
            continue
        if not rows:
            missing.append(run)
        for index, row in enumerate(rows):
            if source := entry.get("full_context_source"):
                row = {
                    "source": source, "index": index, "id": row["question_id"],
                    "question": row["question"], "references": row["references"],
                    "full_context_prediction": row["predicted_answer"],
                    "full_context_em": row["exact_match"], "full_context_f1": row["score"],
                    "full_context_ecr": 1.0,
                }
            groups.setdefault((row["source"], row["id"]), {})[run] = row
    if missing:
        st.info(f"这些 run 缺少可用的 details.jsonl（{'、'.join(missing)}）。")
    # 公共评估和各阶段分别保存题目。相同 ID 但题面或参考答案不同的结果不能并排。
    mismatches = []
    for key, answers in groups.items():
        if baseline := next((row for row in answers.values() if "full_context_prediction" in row), None):
            if any(row["question"] != baseline["question"] or row["references"] != baseline["references"]
                   for row in answers.values()):
                mismatches.append(key)
    if mismatches:
        st.warning(
            f"已跳过 {len(mismatches)} 道与 Full Context 的问题或参考答案不一致的题目"
            f"（首个 ID 为 {mismatches[0][1]}）。"
        )
        for key in mismatches:
            del groups[key]
    return groups


def _show_references(title, texts_by_run):
    if not texts_by_run:
        return
    by_text = {}
    for run, text in texts_by_run.items():
        by_text.setdefault(text, []).append(run)
    st.caption(title)
    for text, runs in by_text.items():
        if len(by_text) > 1:
            st.caption("、".join(runs))
        st.code(text, language=None, wrap_lines=True)


def render_lm_samples(runs, *, output_id):
    with st.container(border=True):
        st.subheader("逐样本 AE 重构与指标对照")
        entries = _select_entries_by_step(runs, key_prefix=f"lm-samples-step:{output_id}")
        groups = _group_details(entries)
        if not groups:
            return
        scope = output_id
        first_run = entries[0]["run_name"]
        references = {key: rows.get(first_run, next(iter(rows.values()))) for key, rows in groups.items()}
        source_col, search_col, sort_col = st.columns([1, 2, 2])
        source = source_col.selectbox(
            "样本来源", [None, *sorted({key[0] for key in groups})],
            format_func=lambda value: value if value is not None else "全部",
            key=f"lm-sample-source:{scope}",
        )
        query = search_col.text_input("搜索样本 ID 或标题", key=f"lm-sample-query:{scope}").strip().casefold()
        order = sort_col.selectbox(
            "样本排序", ["index", "ae_gen_rouge_l", "ntp_recovery"],
            format_func=lambda value: value if value == "index" else f"首个 run 的 {value}（降序）",
            key=f"lm-sample-order:{scope}",
        )
        generated = {
            key for key, rows in groups.items() if any("ae_prediction" in row for row in rows.values())
        }
        only_generated = bool(generated) and st.checkbox(
            "仅看含 AE 生成样例", value=True, key=f"lm-sample-generated:{scope}",
        )
        candidates = [
            key for key, row in references.items()
            if (source is None or key[0] == source)
            and (not only_generated or key in generated)
            and (query in str(key[1]).casefold() or query in (row.get("title") or "").casefold())
        ]
        candidates.sort(key=lambda key: (references[key]["index"], key))
        if order != "index":
            # 未评该样本或指标为空的记录排在有数值的记录之后。
            scores = {key: groups[key].get(first_run, {}).get(order) for key in candidates}
            candidates.sort(key=lambda key: float("-inf") if scores[key] is None else scores[key], reverse=True)
        if not candidates:
            st.info("当前筛选条件下没有样本。")
            return
        sample = st.selectbox(
            "样本", candidates,
            format_func=lambda key: f'{references[key]["index"]} · {key[0]} · {key[1]}'
            + (f' · {references[key]["title"]}' if references[key].get("title") else ""),
            key=f"lm-sample:{scope}",
        )
        selected = groups[sample]
        row = references[sample]
        st.text(f'index {row["index"]} · {row["source"]} · {row["id"]}')
        if row.get("title"):
            st.text(row["title"])

        generation_metrics = {
            "ae_gen_rouge_l": "ROUGE-L", "ae_gen_token_f1": "Token F1",
            "ae_gen_number_recall": "Number Recall", "ae_gen_len_ratio": "Len Ratio",
        }
        metadata = {"index", "id", "source", "title", "ae_reference", "ae_prediction"}
        st.dataframe([
            {
                "run": run, "step": entry["step"],
                **{key: value for key, value in selected[run].items()
                   if key not in metadata and key not in generation_metrics},
            }
            for entry in entries if (run := entry["run_name"]) in selected
        ], hide_index=True)
        if sample not in generated:
            return

        _show_references("参考原文", {
            run: row["ae_reference"] for run, row in selected.items() if "ae_reference" in row
        })
        st.markdown("**AE 重构输出**")
        for entry in entries:
            run = entry["run_name"]
            row = selected.get(run, {})
            st.caption(run)
            if "ae_prediction" not in row:
                st.text("该 run 没有此样本的 AE 生成结果。")
                continue
            st.code(row["ae_prediction"] or "（空输出）", language=None, wrap_lines=True)
            values = []
            for metric, label in generation_metrics.items():
                value = row.get(metric)
                values.append(f"{label} {value:.3f}" if value is not None else f"{label} —")
            st.caption(" · ".join(values))


def _qa_status_matches(rows, status):
    if status == "全部":
        return True
    if status == "仅看答错":
        return any(
            next(row[f"{v}_em"] for v in reversed(QA_VIEWS) if f"{v}_em" in row) == 0
            for row in rows.values()
        )
    return len({
        (row[f"{v}_prediction"], row[f"{v}_em"])
        for row in rows.values() for v in QA_VIEWS if f"{v}_prediction" in row
    }) > 1


def _show_qa_prediction(answer, judgment, view, compact=False):
    st.code(answer[f"{view}_prediction"] or "（空回答）", language=None, wrap_lines=True)
    if compact:
        scores = [f"EM {answer[f'{view}_em']:.0f}", f"F1 {answer[f'{view}_f1']:.1%}"]
        if (ecr := answer.get(f"{view}_ecr")) is not None:
            scores.append(f"ECR {ecr:.2f}×")
        confidence = [
            f"{label} {value:.2%}" for key, label in QA_CONFIDENCE.items()
            if (value := answer.get(f"{view}_{key}")) is not None
        ]
        st.caption(" · ".join(scores), help=" · ".join(confidence) or None)
    correct = judgment.get(f"{view}_judge_correct")
    if correct is not None:
        verdict = "裁判判定正确" if correct else "裁判判定错误"
        if compact:
            with st.expander(verdict):
                st.text(judgment[f"{view}_judge_reason"])
        else:
            st.caption(verdict)
            st.code(judgment[f"{view}_judge_reason"], language=None, wrap_lines=True)


def _show_qa_comparison(answer, judgment):
    views = [v for v in reversed(QA_VIEWS) if f"{v}_prediction" in answer]
    for column, view in zip(st.columns(len(views), border=True), views, strict=True):
        with column:
            st.markdown(f"**{QA_VIEWS[view]}**")
            _show_qa_prediction(answer, judgment, view, compact=True)
    if "adaptive_expand_expansions" in answer:
        rounds = answer["adaptive_expand_expansions"]
        trace = " → ".join(map(str, rounds)) or "未展开"
        st.caption(
            f"块编号从 0 开始 · 真值 {answer['evidence_chunks']} · 自主展开 {trace}"
        )


def render_qa_samples(runs, *, output_id):
    with dashboard_section("逐题回答合并对照"):
        entries = _select_entries_by_step(runs, key_prefix=f"qa-samples-step:qa:{output_id}")
        groups = _group_details(entries)
        if not groups:
            return
        scope = output_id
        references = {key: next(iter(rows.values())) for key, rows in groups.items()}
        sources = sorted({key[0] for key in groups})
        source = None
        if len(sources) > 1:
            source_col, status_col, query_col = st.columns([1, 2, 2])
            source = source_col.selectbox(
                "题目来源", [None, *sources],
                format_func=lambda value: value if value is not None else "全部",
                key=f"qa-sample-source:{scope}",
            )
        else:
            status_col, query_col = st.columns([1, 2])
        status = status_col.selectbox(
            "答题状态", ["全部", "仅看答错", "仅看分歧"],
            help="答错指任一运行的主模式 EM 为 0，基线使用全文，其他运行依次优先自主展开、真值展开、零展开。"
                 "分歧指不同运行或模式的预测文本或 EM 有差异。",
            key=f"qa-sample-status:{scope}",
        )
        query = query_col.text_input("问题关键词", key=f"qa-sample-query:{scope}").strip().casefold()
        candidates = [
            key for key, row in references.items()
            if (source is None or key[0] == source)
            and query in row["question"].casefold()
            and _qa_status_matches(groups[key], status)
        ]
        candidates.sort(key=lambda key: (references[key]["index"], key))
        if not candidates:
            st.info("当前筛选条件下没有题目。")
            return
        sample = st.selectbox(
            "题目", candidates,
            format_func=lambda key: f'{key[0]} · {key[1]} · {references[key]["question"]}',
            key=f"qa-sample:{scope}",
        )
        selected = groups[sample]
        st.text(references[sample]["question"])
        _show_references("参考答案", {
            run: "\n".join(row["references"]) for run, row in selected.items()
        })
        has_gold = any("gold_expand_em" in answer for answer in selected.values())
        compact = any("adaptive_expand_em" in answer or "full_context_em" in answer for answer in selected.values())
        judgments = {}
        for entry in entries:
            run = entry["run_name"]
            if run in selected and entry.get("judge_summary") and entry["has_judge_details"]:
                try:
                    if judgment := load_judge_details(entry["directory"], entry.get("full_context_source")).get(sample):
                        judgments[run] = judgment
                except (OSError, ValueError) as error:
                    st.warning(f"{run} 的 judge_details.jsonl 读取失败（{error}）。")
        baselines = [entry["run_name"] for entry in entries if entry["step"] is None]
        if baselines:
            for column, run in zip(st.columns(len(baselines), border=True), baselines, strict=True):
                with column:
                    st.markdown(f"**{run}**")
                    if run in selected:
                        _show_qa_prediction(selected[run], judgments.get(run, {}), "full_context", compact=True)
                    else:
                        st.text("该基线没有此题的回答记录。")
        table = []
        for entry in entries:
            if entry["step"] is None:
                continue
            run = entry["run_name"]
            if run not in selected:
                st.caption(run)
                st.text("该 run 没有此题的回答记录。")
                continue
            answer = selected[run]
            judgment = judgments.get(run, {})
            if compact:
                st.caption(_run_label(entry))
                _show_qa_comparison(answer, judgment)
                continue
            has_gold_prediction = "gold_expand_prediction" in answer
            st.caption(f"{run} · 零展开" if has_gold_prediction else run)
            _show_qa_prediction(answer, judgment, "zero_expand")
            if has_gold_prediction:
                st.caption(f"{run} · 真值展开")
                _show_qa_prediction(answer, judgment, "gold_expand")
            metrics = {
                "run": run,
                "step": entry["step"],
                "zero_expand_em": answer["zero_expand_em"],
                "zero_expand_f1": answer["zero_expand_f1"],
                "zero_expand_confidence": answer["zero_expand_confidence"],
                "zero_expand_margin": answer["zero_expand_margin"],
            }
            if has_gold:
                metrics.update({
                    "gold_expand_em": answer.get("gold_expand_em"),
                    "gold_expand_f1": answer.get("gold_expand_f1"),
                    "gold_expand_confidence": answer.get("gold_expand_confidence"),
                    "gold_expand_margin": answer.get("gold_expand_margin"),
                    "zero_expand_ecr": answer.get("zero_expand_ecr"),
                    "gold_expand_ecr": answer.get("gold_expand_ecr"),
                })
            if judgments:
                metrics["zero_expand_judge_correct"] = judgment.get("zero_expand_judge_correct")
                if has_gold:
                    metrics["gold_expand_judge_correct"] = judgment.get("gold_expand_judge_correct")
            table.append(metrics)
        if table:
            st.dataframe(table, hide_index=True)


def main(argv=None):
    args = parse_args(argv)
    paths = _scan_paths(args.input)
    st.set_page_config(page_title=PAGE_TITLE, layout="wide")
    st.title(PAGE_TITLE)

    st.sidebar.header("扫描路径")
    for path in paths:
        st.sidebar.caption(str(path))
    if st.sidebar.button("刷新结果"):
        st.cache_data.clear()
        st.rerun()

    entries = discover_eval_entries(paths)
    if not entries:
        st.info("未找到 LM 或 QA 评估结果。请检查扫描路径，或先运行 eval_lm.sh / eval_qa.sh。")
        return

    checkpoint_runs = {entry["run_name"] for entry in entries if entry["step"] is not None}
    run_indices = {name: index for index, name in enumerate(sorted(checkpoint_runs, key=natural_key))}
    tasks = [task for task in TASK_LABELS if any(entry["task"] == task for entry in entries)]
    if len(tasks) > 1:
        task = st.sidebar.radio("评估任务", tasks, format_func=TASK_LABELS.__getitem__)
    else:
        task = tasks[0]
        st.sidebar.caption(TASK_LABELS[task])

    task_entries = [entry for entry in entries if entry["task"] == task]
    output_ids = sorted({entry["output_id"] for entry in task_entries}, key=natural_key)
    if len(output_ids) > 1:
        output_id = st.sidebar.selectbox("数据集 / output_id", output_ids, key=f"dataset:{task}")
    else:
        output_id = output_ids[0]
        st.sidebar.caption(f"数据集 · {output_id}")

    runs = {}
    for entry in task_entries:
        if entry["output_id"] == output_id:
            by_step = runs.setdefault(entry["run_name"], {})
            if entry["step"] is None and None in by_step:
                st.error(
                    f"{output_id} 检测到多份 {entry['run_name']} 结果，请用 --input 为同一生成上限只指定一份基线。"
                    f"冲突目录为 {by_step[None]['directory']} 和 {entry['directory']}。"
                )
                return
            by_step.setdefault(entry["step"], entry)
    st.sidebar.header("运行筛选")
    selected = {}
    for name, by_step in runs.items():
        tag = by_step[max(by_step)]["config_tag"]
        label = f"{name} · {tag}" if tag else name
        if st.sidebar.checkbox(label, value=True, key=f"run:{task}:{output_id}:{name}"):
            selected[name] = by_step
    if not selected:
        st.info("请在侧边栏勾选需要比较的运行。")
        return

    multiple_steps = any(len(by_step) > 1 for by_step in selected.values())
    latest = [by_step[max(by_step)] for by_step in selected.values()]
    history = [entry for by_step in selected.values() for entry in by_step.values()] if multiple_steps else []
    legend = _chart_legend(latest, run_indices)
    if task == "lm":
        _render_lm_charts(latest, legend, history)
    else:
        _render_qa_charts(latest, legend, history)
    _render_statistics(selected, task=task, output_id=output_id)
    if task == "lm":
        render_lm_samples(selected, output_id=output_id)
    else:
        render_qa_samples(selected, output_id=output_id)


if __name__ == "__main__":
    main()
