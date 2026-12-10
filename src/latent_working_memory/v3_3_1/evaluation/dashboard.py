"""本地比较 v3.3.1 Stage 0 的 LM 与 QA 及 Stage A 的 QA 独立评估结果。"""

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
    grouped_bar_x_encoding,
    grouped_bar_x_offset_encoding,
    interactive_line_chart_spec,
    reference_rule_layer,
    render_vega_chart,
    zero_bar_indicator_layers,
)


DEFAULT_INPUT_ROOT = Path("artifacts/v3-3-1")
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
QA_SCORES = {"zero_expand_em": "零展开 EM", "zero_expand_f1": "零展开 F1"}
QA_CONFIDENCE = {
    "zero_expand_confidence": "零展开 Confidence",
    "zero_expand_margin": "零展开 Margin",
}
QA_STAGE_A_CONFIDENCE = {
    "gold_expand_confidence": "真值展开 Confidence",
    "gold_expand_margin": "真值展开 Margin",
    **QA_CONFIDENCE,
}
QA_STAGE_A_SCORES = {
    "gold_expand_em": "真值展开 EM", "gold_expand_f1": "真值展开 F1", **QA_SCORES,
}
QA_JUDGE_SCORES = {"zero_expand_judge_acc": "零展开 Judge Acc"}
QA_STAGE_A_JUDGE_SCORES = {"gold_expand_judge_acc": "真值展开 Judge Acc", **QA_JUDGE_SCORES}
QA_ECR = {"zero_expand_ecr": "零展开 ECR", "gold_expand_ecr": "真值展开 ECR"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, nargs="+", action="extend", default=[], metavar="DIRECTORY",
        help=f"一个或多个总产物、训练 run、评估 checkpoint 或结果目录（默认 {DEFAULT_INPUT_ROOT}）",
    )
    args = parser.parse_args(argv)
    args.input = args.input or [DEFAULT_INPUT_ROOT]
    return args


def _resolve_input(path):
    path = Path(path).expanduser()
    return (path if path.exists() else PROJECT_ROOT / path).resolve()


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


def _load_judge_summary(directory, has_details):
    try:
        summary = _load_summary(_signature(directory / "judge_summary.json"))
    except OSError:
        return None, False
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
    directories = set()
    for input_path in input_paths:
        root = _resolve_input(input_path)
        if ".locks" in root.parts:
            continue
        for current, children, files in walk(root):
            if ".locks" in children:
                children.remove(".locks")
            if "summary.json" in files:
                directories.add(Path(current).resolve())

    entries = []
    for directory in directories:
        try:
            summary = _load_summary(_signature(directory / "summary.json"))
        except OSError:
            continue
        if (
            not isinstance(summary, dict) or summary.get("task") not in ("lm", "qa")
            or not isinstance(summary.get("output_id"), str)
            or any(not isinstance(summary.get(key), dict) for key in _SUMMARY_MAPPINGS)
            or not isinstance(summary["config"].get("encoding", {}), dict)
        ):
            continue
        if summary["task"] == "qa":
            overall = summary["overall"]
            if (
                not isinstance(overall.get("zero_expand_em"), (int, float))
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
        has_details = (directory / "details.jsonl").is_file()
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
        entry["task"], entry["output_id"], natural_key(entry["run_name"]),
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


def load_judge_details(directory):
    path = Path(directory).resolve() / "judge_details.jsonl"
    try:
        rows = _load_details_cached(_signature(path))
    except FileNotFoundError:
        return {}
    return {(row["source"], row["id"]): row for row in rows}


def run_color(run_index: int, lightness: float = 0.46, saturation: float = 0.65) -> str:
    hue = (0.60 + run_index * 0.61803398875) % 1.0
    return "#" + "".join(f"{round(channel * 255):02x}" for channel in hls_to_rgb(hue, lightness, saturation))


def _stats(entry, source=None):
    summary = entry["summary"]
    stats = summary["overall"] if source is None else summary["by_source"].get(source, {})
    if judge_summary := entry.get("judge_summary"):
        judge_stats = judge_summary["overall"] if source is None else judge_summary["by_source"].get(source)
        if isinstance(judge_stats, dict):
            return {
                **stats,
                **{metric: value for metric, value in judge_stats.items() if metric.endswith("_judge_acc")},
            }
    return stats


def _sources(entries):
    return sorted({source for entry in entries for source in entry["summary"]["by_source"]}, key=natural_key)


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
        {"field": "step", "type": "quantitative", "title": "Checkpoint step", "format": "d"},
        {"field": "source", "type": "nominal", "title": "来源"},
        {"field": "metric", "type": "nominal", "title": "指标"},
        {"field": "value", "type": "quantitative", "title": "数值", "format": ".3%" if percent else ".5g"},
    ]


def _bar_chart(title, rows, colors, categories, percent=False, references=(), height=230):
    st.markdown(f"**{title}**")
    if not rows:
        st.caption("当前范围暂无可绘制的指标。")
        return
    domain = list(colors)
    position = {
        "x": grouped_bar_x_encoding({
            "field": "category", "type": "nominal", "sort": list(categories),
            "axis": {"title": None, "labelAngle": 0},
        }),
        "xOffset": grouped_bar_x_offset_encoding({"field": "run", "type": "nominal", "sort": domain}),
        "y": _y_encoding(rows, percent),
    }
    color = {
        "field": "run", "type": "nominal",
        "scale": {"domain": domain, "range": list(colors.values())},
        "legend": {"orient": "top", "title": None, "values": domain, "labelLimit": 0},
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


def _trend_chart(title, rows, colors, percent=False, references=()):
    st.markdown(f"**{title}**")
    if not rows:
        st.caption("当前范围暂无可绘制的指标。")
        return
    render_vega_chart(rows, {
        **interactive_line_chart_spec(
            x={"field": "step", "type": "quantitative", "title": "Checkpoint step",
               "scale": {"zero": False}, "axis": {"format": "d", "tickMinStep": 1}},
            y=_y_encoding(rows, percent),
            colors=colors,
            series_field="run",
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


def _render_trend_grid(history, specs, colors, *, source=None, columns=2):
    for start in range(0, len(specs), columns):
        for column, (metric, title, percent, references) in zip(
            st.columns(columns), specs[start : start + columns], strict=False
        ):
            with column:
                rows = _metric_points(history, {metric: title}, source=source)
                _trend_chart(title, rows, colors, percent=percent, references=references)


def _render_lm_charts(entries, colors, history):
    sources = _sources(history or entries)
    output_id = entries[0]["output_id"]
    with st.container(border=True):
        st.subheader("质量与损失")
        source = _source_scope(sources, f"lm-quality-source:{output_id}")
        if history:
            _render_trend_grid(history, LM_QUALITY_LOSS_TRENDS, colors, source=source)
        else:
            _bar_chart("恢复率与 AE 质量", _metric_points(entries, LM_QUALITY, source=source),
                       colors, LM_QUALITY.values(), percent=True, references=(0, 1))
            _bar_chart("损失对比（NLL，越低越好）", _metric_points(entries, LM_LOSSES, source=source),
                       colors, LM_LOSSES.values())

    with st.container(border=True):
        st.subheader("写入几何")
        source = _source_scope(sources, f"lm-geometry-source:{output_id}")
        if history:
            _render_trend_grid(history, LM_GEOMETRY_TRENDS, colors, source=source)
        else:
            for column, (title, metrics, references) in zip(st.columns(3), LM_GEOMETRY, strict=True):
                with column:
                    _bar_chart(title, _metric_points(entries, metrics, source=source), colors, metrics.values(),
                               references=references, height=165)


def _render_qa_charts(entries, colors, history):
    displayed = history or entries
    sources = _sources(displayed)
    output_id = entries[0]["output_id"]
    present = {metric for entry in displayed for metric in _stats(entry)}
    has_gold = "gold_expand_em" in present
    has_ecr = not present.isdisjoint(QA_ECR)
    has_judge = any(metric.endswith("_judge_acc") for metric in present)
    scores = QA_STAGE_A_SCORES if has_gold else QA_SCORES
    if has_judge:
        judge_scores = QA_STAGE_A_JUDGE_SCORES if has_gold else QA_JUDGE_SCORES
        scores = {
            **{metric: label for metric, label in judge_scores.items() if not history or metric in present},
            **scores,
        }
    views = ("gold_expand", "zero_expand") if has_gold else ("zero_expand",)
    scores_by_view = [
        {metric: label for metric, label in scores.items() if metric.startswith(view)}
        for view in views
    ]
    confidence = QA_STAGE_A_CONFIDENCE if has_gold else QA_CONFIDENCE
    confidence_by_view = [
        {metric: label for metric, label in confidence.items() if metric.startswith(view)}
        for view in views
    ]
    with st.container(border=True):
        st.subheader("问答质量与诊断")
        stale = [f"{entry['run_name']} · step {entry['step']}" for entry in displayed if entry.get("judge_stale")]
        if stale:
            st.warning(f"details.jsonl 与 Judge Accuracy 汇总不匹配，已跳过对应的裁判结果（{'、'.join(stale)}）。")
        source = _source_scope(sources, f"qa-metrics-source:{output_id}")
        if history:
            metric_groups = [(metrics, True) for metrics in (*scores_by_view, *confidence_by_view)]
            if has_gold and has_ecr:
                metric_groups.append((QA_ECR, False))
            for metrics, percent in metric_groups:
                specs = [(metric, label, percent, ()) for metric, label in metrics.items()]
                _render_trend_grid(history, specs, colors, source=source, columns=len(metrics))
        else:
            scores = {metric: label for metrics in scores_by_view for metric, label in metrics.items()}
            title = "问答质量（Judge / EM / F1）" if has_judge else "问答 EM / F1"
            _bar_chart(title, _metric_points(entries, scores, source=source),
                       colors, scores.values(), percent=True)
            _bar_chart("置信度与边际（Confidence / Margin）", _metric_points(entries, confidence, source=source),
                       colors, confidence.values(), percent=True)
            if has_ecr:
                _bar_chart("有效压缩率（ECR）", _metric_points(entries, QA_ECR, source=source),
                           colors, QA_ECR.values(), percent=False)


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


def _render_statistics(runs, *, task, output_id):
    with st.container(border=True):
        st.subheader("汇总统计")
        entries = _select_entries_by_step(runs, key_prefix=f"stats-step:{task}:{output_id}")
        source = _source_scope(_sources(entries), f"stats-source:{task}:{output_id}")
        rows = []
        for entry in entries:
            rows.append({
                "run": entry["run_name"], "step": entry["step"],
                **_encoding_settings(entry["summary"]["config"]), **_stats(entry, source),
            })
        st.dataframe(rows, hide_index=True)

        with st.expander("评估配置与目录"):
            for entry in entries:
                summary = entry["summary"]
                st.markdown(f"**{entry['run_name']} · step {entry['step']}**")
                st.text(str(entry["directory"]))
                configuration = {key: summary[key] for key in ("checkpoint", "config", "inputs")}
                if judge_summary := entry.get("judge_summary"):
                    configuration["judge"] = {
                        key: value for key, value in judge_summary.items()
                        if key not in (
                            "task", "benchmark", "system_prompt", "details_sha256", "overall", "by_source", "by_hops",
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
        for row in rows:
            groups.setdefault((row["source"], row["id"]), {})[run] = row
    if missing:
        st.info(f"这些 run 缺少可用的 details.jsonl（{'、'.join(missing)}）。")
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
            (row["gold_expand_em"] if "gold_expand_em" in row else row["zero_expand_em"]) == 0
            for row in rows.values()
        )
    return len({
        (row["zero_expand_prediction"], row["zero_expand_em"],
         row.get("gold_expand_prediction"), row.get("gold_expand_em"))
        for row in rows.values()
    }) > 1


def _show_qa_prediction(answer, judgment, view):
    st.code(answer[f"{view}_prediction"] or "（空回答）", language=None, wrap_lines=True)
    correct = judgment.get(f"{view}_judge_correct")
    if correct is not None:
        verdict = "正确" if correct else "错误"
        st.caption(f"裁判判定 {verdict}")
        st.code(judgment[f"{view}_judge_reason"], language=None, wrap_lines=True)


def render_qa_samples(runs, *, output_id):
    with st.container(border=True):
        st.subheader("逐题回答合并对照")
        entries = _select_entries_by_step(runs, key_prefix=f"qa-samples-step:qa:{output_id}")
        groups = _group_details(entries)
        if not groups:
            return
        scope = output_id
        references = {key: next(iter(rows.values())) for key, rows in groups.items()}
        source_col, status_col, query_col = st.columns([1, 2, 2])
        source = source_col.selectbox(
            "题目来源", [None, *sorted({key[0] for key in groups})],
            format_func=lambda value: value if value is not None else "全部",
            key=f"qa-sample-source:{scope}",
        )
        error_help = "答错指至少一个预测的 EM 为 0。"
        if any("gold_expand_em" in _stats(entry) for entry in entries):
            error_help = "答错指至少一个 run 的 EM 为 0（有真值展开时使用真值展开 EM）。"
        status = status_col.selectbox(
            "答题状态", ["全部", "仅看答错", "仅看分歧"],
            help=f"{error_help}分歧指不同 run 的预测文本或 EM 有差异。",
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
        judgments = {}
        for entry in entries:
            run = entry["run_name"]
            if run in selected and entry.get("judge_summary") and entry["has_judge_details"]:
                try:
                    if judgment := load_judge_details(entry["directory"]).get(sample):
                        judgments[run] = judgment
                except (OSError, ValueError) as error:
                    st.warning(f"{run} 的 judge_details.jsonl 读取失败（{error}）。")
        table = []
        for entry in entries:
            run = entry["run_name"]
            if run not in selected:
                st.caption(run)
                st.text("该 run 没有此题的回答记录。")
                continue
            answer = selected[run]
            judgment = judgments.get(run, {})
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
        st.dataframe(table, hide_index=True)


def main(argv=None):
    args = parse_args(argv)
    paths = list(dict.fromkeys(_resolve_input(path) for path in args.input))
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

    run_indices = {
        name: index for index, name in enumerate(sorted({entry["run_name"] for entry in entries}, key=natural_key))
    }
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
            runs.setdefault(entry["run_name"], {}).setdefault(entry["step"], entry)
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
    colors = {name: run_color(run_indices[name]) for name in selected}
    if task == "lm":
        _render_lm_charts(latest, colors, history)
    else:
        _render_qa_charts(latest, colors, history)
    _render_statistics(selected, task=task, output_id=output_id)
    if task == "lm":
        render_lm_samples(selected, output_id=output_id)
    else:
        render_qa_samples(selected, output_id=output_id)


if __name__ == "__main__":
    main()
