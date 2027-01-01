"""扫描评估目录，按数据集与评估条件对齐 checkpoint、逐题记录和 Vanilla 基线。"""

from collections import defaultdict
from hashlib import sha256
import json
from os import walk
from pathlib import Path
import re

import streamlit as st

from benchmarks.data import LOCOMO_CATEGORIES
from benchmarks.documents import mean_score
from benchmarks.qasper.evaluate import answer_type_groups
from benchmarks.vendor.longbench import QA_SUBSETS
from latent_working_memory.v3_3_1.scoring import summarize_qa_groups

from . import FINE_PREFILL_TAGS, QA_BENCHMARK_IDS, qa_dataset_name


DEFAULT_INPUT_ROOT = Path("artifacts/v3-3-1")
VANILLA_ROOT = Path("artifacts/baselines/vanilla/eval/Qwen3-4B-Instruct-2507")
VANILLA_VARIANTS = {
    "official": ("musique_dev", "musique"),
    "ext": ("musique-dev-ext", "musique-dev-ext"),
}
PROJECT_ROOT = Path(__file__).resolve().parents[4]
_CHECKPOINT_STEP = re.compile(r"global_step_\d+")
_SUMMARY_MAPPINGS = ("checkpoint", "config", "inputs", "overall", "by_source")
_MASK_LABELS = {"chunk_independent": "indep", "chunk_contextualized": "ctx"}
_OVERRIDES = ("fine_prefill_loop", "fine_prefill_answer", "router_rel_threshold")
_PREFILL_MODES = {tag: mode for mode, tag in FINE_PREFILL_TAGS.items()}
_LEGACY_OUTPUT = re.compile(
    r"(musique_dev|musique-dev-ext|qasper_test|locomo)(?=_rel|_pf-)"
    r"(?:_rel(?P<rel>\d+(?:p\d+)?))?(?:_pf-(?P<pf>[a-z0-9_-]+))?"
)


def _resolve_input(path, project_root):
    path = Path(path).expanduser()
    return (path if path.exists() else project_root / path).resolve()


def scan_paths(input_paths, project_root):
    paths = list(dict.fromkeys(_resolve_input(path, project_root) for path in input_paths))
    baseline = _resolve_input(VANILLA_ROOT, project_root)
    if _resolve_input(DEFAULT_INPUT_ROOT, project_root) in paths and baseline.is_dir() and baseline not in paths:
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


def _has_override(summary):
    return any(summary["inputs"].get(key) is not None for key in _OVERRIDES)


def _dataset_id(summary):
    inputs = summary["inputs"]
    output_id = summary["output_id"]
    if summary["task"] == "lm":
        return output_id
    if dataset_id := inputs.get("dataset_id"):
        if summary.get("benchmark") == "longbench_qa" and set(inputs["subsets"]) != set(QA_SUBSETS):
            return f"{dataset_id}_{'-'.join(inputs['subsets'])}"
        return dataset_id
    # 老摘要的自定义目录名可能恰好包含 rel / pf，只有标准数据集或显式覆盖才归并。
    if match := _LEGACY_OUTPUT.fullmatch(output_id):
        return match[1]
    if _has_override(summary):
        if benchmark_id := QA_BENCHMARK_IDS.get(summary.get("benchmark")):
            return benchmark_id
        if data := inputs.get("data"):
            return qa_dataset_name(Path(data))
    return output_id


def _legacy_conditions(match):
    defaults = {}
    if rel := match["rel"]:
        defaults["router_rel_threshold"] = float(rel.replace("p", ".")) if "p" in rel else int(rel) / 100
    if pf := match["pf"]:
        loop, _, answer = pf.partition("_")
        if pf.startswith("loop-"):
            loop, answer = pf[5:], ""
        elif pf.startswith("ans-"):
            loop, answer = "", pf[4:]
        else:
            answer = answer or loop
        if loop in _PREFILL_MODES:
            defaults["fine_prefill_loop"] = _PREFILL_MODES[loop]
        if answer in _PREFILL_MODES:
            defaults["fine_prefill_answer"] = _PREFILL_MODES[answer]
    return defaults


def _condition_key(summary):
    stage = summary.get("checkpoint", {}).get("stage")
    if stage == "stage0" or summary.get("task") == "lm":
        return None, None, None
    inputs, config = summary["inputs"], summary["config"]
    # 目录后缀仅补足旧摘要未记录的条件，不能覆盖实际配置或显式参数。
    defaults = {}
    if "dataset_id" not in inputs and (match := _LEGACY_OUTPUT.fullmatch(summary.get("output_id", ""))):
        defaults = _legacy_conditions(match)
    effective = defaults | config | (config.get("expansion") or {}) | inputs
    return (
        effective.get("fine_prefill_loop", None if stage == "stage_a" else "independent"),
        effective.get("fine_prefill_answer", "independent"),
        effective.get("router_rel_threshold"),
    )


def fine_prefill_label(loop, answer):
    if answer is None:
        return None
    if loop is None or loop == answer:
        return FINE_PREFILL_TAGS[answer]
    return f"{FINE_PREFILL_TAGS[loop]}/{FINE_PREFILL_TAGS[answer]}"


def condition_tag(summary, show_default=False):
    loop, answer, threshold = _condition_key(summary)
    prefill = fine_prefill_label(loop, answer)
    tags = []
    if prefill and (show_default or prefill != "indep"):
        tags.append(f"pf:{prefill}")
    if threshold is not None:
        tags.append(f"rel:{threshold}")
    return " ".join(tags)


def _label_series(entries):
    # 同一条件跨步沿用同一标签，筛选运行或切换步数不会改变图例和逐题索引。
    runs = defaultdict(list)
    for entry in entries:
        entry["series_label"] = entry["run_name"]
        if entry["task"] == "qa" and entry["step"] is not None:
            entry["condition_key"] = _condition_key(entry["summary"])
            runs[entry["dataset_id"], entry["run_name"]].append(entry)
    for (_, name), run in runs.items():
        multiple = len({entry["condition_key"] for entry in run}) > 1
        explicit = any(_has_override(entry["summary"]) for entry in run)
        for entry in run:
            show_default = multiple or (explicit and entry["condition_key"][2] is None)
            tag = condition_tag(entry["summary"], show_default=show_default)
            if tag:
                entry["series_label"] = f"{name} [{tag}]"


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


def encoding_tag(config):
    settings = _encoding_settings(config)
    cr, m, mask = settings["cr"], settings["m"], settings["mask"]
    compression = f"{cr:g}× (m={m})" if cr is not None else None
    mask_label = _MASK_LABELS.get(mask, mask) if isinstance(mask, str) else None
    return " · ".join(
        part for part in (settings["pooling"], compression, mask_label) if isinstance(part, str) and part
    )


def config_tag(summary):
    return " · ".join(filter(None, (encoding_tag(summary["config"]), condition_tag(summary))))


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
    """公共基线的 F1、可选 EM 和 Judge 使用同一套看板字段。"""
    def scores(row):
        if metrics["metric"] == "judge_accuracy":
            return {"full_context_judge_acc": row["score"]}
        return {
            "samples": row["samples"],
            **({"full_context_em": row["exact_match"]} if "exact_match" in row else {}),
            "full_context_f1": row["score"], "full_context_ecr": 1.0,
        }

    overall = scores(metrics)
    result = {"task": "qa", "overall": overall, "by_source": {source: overall}}
    groups = [row for row in metrics["groups"] if row["samples"]]
    if source == "locomo":
        result["by_group"] = {LOCOMO_CATEGORIES[row["category"]]: scores(row) for row in groups}
    elif source == "qasper":
        if metrics["metric"] == "answer_f1":
            overall["full_context_by_answer_type"] = groups
    else:
        result["by_hops"] = {str(row["hops"]): scores(row) for row in groups}
    return result


def _load_judge_summary(directory, has_details, full_context_source=None):
    try:
        summary = _load_summary(_signature(directory / "judge_summary.json"))
    except OSError:
        return None, False
    if full_context_source and isinstance(summary, dict):
        benchmark = full_context_source if full_context_source in ("locomo", "qasper") else "musique"
        if summary.get("benchmark") != benchmark or summary.get("metrics", {}).get("metric") != "judge_accuracy":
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
    for root in input_paths:
        root = Path(root).resolve()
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
        if summary.get("method") == "vanilla":
            settings = dict(summary.get("settings", {}))
            benchmark = summary.get("benchmark")
            variant = settings.get("input_variant")
            if benchmark == "locomo":
                output_id = source = "locomo"
                protocol = summary["protocol"]
                if protocol["categories"] != [1, 2, 3, 4] or protocol["max_new_tokens"] != 50:
                    continue
                settings["max_new_tokens"] = 50
            elif benchmark == "qasper" and summary.get("split") == "test":
                output_id, source = "qasper_test", "qasper"
                if settings.get("max_new_tokens") != 128:
                    continue
            elif benchmark == "musique" and summary.get("split") == "dev" and variant in VANILLA_VARIANTS:
                output_id, source = VANILLA_VARIANTS[variant]
                if settings.get("max_new_tokens") not in (32, 128):
                    continue
            else:
                continue
            budget = settings["max_new_tokens"]
            if (
                settings.get("seed") != 42
                or Path(settings["model"]["model_name_or_path"]).name != VANILLA_ROOT.name
                or summary.get("metrics", {}).get("metric") != ("f1" if benchmark == "locomo" else "answer_f1")
            ):
                continue
            judge_summary, judge_stale = _load_judge_summary(directory, has_details, source)
            entries.append({
                "directory": directory, "task": "qa", "output_id": output_id, "dataset_id": output_id,
                "run_name": f"Vanilla · {budget}", "step": None, "stage": None,
                "full_context_source": source,
                "summary": {
                    "config": settings, "inputs": summary["data"], "benchmark": benchmark,
                    **_full_context_groups(summary["metrics"], source),
                },
                "has_details": has_details, "judge_summary": judge_summary, "judge_stale": judge_stale,
                "has_judge_details": (directory / "judge_details.jsonl").is_file(),
                "config_tag": VANILLA_ROOT.name,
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
                or not isinstance(overall.get("zero_expand_f1"), (int, float))
                or "zero_expand_easy_rate" in overall
                or (
                    ("gold_expand_f1" in overall or "gold_expand_em" in overall)
                    and not {"gold_expand_f1", "gold_expand_confidence", "gold_expand_margin"} <= overall.keys()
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
            "dataset_id": _dataset_id(summary),
            "run_name": _run_name(directory, output_id, checkpoint_path),
            "step": step,
            "stage": checkpoint.get("stage"),
            "summary": summary,
            "has_details": has_details,
            "judge_summary": judge_summary,
            "judge_stale": judge_stale,
            "has_judge_details": task == "qa" and (directory / "judge_details.jsonl").is_file(),
            "config_tag": config_tag(summary),
        })
    _label_series(entries)
    return sorted(entries, key=lambda entry: (
        entry["task"], entry["dataset_id"], entry["step"] is not None, natural_key(entry["series_label"]),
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
                "full_context_judge_correct": row["correct"],
                "full_context_judge_reason": row.get("reason"),
            }
            for row in rows
        }
    return {(row["source"], row["id"]): row for row in rows}


def _full_context_detail(row, source, index):
    if source == "locomo":
        identity, question, prediction = row["id"], row["metadata"]["question"], row["prediction"]
    else:
        identity, question, prediction = row["question_id"], row["question"], row["predicted_answer"]
    return {
        "source": source, "index": index, "id": identity, "question": question, "references": row["references"],
        "full_context_prediction": prediction, "full_context_f1": row["score"], "full_context_ecr": 1.0,
        **({"status": "skipped", "skip_reason": row["skip_reason"]}
           if row.get("status") == "skipped" else {}),
        **({"full_context_em": row["exact_match"]} if "exact_match" in row else {}),
        **({"full_context_answer_type": row["answer_type"]} if source == "qasper" else {}),
    }


def _document_scope(runs, dataset_id):
    """对齐所有 checkpoint 与全文基线。真值子集固定题号，不能混入全量分数。"""
    entries = [entry for steps in runs.values() for entry in steps.values()]
    methods = [entry for entry in entries if entry["step"] is not None]
    if not methods or methods[0]["summary"].get("benchmark") not in ("locomo", "qasper"):
        return
    summary = methods[0]["summary"]
    n = summary["overall"]["samples"]
    gold = summary["overall"]["gold_expand_samples"]
    paired = False
    if 0 < gold < n:
        scopes = [f"全量 · {n} 题", f"有效证据 · {gold} 题"]
        paired = st.segmented_control(
            "比较范围", scopes, default=scopes[0], required=True, key=f"qa-scope:{dataset_id}",
        ) == scopes[1]

    reference = None
    for entry in methods:
        rows = load_details(entry["directory"])
        current = {
            row["id"]: (row["question"], row["references"], row["group"])
            for row in rows if not paired or "gold_expand_prediction" in row
        }
        if len(current) != (gold if paired else n) or (reference is not None and current != reference):
            st.error("所选运行缺少逐题记录或题集不一致，请选择相同题集的结果。")
            st.stop()
        reference = current
        if paired:
            for key in ("summary", "judge_summary"):
                stats = entry[key]
                if stats and "on_gold" in stats:
                    entry[key] = {**stats, **stats["on_gold"]}
        else:
            entry["hide_gold"] = gold < n

    def aggregate(rows):
        result = {
            "samples": len(rows), "full_context_ecr": 1.0,
            "full_context_f1": mean_score(rows, "full_context_f1"),
        }
        if all("full_context_judge_correct" in row for row in rows):
            result["full_context_judge_acc"] = mean_score(rows, "full_context_judge_correct")
        if "full_context_answer_type" in rows[0]:
            result["full_context_by_answer_type"] = answer_type_groups([
                {**row, "score": row["full_context_f1"],
                 "answer_type": row["full_context_answer_type"]}
                for row in rows
            ])
        return result

    for entry in entries:
        entry["question_ids"] = reference.keys()
        if entry["step"] is not None:
            continue
        source = entry["full_context_source"]
        judgments = load_judge_details(entry["directory"], source) if entry["judge_summary"] else {}
        matched = {}
        for index, item in enumerate(load_details(entry["directory"])):
            row = _full_context_detail(item, source, index)
            identity = row["id"]
            if identity in reference and (row["question"], row["references"]) == reference[identity][:2]:
                row["group"] = reference[identity][2]
                matched[identity] = {**row, **judgments.get((source, identity), {})}
        if matched.keys() != reference.keys():
            st.error("Vanilla 缺少同题记录或参考答案不一致，请检查基线文件或取消勾选该基线。")
            st.stop()
        groups = summarize_qa_groups(list(matched.values()), aggregate)
        entry["summary"].update(groups)
        if entry["judge_summary"]:
            entry["judge_summary"].update(groups)


def _group_details(entries):
    # 数据筛选或分片顺序可能不同，按来源与样本 ID 对齐各 run。
    groups = {}
    missing = []
    for entry in entries:
        run = entry["series_label"]
        try:
            rows = load_details(entry["directory"]) if entry["has_details"] else []
        except (OSError, ValueError) as error:
            st.warning(f"{run} 的 details.jsonl 读取失败（{error}）。")
            continue
        if not rows:
            missing.append(run)
        for index, row in enumerate(rows):
            if source := entry.get("full_context_source"):
                row = _full_context_detail(row, source, index)
            if "question_ids" in entry and row["id"] not in entry["question_ids"]:
                continue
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
            f"已跳过 {len(mismatches)} 道与 Vanilla 的问题或参考答案不一致的题目"
            f"（首个 ID 为 {mismatches[0][1]}）。"
        )
        for key in mismatches:
            del groups[key]
    return groups
