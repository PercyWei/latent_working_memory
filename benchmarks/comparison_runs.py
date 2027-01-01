"""从已评分运行的配置组织方法、checkpoint 和评估参数。"""

from collections import Counter, defaultdict
from colorsys import hls_to_rgb
import json
from pathlib import Path
import re


def natural_key(value):
    parts = re.split(r"([0-9]+)", value)
    return tuple(int(part) if index % 2 else part.casefold()
                 for index, part in enumerate(parts)), value


def checkpoint_stage_order(summary):
    """按 ICAE 评估配置中的训练阶段排列 checkpoint。"""
    if summary["method"] == "icae":
        return ("pretrained", "finetuned").index(summary["settings"]["stage"])
    return 0


def lclm_output_name(settings):
    """评估目录和看板共用的 LCLM 设置名。"""
    if settings["mode"] == "full_context":
        return "full_context"
    name = f"cr{settings['compression_ratio']}"
    if settings["mode"] == "agent":
        name += "_agent"
        for key, tag, default in (
            ("agent_max_calls", "c", 16),
            ("agent_segment_tokens", "s", 1024),
            ("agent_turn_max_tokens", "t", 512),
        ):
            if settings[key] != default:
                name += f"_{tag}{settings[key]}"
    return name


def run_identity(summary):
    """只读取各方法当前写入的配置，不从目录或运行标签推断参数。"""
    method = summary["method"]
    settings = summary if method == "vanilla" and summary["benchmark"] == "ruler" else summary["settings"]
    if method in ("vanilla", "bm25-rag", "dense-rag"):
        model = settings["model"]
        paths = [model["model_name_or_path"]]
        if "lora_path" in model:
            paths.append(model["lora_path"])
        checkpoint = "+".join(paths)
        name = "+".join(Path(path).name for path in paths)
        if method == "vanilla":
            return checkpoint, name, (), ""
        retrieval = settings["retrieval"]
        if retrieval["top_k"] is not None:
            values = (0, retrieval["top_k"])
        else:
            values = (1, retrieval["budget_ratio"], retrieval["max_chunks"] or 0)
        values += (retrieval["max_chunk_tokens"], retrieval["min_chunk_tokens"] or 0)
        if method == "dense-rag":
            values += (retrieval["embedding_model_path"], retrieval["embedding_max_length"],
                       retrieval["query_instruction"])
        return checkpoint, name, values, retrieval["budget_tag"]
    if method == "icae":
        checkpoint = settings["checkpoint"]
        values = (settings["fixed_mem_size"], settings["mean_compression_rate"])
        setting = f"mem{values[0]}_cr{values[1]}"
    elif method == "autocompressors":
        checkpoint = settings["checkpoint"]
        values = (settings["segment_length"],)
        setting = f"seg{values[0]}"
    elif method == "sdcc":
        checkpoint = settings["checkpoint"]
        if settings.get("ratio") is None:
            scale = settings["compress_ratio_scale"]
            values = (0, scale)
            setting = f"scale{scale:g}"
        else:
            ratio = settings["ratio"]
            values = (1, round(1 / ratio), -ratio)
            setting = f"ratio{ratio:g}"
    elif method == "lclm":
        checkpoint = settings["checkpoint"]
        setting = lclm_output_name(settings)
        if settings["mode"] == "full_context":
            values = (1, 0)
        else:
            values = (0, settings["compression_ratio"])
            if settings["mode"] == "agent":
                values += (1, settings["agent_max_calls"], settings["agent_segment_tokens"],
                           settings["agent_turn_max_tokens"])
    elif method == "latentpress":
        checkpoint = settings["checkpoint"]
        values = (settings["factor"], settings["enc_window"])
        setting = f"cr{values[0]}_w{values[1]}"
    elif method == "gmsa":
        checkpoint = settings["checkpoint"]
        values = (settings["merge_size"], settings["enc_window"])
        setting = f"cr{values[0]}_w{values[1]}"
    elif method in ("cocom", "pisco"):
        checkpoint = settings["checkpoint"]
        values = (settings["compr_rate"], settings["enc_window"])
        setting = f"cr{values[0]}_w{values[1]}"
    elif method == "sedem":
        checkpoint = settings["checkpoint"]
        if settings["selection_mode"] == "learned":
            values, selection = (0, settings["top_k"]), f"k{settings['top_k']}"
        else:
            values, selection = (1, 0), "all"
        values += (settings["memory_slots"], settings["compression_factor"])
        setting = f"{selection}_m{values[2]}_c{values[3]}"
    elif method == "activation-beacon":
        checkpoint = settings["checkpoint"]
        values = (settings["beacon_ratio"], settings["beacon_window"])
        setting = f"cr{values[0]}_w{values[1]}"
    elif method == "ssa":
        checkpoint = settings["checkpoint"]
        values = (tuple(settings["chunk_size"]), settings["decode_select"])
        setting = f"chunk{'-'.join(map(str, values[0]))}_{values[1]}"
    elif method in ("lact", "e2-ttt"):
        checkpoint = settings["checkpoint"]
        values, setting = (), ""
    elif method == "in-place-ttt":
        checkpoint = settings["checkpoint"]
        values = (settings["mlp_chunk_size"],)
        setting = f"mlp{values[0]}"
        if summary["benchmark"] in ("longmemeval_s_cleaned", "longmemeval_oracle"):
            values += (settings["max_seq_len"],)
            setting += f"_len{values[1]}"
    else:
        raise ValueError(f"尚未定义方法 {method!r} 的 checkpoint 与评估参数，请先补充 run_identity")
    name = Path(checkpoint).stem if method == "icae" else Path(checkpoint).name
    return checkpoint, name, values, setting


def scope_name(summary):
    benchmark = summary["benchmark"]
    if benchmark == "longmemeval_s_cleaned":
        return "S"
    if benchmark == "longmemeval_oracle":
        return "Oracle"
    if benchmark == "musique" and summary["settings"].get("input_variant") == "ext":
        return "dev-ext"
    if benchmark in ("qasper", "musique"):
        return summary["split"]
    return benchmark


def series_color(index, lightness=0.50):
    hue = (0.60 + index * 0.618) % 1
    rgb = hls_to_rgb(hue, lightness, 0.65)
    return "#" + "".join(f"{round(value * 255):02x}" for value in rgb)


def prepare_runs(runs):
    """在筛选前确定排序、完整标签和颜色，返回副本并保留原始 alias。"""
    prepared = []
    method_order = {}
    checkpoints = defaultdict(dict)
    for run in runs:
        summary = run["summary"]
        checkpoint_id, checkpoint, values, setting = run_identity(summary)
        method = summary["method"]
        method_order.setdefault(method, len(method_order))
        item = {**run, "alias": run["label"], "method": method,
                "scope": run.get("scope", summary["benchmark"]),
                "checkpoint_id": checkpoint_id, "checkpoint": checkpoint,
                "setting_sort": values, "setting": setting}
        prepared.append(item)
        checkpoints[(method, checkpoint)][checkpoint_id] = item

    # 同名 checkpoint 使用能区分它们的最短路径后缀，内部仍按完整路径分组。
    checkpoint_names = {}
    for (method, name), identities in checkpoints.items():
        if len(identities) == 1:
            identity = next(iter(identities))
            checkpoint_names[(method, identity)] = name
            continue
        parts = {identity: Path(identity).parts for identity in identities}
        depth = 1
        while len({tuple(value[-depth:]) for value in parts.values()}) != len(parts):
            depth += 1
        for identity, value in parts.items():
            path = Path(*value[-depth:])
            checkpoint_names[(method, identity)] = str(path.with_suffix("") if method == "icae" else path)
    for run in prepared:
        run["checkpoint"] = checkpoint_names[(run["method"], run["checkpoint_id"])]

    has_empty_setting = {run["method"] for run in prepared if not run["setting_sort"]}
    setting_checkpoints = defaultdict(set)
    for run in prepared:
        if run["setting_sort"]:
            setting_checkpoints[(run["method"], run["setting_sort"])].add(run["checkpoint_id"])
    merged_methods = {
        run["method"] for run in prepared
        if run["method"] not in has_empty_setting
        and all(
            len(checkpoints) == 1
            for (method, _), checkpoints in setting_checkpoints.items()
            if method == run["method"]
        )
    }
    for run in prepared:
        run["color_group"] = (
            (run["method"], None) if run["method"] in merged_methods
            else (run["method"], run["checkpoint_id"])
        )

    # 按固定顺序分配色相，使调整方法的展示顺序时色相保持一致。
    prepared.sort(key=lambda run: (
        natural_key(run["method"]),
        run["setting_sort"] if run["method"] in merged_methods else (),
        natural_key(run["checkpoint"]), run["checkpoint_id"],
        run["setting_sort"], natural_key(run["alias"]), str(run["directory"]),
    ))

    by_color_group, by_label = defaultdict(list), defaultdict(list)
    for run in prepared:
        base_label = " · ".join(part for part in (
            run["method"], run["checkpoint"], run["setting"],
        ) if part)
        by_label[base_label].append(run)
        by_color_group[run["color_group"]].append(run)

    multiple_scopes = len({scope_name(run["summary"]) for run in prepared}) > 1
    for base_label, group in by_label.items():
        scopes = defaultdict(list)
        for run in group:
            scopes[scope_name(run["summary"])].append(run)
        for scope, scoped_runs in scopes.items():
            for run in scoped_runs:
                label = base_label
                if multiple_scopes:
                    label += f" · {scope}"
                if len(scoped_runs) > 1:
                    label += f" · {run['alias']}"
                run["display_label"] = label
                run["label"] = label

    color_keys, method_keys = {}, defaultdict(set)
    for group in by_color_group.values():
        repeats = defaultdict(list)
        for run in group:
            repeats[(run["setting_sort"], scope_name(run["summary"]))].append(run)
        for (setting, _scope), scoped_runs in repeats.items():
            for repeat_index, run in enumerate(scoped_runs):
                color_keys[id(run)] = (setting, repeat_index)
                if setting:
                    method_keys[run["method"]].add((setting, repeat_index))

    for index, ((method, _group_id), group) in enumerate(by_color_group.items()):
        keys = sorted(method_keys[method] if group[0]["setting_sort"] else
                      {color_keys[id(run)] for run in group})
        lightness = {key: 0.50 if len(keys) == 1 else 0.28 + 0.48 * i / (len(keys) - 1)
                     for i, key in enumerate(keys)}
        for run in group:
            run["color"] = series_color(index, lightness[color_keys[id(run)]])
    return sorted(prepared, key=lambda run: (
        method_order[run["method"]], checkpoint_stage_order(run["summary"]),
    ))


def config_entries(prepared, *, id_prefix="cfg"):
    """同配置在各设置内独立编号，按出现次序配对，保留未配对的运行。"""
    repeats = Counter()
    configs = {}
    for run in prepared:
        method, scope = run["method"], run["scope"]
        summary = run["summary"]
        judge = summary["judge"]["model"] if "judge" in summary else None
        identity = (method, run["checkpoint_id"], run["setting_sort"], judge)
        key = (*identity, repeats[identity, scope])
        repeats[identity, scope] += 1
        if key not in configs:
            configs[key] = {
                "id": f"{id_prefix}:" + json.dumps(key, ensure_ascii=False),
                "method": method, "checkpoint_id": run["checkpoint_id"],
                "checkpoint": run["checkpoint"], "setting": run["setting"],
                "setting_sort": run["setting_sort"],
                "stage": summary["settings"]["stage"] if method == "icae" else None,
                "judge": judge, "color": run["color"], "color_group": run["color_group"],
                "runs": {},
            }
        configs[key]["runs"][scope] = run
    return list(configs.values())


def assign_compact_labels(configs, *, scope_labels=None, omit_method=False):
    """同一方法优先以参数区分，仅在冲突时补充阶段、模型、裁判和运行别名。"""
    by_method = defaultdict(list)
    for cfg in configs:
        by_method[cfg["method"]].append(cfg)
    for method, group in by_method.items():
        settings = {cfg["setting"] for cfg in group}
        distinct_settings = len(settings) == len(group) and all(settings)
        distinct_stages = method == "icae" and len({
            (cfg["stage"], cfg["setting"]) for cfg in group
        }) == len(group)
        prefix = "" if omit_method else f"{method} · "
        for cfg in group:
            if distinct_settings:
                cfg["label"] = prefix + cfg["setting"]
            elif distinct_stages:
                cfg["label"] = f"{prefix}{cfg['stage']} · {cfg['setting']}"
            else:
                parts = (cfg["checkpoint"], cfg["setting"])
                cfg["label"] = prefix + " · ".join(part for part in parts if part)

    for suffix in ("judge", "alias"):
        counts = Counter(cfg["label"] for cfg in configs)
        for cfg in configs:
            if counts[cfg["label"]] > 1:
                value = cfg["judge"] if suffix == "judge" else next(iter(cfg["runs"].values()))["alias"]
                if value is not None:
                    cfg["label"] += f" · {value}"

    for cfg in configs:
        method, label = cfg["method"], cfg["label"]
        cfg["short_label"] = (
            label.removeprefix(f"{method} · ") if not omit_method and len(by_method[method]) > 1 else label
        )
        help_lines = [f"checkpoint / 模型 · {cfg['checkpoint_id']}"]
        scopes = scope_labels if scope_labels is not None else {key: key for key in cfg["runs"]}
        for scope, task in scopes.items():
            if scope in cfg["runs"]:
                help_lines.append(f"{task} · {cfg['runs'][scope]['directory']}")
        cfg["help"] = "  \n".join(help_lines)
