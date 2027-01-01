"""B4：在同一组窗口内移动证据，测量五个位置的检索、几何和交叉读出。"""

from hashlib import sha256
from itertools import islice
import json
from statistics import fmean
from time import perf_counter

import torch
import torch.nn.functional as F

from . import ROOT, _intervention as common
from ._length_windows import _pilot_ids
from .analyze import holm, paired
from .data import documents
from .geometry import pair_alignment, query_statistics
from .memory import _tokenizer
from .target_position import measurements, windows

EXPERIMENT = "position_curve"
POSITIONS = (1, 4, 7, 11, 14)
METRICS = ("hit4", "window4", "percentile", "hit1", "background_hit4")


def samples(tokenizer, args):
    pool = json.loads((ROOT.parent / "pools/common-a120-g30.json").read_text())
    pilot = _pilot_ids()
    items = list(islice(documents("common"), 24, None))
    ids = [key for key, _, _ in items]
    if len(ids) != 96 or set(ids) != set(pool["answerable"]) - set(pilot):
        raise ValueError("expected the 96 common questions outside the pilot")
    # 复用原干预的分词与选窗。已有原始运行时逐条核对输入。
    path = ROOT / "position" / f"target-{args.method}" / "details.jsonl"
    original = {}
    if path.exists():
        original = {r["id"]: r for r in map(json.loads, path.read_text().splitlines())}
        if list(original) != ids:
            raise ValueError("target_position question IDs differ")
    result = []
    for key, text, (q,) in items[: args.limit]:
        starts, chunks, offset = windows(tokenizer, text, q)
        if original and (starts, offset) != (
            original[key]["window_starts"],
            original[key]["block_offset"],
        ):
            raise ValueError(f"{key}: target_position windows differ")
        spec = {
            "window_starts": starts,
            "windows_sha256": sha256(json.dumps(chunks).encode()).hexdigest(),
            "block_offset": offset,
        }
        result.append((q, chunks, spec))
    return result


def position_layout(position, offset):
    if position not in POSITIONS or offset not in range(4):
        raise ValueError("invalid target position or block offset")
    order = list(range(16))
    order[1], order[position] = order[position], order[1]
    return {
        "window_order": order,
        "evidence_window_idx": position,
        "evidence_block_indices": list(range(4 * position, 4 * position + 4)),
        "evidence_center_block": 4 * position + offset,
        # 第 1 窗的背景来自第 14 窗，其余位置均取原始排列在该处的背景。
        "background_reference": 14 if position == 1 else 1,
    }


def position_document(chunks, position, offset, eos_token_id):
    if len(chunks) != 16 or any(len(chunk) != 1024 for chunk in chunks):
        raise ValueError("expected sixteen complete windows")
    layout = position_layout(position, offset)
    tokens = [t for i in layout["window_order"] for t in chunks[i]]
    tokens[-1] = eos_token_id
    return tokens, layout


def position_geometry(memories, scores, evidence):
    bg = [i for i in range(64) if i not in evidence]
    pair = pair_alignment(memories["G"], memories["L"], evidence)
    result = {"ev_cos_GL": pair["cos"], "ev_norm_ratio_GL": pair["norm_ratio"]}
    for key in "GL":
        blocks = memories[key]
        ev = torch.cat([blocks[i] for i in evidence]).float()
        center = torch.cat(blocks).float().mean(0)
        result[f"ev_cos_to_doc_mean_{key}"] = F.cosine_similarity(ev, center, dim=1).mean().item()
        best, median = query_statistics(scores[key], evidence, bg)
        result[f"query_ev_maxsim_{key}"] = best
        result[f"query_bg_median_maxsim_{key}"] = median
    return result


def evaluate(backend, question, query, chunks, spec, settings, batch_size):
    offset = spec["block_offset"]
    positions = settings["positions"]
    references = {position_layout(p, offset)["background_reference"] for p in positions}
    rankings, placements = {}, {}
    for position in sorted(set(positions) | references):
        tokens, layout = position_document(
            chunks, position, offset, _tokenizer(backend).eos_token_id
        )
        memories, scores, rank = common.encode(backend, tokens, query)
        rankings[position] = rank
        if position not in positions:
            continue
        trial = {
            **layout,
            "n_blocks": 64,
            "memory_slots": 2048,
            "rank": rank,
            "telemetry": position_geometry(memories, scores, layout["evidence_block_indices"]),
        }
        common.decode(backend, question, memories, trial, batch_size)
        placements[str(position)] = trial
    for trial in placements.values():
        center = trial["evidence_center_block"]
        background = rankings[trial["background_reference"]]
        trial["retrieval"] = {
            k: {
                **measurements(order, center),
                "background_top4": background[k][:4],
                "background_hit4": center in background[k][:4],
            }
            for k, order in trial["rank"].items()
        }
    return {"placements": placements}


def _aggregate(rows, labels=None):
    means, values = {}, {}
    for pos in rows[0]["placements"]:
        data = []
        for row in rows:
            trial = row["placements"][pos]
            metrics = {
                f"{source}/{metric}": result[metric]
                for source, result in trial["retrieval"].items()
                for metric in METRICS
            }
            metrics.update(trial["telemetry"])
            for name, output in trial["generation"].items():
                metrics[f"token_f1/{name}"] = output["token_f1"]
                if labels is not None:
                    metrics[f"Acc/{name}"] = labels[row["id"]][
                        f"placements/{pos}/generation/{name}"
                    ]
            data.append(metrics)
        values[pos] = data
        means[pos] = {k: fmean(v[k] for v in data) for k in data[0]}
    return means, values


def summarize(rows, plan):
    keys = list(map(str, plan["positions"]))
    sources = "GLN" if plan["method"] == "lclm" else "GL"
    for row in rows:
        placements = row["placements"]
        starts = row["spec"]["window_starts"]
        if list(placements) != keys or len(starts) != 16 or len(set(starts)) != 16:
            raise ValueError(f"{row['id']}: position inputs differ from plan")
        for pos, trial in placements.items():
            expected = position_layout(int(pos), row["spec"]["block_offset"])
            if any(trial[k] != v for k, v in expected.items()):
                raise ValueError(f"{row['id']}/{pos}: position swap differs")
            common.verify_trial(trial, sources, 16384)
            center = trial["evidence_center_block"]
            other = placements.get(str(trial["background_reference"]))
            for source, order in trial["rank"].items():
                result = trial["retrieval"][source]
                background = result["background_top4"]
                if (
                    any(result[k] != v for k, v in measurements(order, center).items())
                    or (other and background != other["rank"][source][:4])
                    or result["background_hit4"] != (center in background)
                ):
                    raise ValueError(f"{row['id']}/{pos}: inconsistent retrieval")
    return {"n": len(rows), "placements": _aggregate(rows)[0]}


def position_tests(ids, values):
    tests = []
    keys = next(iter(values.values()))[0]
    if {"1", "14"} <= values.keys():
        for metric in keys:
            early = [v[metric] for v in values["1"]]
            late = [v[metric] for v in values["14"]]
            delta = [b - a for a, b in zip(early, late, strict=True)]
            tests.append({"contrast": "pos14-pos1", "metric": metric, **paired(ids, delta)})
            if "7" in values:
                delta = [
                    mid[metric] - (a + b) / 2
                    for a, b, mid in zip(early, late, values["7"], strict=True)
                ]
                tests.append({"contrast": "pos7-edges", "metric": metric, **paired(ids, delta)})
    contrasts = {metric: (f"L/{metric}", f"G/{metric}") for metric in METRICS}
    for metric in ("ev_cos_to_doc_mean", "query_ev_maxsim", "query_bg_median_maxsim"):
        contrasts[metric] = (f"{metric}_L", f"{metric}_G")
    for metric in ("token_f1", "Acc"):
        if f"{metric}/GG" in keys:
            contrasts[f"{metric}/LL-GG"] = (f"{metric}/LL", f"{metric}/GG")
            contrasts[f"{metric}/OL-OG"] = (f"{metric}/OL", f"{metric}/OG")
    for name, (left, right) in contrasts.items():
        delta = [fmean(v[i][left] - v[i][right] for v in values.values()) for i in range(len(ids))]
        tests.append({"contrast": "L-G average", "metric": name, **paired(ids, delta)})
    return tests


def compare(judge_labels=None):
    start = perf_counter()
    runs, labels = common.read_pair(EXPERIMENT, "placements", summarize, judge_labels)
    ids = [r["id"] for r in runs["sdcc"]]
    tests, results = [], {}
    for method, rows in runs.items():
        results[method], values = _aggregate(rows, labels.get(method))
        tests.extend({"method": method, **t} for t in position_tests(ids, values))
    holm(tests)
    report = {"n": len(ids), "judged": bool(labels), "placements": results, "tests": tests}
    common.publish(EXPERIMENT, report, start)
    return report


def main():
    parser = common.parser_for(__doc__)
    parser.add_argument(
        "--positions", type=int, nargs="+", choices=POSITIONS, default=list(POSITIONS)
    )
    args = parser.parse_args()
    if args.positions != sorted(set(args.positions)):
        parser.error("expected strictly increasing positions")
    if args.method == "compare":
        compare(args.judge_labels)
        return
    common.run(args, EXPERIMENT, {"positions": args.positions}, samples, evaluate, summarize)


if __name__ == "__main__":
    main()
