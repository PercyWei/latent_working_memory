"""从本地 exp7、exp7p 产物和补采记录提取上游指标、L0 注意力分布、距离剖面、向量分解与同题反事实对照。"""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
from statistics import fmean
from time import perf_counter

import numpy as np

from ... import REGIONS
from . import (
    DEFAULT_DASHBOARD_DATA_PATH,
    DEFAULT_EXP7P_SUMMARY_PATH,
    DEFAULT_L0_HIST_ROOT,
    DEFAULT_SUMMARY_PATH,
    DEFAULT_VECTOR_DECOMP_ROOT,
)
from .spec import (
    ATTN_HIST_SCHEMES,
    COHORTS,
    COUNTERFACTUAL_SPECS,
    DEFAULT_SETTINGS,
    DIST_BIN_EDGES,
    GEOMETRY_REGION_SOURCE,
    POS_BIN_COUNT,
    RETRIEVAL_LAYERS,
    SHALLOW_LAYERS,
    TOP_K,
    setting_color,
)

_LAYER_FIELD_MAP = {
    "post_o_norm": "di_o_norm",
    "mass_distractor_soft": "di_mass",
    "eff_distractor_soft": "di_eff",
    "di_eff_bias_only": "di_beff",
    "top10_bias_lift": "di_top10_bias_lift",
    "top10_residual_lift": "di_top10_res_lift",
    "c10": "di_c10",
    "jensen_gap": "di_jensen_gap",
    "v_r_bias_raw": "di_v_raw",
    "v_r_bias_debias_mean": "di_v_debias",
    "cos_to_l0": "di_cos_to_l0",
}
_EXP7P_LAYER_FIELDS = (
    "sys_h_cos_vs_l0", "ev_h_cos_vs_l0", "di_h_cos_vs_l0", "ques_h_cos_vs_l0",
    "ques_h_norm", "di_eff", "di_eff_bias_only",
    "di_v_r_bias_raw", "di_v_r_bias_debias_mean", "di_post_o_norm",
    "ques_h_attn_delta_cos_vs_d0", "ques_h_mlp_delta_cos_vs_d0",
    "ques_h_attn_delta_norm_ratio_vs_d0", "ques_h_mlp_delta_norm_ratio_vs_d0",
)
_SLOT_FIELDS = (
    "between_energy", "within_energy", "between_share", "mean_shift_energy_vs_text",
    "total_mse_vs_text_mean", "erank_centered", "erank_within_slot",
    "per_slot_variance_share", "per_slot_shift_energy", "per_slot_cos_vs_mean",
    "per_slot_cos_vs_text_mean", "per_slot_mean_norm", "per_slot_rms_norm",
)
_L0_TEXT_FIELDS = (
    "tokens", "total_energy", "mean_energy", "p_global", "centered_energy",
    "erank_centered", "mean_norm",
)


def _layers(rows, geometry):
    eranks = geometry.get("k_pre_rope_erank_centered", {})
    energies = geometry.get("k_pre_rope_p_global", {})
    cosines = geometry.get("k_pre_rope_mean_cos_vs_text", {})
    layers = {}
    for i, row in sorted(rows.items()):
        erank = eranks.get(str(i), {})
        energy = energies.get(str(i), {})
        layers[i] = {
            "layer": i,
            **{field: row.get(src) for src, field in _LAYER_FIELD_MAP.items()},
            "di_k_cos": cosines.get(str(i)),
        }
        for region, src in GEOMETRY_REGION_SOURCE.items():
            layers[i][f"{region}_k_erank"] = erank.get(src)
            layers[i][f"{region}_k_p_global"] = energy.get(src)
    return layers


def _mean(layers, window, field):
    values = [v for i in window if (v := layers.get(i, {}).get(field)) is not None]
    return fmean(values) if values else None


def _contrast_metrics(rows):
    # exp7 已逐题相对本设置的 D=0 计算余弦与模长比，再对题群取均值。
    return {
        "l0_di_eff": rows.get(0, {}).get("eff_distractor_soft"),
        "l06_di_v_raw": _mean(rows, SHALLOW_LAYERS, "v_r_bias_raw"),
        "l1_q_cos": rows.get(1, {}).get("q_cosine_vs_d0"),
        "l7_q_norm_ratio": rows.get(7, {}).get("q_norm_ratio_vs_d0"),
    }


def _overview(samples, vocab_mean_norm, geometry, layers, contrasts):
    hidden = geometry.get("l0_hidden", {})
    ev = hidden.get(GEOMETRY_REGION_SOURCE["ev"]) or {}
    di = hidden.get(GEOMETRY_REGION_SOURCE["di"]) or {}
    l0 = layers.get(0, {})
    metrics = {
        "samples": samples,
        "vocab_mean_norm": vocab_mean_norm,
        "l0_ev_norm": ev.get("mean_norm"),
        "l0_ev_norm_ratio": ev.get("norm_ratio_vs_vocab"),
        "l0_di_norm": di.get("mean_norm"),
        "l0_di_norm_ratio": di.get("norm_ratio_vs_vocab"),
        "l0_di_vocab_angle": di.get("subspace_angle_mean_vs_vocab"),
        "l0_di_beff": l0.get("di_beff"),
        "l0_di_top10_bias_lift": l0.get("di_top10_bias_lift"),
        "l0_di_top10_res_lift": l0.get("di_top10_res_lift"),
        "l0_di_c10": l0.get("di_c10"),
        "l0_di_jensen_gap": l0.get("di_jensen_gap"),
        "l0_di_mass": l0.get("di_mass"),
        "l06_di_v_debias": _mean(layers, SHALLOW_LAYERS, "di_v_debias"),
        "l0_di_o_norm": l0.get("di_o_norm"),
        "l6_di_o_norm": layers.get(6, {}).get("di_o_norm"),
        "l06_di_cos_to_l0": _mean(layers, SHALLOW_LAYERS, "di_cos_to_l0"),
        **contrasts,
    }
    for prefix, window in (("l16", SHALLOW_LAYERS[1:]), ("l2229", RETRIEVAL_LAYERS)):
        for field in ("di_k_cos", "di_k_erank", "di_k_p_global", "ev_k_erank", "ev_k_p_global"):
            metrics[f"{prefix}_{field}"] = _mean(layers, window, field)
    return metrics


def _phase_summary(phase):
    # 保留无曝光槽位的空值及其位置，峰值只统计有观测的槽位。
    layers = phase["layers"]
    l0 = layers.get("0", {}).get("phase_lift", [])
    peaks = {
        i: max((v for v in row["phase_lift"] if v is not None), default=None)
        for i, row in layers.items()
    }
    layers_attn_share = {}
    for layer_key, row in sorted(layers.items(), key=lambda kv: int(kv[0])):
        mass = row["phase_mass"]
        total = sum(v for v in mass if v is not None)
        if total > 0:
            layers_attn_share[str(layer_key)] = [
                v / total if v is not None else None for v in mass
            ]
    return {
        "phase_kind": phase["phase_kind"],
        "phase_period": phase["phase_period"],
        "di_phase_lift": l0,
        "l0_max_lift": peaks.get("0"),
        "l0_min_lift": min((v for v in l0 if v is not None), default=None),
        "layer_max_lifts": peaks,
        "layers_attn_share": layers_attn_share,
    }


def _cohort_records(stream, plan_path):
    expected = None
    if plan_path is not None and Path(plan_path).is_file():
        expected = json.loads(Path(plan_path).read_text(encoding="utf-8"))["cohorts"]
    for line in stream:
        row = json.loads(line)
        qid, cohort = row["question_id"], row["cohort"]
        if expected is not None and expected.get(qid) != cohort:
            raise ValueError(
                f"{stream.name}: question/cohort disagrees with plan.json for {qid}/{cohort}"
            )
        yield qid, cohort, row


def _load_exp7p_l0_head_mass(records_path, plan_path=None) -> dict[str, dict]:
    stats = {}
    with Path(records_path).open(encoding="utf-8") as stream:
        for qid, cohort, row in _cohort_records(stream, plan_path):
            l0 = next(layer for layer in row["layers"] if int(layer["layer"]) == 0)
            regs = l0["regions"]
            di = regs["distractor_soft"]
            if di["head_lse"] is None or di["head_c10"] is None:
                continue
            lses = np.stack(
                [
                    np.asarray(reg["head_lse"], dtype=float)
                    for reg in regs.values() if reg["head_lse"] is not None
                ],
                axis=0,
            )
            c10 = np.asarray(di["head_c10"], dtype=float)
            if lses.ndim != 2 or not c10.size or c10.shape != lses.shape[1:]:
                raise ValueError(f"{records_path}: inconsistent L0 head arrays for {qid}")
            if not np.isfinite(lses).all() or not np.isfinite(c10).all():
                raise ValueError(f"{records_path}: non-finite L0 head values for {qid}")
            mx = lses.max(axis=0)
            lse_all = mx + np.log(np.exp(lses - mx).sum(axis=0))
            di_mass = np.exp(np.asarray(di["head_lse"], dtype=float) - lse_all)
            top10_full = di_mass * c10
            for name in (cohort, "all"):
                if name not in stats:
                    stats[name] = di_mass, top10_full, 1
                    continue
                sum_di, sum_top10, count = stats[name]
                if sum_di.shape != di_mass.shape:
                    raise ValueError(f"{records_path}: inconsistent L0 head count for {qid}")
                stats[name] = sum_di + di_mass, sum_top10 + top10_full, count + 1
    return {
        name: {
            "questions": count, "di_mass": (sum_di / count).tolist(),
            "top10_full": (sum_top10 / count).tolist(),
        }
        for name, (sum_di, sum_top10, count) in stats.items()
    }


def _extract_l0_spikes(records_path, plan_path=None) -> dict[str, dict]:
    stats = {
        name: (
            np.zeros(TOP_K), np.zeros(TOP_K, dtype=int),
            np.zeros(POS_BIN_COUNT), np.zeros(len(DIST_BIN_EDGES)),
        )
        for name in COHORTS
    }
    with Path(records_path).open(encoding="utf-8") as stream:
        for _, cohort, row in _cohort_records(stream, plan_path):
            layers = row.get("layers")
            if not layers or layers[0]["layer"] != 0:
                continue
            regions = layers[0]["regions"]
            vis = {
                name: np.asarray(region["head_lse"], dtype=np.float64)
                for name, region in regions.items()
                if region is not None and region["head_lse"] is not None
            }
            if "distractor_soft" not in vis:
                continue
            di = regions["distractor_soft"]
            lse_all = np.logaddexp.reduce(list(vis.values()))
            a = np.exp(vis["distractor_soft"] - lse_all)
            mass = a.sum()
            if mass <= 0 or not di["top10_logit"]:
                continue
            w = a / mass
            logit = np.asarray(di["top10_logit"], dtype=np.float64)
            k = min(TOP_K, logit.shape[1])
            top_p = np.exp(logit[:, :k] - vis["distractor_soft"][:, None])
            q_share = w @ top_p

            # 拼接各段干扰区，去掉段间空隙。绝对距离仍使用原始位置。
            pos = np.asarray(di["top10_position"])
            starts, ends = np.asarray(row["regions"]["distractor_soft"]).T
            lengths = ends - starts
            offsets = lengths.cumsum() - lengths
            span = np.searchsorted(ends, pos, side="right")
            rel = (pos - starts[span] + offsets[span]) / max(lengths.sum(), 1)
            pos_idx = np.floor(np.clip(rel, 0, 1 - 1e-12) * POS_BIN_COUNT).astype(int)
            last = row["regions"]["question_suffix"][0][1] - 1
            dist = np.maximum(last - pos, 0)
            dist_idx = np.searchsorted(DIST_BIN_EDGES[1:], dist, side="right")
            weights = w[:, None] / pos.shape[1]
            for name in (cohort, "all"):
                sums, counts, pos_hist, dist_hist = stats[name]
                sums[:k] += q_share
                counts[:k] += 1
                np.add.at(pos_hist, pos_idx, weights)
                np.add.at(dist_hist, dist_idx, weights)

    spikes = {}
    for name, (sums, counts, pos_hist, dist_hist) in stats.items():
        if not counts[0]:
            continue
        share = np.divide(sums, counts, out=np.full(TOP_K, np.nan), where=counts > 0)
        spikes[name] = {
            "rank_share": [float(v) if math.isfinite(v) else None for v in share],
            "rank_cum_share": [float(v) if math.isfinite(v) else None for v in share.cumsum()],
            "pos_bins": (pos_hist / pos_hist.sum()).tolist(),
            "dist_bins": (dist_hist / dist_hist.sum()).tolist(),
        }
    return spikes


def _validate_finite_bins(path, qid, field, values, size):
    if not isinstance(values, list) or len(values) != size:
        raise ValueError(f"{path}: expected {size} bins in {field} for {qid}")
    if not all(type(v) in (int, float) and math.isfinite(v) for v in values):
        raise ValueError(f"{path}: expected finite values in {field} for {qid}")


def _load_l0_bins(path, plan_path, kinds, valid_field, scalars=()):
    sizes = {
        f"{mode}_{kind}": len(scheme["fine_labels"])
        for mode, scheme in ATTN_HIST_SCHEMES.items()
        for kind in kinds
    }
    groups = {
        name: {field: [] for field in ("question_ids", "n_di", *sizes, *scalars)}
        for name in COHORTS
    }
    with Path(path).open(encoding="utf-8") as stream:
        for qid, cohort, row in _cohort_records(stream, plan_path):
            if row[valid_field] is None:
                continue
            n_di = row["distractor_tokens"]
            if type(n_di) is not int or n_di < 0:
                raise ValueError(f"{path}: invalid distractor_tokens for {qid}")
            for field, size in sizes.items():
                _validate_finite_bins(path, qid, field, row[field], size)
            for field in scalars:
                if type(row[field]) not in (int, float) or not math.isfinite(row[field]):
                    raise ValueError(f"{path}: expected finite value in {field} for {qid}")
            for name in (cohort, "all"):
                group = groups[name]
                group["question_ids"].append(qid)
                group["n_di"].append(n_di)
                for field in (*sizes, *scalars):
                    group[field].append(row[field])
    return {name: group for name, group in groups.items() if group["question_ids"]}


def _load_l0_attn_hist(hist_path, plan_path=None) -> dict[str, dict]:
    return _load_l0_bins(hist_path, plan_path, ("counts", "masses"), "prob_counts")


def _load_l0_attn_attr(attr_path, plan_path=None) -> dict[str, dict]:
    return _load_l0_bins(
        attr_path, plan_path, ("masses", "bias_num", "total_num"), "prob_masses",
        ("all_bias_lift", "all_res_lift", "all_total_lift"),
    )


def _summarize_l0_dist_profile(rows):
    max_bins = max(len(row["counts"]) for row in rows)
    distances = [row["max_dist"] for row in rows]
    p10, median, p90 = np.percentile(distances, [10, 50, 90]).tolist()
    count_fields = ("coverage", "counts_sum", "bias_counts_sum")
    float_fields = (
        "masses_sum", "total_sum", "total_attn_sum", "bias_masses_sum",
        "bias_sum", "bias_attn_sum", "bias_total_sum", "bias_total_attn_sum",
    )
    sums = {field: np.zeros(max_bins, dtype=int) for field in count_fields}
    sums.update({field: np.zeros(max_bins) for field in float_fields})
    bias_questions = 0
    for row in rows:
        counts = np.asarray(row["counts"])
        n = len(counts)
        sums["coverage"][:n] += counts > 0
        sums["counts_sum"][:n] += counts
        sums["masses_sum"][:n] += row["masses"]
        sums["total_sum"][:n] += row["total_sum"]
        sums["total_attn_sum"][:n] += row["total_attn_sum"]
        # 残差只在可估计偏置的同一批题上从总打分中扣除偏置。
        if row["bias_sum"] is not None:
            bias_questions += 1
            sums["bias_counts_sum"][:n] += counts
            sums["bias_masses_sum"][:n] += row["masses"]
            sums["bias_sum"][:n] += row["bias_sum"]
            sums["bias_attn_sum"][:n] += row["bias_attn_sum"]
            sums["bias_total_sum"][:n] += row["total_sum"]
            sums["bias_total_attn_sum"][:n] += row["total_attn_sum"]
    return {
        "bin_size": rows[0]["bin_size"],
        "questions": len(rows),
        "bias_questions": bias_questions,
        "total_distractor_tokens": sum(row["distractor_tokens"] for row in rows),
        "max_dist_median": median, "max_dist_p10": p10, "max_dist_p90": p90,
        "max_dist_max": max(distances),
        **{field: values.tolist() for field, values in sums.items()},
    }


def _load_l0_dist_profile(path, plan_path=None) -> dict[str, dict]:
    groups = {name: [] for name in COHORTS}
    bin_size = None
    fields = ("masses", "total_sum", "total_attn_sum")
    bias_fields = ("bias_sum", "bias_attn_sum")
    with Path(path).open(encoding="utf-8") as stream:
        for qid, cohort, row in _cohort_records(stream, plan_path):
            size = row["bin_size"]
            if type(size) is not int or size < 1 or (bin_size is not None and size != bin_size):
                raise ValueError(f"{path}: invalid or inconsistent bin_size for {qid}")
            bin_size = size
            n_di = row["distractor_tokens"]
            if type(n_di) is not int or n_di < 0:
                raise ValueError(f"{path}: invalid distractor_tokens for {qid}")
            counts = row["counts"]
            if counts is None:
                for field in ("max_dist", *fields, *bias_fields):
                    if row[field] is not None:
                        raise ValueError(f"{path}: non-null {field} with null counts for {qid}")
                continue
            max_dist = row["max_dist"]
            if type(max_dist) is not int or max_dist < 0:
                raise ValueError(f"{path}: invalid max_dist for {qid}")
            n_bins = max_dist // size + 1
            if (
                not isinstance(counts, list)
                or len(counts) != n_bins
                or not all(type(c) is int and c >= 0 for c in counts)
                or sum(counts) != n_di
            ):
                raise ValueError(
                    f"{path}: expected {n_bins} counts summing to distractor_tokens for {qid}"
                )
            if (row["bias_sum"] is None) != (row["bias_attn_sum"] is None):
                raise ValueError(f"{path}: inconsistent bias_sum and bias_attn_sum for {qid}")
            for field in fields:
                _validate_finite_bins(path, qid, field, row[field], n_bins)
            if row["bias_sum"] is not None:
                for field in bias_fields:
                    _validate_finite_bins(path, qid, field, row[field], n_bins)
            for name in (cohort, "all"):
                groups[name].append(row)
    return {name: _summarize_l0_dist_profile(rows) for name, rows in groups.items() if rows}


def _vector_spaces(row, text, spaces, text_fields):
    result = {}
    for space in spaces:
        result[space] = {region: row[space][region] for region in REGIONS}
        slots = row[f"{space}_slots"]
        result[f"{space}_slots"] = (
            {field: slots[field] for field in _SLOT_FIELDS} if slots is not None else None
        )
        if text is not None:
            result[f"{space}_text"] = {
                region: {field: text[space][region][field] for field in text_fields}
                for region in REGIONS
            }
    return result


def _load_vector_decomp(path):
    with path.open(encoding="utf-8") as stream:
        conditions = json.load(stream, parse_constant=lambda _: None)["conditions"]
    full = conditions.get("s_dall_full")
    text = conditions.get("s_dall_text", {})
    if not isinstance(full, dict) or not isinstance(text, dict):
        raise ValueError(f"{path}: expected vector decomposition by cohort")

    groups = {}
    for name in COHORTS:
        if name not in full:
            continue
        cohort, control = full[name], text.get(name)
        rows = cohort["layers"]
        hidden = cohort["l0_hidden"]
        if (
            type(cohort["questions"]) is not int or not isinstance(hidden, dict)
            or not isinstance(rows, list) or not rows
        ):
            raise ValueError(f"{path}: invalid vector decomposition for {name}")
        # 同一题群的各层与表示共享干扰区槽位曝光，统一取自原始输入。
        slots = hidden["raw_slots"]
        if slots is not None and len(slots["exposure"]) != slots["phase_period"]:
            raise ValueError(f"{path}: inconsistent slot exposure for {name}")
        text_layers = {r["layer"]: r for r in control["layers"]} if control is not None else {}
        layers = []
        for row in sorted(rows, key=lambda r: r["layer"]):
            index = row["layer"]
            reference = text_layers[index] if control is not None else None
            mlp = row["ques_mlp"]
            if (
                not isinstance(mlp["m_question_energies_sorted"], list)
                or not isinstance(mlp["m_within_q_ranked_norm_mean"], list)
                or not isinstance(mlp["m_within_q_ranked_norm_counts"], list)
                or len(mlp["m_within_q_ranked_norm_mean"]) != len(mlp["m_within_q_ranked_norm_counts"])
            ):
                raise ValueError(f"{path}: invalid ques_mlp rank distribution for {name} layer {index}")
            layers.append({
                "layer": index,
                **_vector_spaces(row, reference, ("k", "v"), ("p_global", "erank_centered")),
                "h_norm": {region: row["h_norm"][region] for region in REGIONS},
                "h_norm_text": (
                    {region: reference["h_norm"][region] for region in REGIONS}
                    if reference is not None else None
                ),
                "ques_mlp": mlp,
            })
        groups[name] = {
            "questions": cohort["questions"],
            "phase_kind": slots["phase_kind"] if slots is not None else None,
            "phase_period": slots["phase_period"] if slots is not None else None,
            "slot_exposure": slots["exposure"] if slots is not None else None,
            "has_text": control is not None,
            "l0_hidden": _vector_spaces(
                hidden, control["l0_hidden"] if control is not None else None,
                ("raw", "normed"), _L0_TEXT_FIELDS,
            ),
            "layers": layers,
        }
    return groups


def build_dashboard_data(
    summary_path=DEFAULT_SUMMARY_PATH,
    output_path=DEFAULT_DASHBOARD_DATA_PATH,
    settings=DEFAULT_SETTINGS,
    exp7_root=None,
    l0_hist_root=DEFAULT_L0_HIST_ROOT,
    exp7p_summary_path=None,
    vector_decomp_root=None,
) -> dict:
    with Path(summary_path).open(encoding="utf-8") as stream:
        summary = json.load(stream, parse_constant=lambda _: None)
    exp7p_summary = {}
    exp7p_root = None
    if exp7p_summary_path is not None and Path(exp7p_summary_path).is_file():
        exp7p_root = Path(exp7p_summary_path).resolve().parent.parent
        with Path(exp7p_summary_path).open(encoding="utf-8") as stream:
            exp7p_summary = json.load(stream, parse_constant=lambda _: None)
    records_root = (
        Path(exp7_root) if exp7_root is not None else Path(summary_path).resolve().parent.parent
    )
    conditions = summary.get("conditions", {})
    exp7p_conditions = exp7p_summary.get("conditions", {})
    groups = {
        name: {
            "samples": {}, "overview": {}, "l0_entry": {}, "layers_full": {}, "phase_l0": {},
            "exp7p_layers": {}, "exp7p_layers_text": {},
            "exp7p_phase_l0": {}, "exp7p_l0_text_di_eff": {},
            "exp7p_l0_head_mass": {},
            "spike_l0": {}, "attn_hist_l0": {}, "attn_attr_l0": {}, "dist_profile_l0": {},
            "counterfactual": {}, "vector_decomp": {},
        }
        for name in COHORTS
    }
    metadata = []
    for spec in sorted(settings, key=lambda s: s.spectrum_order):
        run, key = spec.run_relpath, spec.key
        full = conditions.get(f"{run}/s_dall_full", {}).get("cohorts", {})
        if not full.keys() & groups.keys():
            continue
        directory = records_root / run
        plan_path = directory / "plan.json"
        records_path = directory / "s_dall_full/records.jsonl"
        spikes = _extract_l0_spikes(records_path, plan_path) if records_path.is_file() else {}
        head_masses = {}
        if exp7p_root is not None:
            exp7p_records_path = exp7p_root / run / "s_dall_full/records.jsonl"
            if exp7p_records_path.is_file():
                head_masses = _load_exp7p_l0_head_mass(
                    exp7p_records_path, exp7p_root / run / "plan.json",
                )
        hist_path = Path(l0_hist_root) / run / "l0_attn_hist.jsonl"
        hists = _load_l0_attn_hist(hist_path, plan_path) if hist_path.is_file() else {}
        attr_path = hist_path.with_name("l0_attn_attr.jsonl")
        attrs = _load_l0_attn_attr(attr_path, plan_path) if attr_path.is_file() else {}
        dist_path = hist_path.with_name("l0_dist_profile.jsonl")
        profiles = _load_l0_dist_profile(dist_path, plan_path) if dist_path.is_file() else {}
        vectors = {}
        if vector_decomp_root is not None:
            vector_path = Path(vector_decomp_root) / run / "vector_decomp.json"
            if vector_path.is_file():
                vectors = _load_vector_decomp(vector_path)
        text = conditions.get(f"{run}/s_dall_text", {}).get("cohorts", {})
        run_geometry = summary.get("geometry", {}).get(run, {})
        geometry = run_geometry.get("conditions", {}).get("s_dall_full", {})
        vocab = run_geometry.get("vocab_baseline", {}).get("mean_norm")
        exp7p_cohorts = exp7p_conditions.get(f"{run}/s_dall_full", {}).get("cohorts", {})
        exp7p_text_cohorts = exp7p_conditions.get(f"{run}/s_dall_text", {}).get("cohorts", {})
        exp7p_geometry = exp7p_summary.get("geometry", {}).get(run, {})
        exp7p_vocab = exp7p_geometry.get("vocab_baseline", {}).get("mean_norm")
        exp7p_full = exp7p_geometry.get("conditions", {}).get("s_dall_full", {})
        meta = {
            **asdict(spec), "color": setting_color(spec), "has_text": bool(text),
            "phase_kind": None, "phase_period": None,
        }
        metadata.append(meta)
        for name, group in groups.items():
            if name not in full:
                continue
            cohort = full[name]
            geo = geometry.get(name, {})
            rows = {row["layer"]: row for row in cohort["layers"]}
            layers = _layers(rows, geo)
            values = _contrast_metrics(rows)
            text_layers = text.get(name, {}).get("layers", [])
            control = _contrast_metrics({row["layer"]: row for row in text_layers})
            group["samples"][key] = cohort["samples"]
            group["overview"][key] = _overview(cohort["samples"], vocab, geo, layers, values)
            if name in head_masses:
                group["exp7p_l0_head_mass"][key] = head_masses[name]
            exp7p_rows = exp7p_cohorts.get(name, {}).get("layers", [])
            exp7p_text_rows = exp7p_text_cohorts.get(name, {}).get("layers", [])
            if exp7p_text_rows:
                group["exp7p_layers_text"][key] = [
                    {"layer": int(row["layer"]), **{f: row.get(f) for f in _EXP7P_LAYER_FIELDS}}
                    for row in sorted(exp7p_text_rows, key=lambda r: int(r["layer"]))
                ]
            if exp7p_rows:
                group["exp7p_layers"][key] = [
                    {"layer": int(row["layer"]), **{f: row.get(f) for f in _EXP7P_LAYER_FIELDS}}
                    for row in sorted(exp7p_rows, key=lambda r: int(r["layer"]))
                ]
                text_l0 = next(
                    (row.get("di_eff") for row in exp7p_text_rows if int(row["layer"]) == 0),
                    None,
                )
                if text_l0 is not None:
                    group["exp7p_l0_text_di_eff"][key] = text_l0
            exp7p_geo = exp7p_full.get(name, {})
            exp7p_phase = exp7p_geo.get("distractor_phase_lift", {})
            if exp7p_phase.get("phase_kind") and exp7p_phase.get("layers"):
                group["exp7p_phase_l0"][key] = _phase_summary(exp7p_phase)
            l0_hidden = exp7p_geo.get("l0_hidden", {})
            if isinstance(l0_hidden, dict) and any(
                l0_hidden.get(region) is not None for region in REGIONS
            ):
                group["l0_entry"][key] = {
                    "vocab_mean_norm": exp7p_vocab,
                    "regions": {
                        region: (
                            {
                                "tokens": int(row["tokens"]),
                                "mean_norm": row.get("mean_norm"),
                                "norm_ratio_vs_vocab": row.get("norm_ratio_vs_vocab"),
                                "subspace_cos_vs_vocab": row.get("subspace_cos_vs_vocab"),
                            }
                            if (row := l0_hidden.get(region)) is not None else None
                        )
                        for region in REGIONS
                    },
                }
            group["layers_full"][key] = list(layers.values())
            if name in spikes:
                group["spike_l0"][key] = spikes[name]
            if name in hists:
                group["attn_hist_l0"][key] = hists[name]
            if name in attrs:
                group["attn_attr_l0"][key] = attrs[name]
            if name in profiles:
                group["dist_profile_l0"][key] = profiles[name]
            if name in vectors:
                group["vector_decomp"][key] = vectors[name]
            group["counterfactual"][key] = {"has_text": name in text}
            for metric in COUNTERFACTUAL_SPECS:
                field = metric["key"]
                group["counterfactual"][key][field] = {
                    "full": values[field], "text": control[field],
                }
            phase = geo.get("distractor_phase_lift", {})
            if phase.get("phase_kind") and phase.get("layers"):
                group["phase_l0"][key] = _phase_summary(phase)
                meta["phase_kind"] = phase["phase_kind"]
                meta["phase_period"] = phase["phase_period"]

    if not metadata:
        raise ValueError(f"{summary_path} 中没有匹配指定设置的 s_dall_full 题群")
    data = {
        "settings": metadata,
        "cohorts": {name: group for name, group in groups.items() if group["samples"]},
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    path.write_text(payload + "\n", encoding="utf-8")
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-path", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--exp7p-summary-path", type=Path, default=DEFAULT_EXP7P_SUMMARY_PATH)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_DASHBOARD_DATA_PATH)
    parser.add_argument("--exp7-root", type=Path, default=None)
    parser.add_argument("--l0-hist-root", type=Path, default=DEFAULT_L0_HIST_ROOT)
    parser.add_argument("--vector-decomp-root", type=Path, default=DEFAULT_VECTOR_DECOMP_ROOT)
    args = parser.parse_args(argv)
    started = perf_counter()
    data = build_dashboard_data(
        args.summary_path, args.output_path, exp7_root=args.exp7_root, l0_hist_root=args.l0_hist_root,
        exp7p_summary_path=args.exp7p_summary_path, vector_decomp_root=args.vector_decomp_root,
    )
    spike_settings = {key for group in data["cohorts"].values() for key in group["spike_l0"]}
    hist_settings = {key for group in data["cohorts"].values() for key in group["attn_hist_l0"]}
    attr_settings = {key for group in data["cohorts"].values() for key in group["attn_attr_l0"]}
    dist_settings = {key for group in data["cohorts"].values() for key in group["dist_profile_l0"]}
    entry_settings = {key for group in data["cohorts"].values() for key in group["l0_entry"]}
    layer_settings = {key for group in data["cohorts"].values() for key in group["exp7p_layers"]}
    text_layer_settings = {
        key for group in data["cohorts"].values() for key in group["exp7p_layers_text"]
    }
    phase_settings = {key for group in data["cohorts"].values() for key in group["exp7p_phase_l0"]}
    head_mass_settings = {
        key for group in data["cohorts"].values() for key in group["exp7p_l0_head_mass"]
    }
    vd_settings = {key for group in data["cohorts"].values() for key in group["vector_decomp"]}
    print(
        f"{args.summary_path} → {args.output_path}  "
        f"{len(data['settings'])} 个设置 / {len(data['cohorts'])} 个题群  "
        f"spike_l0 {len(spike_settings)} 个设置 / attn_hist_l0 {len(hist_settings)} 个设置 / "
        f"attn_attr_l0 {len(attr_settings)} 个设置 / dist_profile_l0 {len(dist_settings)} 个设置 / "
        f"l0_entry {len(entry_settings)} 个设置 / exp7p_layers {len(layer_settings)} 个设置 / "
        f"exp7p_layers_text {len(text_layer_settings)} 个设置 / "
        f"exp7p_phase_l0 {len(phase_settings)} 个设置 / "
        f"exp7p_l0_head_mass {len(head_mass_settings)} 个设置 / "
        f"vector_decomp {len(vd_settings)} 个设置  "
        f"{perf_counter() - started:.2f}s"
    )


if __name__ == "__main__":
    main()
