"""从 dashboard_data.json 渲染下游动力学的两张主图和一张补充图。"""

import argparse
from contextlib import contextmanager
from io import BytesIO, StringIO
from itertools import groupby
import json
from operator import itemgetter
from pathlib import Path
from statistics import fmean
from struct import unpack
from threading import Lock
from time import perf_counter

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.scale import FuncScale
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

from . import DEFAULT_DASHBOARD_DATA_PATH, DEFAULT_FIGURES_DIR
from .spec import (
    COHORTS, DEEP_LAYERS, DEEP_VIEW_KEYS, OUTCOME_COLORS, OUTCOME_LABELS, OUTCOME_ORDER,
)


FIGURE_SPECS = (
    {
        "key": "fig1_three_stage_spectrum",
        "title": "三阶段下游动力学演化与外显退化谱系",
        "caption": (
            "同列对应同一设置。复读过半归入③，其余按深层证据占比中位数划分，"
            "低于 1% 归入②。ΔQ 为问题区注意力占比差（D=all − D=0）。"
        ),
        "is_supplement": False,
    },
    {
        "key": "fig2_deep_retrieval_and_outcomes",
        "title": "深层检索窗（L22–L29）漏检分布与单题成败归因",
        "caption": (
            "E 为逐题证据区注意力占比的跨层均值。左图用平方根刻度保留零值，"
            "AUC 以答对为正类，缺少任一类别时显示横线。右图为 E 严格超过阈值的题目比例。"
        ),
        "is_supplement": False,
    },
    {
        "key": "fig3_layer_retrieval_window",
        "title": "代表设置跨层证据检索窗演进（中位数与 [p10, p90] 分位带）",
        "caption": (
            "补充图 S1 选取至多五个代表设置。实线为逐层中位数，色带覆盖 p10–p90。"
            "选中 SDCC 8× 时，虚线给出同一题群的均值。"
        ),
        "is_supplement": True,
    },
)
_WINDOW = DEEP_VIEW_KEYS[0]
_REPRESENTATIVES = ("native_full", "lclm_cr8", "sdcc_r0125", "sdcc_r025", "icae_cr4")
_FONTS = (
    "PingFang SC", "Heiti SC", "STHeiti", "Noto Sans CJK SC", "Source Han Sans SC",
    "WenQuanYi Micro Hei", "Arial Unicode MS", "DejaVu Sans",
)
_INK = "#172a40"
_MUTED = "#4c6075"
_BOX = "#d1d8e0"
_RENDER_LOCK = Lock()
_STYLE = {
    "font.family": next(name for name in _FONTS if name in font_manager.get_font_names()),
    "font.size": 10,
    "text.color": _INK,
    "axes.labelcolor": _MUTED,
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.edgecolor": "#b5c1cf",
    "axes.facecolor": "none",
    "axes.titlelocation": "left",
    "axes.titleweight": "semibold",
    "axes.titlepad": 23,
    "axes.axisbelow": True,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": "#dce3ea",
    "grid.linewidth": 0.6,
    "xtick.color": _INK,
    "ytick.color": _MUTED,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "xtick.major.pad": 7,
    "ytick.major.pad": 7,
    "legend.frameon": False,
    "svg.hashsalt": "downstream_dynamics",
}


@contextmanager
def _figure(size, dpi, title, cohort, settings, group):
    # rc_context 会临时修改进程级配置，串行覆盖构图与两种后端的输出。
    with _RENDER_LOCK, mpl.rc_context(_STYLE):
        fig = Figure(figsize=size, dpi=dpi, facecolor="white")
        FigureCanvasAgg(fig)
        counts = {group["stage_summaries"][k]["samples"] for k in settings}
        note = COHORTS[cohort]
        if len(counts) == 1:
            note += f"    /    每个设置 {counts.pop()} 题"
        elif counts:
            note += f"    /    每个设置 {min(counts)}–{max(counts)} 题"
        y = 1 - 0.31 / size[1]
        fig.text(0.055, y, title, size=15, weight="semibold", va="center")
        fig.text(0.975, y, note, size=10, color=_MUTED, ha="right", va="center")
        yield fig


def _encode(fig):
    png, svg = BytesIO(), StringIO()
    fig.canvas.print_png(png)
    fig.savefig(svg, format="svg", metadata={"Date": None})
    return png.getvalue(), svg.getvalue()


def _select(data, cohort, setting_keys):
    group = data["cohorts"].get(cohort, {})
    settings = {
        s["key"]: s for s in sorted(data["settings"], key=itemgetter("spectrum_order"))
        if s["key"] in group.get("stage_summaries", {})
        and (setting_keys is None or s["key"] in setting_keys)
    }
    questions = {key: [] for key in settings}
    for q in group.get("questions", []):
        if q["setting_key"] in settings:
            questions[q["setting_key"]].append(q)
    return group, settings, questions


def _outcome_legend(fig):
    handles = [
        Line2D([], [], marker="o", ms=7, ls="", color=OUTCOME_COLORS[o], label=OUTCOME_LABELS[o])
        for o in OUTCOME_ORDER
    ]
    handles.extend([
        Line2D([], [], marker="D", ms=5.5, ls="", mec="black", mfc="white", label="均值"),
        Line2D([], [], color=_INK, lw=2, label="中位数"),
        Patch(facecolor=_BOX, edgecolor="#8291a3", label="灰箱 p25–p75"),
        Line2D([], [], color=_MUTED, marker="|", lw=1, label="须 p10–p90"),
    ])
    fig.legend(
        handles=handles, ncols=len(handles), loc="center",
        bbox_to_anchor=(0.51, 1 - 0.72 / fig.get_figheight()), handlelength=1.4,
        handletextpad=0.5, columnspacing=1.8, numpoints=1,
    )


def _no_data(ax, message):
    ax.set_yticks([])
    ax.text(0.5, 0.5, message, transform=ax.transAxes, ha="center", va="center", color=_MUTED)


def _distribution(ax, questions, stats, metric):
    """沿用离线箱线统计和逐题横向偏移，均值与零值均保留。"""
    boxes = []
    points = {o: [] for o in OUTCOME_ORDER}
    scale = min(1, len(questions) / 6)
    for i, (key, rows) in enumerate(questions.items()):
        s = stats.get(key)
        if not s or not s["n"]:
            continue
        boxes.append((i, s["p10"], s["p25"], s["p50"], s["p75"], s["p90"], s["mean"]))
        for q in rows:
            value = q["deep"].get(_WINDOW, {}).get("e") if metric == "e" else q.get(metric)
            if value is not None:
                points[q["outcome"]].append((i + scale * q["jitter"], value))
    ax.set_xlim(-0.5, max(1, len(questions)) - 0.5)
    if not boxes:
        _no_data(ax, "当前筛选下没有有效记录")
        return

    # Matplotlib 3.11 的 bxp 遍历全局 rcParams，会触发交互后端选择。
    x, low, q1, median, q3, high, mean = np.asarray(boxes).T
    half = 0.3 * scale
    ax.vlines(x, low, high, colors=_MUTED, lw=1)
    for bound in (low, high):
        ax.hlines(bound, x - half / 2, x + half / 2, colors=_MUTED, lw=1)
    ax.bar(x, q3 - q1, width=2 * half, bottom=q1, color=_BOX, edgecolor="#8291a3", zorder=2)
    ax.hlines(median, x - half, x + half, colors=_INK, lw=2, zorder=2.2)
    ax.scatter(
        x, mean, marker="D", s=30, facecolor="white", edgecolor="black", zorder=5, clip_on=False,
    )
    for outcome, xy in points.items():
        if xy:
            correct = outcome == "correct"
            ax.scatter(
                *zip(*xy), color=OUTCOME_COLORS[outcome], s=13 if correct else 10,
                alpha=0.88 if correct else 0.62, edgecolors="white", linewidths=0.25,
                clip_on=False, zorder=3 if correct else 2.5,
            )


def _zones(fig, settings, stages, evidence):
    """按多数复读、检索窗中位数低于 1% 判断退化，合并筛选后相邻的同区设置。"""
    zones = {}
    for k in settings:
        median = evidence.get(k, {}).get("p50")
        if stages[k]["outcome_counts"]["repeat"] > stages[k]["samples"] / 2:
            zones[k] = 3
        elif median is None:
            zones[k] = 0
        else:
            zones[k] = 2 if median < 0.01 else 1
    styles = (
        ("缺少检索窗记录", "#f6f7fa", _MUTED),
        ("① 正常作答区", "#f1f9f7", "#166755"),
        ("② 证据漏检区", "#fff8ef", "#955011"),
        ("③ 复读退化区", "#fdf3f4", "#a83842"),
    )
    layout = fig.subplotpars
    left = layout.left
    for zone, keys in groupby(zones.values()):
        width = (layout.right - layout.left) * len(list(keys)) / len(zones)
        label, tint, color = styles[zone]
        if zone == 2 and width > 0.2:
            label += "（生成仍稳定）"
        fig.add_artist(Rectangle(
            (left, layout.bottom), width, 0.9 - layout.bottom, transform=fig.transFigure,
            facecolor=tint, edgecolor="none", zorder=-1,
        ))
        fig.text(left + width / 2, 0.874, label, color=color, ha="center", weight="semibold")
        left += width
    return zones


def _stage_notes(axes, stages, zones, cohort):
    normal, degraded = [], []
    for k, zone in zones.items():
        s = stages[k]["l1_cos"]
        if s["n"] and zone == 1:
            normal.append(s["p10"])
        elif s["n"] and zone in (2, 3):
            degraded.append(s["p90"])
    if normal and degraded and min(normal) > max(degraded):
        low, high = max(degraded), min(normal)
        axes[0].axhspan(low, high, color="#527fc9", alpha=0.08, zorder=0)
        axes[0].set_title(
            f"浅蓝带    p10–p90 无重叠间隔  {low:.3f}–{high:.3f}",
            loc="right", size=9.5, color=_MUTED, weight="normal",
        )
    if cohort == "answerable":
        notes = []
        for outcome, label in (("no_info", "普遍拒答"), ("repeat", "复读退化")):
            medians = [
                stages[k]["l7_norm"]["p50"] for k, zone in zones.items()
                if zone in (2, 3) and stages[k]["l7_norm"]["n"]
                and stages[k]["outcome_counts"][outcome] > stages[k]["samples"] / 2
            ]
            if medians:
                prefix = "≥" if len(medians) > 1 else "约 "
                notes.append(f"{prefix}{min(medians):.1f}× {label}")
        if notes:
            axes[1].set_title(
                "所选设置中位数    " + "     /     ".join(notes),
                loc="right", size=9.5, color=_MUTED, weight="normal",
            )


def _outcomes(ax, settings, stages, questions):
    labels = []
    for i, (key, spec) in enumerate(settings.items()):
        lengths = [q["history_tokens"] for q in questions[key]]
        length = f"{fmean(lengths) / 1000:.1f}k" if lengths else "—"
        labels.append(f"{spec['short_label']}\n{length}")
        bottom = 0
        for outcome in OUTCOME_ORDER:
            count = stages[key]["outcome_counts"][outcome]
            if not count:
                continue
            share = count / stages[key]["samples"]
            ax.bar(
                i, share, width=min(0.64, len(settings) / 10), bottom=bottom,
                color=OUTCOME_COLORS[outcome], edgecolor="white", linewidth=0.6,
            )
            if share >= 0.12:
                text = f"{share:.1%}".replace(".0%", "%")
                if outcome == "unlabeled" and share == 1:
                    text += "\n无标签"
                ax.text(
                    i, bottom + share / 2, text, va="center", ha="center", size=9.5,
                    color=_INK if outcome in ("wrong_ans", "no_info") else "white",
                    weight="semibold",
                )
            bottom += share
    ax.set_xticks(range(len(settings)), labels)
    ax.set_yticks(np.linspace(0, 1, 5))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylim(0, 1)


def render_three_stage_spectrum(
    data, cohort="answerable", setting_keys=None, *, dpi=200,
) -> tuple[bytes, str]:
    group, settings, questions = _select(data, cohort, setting_keys)
    stages = group.get("stage_summaries", {})
    evidence = group.get("deep_box_summaries", {}).get(_WINDOW, {}).get("e", {})
    with _figure((12.6, 10.6), dpi, FIGURE_SPECS[0]["title"], cohort, settings, group) as fig:
        axes = fig.subplots(4, 1, sharex=True)
        fig.subplots_adjust(left=0.065, right=0.98, top=0.805, bottom=0.07, hspace=0.48)
        _outcome_legend(fig)
        zones = _zones(fig, settings, stages, evidence)
        panels = (
            ("l1_cos", "(a)  浅层入口：L1 问题区方向余弦", ".3f", None),
            ("l7_norm", "(b)  中层转折：L7 问题区模长比", ".2f", 1),
            ("deep_dq", "(c)  深层滞留：L22–35 问题区注意力漂移 ΔQ", "+.1%", 0),
        )
        for ax, (metric, title, fmt, reference) in zip(axes[:3], panels, strict=True):
            ax.set_title(title)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
            stats = {k: stages[k].get(metric) for k in settings}
            if reference is not None:
                ax.axhline(reference, color="#8795a6", lw=1, ls="--", zorder=1)
            _distribution(ax, questions, stats, metric)
            ax.text(-0.008, 1.09, "p50", ha="right", va="center", transform=ax.transAxes,
                    size=9, color=_MUTED)
            for i, s in enumerate(stats.values()):
                label = format(s["p50"], fmt) if s and s["n"] else "—"
                if metric == "l7_norm" and label != "—":
                    label += "×"
                ax.text(i, 1.09, label, transform=ax.get_xaxis_transform(),
                        ha="center", va="center", weight="semibold")
        _stage_notes(axes, stages, zones, cohort)
        axes[2].yaxis.set_major_formatter(PercentFormatter(1))
        axes[3].set_title("(d)  外显作答结局构成", pad=11)
        axes[3].set_title("横轴第二行    平均历史软长度（千 token）", loc="right", pad=11,
                          size=9.5, color=_MUTED, weight="normal")
        _outcomes(axes[3], settings, stages, questions)
        return _encode(fig)


def _tail_note(ax, questions, stats):
    key = "sdcc_r0125"
    s = stats.get(key)
    if not s or not s["n"] or s["mean"] <= s["p75"]:
        return
    hits = [
        (q["deep"][_WINDOW]["e"], q["jitter"]) for q in questions[key]
        if q["outcome"] == "correct" and q["deep"][_WINDOW]["e"] is not None
    ]
    if not hits or max(hits)[0] <= max(s["p90"], s["mean"]):
        return
    high, jitter = max(hits)
    i = list(questions).index(key)
    n = len(questions)
    # 谱系右侧的设置高尾较低。若该列恰好在最右侧，给短注预留空间。
    x = i + n * 0.15
    ax.set_xlim(right=max(n - 0.5, x + n * 0.1))
    xytext = (x, (0.65 * np.sqrt(high) + 0.35 * np.sqrt(s["mean"])) ** 2)
    for point in ((i + jitter * min(1, n / 6), high), (i, s["mean"])):
        ax.annotate(
            "", xy=point, xytext=xytext,
            arrowprops={"arrowstyle": "->", "color": "#387364", "lw": 0.9, "shrinkB": 5},
        )
    ax.text(
        *xytext, f"高尾含答对样本\n均值 {s['mean']:.2%}", ha="center", va="center",
        color="#185b4b", size=8.5, zorder=6, bbox={"fc": "white", "ec": "none", "pad": 1.5},
    )


def _deep_distribution(ax, group, settings, questions, cohort, stats):
    ax.set_title("(a)  分设置深层证据区注意力占比 E 逐题分布", pad=34)
    ax.set_yscale(FuncScale(ax, (
        lambda y: np.sqrt(np.maximum(y, 0.0)), lambda y: np.square(np.maximum(y, 0.0)),
    )))
    _distribution(ax, questions, stats, "e")
    labels = [s["short_label"].replace(" ", "\n") for s in settings.values()]
    ax.set_xticks(range(len(labels)), labels, fontsize=9)
    for i, k in enumerate(settings):
        median = stats.get(k, {}).get("p50")
        auc = group.get("setting_auc", {}).get(k, {}).get("e")
        med_label = f"{median:.2%}" if median is not None else "—"
        auc_label = f"{auc:.2f}" if auc is not None else "—"
        ax.text(i, 1.08, f"中位 {med_label}\nAUC {auc_label}", transform=ax.get_xaxis_transform(),
                ha="center", va="center", fontsize=8, linespacing=1.45)
    maxima = [stats[k]["max"] for k in settings if k in stats and stats[k]["n"]]
    if maxima:
        top = max(max(maxima) * 1.08, 0.0001)
        # 在平方根空间放置刻度，再将其还原成原始占比。
        ticks = MaxNLocator(nbins=8, steps=[1, 2, 5, 10]).tick_values(0, np.sqrt(top))
        ax.set_yticks(ticks ** 2)
        ax.set_ylim(0, ticks[-1] ** 2)
        ax.yaxis.set_major_formatter(lambda y, _: f"{100 * y:g}%")
        if cohort == "answerable" and "sdcc_r0125" in settings:
            _tail_note(ax, questions, stats)


def _coverage(ax, group, settings, stats):
    ax.set_title("(b)  阈值–覆盖率曲线（1 − ECDF）", pad=34)
    curves = group.get("ccdf", {}).get(_WINDOW, {}).get("e", {})
    keys = [k for k in settings if curves.get(k)]
    if not keys:
        _no_data(ax, "当前筛选下没有检索窗记录")
        ax.set_xticks([])
        return
    maximum = max(curves[k][-1][0] for k in keys)
    p90 = max(stats[k]["p90"] for k in keys)
    upper = max(0.015, min(0.12, maximum * 1.04), p90 * 1.04)
    for k in keys:
        s = settings[k]
        x, y = zip(*curves[k])
        native = k == "native_full"
        color = np.array(mpl.colors.to_rgb(s["color"])) * 0.58 if native else s["color"]
        if len(x) == 1:
            x, y = (0, upper), (0, 0)
        ax.step(
            x, y, where="post", color=color, lw=2.2 if native else 1.6,
            ls="--" if k == "sdcc_dynamic" else "-", label=s["short_label"],
        )
    ax.set(xlim=(0, upper), ylim=(0, 1.02), xlabel="证据占比阈值 τ")
    ax.axvline(0.01, ls="--", lw=1, color="#93a6be")
    ax.text(0.01, 1.045, "τ = 1%", transform=ax.get_xaxis_transform(), ha="center",
            color=_MUTED, size=9)
    ax.xaxis.set_major_formatter(lambda x, _: f"{100 * x:g}%")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(loc="upper right", fontsize=9, labelspacing=0.6, handlelength=2.4)


def render_deep_retrieval_and_outcomes(
    data, cohort="answerable", setting_keys=None, *, dpi=200,
) -> tuple[bytes, str]:
    group, settings, questions = _select(data, cohort, setting_keys)
    stats = group.get("deep_box_summaries", {}).get(_WINDOW, {}).get("e", {})
    with _figure((13.4, 5.2), dpi, FIGURE_SPECS[1]["title"], cohort, settings, group) as fig:
        left, right = fig.subplots(1, 2, width_ratios=(1.2, 1))
        fig.subplots_adjust(left=0.055, right=0.975, top=0.68, bottom=0.15, wspace=0.16)
        _outcome_legend(fig)
        _deep_distribution(left, group, settings, questions, cohort, stats)
        _coverage(right, group, settings, stats)
        return _encode(fig)


def render_layer_retrieval_window(
    data, cohort="answerable", setting_keys=None, *, dpi=200,
) -> tuple[bytes, str]:
    group, settings, _ = _select(data, cohort, setting_keys)
    layers = group.get("layer_quantiles", {})
    keys = [k for k in _REPRESENTATIVES if k in settings]
    if len(keys) < 2:
        keys = list(dict.fromkeys([*keys, *settings]))[:5]
    selected = {k: settings[k] for k in keys if layers.get(k)}
    with _figure((11.2, 4.6), dpi, FIGURE_SPECS[2]["title"], cohort, selected, group) as fig:
        ax = fig.subplots()
        fig.subplots_adjust(left=0.085, right=0.975, top=0.76, bottom=0.135)
        if not selected:
            _no_data(ax, "当前筛选下没有逐层记录")
            ax.set_xticks([])
            return _encode(fig)
        last = max(layers[k][-1]["layer"] for k in selected)
        if last >= DEEP_LAYERS[-1]:
            ax.axvspan(DEEP_LAYERS[0] - 0.5, DEEP_LAYERS[-1] + 0.5, color="#edf5ff", zorder=0)
            ax.axvline(24, ymax=0.9, color="#7193be", lw=1.1, ls="--", zorder=1)
            ax.text(25.5, 0.93, "L22–L29 检索窗", transform=ax.get_xaxis_transform(),
                    ha="center", color="#395f93", size=9.5)
        for k, s in selected.items():
            cols = np.array([
                [r["layer"], r["e_p10"], r["e_p50"], r["e_p90"], r["e_mean"]]
                for r in layers[k]
            ], dtype=float)
            x, low, median, high, mean = cols.T
            color, label = s["color"], s["short_label"]
            ax.fill_between(x, low, high, color=color, alpha=0.11, linewidth=0)
            ax.plot(x, median, color=color, lw=2, marker="o", ms=3, label=label)
            if k == "sdcc_r0125":
                ax.plot(x, mean, color=color, ls="--", lw=1.7, label=f"{label} 均值")
        ax.set_xlim(-0.3, last + 0.3)
        stride = 2 if last > 18 else 1
        ax.set_xticks([*range(0, last - stride + 1, stride), last])
        ax.xaxis.set_major_formatter("L{x:.0f}")
        ax.set_ylabel("证据区注意力占比 E")
        ax.set_ylim(0, max(0.001, ax.get_ylim()[1]) * 1.1)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncols=6, columnspacing=1.6)
        return _encode(fig)


def render_figure_bundle(
    data, cohort="answerable", setting_keys=None, *, dpi=200, include_supplement=True,
) -> list[dict]:
    renderers = (
        render_three_stage_spectrum,
        render_deep_retrieval_and_outcomes,
        render_layer_retrieval_window,
    )
    bundle = []
    for spec, render in zip(FIGURE_SPECS, renderers, strict=True):
        if spec["is_supplement"] and not include_supplement:
            continue
        png, svg = render(data, cohort, setting_keys, dpi=dpi)
        width, height = unpack(">II", png[16:24])
        bundle.append({
            **spec, "png_bytes": png, "svg_text": svg, "width_px": width, "height_px": height,
        })
    return bundle


def save_figures(
    data, output_dir, cohort="answerable", setting_keys=None, *, dpi=300, include_supplement=True,
) -> list[Path]:
    bundle = render_figure_bundle(
        data, cohort, setting_keys, dpi=dpi, include_supplement=include_supplement,
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for item in bundle:
        png = output_dir / f"{item['key']}.png"
        svg = png.with_suffix(".svg")
        png.write_bytes(item["png_bytes"])
        svg.write_text(item["svg_text"], encoding="utf-8")
        paths.extend((png, svg))
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-path", type=Path, default=DEFAULT_DASHBOARD_DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--cohort", choices=COHORTS, default="answerable")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--no-supplement", action="store_true")
    args = parser.parse_args(argv)
    started = perf_counter()
    data = json.loads(args.input_path.read_text(encoding="utf-8"))
    paths = save_figures(
        data, args.output_dir, args.cohort, dpi=args.dpi, include_supplement=not args.no_supplement,
    )
    for path in paths:
        print(path)
    print(f"导出 {len(paths)} 个文件，耗时 {perf_counter() - started:.2f}s")


if __name__ == "__main__":
    main()
