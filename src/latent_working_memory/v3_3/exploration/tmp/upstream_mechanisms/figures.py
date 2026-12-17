"""从本地 dashboard_data.json 渲染第三章上游表示机理与成因分析的五张复合图。"""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from statistics import fmean
from struct import unpack
from time import perf_counter

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from ..downstream_dynamics.figures import _MUTED, _RENDER_LOCK, _STYLE, _encode
from . import DEFAULT_DASHBOARD_DATA_PATH, DEFAULT_FIGURES_DIR
from .spec import COHORTS, COUNTERFACTUAL_SPECS, RETRIEVAL_LAYERS, SHALLOW_LAYERS

FIGURE_SPECS = (
    {
        "key": "fig1_entry_geometry",
        "section": "1. H 端入口几何",
        "title": "H 端入口几何：L0 输入模长、词表夹角与浅层方向保持",
        "caption": (
            "L0 干扰区输入模长比 di_norm_ratio 以词表平均模长为基准（虚线 1×）。"
            "词表子空间夹角 di_vocab_angle 使用非零起点横轴，阴影带标出所选压缩方法的夹角范围。"
            "di_cos_to_l0 表示 L0–L6 各层干扰区残差方向与 L0 对应方向的余弦。"
        ),
    },
    {
        "key": "fig2a_shallow_k_scoring",
        "section": "2. 浅层触发机制",
        "title": "浅层触发（上）：L0 干扰区 K 端打分与微观来源",
        "caption": (
            "对照 L0 干扰区有效打分与仅偏置打分，再用 Top-10 位置的偏置增量、残差增量和注意力占比"
            "区分公共偏置与局部热点。下排对照干扰区注意力占比、Jensen 差距和周期槽位相位比，"
            "相位比为 1× 表示注意力与曝光比例一致。"
        ),
    },
    {
        "key": "fig2b_shallow_vo_injection",
        "section": "2. 浅层触发机制",
        "title": "浅层触发（下）：干扰区 V 端静态偏置与 O 端残差注入",
        "caption": (
            "两张 V 偏置图分别展示 L0–L6 干扰区原始和去均值后的平均偏置比，横轴刻度相互独立。"
            "L0–L7 输出投影模长反映干扰区对末位问题残差流的逐层注入幅度，阴影标出 L4–L6。"
        ),
    },
    {
        "key": "fig3_key_geometry_across_layers",
        "section": "3. 全层 Key 分布几何",
        "title": "全层 RoPE 前 Key 分布几何（干扰区与证据区）",
        "caption": (
            "浅色带标出 L1–L6 和 L22–L29。表中范围为同一方法各设置的窗口均值范围，"
            "横线表示缺失。原生基线没有与 text 的余弦对照。"
        ),
    },
    {
        "key": "fig4_counterfactual_closure",
        "section": "4. 同题反事实对照",
        "title": "同题反事实对照（D=all full → D=all text）",
        "caption": (
            "固定同题证据区，仅将干扰区替换为等长纯文本。实心点为 full，空心点为 text，"
            "Δ = text − full。各列使用独立刻度，仅展示配对设置。"
        ),
    },
)
_ZERO = {"color": "#79899d", "lw": 0.9, "ls": "--", "zorder": 1}
_METHODS = {"full_context": "原生", "lclm": "LCLM", "sdcc": "SDCC", "icae": "ICAE"}


@contextmanager
def _figure(data, cohort, setting_keys, dpi, size, title):
    group = data["cohorts"].get(cohort, {})
    settings = {
        s["key"]: s for s in data["settings"]
        if s["key"] in group.get("overview", {})
        and (setting_keys is None or s["key"] in setting_keys)
    }
    counts = {group["samples"][key] for key in settings}
    note = COHORTS[cohort]
    if counts:
        note += f"    /    每个设置 {_span(counts, 'd')} 题"

    # 两个专题共用锁，避免多会话并发修改全局字体与渲染配置。
    with _RENDER_LOCK, mpl.rc_context({**_STYLE, "svg.hashsalt": "upstream_mechanisms"}):
        fig = Figure(figsize=size, dpi=dpi, facecolor="white")
        FigureCanvasAgg(fig)
        y = 1 - 0.30 / size[1]
        fig.text(0.046, y, title, size=15, weight="semibold", va="center")
        fig.text(0.975, y, note, va="center", ha="right", color=_MUTED)
        if settings:
            legend_y = 1 - min(0.12, 0.72 / size[1])
            fig.legend(
                handles=[
                    Line2D([], [], lw=2, marker="o", ms=4, color=s["color"], label=s["short_label"])
                    for s in settings.values()
                ],
                loc="center", bbox_to_anchor=(0.51, legend_y), ncols=len(settings),
                handlelength=1.6, handletextpad=0.6, columnspacing=2,
            )
        yield fig, group, settings


def _span(values, fmt):
    valid = [v for v in values if v is not None]
    if not valid:
        return "—"
    low, high = format(min(valid), fmt), format(max(valid), fmt)
    return low if low == high else f"{low}–{high}"


def _panel(ax, title, subtitle, pad=21):
    ax.set_title(title, size=12, pad=pad)
    ax.annotate(subtitle, (0, 1), xycoords="axes fraction", xytext=(0, pad - 4),
                textcoords="offset points", va="top", color=_MUTED, size=9)


def _no_data(ax, label):
    ax.set_axis_off()
    ax.text(0.5, 0.5, label, ha="center", va="center", transform=ax.transAxes, color=_MUTED)


def _shallow_axes(fig):
    gs_left = fig.add_gridspec(1, 2, left=0.078, right=0.585, top=0.76, bottom=0.12, wspace=0.10)
    gs_right = fig.add_gridspec(1, 1, left=0.655, right=0.975, top=0.76, bottom=0.12)
    return fig.add_subplot(gs_left[0]), fig.add_subplot(gs_left[1]), fig.add_subplot(gs_right[0])


def _horizontal_axis(ax, settings, show_labels):
    ax.grid(False)
    ax.grid(True, axis="x")
    ax.spines["bottom"].set_visible(True)
    ax.set_yticks(range(len(settings)), [s["short_label"] for s in settings.values()], size=9)
    ax.tick_params(labelleft=show_labels, axis="y")
    ax.set_ylim(len(settings) - 0.5, -0.5)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))


def _format_ratio(v):
    return f"{v:.2f}×" if v < 10 else f"{v:.1f}×"


def _empty_column(ax):
    ax.set_xticks([])
    ax.text(0.5, 0.5, "—", transform=ax.transAxes, ha="center", va="center", color=_MUTED)


def _hbar(ax, group, settings, metric, formatter, show_labels):
    _horizontal_axis(ax, settings, show_labels)
    values = [group["overview"][k][metric] for k in settings]
    max_v = max((v for v in values if v is not None), default=None)
    if max_v is None:
        _empty_column(ax)
        return
    ax.set_xlim(0, max_v * 1.22 if max_v > 0 else 1)
    for i, (s, v) in enumerate(zip(settings.values(), values, strict=True)):
        if v is None:
            continue
        ax.barh(i, v, height=0.56, color=s["color"])
        ax.annotate(formatter(v), (v, i), xytext=(5, 0), textcoords="offset points",
                    va="center", size=9)


def _vocab_angle(ax, group, settings):
    values = {k: group["overview"][k]["l0_di_vocab_angle"] for k in settings}
    valid = [v for v in values.values() if v is not None]
    if not valid:
        _no_data(ax, "缺少 L0 词表子空间夹角")
        return
    lo, hi = min(valid), max(valid)
    span = hi - lo
    if span < 1e-6:
        left, right = max(0, lo - 2.0), hi + 2.0
    else:
        left = max(0, lo - max(1.8, 0.28 * span))
        right = hi + max(2.4, 0.38 * span)
    _horizontal_axis(ax, settings, False)
    ax.set_xlim(left, right)
    ax.xaxis.set_major_formatter("{x:g}°")
    compressed = {v for k, v in values.items() if settings[k]["method"] != "full_context"
                  and v is not None}
    note = "非零起点" if left > 0 else "横轴从 0° 起"
    if len(compressed) >= 2:
        ax.axvspan(min(compressed), max(compressed), color="#edf0f4", zorder=0)
        note += "，阴影为压缩方法范围"
    _panel(ax, "(b)  L0 相对词表子空间夹角", f"di_vocab_angle  ·  {note}")
    for i, (key, v) in enumerate(values.items()):
        if v is None:
            continue
        ax.scatter(v, i, color=settings[key]["color"], s=58, edgecolors="white", zorder=3)
        ax.annotate(f"{v:.1f}°", (v, i), xytext=(7, 0), textcoords="offset points",
                    va="center", size=9)


def _layer_axis(ax):
    last = max(max(line.get_xdata()) for line in ax.lines)
    ax.set_xticks(range(last + 1), [f"L{i}" for i in range(last + 1)])
    ax.set_xlim((-0.35, 0.35) if last == 0 else (-0.15, last + 0.15))


def _direction(ax, group, settings):
    notes = []
    for method, label in _METHODS.items():
        values = [group["overview"][k]["l06_di_cos_to_l0"] for k, s in settings.items()
                  if s["method"] == method]
        if values:
            notes.append(f"{label} {_span(values, '.3f')}")
    _panel(ax, "(c)  L0–L6 干扰区相对 L0 的残差方向余弦 di_cos_to_l0",
           "均值    " + "    ".join(notes))
    for key, s in settings.items():
        series = [r for r in group["layers_full"][key] if r["layer"] <= 6]
        ys = [r["di_cos_to_l0"] for r in series]
        if not any(v is not None for v in ys):
            continue
        ax.plot([r["layer"] for r in series], ys, marker="o", ms=4, color=s["color"], lw=1.6)
    if not ax.lines:
        _no_data(ax, "缺少干扰区相对 L0 的方向余弦")
        return
    _layer_axis(ax)
    ax.set_ylim(min(0.0, ax.dataLim.ymin - 0.05), 1.05)


def render_entry_geometry(data, cohort="answerable", setting_keys=None, dpi=180) -> tuple[bytes, str]:
    with _figure(data, cohort, setting_keys, dpi, (15.2, 5.0), FIGURE_SPECS[0]["title"]) as result:
        fig, group, settings = result
        norm, angle, direction = _shallow_axes(fig)
        _panel(norm, "(a)  L0 干扰区输入模长比", "di_norm_ratio  ·  虚线为词表均值 1×")
        _hbar(norm, group, settings, "l0_di_norm_ratio", _format_ratio, True)
        norm.axvline(1, **_ZERO)
        _vocab_angle(angle, group, settings)
        _direction(direction, group, settings)
        return _encode(fig)


def _scores(ax, group, settings):
    _panel(ax, "(a)  L0 干扰区有效打分与仅偏置有效打分对比",
           "深色为有效打分 di_eff，浅色为仅偏置有效打分 di_beff，虚线为 0")
    ax.axhline(0, **_ZERO)
    width = min(len(settings) * 0.06, 0.34)
    for i, (key, s) in enumerate(settings.items()):
        row = group["overview"][key]
        eff, beff = row["l0_di_eff"], row["l0_di_beff"]
        if i:
            ax.axvline(i - 0.5, lw=0.65, color="#ccd5df", ls="--")
        for v, bias_only in ((eff, False), (beff, True)):
            if v is None:
                continue
            x = i + width * (0.53 if bias_only else -0.53)
            ax.bar(x, v, width, color=s["color"], alpha=0.33 if bias_only else 1)
            if v == 0:
                ax.hlines(0, x - width / 2, x + width / 2, lw=2, color=s["color"])
            if not bias_only or (eff is not None and eff * beff < 0):
                ax.annotate(f"{v:+.2f}", (x, v), ha="center", va="bottom" if v >= 0 else "top",
                            size=8 if bias_only else 8.5, alpha=0.75 if bias_only else 1,
                            textcoords="offset points", xytext=(0, 4 if v >= 0 else -4))
    if not ax.patches:
        _no_data(ax, "缺少 L0 干扰区打分")
        return
    ax.set_xticks(range(len(settings)), [s["short_label"] for s in settings.values()], size=8.5)
    ax.set_xlim(-0.5, len(settings) - 0.5)
    ax.margins(y=0.18)
    ax.spines["bottom"].set_visible(False)


def _attribution(ax, group, settings):
    _panel(ax, "(b)  L0 干扰区微观归因象限",
           "气泡面积表示 di_c10（干扰区内打分最高的 10 个位置所占的注意力比例）")
    points = {}
    for key, s in settings.items():
        row = group["overview"][key]
        x, y, c = row["l0_di_top10_bias_lift"], row["l0_di_top10_res_lift"], row["l0_di_c10"]
        if None in (x, y, c):
            continue
        ax.scatter(x, y, s=1250 * c, color=s["color"], edgecolors="white", lw=1, zorder=3)
        points.setdefault(s["method"], []).append((x, y, key))
    if not points:
        _no_data(ax, "缺少干扰区 Top-10 归因")
        return
    ax.axvline(0, **_ZERO)
    ax.axhline(0, **_ZERO)
    ax.margins(x=0.10, y=0.16)
    ax.set_xlabel("干扰区 Top-10 偏置增量 di_top10_bias_lift", labelpad=4)
    ax.set_ylabel("干扰区 Top-10 残差增量 di_top10_res_lift", labelpad=4)
    left, right = ax.get_xlim()
    bottom, top = ax.get_ylim()
    for method, name in (("lclm", "LCLM 稳态区"), ("sdcc", "SDCC 静态偏置带"),
                         ("icae", "ICAE 周期热点区")):
        if method not in points:
            continue
        xs, ys, keys = zip(*points[method], strict=True)
        x, y = fmean(xs), max(ys)
        concentration = _span([group["overview"][k]["l0_di_c10"] for k in keys], ".3f")
        if method == "icae":
            peak = group.get("phase_l0", {}).get(keys[0], {}).get("l0_max_lift")
            label = name if peak is not None else "ICAE"
            offset = 19 if x < (left + right) / 2 else -19
            ax.annotate(f"{label}    di_c10 {concentration}", (x, y), xytext=(offset, 0),
                        textcoords="offset points", ha="left" if offset > 0 else "right",
                        va="center", size=9.5,
                        bbox={"fc": "white", "ec": "none", "pad": 1.5})
            continue
        # 调整筛选范围时，给靠近边界的气泡保留标注空间。
        tx = min(0.865, max(0.135, (x - left) / (right - left)))
        ty = (y - bottom) / (top - bottom)
        ax.annotate(f"{name}\ndi_c10 {concentration}", (x, y),
                    xytext=(tx, ty + 0.30 if ty < 0.55 else ty - 0.30),
                    textcoords="axes fraction", ha="center", va="center", size=9,
                    linespacing=1.5, bbox={"fc": "white", "ec": "none", "pad": 1.5},
                    arrowprops={"arrowstyle": "-", "color": _MUTED, "lw": 0.8, "shrinkB": 9})


def _mass_and_gap(ax, group, settings):
    columns = (
        ("l0_di_mass", "注意力占比 di_mass", (0.145, 0.0, 0.385, 0.87)),
        ("l0_di_jensen_gap", "Jensen 差距 di_jensen_gap", (0.57, 0.0, 0.415, 0.87)),
    )
    if not any(group["overview"][k][metric] is not None for k in settings for metric, *_ in columns):
        _no_data(ax, "缺少 L0 干扰区占比与 Jensen 差距")
        return
    ax.set_axis_off()
    _panel(ax, "(c)  L0 干扰区注意力占比与 Jensen 差距",
           "两列横轴各自从 0 起算，按同一设置顺序对照", pad=34)
    for metric, title, bounds in columns:
        col = ax.inset_axes(bounds)
        col.set_title(title, loc="center", size=10, pad=5)
        _hbar(col, group, settings, metric, "{:.2f}".format, metric == "l0_di_mass")


def _phase(ax, group, settings):
    phases = {k: p for k, p in group.get("phase_l0", {}).items()
              if k in settings and p["l0_max_lift"] is not None}
    if not phases:
        _no_data(ax, "所选设置无固定周期相位记录")
        return
    periods = sorted({p["phase_period"] for p in phases.values()})
    period = 128 if 128 in periods else periods[0]
    shown = {k: p for k, p in phases.items() if p["phase_period"] == period}
    peak_key = max(shown, key=lambda k: shown[k]["l0_max_lift"])
    peak = shown[peak_key]["l0_max_lift"]
    subtitle = f"P={period}    L0 di_phase_lift 峰值 {peak:.2f}×（{settings[peak_key]['short_label']}）"
    other = []
    for k, p in phases.items():
        label = settings[k]["short_label"]
        if k not in shown:
            other.append(f"{label} P={p['phase_period']} ({p['l0_max_lift']:.2f}×)")
            continue
        if k != peak_key:
            subtitle += f"    {label} {p['l0_max_lift']:.2f}×"
        values = [v if v is not None else float("nan") for v in p["di_phase_lift"]]
        ax.plot(range(period), values, lw=1.6, color=settings[k]["color"],
                marker="o" if period == 1 else None)
    if other:
        subtitle += "\n未叠加    " + "    ".join(other)
    _panel(ax, "(d)  L0 干扰区周期槽位相位比", subtitle, pad=34)
    ax.axhline(1, **_ZERO)
    if period == 1:
        ax.set_xlim(-0.5, 0.5)
        ax.set_xticks([0])
    else:
        ax.set_xlim(0, period - 1)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
    ax.set_ylim(0, peak * 1.15)
    ax.set_xlabel("相位槽位")
    ax.set_ylabel("相对曝光倍率")
    if peak >= 2:
        idx = shown[peak_key]["di_phase_lift"].index(peak)
        dx = 8 if idx < period / 2 else -8
        ax.annotate(f"槽位 {idx}: {peak:.2f}×", (idx, peak), xytext=(dx, 3),
                    textcoords="offset points", ha="left" if dx > 0 else "right",
                    color=settings[peak_key]["color"], size=9.5, weight="semibold")


def render_shallow_k_scoring(
    data, cohort="answerable", setting_keys=None, dpi=180,
) -> tuple[bytes, str]:
    with _figure(data, cohort, setting_keys, dpi, (15.2, 8.9), FIGURE_SPECS[1]["title"]) as result:
        fig, group, settings = result
        axes = fig.subplots(2, 2)
        fig.subplots_adjust(left=0.048, right=0.975, top=0.815, bottom=0.075,
                            hspace=0.48, wspace=0.17)
        for ax, draw in zip(axes.flat, (_scores, _attribution, _mass_and_gap, _phase), strict=True):
            draw(ax, group, settings)
        return _encode(fig)


def _injection(ax, group, settings):
    _panel(ax, "(c)  L0–L7 干扰区输出投影模长 di_o_norm",
           "末位注意力输出经 W_O 投影后的干扰区分量，阴影为 L4–L6")
    for key, s in settings.items():
        series = [r for r in group["layers_full"][key] if r["layer"] <= 7]
        if not any(r["di_o_norm"] is not None for r in series):
            continue
        icae = s["method"] == "icae"
        ax.plot([r["layer"] for r in series], [r["di_o_norm"] for r in series],
                marker="o", ms=4, color=s["color"], lw=2.5 if icae else 1.6,
                zorder=3 if icae else 2)
        if icae:
            for r in series:
                layer, value = r["layer"], r["di_o_norm"]
                if 4 <= layer <= 6 and value is not None:
                    ax.annotate(f"{value:.2f}", (layer, value), xytext=(-6, 7),
                                textcoords="offset points", ha="right", size=9, color=s["color"])
    if not ax.lines:
        _no_data(ax, "缺少干扰区输出投影模长")
        return
    _layer_axis(ax)
    ax.axvspan(3.5, 6.5, color="#f1f5fa", zorder=0)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.09)


def render_shallow_vo_injection(
    data, cohort="answerable", setting_keys=None, dpi=180,
) -> tuple[bytes, str]:
    with _figure(data, cohort, setting_keys, dpi, (15.2, 5.0), FIGURE_SPECS[2]["title"]) as result:
        fig, group, settings = result
        raw, debias, injection = _shallow_axes(fig)
        _panel(raw, "(a)  干扰区 V 偏置比（原始）", "L0–L6 均值  ·  di_v_raw")
        _panel(debias, "(b)  干扰区 V 偏置比（去均值）", "L0–L6 均值  ·  di_v_debias")
        _hbar(raw, group, settings, "l06_di_v_raw", "{:.3f}".format, True)
        _hbar(debias, group, settings, "l06_di_v_debias", "{:.3f}".format, False)
        _injection(injection, group, settings)
        return _encode(fig)


def _geometry_summary(ax, group, settings, columns, fmt):
    """每种方法一行，给出所选设置各自窗口均值的范围。"""
    ax.add_patch(Rectangle(
        (0, -0.238), 1, 0.10, transform=ax.transAxes, fc="#f1f5fa", ec="none", clip_on=False,
    ))
    method_x, metric_xs = 0.03, (0.41, 0.79)
    for x, title in zip((method_x, *metric_xs), ("方法", *columns), strict=True):
        ax.text(x, -0.21, title, transform=ax.transAxes, size=8.5, weight="semibold",
                ha="left" if x == method_x else "center")
    y = -0.30
    for method, label in _METHODS.items():
        keys = [k for k, s in settings.items() if s["method"] == method]
        if not keys:
            continue
        ax.text(method_x, y, label, transform=ax.transAxes, size=9.5)
        for x, metric in zip(metric_xs, columns.values(), strict=True):
            values = [group["overview"][k][metric] for k in keys]
            ax.text(x, y, _span(values, fmt), transform=ax.transAxes, ha="center", size=9.5)
        y -= 0.084


def _geometry_lines(ax, group, settings, metrics, last):
    for metric in metrics:
        dashed = metric == "di_k_p_global"
        for key, s in settings.items():
            rows = group["layers_full"][key]
            ys = [r[metric] for r in rows]
            if not any(y is not None for y in ys):
                continue
            alpha = 0.78 if s["method"] == "sdcc" else 0.32
            ax.plot([r["layer"] for r in rows], ys, color=s["color"],
                    ls="--" if dashed else "-", lw=1.15 if dashed else 1.5,
                    alpha=alpha if dashed else 0.95, marker="o" if last < 8 else None, ms=3)
    if not ax.lines:
        _no_data(ax, "缺少逐层记录")
        return
    ax.set_xlim(-0.5, last + 0.5)
    ticks = list(range(0, last, max(1, round(last / 7))))
    ax.set_xticks([*ticks, last])
    ax.xaxis.set_major_formatter("L{x:.0f}")
    for layers, color in ((SHALLOW_LAYERS[1:], "#e7f4f1"), (RETRIEVAL_LAYERS, "#eaf1fb")):
        if last >= layers[0]:
            ax.axvspan(layers[0] - 0.5, layers[-1] + 0.5, color=color, zorder=0)


def render_key_geometry_across_layers(
    data, cohort="answerable", setting_keys=None, dpi=180,
) -> tuple[bytes, str]:
    with _figure(data, cohort, setting_keys, dpi, (15.2, 6.4), FIGURE_SPECS[3]["title"]) as result:
        fig, group, settings = result
        axes = fig.subplots(1, 3)
        fig.subplots_adjust(left=0.046, right=0.975, top=0.75, bottom=0.31, wspace=0.17)
        last = max((r["layer"] for k in settings for r in group["layers_full"][k]), default=0)
        for ax, region, name in (
            (axes[0], "di", "(a)  干扰区"),
            (axes[1], "ev", "(b)  证据区"),
        ):
            _panel(ax, f"{name} RoPE 前 Key 有效秩 {region}_k_erank",
                   "浅绿为 L1–L6，浅蓝为 L22–L29")
            _geometry_lines(ax, group, settings, [f"{region}_k_erank"], last)
            _geometry_summary(ax, group, settings, {
                "L1–L6": f"l16_{region}_k_erank",
                "L22–L29": f"l2229_{region}_k_erank",
            }, ".1f")
        top = max(ax.get_ylim()[1] for ax in axes[:2])
        for ax in axes[:2]:
            ax.set_ylim(0, top)
        ax = axes[2]
        _panel(ax, "(c)  干扰区 RoPE 前 Key 均值余弦与能量比",
               "实线为干扰区 di_k_cos，虚线为干扰区 di_k_p_global")
        _geometry_lines(ax, group, settings, ["di_k_cos", "di_k_p_global"], last)
        _geometry_summary(ax, group, settings, {
            "L22–L29 di_k_cos": "l2229_di_k_cos",
            "L22–L29 di_k_p_global": "l2229_di_k_p_global",
        }, ".3f")
        return _encode(fig)


def _pair_column(ax, pairs, settings, metric, letter):
    _horizontal_axis(ax, settings, letter == "a")
    ax.set_title(f"({letter})  {metric['group_role']} · {metric['short_title']}", size=11, pad=22)
    values = []
    for i, (key, s) in enumerate(settings.items()):
        pair = pairs[key][metric["key"]]
        full, text = pair["full"], pair["text"]
        if full is None or text is None:
            continue
        values.extend((full, text))
        color = s["color"]
        ax.plot([full, text], [i, i], color=color, lw=1.8)
        ax.scatter([full, text], [i, i], s=[55, 32], edgecolors=color,
                   facecolors=[color, "white"], lw=1.5, zorder=3)
        ax.text(0.99, i, f"{text - full:+{metric['format']}}", transform=ax.get_yaxis_transform(),
                ha="right", va="center", size=9)
    if not values:
        _empty_column(ax)
        return
    ax.text(0.99, 1.02, "Δ", transform=ax.transAxes, ha="right", color=_MUTED, weight="semibold")
    lo, hi = min(values), max(values)
    span = max(hi - lo, 0.05)
    left = lo - 0.14 * span
    ax.set_xlim(left, hi + 0.44 * span)
    # Δ 栏不绘制刻度与网格，避免穿过差值数字。
    ax.set_xticks([t for t in ax.get_xticks() if left <= t <= hi + 0.12 * span])
    reference = {"l0_di_eff": 0, "l7_q_norm_ratio": 1}.get(metric["key"])
    if reference is not None and lo <= reference <= hi:
        ax.axvline(reference, **_ZERO)


def render_counterfactual_closure(
    data, cohort="answerable", setting_keys=None, dpi=180,
) -> tuple[bytes, str]:
    pairs = data["cohorts"].get(cohort, {}).get("counterfactual", {})
    paired = [k for k, pair in pairs.items()
              if pair["has_text"] and (setting_keys is None or k in setting_keys)]
    with _figure(data, cohort, paired, dpi, (15.2, 5.0), FIGURE_SPECS[4]["title"]) as result:
        fig, _, settings = result
        if not settings:
            _no_data(fig.add_subplot(), "没有同题 text 对照")
            return _encode(fig)
        gs_up = fig.add_gridspec(1, 2, left=0.078, right=0.505, top=0.74, bottom=0.13, wspace=0.14)
        gs_dn = fig.add_gridspec(1, 2, left=0.545, right=0.975, top=0.74, bottom=0.13, wspace=0.14)
        slots = (gs_up[0], gs_up[1], gs_dn[0], gs_dn[1])
        for slot, metric, letter in zip(slots, COUNTERFACTUAL_SPECS, "abcd", strict=True):
            _pair_column(fig.add_subplot(slot), pairs, settings, metric, letter)
        return _encode(fig)


def render_figure_bundle(data, cohort="answerable", setting_keys=None, dpi=180) -> list[dict]:
    bundle = []
    renderers = (
        render_entry_geometry, render_shallow_k_scoring, render_shallow_vo_injection,
        render_key_geometry_across_layers, render_counterfactual_closure,
    )
    for spec, render in zip(FIGURE_SPECS, renderers, strict=True):
        png, svg = render(data, cohort, setting_keys, dpi)
        width, height = unpack(">II", png[16:24])
        bundle.append({
            **spec, "png_bytes": png, "svg_text": svg, "width_px": width, "height_px": height,
        })
    return bundle


def write_figure_bundle(bundle, output_dir) -> list[Path]:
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


def save_figures(data, output_dir, cohort="answerable", setting_keys=None, dpi=300) -> list[Path]:
    return write_figure_bundle(render_figure_bundle(data, cohort, setting_keys, dpi), output_dir)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-path", type=Path, default=DEFAULT_DASHBOARD_DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--cohort", choices=COHORTS, default="answerable")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args(argv)
    started = perf_counter()
    data = json.loads(args.input_path.read_text(encoding="utf-8"))
    paths = save_figures(data, args.output_dir, args.cohort, dpi=args.dpi)
    for path in paths:
        print(path)
    print(f"导出 {len(paths)} 个文件，耗时 {perf_counter() - started:.2f}s")


if __name__ == "__main__":
    main()
