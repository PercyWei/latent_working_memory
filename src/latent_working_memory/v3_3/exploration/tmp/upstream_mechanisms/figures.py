"""从本地 dashboard_data.json 渲染浅层触发与全层 Key 几何两张复合图。"""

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
        "key": "fig1_shallow_trigger_and_counterfactual",
        "title": "浅层双路径触发与同题反事实闭环",
        "caption": (
            "对照 L0 干扰区输入模长比与有效打分，再看干扰区 Top-10 偏置增量和残差增量。"
            "反事实仅将干扰区替换为等长文本，保留原有证据区。四项指标各用独立刻度。"
        ),
    },
    {
        "key": "fig2_key_geometry_across_layers",
        "title": "全层 RoPE 前 Key 分布几何（干扰区与证据区）",
        "caption": (
            "浅色带标出 L1–L6 和 L22–L29。表中范围为同一方法各设置的窗口均值范围，"
            "横线表示缺失。原生基线没有与 text 的余弦对照。"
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
        fig.text(0.046, y, title, size=16, weight="semibold", va="center")
        fig.text(0.975, y, note, va="center", ha="right", color=_MUTED)
        if settings:
            fig.legend(
                handles=[
                    Line2D([], [], lw=2, marker="o", ms=4, color=s["color"], label=s["short_label"])
                    for s in settings.values()
                ],
                loc="center", bbox_to_anchor=(0.51, 1 - 0.72 / size[1]), ncols=len(settings),
                handlelength=1.6, handletextpad=0.6, columnspacing=2,
            )
        yield fig, group, settings


def _span(values, fmt):
    valid = [v for v in values if v is not None]
    if not valid:
        return "—"
    low, high = format(min(valid), fmt), format(max(valid), fmt)
    return low if low == high else f"{low}–{high}"


def _panel(ax, title, subtitle):
    ax.set_title(title, size=12, pad=26)
    ax.annotate(subtitle, (0, 1), xycoords="axes fraction", xytext=(0, 7),
                textcoords="offset points", color=_MUTED, size=9.5)


def _no_data(ax, label):
    ax.set_axis_off()
    ax.text(0.5, 0.5, label, ha="center", va="center", transform=ax.transAxes, color=_MUTED)


def _scores(ax, group, settings):
    _panel(ax, "(a)  L0 干扰区有效打分与仅偏置有效打分对比",
           "深色为 di_eff，浅色为 di_beff    /    横轴下排为 L0 干扰区输入模长比 di_norm_ratio")
    ax.axhline(0, **_ZERO)
    labels = []
    width = min(len(settings) * 0.06, 0.34)
    for i, (key, s) in enumerate(settings.items()):
        row = group["overview"][key]
        ratio = row["l0_di_norm_ratio"]
        norm = f"{ratio:.2f}×" if ratio is not None else "—"
        labels.append(f"{s['short_label']}\n{norm}")
        if i:
            ax.axvline(i - 0.5, lw=0.65, color="#ccd5df", ls="--")
        for metric, offset, alpha in (("l0_di_eff", -0.53, 1), ("l0_di_beff", 0.53, 0.33)):
            v = row[metric]
            if v is None:
                continue
            x = i + width * offset
            ax.bar(x, v, width, color=s["color"], alpha=alpha)
            if v == 0:
                ax.hlines(0, x - width / 2, x + width / 2, lw=2, color=s["color"])
        eff = row["l0_di_eff"]
        if eff is not None:
            ax.annotate(f"{eff:+.2f}", (i - width * 0.53, eff), ha="center",
                        va="bottom" if eff >= 0 else "top", size=8.5, textcoords="offset points",
                        xytext=(0, 4 if eff >= 0 else -4))
    if not ax.patches:
        _no_data(ax, "缺少 L0 干扰区打分")
        return
    ax.set_xticks(range(len(labels)), labels, size=8.5, linespacing=1.6)
    ax.set_xlim(-0.5, len(settings) - 0.5)
    ax.margins(y=0.14)
    ax.spines["bottom"].set_visible(False)


def _attribution(ax, group, settings):
    _panel(ax, "(b)  L0 干扰区微观归因象限",
           "气泡面积表示 di_c10（干扰区注意力集中在前 10 个位置的比例）")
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
            phase = "" if peak is None else f"\nL0 di_phase_lift 峰值 {peak:.2f}×"
            label = name if peak is not None else "ICAE"
            offset = 19 if x < (left + right) / 2 else -19
            ax.annotate(f"{label}    di_c10 {concentration}{phase}", (x, y), xytext=(offset, 0),
                        textcoords="offset points", ha="left" if offset > 0 else "right",
                        va="center", size=9.5, linespacing=1.5,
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


def _injection(ax, group, settings):
    notes = []
    for method, label in _METHODS.items():
        values = [group["overview"][k]["l06_di_v_debias"] for k, s in settings.items()
                  if s["method"] == method]
        if values:
            notes.append(f"{label} {_span(values, '.3f')}")
    _panel(ax, "(c)  浅层 L0–L7 干扰区输出投影模长与 V 端偏置",
           "L0–L6 干扰区 V 偏置比 di_v_debias    " + "   /   ".join(notes))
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
    last = max(max(line.get_xdata()) for line in ax.lines)
    if last >= 4:
        ax.axvspan(3.5, 6.5, color="#f1f5fa", zorder=0)
    ax.set_xticks(range(last + 1), [f"L{i}" for i in range(last + 1)])
    ax.set_xlim(-0.15, last + 0.15)
    ax.set_ylabel("干扰区输出投影模长 di_o_norm")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.09)


def _pairs(ax, group, settings):
    _panel(ax, "(d)  同题反事实闭环（D=all full → D=all text）",
           "实心为 full，空心为 text    /    各列独立刻度，仅展示配对设置")
    ax.set_axis_off()
    pairs = group.get("counterfactual", {})
    keys = [k for k in settings if pairs.get(k, {}).get("has_text")]
    if not keys:
        _no_data(ax, "没有同题 text 对照")
        return
    for j, metric in enumerate(COUNTERFACTUAL_SPECS):
        col = ax.inset_axes((0.135 + j * 0.225, 0, 0.19, 0.87))
        col.set_title(metric["short_title"], loc="center", size=9.5, pad=10)
        col.set_yticks(range(len(keys)), [settings[k]["short_label"] for k in keys], size=9)
        col.tick_params(labelleft=j == 0, labelsize=8.5)
        col.set_ylim(len(keys) - 0.5, -0.5)
        for i, key in enumerate(keys):
            pair = pairs[key][metric["key"]]
            full, text = pair["full"], pair["text"]
            if full is None or text is None:
                continue
            color = settings[key]["color"]
            col.plot([full, text], [i, i], color=color, lw=1.8)
            col.scatter([full, text], [i, i], s=[38, 24], edgecolors=color,
                        facecolors=[color, "white"], lw=1.4, zorder=3)
        if col.lines:
            col.margins(x=0.10)
            col.xaxis.set_major_locator(MaxNLocator(nbins=3))
            reference = {"l0_di_eff": 0, "l7_q_norm_ratio": 1}.get(metric["key"])
            left, right = col.get_xlim()
            if reference is not None and left <= reference <= right:
                col.axvline(reference, **_ZERO)
        else:
            col.set_xticks([])
            col.text(0.5, 0.5, "—", color=_MUTED, transform=col.transAxes, ha="center")


def render_shallow_trigger_and_counterfactual(
    data, cohort="answerable", setting_keys=None, dpi=180,
) -> tuple[bytes, str]:
    with _figure(data, cohort, setting_keys, dpi, (15, 8.9), FIGURE_SPECS[0]["title"]) as result:
        fig, group, settings = result
        axes = fig.subplots(2, 2)
        fig.subplots_adjust(left=0.046, right=0.975, top=0.815, bottom=0.066,
                            hspace=0.48, wspace=0.16)
        panels = (_scores, _attribution, _injection, _pairs)
        for ax, draw in zip(axes.flat, panels, strict=True):
            draw(ax, group, settings)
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
    with _figure(data, cohort, setting_keys, dpi, (15, 6.4), FIGURE_SPECS[1]["title"]) as result:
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


def render_figure_bundle(data, cohort="answerable", setting_keys=None, dpi=180) -> list[dict]:
    bundle = []
    renderers = (render_shallow_trigger_and_counterfactual, render_key_geometry_across_layers)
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
