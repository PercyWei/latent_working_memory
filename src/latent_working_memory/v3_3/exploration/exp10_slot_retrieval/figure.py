"""把冻结的两组配对比较画成区间图。"""

import json
from math import ceil, floor

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from . import ROOT


CONTROLS = {
    "mean": "均值余弦",
    "pooled": "同倍率查询",
    "bm25": "原文 BM25",
    "full": "完整前缀",
    "random": "随机选块",
    "mismatch": "问题错配",
}


def panel(ax, tests, title, subtitle):
    ink = "#172D3E"
    low = 100 * min(min(t["ci95"][0] for t in tests), 0)
    high = 100 * max(max(t["ci95"][1] for t in tests), 0)
    margin = (high - low) * 0.07
    ax.set_xlim(floor(low - margin), ceil(high + margin))
    ax.set_ylim(-0.7, 7.2)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.grid(axis="x", color="#E1E9EF", linewidth=0.8)
    ax.axvline(0, color="#8097A5", linewidth=1.2)
    for i, t in enumerate(tests):
        y = 6.2 - i - (1.55 if i >= 3 else 0)
        sdcc = "sdcc" in t["run"]
        color = "#007776" if sdcc else "#4B58AA"
        if i % 3 == 0:
            model = "SDCC 8×" if sdcc else "LCLM 8×"
            if t["run"].endswith("block"):
                model += " · 独立写块"
            ax.text(
                -0.385,
                y + 0.63,
                model,
                transform=ax.get_yaxis_transform(),
                va="center",
                color=color,
                fontsize=11,
                fontweight="bold",
            )
        left, right = [x * 100 for x in t["ci95"]]
        point = t["delta"] * 100
        ax.plot([left, right], [y, y], color=color, linewidth=2.5, solid_capstyle="round")
        ax.scatter(
            point,
            y,
            color=color,
            marker="o" if sdcc else "s",
            s=60,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        ax.text(
            -0.035,
            y,
            CONTROLS[t["control"]],
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            color=ink,
            fontsize=10.5,
        )
        flag = " *" if t["holm"] < 0.05 else ""
        ax.text(
            1.03,
            y,
            f"{point:+.1f}{flag}",
            transform=ax.get_yaxis_transform(),
            va="center",
            color=color,
            fontsize=11,
            fontweight="bold",
        )
    ax.text(-0.385, 1.19, title, transform=ax.transAxes, fontsize=15, color=ink, fontweight="bold")
    ax.text(-0.385, 1.085, subtitle, transform=ax.transAxes, fontsize=10.5, color="#50687C")
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="x", colors="#50687C", length=0, pad=7)
    ax.set_yticks([])


def main():
    directory = ROOT / "report"
    results = json.loads((directory / "paired.json").read_text())
    with plt.rc_context({"font.family": ["DejaVu Sans", "PingFang SC"]}):
        fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.9))
        fig.subplots_adjust(left=0.143, right=0.927, wspace=0.76, top=0.775, bottom=0.205)
        panel(
            axes[0],
            [t for t in results if t["metric"] == "recall4"],
            "证据定位   /   LongMemEval S",
            "逐 token 检索减去各对照的 R@4 · 350 题",
        )
        panel(
            axes[1],
            [t for t in results if t["metric"] == "f1"],
            "回答质量   /   LoCoMo",
            "逐 token 检索减去各对照的官方 F1 · 10 段对话共 1,540 题",
        )
        fig.text(
            0.035,
            0.067,
            "差值单位为百分点，正值表示逐 token 检索更优。线段为配对 bootstrap 95% 区间。"
            "  * 表示双侧随机化检验经任务内 Holm 校正后 p < 0.05。",
            fontsize=10,
            color="#425B6E",
        )
        fig.savefig(directory / "paired.png", dpi=190, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
