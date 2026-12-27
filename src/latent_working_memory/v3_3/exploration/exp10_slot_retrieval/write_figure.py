"""对齐写入的定位曲线和两种表示交叉读出的交互图。"""

import json

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from . import ROOT
from .analyze import LOCOMO


INK, MUTED = "#172D3E", "#4E687B"
TEAL, NAVY = "#007776", "#48589B"


def frame(ax, title, subtitle):
    ax.text(-0.105, 1.31, title, transform=ax.transAxes, fontsize=15, color=INK, fontweight="bold")
    ax.text(-0.105, 1.19, subtitle, transform=ax.transAxes, fontsize=10.5, color=MUTED)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color="#DCE5EB", linewidth=0.85)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=8, labelsize=10.5, colors=MUTED)


def plot(ax, series, label, color, marker):
    ax.plot(
        range(len(series)),
        series,
        marker=marker,
        linewidth=2.7,
        label=label,
        color=color,
        markersize=8.8,
        markeredgewidth=1.1,
        markeredgecolor="white",
        clip_on=False,
    )


def main():
    r = json.loads((ROOT / "aligned" / LOCOMO[0] / "summary.json").read_text())
    with plt.rc_context({"font.family": ["DejaVu Sans", "PingFang SC"]}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(12.6, 5.65))
        fig.subplots_adjust(left=0.078, right=0.962, wspace=0.26, top=0.707, bottom=0.225)
        frame(left, "写入窗口   /   证据定位", "每窗可见的候选块数与中心 R@4 · 1,527 题")
        windows = ["w1", "w4", "w16", "w64", "G"]
        left.set(ylim=(0.235, 0.775), xlim=(-0.32, 4.32), yticks=[0.3, 0.4, 0.5, 0.6, 0.7])
        left.set_xticks(range(5), ["1", "4", "16", "64", "整篇"])
        for key, label, color, marker in [
            ("", "逐 token", TEAL, "o"),
            ("_white", "白化", NAVY, "s"),
        ]:
            series = [r["retrieval"][k + key]["recall4"] for k in windows]
            plot(left, series, label, color, marker)
            for i, v in enumerate(series):
                left.annotate(
                    f"{100 * v:.1f}",
                    (i, v),
                    xytext=(0, 10 if key else -18),
                    ha="center",
                    textcoords="offset points",
                    color=color,
                    fontsize=10.5,
                    fontweight="bold",
                )
        frame(right, "交叉读出   /   回答质量", "固定选 4 块，分别替换选块和读入的槽 · 1,540 题")
        right.set(ylim=(0.10, 0.345), xlim=(-0.3, 1.30), yticks=[0.10, 0.15, 0.20, 0.25, 0.30])
        right.set_xticks([0, 1], ["整篇槽选块", "局部槽选块"])
        for key, label, color, marker in [
            ("L", "读局部槽", TEAL, "o"),
            ("G", "读整篇槽", NAVY, "s"),
        ]:
            series = [r["generation"][k + key]["f1"] for k in "GL"]
            plot(right, series, label, color, marker)
            for i, v in enumerate(series):
                right.annotate(
                    f"{100 * v:.2f}",
                    (i, v),
                    xytext=(0, 10 if key == "L" else -19),
                    ha="center",
                    textcoords="offset points",
                    color=color,
                    fontsize=11,
                    fontweight="bold",
                )
        for ax in (left, right):
            ax.legend(
                loc="lower left",
                bbox_to_anchor=(-0.026, 1.01),
                ncol=2,
                frameon=False,
                columnspacing=1.65,
                labelcolor=MUTED,
                fontsize=10.5,
                borderaxespad=0,
            )
        interaction = next(t for t in r["tests"] if t["contrast"] == "interaction")
        lo, hi = interaction["ci95"]
        fig.text(
            0.037,
            0.094,
            "LoCoMo · SDCC 8×。每块约 256 个原文 token，整篇共用一个 EOS。局部槽由每块各自编码，池化边界与整篇相同。",
            fontsize=10,
            color=MUTED,
        )
        fig.text(
            0.037,
            0.045,
            f"右图为官方 F1。两条线的增幅之差为 {interaction['delta'] * 100:+.2f} 个百分点，按 10 段对话配对的 95% 区间为 [{lo * 100:+.2f}, {hi * 100:+.2f}]。",
            fontsize=10,
            color=MUTED,
        )
        fig.savefig(ROOT / "report/write_window.png", dpi=185, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
