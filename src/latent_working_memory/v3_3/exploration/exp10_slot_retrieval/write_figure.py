"""对齐写入的定位曲线和两种表示交叉读出的交互图。"""

import json

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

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


def replication(qa):
    """从各自预定的检验族中取出共用的三个量。"""
    rows = []
    for method, name in zip(("sdcc", "lclm"), LOCOMO, strict=True):
        result = json.loads((ROOT / "aligned" / name / "summary.json").read_text())
        lookup = {t["contrast"]: t for t in result["tests"]}
        keys = (
            ("recall_w1-G", "LL-GG", "interaction")
            if method == "sdcc"
            else ("recall_L-G", "LL-GG", "interaction_L-G")
        )
        rows.append([lookup[k] for k in keys])
    for method in ("sdcc", "lclm"):
        lookup = {t["contrast"]: t for t in qa["tests"] if t["method"] == method}
        rows.append([lookup[k] for k in ("recall_L-G", "LL-GG", "interaction")])

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 5.2))
    fig.subplots_adjust(left=0.20, right=0.913, wspace=0.58, top=0.705, bottom=0.26)
    titles = ("证据中心 R@4", "回答 F1", "选块与读出的交互")
    captions = ("L 选块 − G 选块", "LL − GG", "(LL − GL) − (LG − GG)")
    levels = (3.45, 2.55, 1.15, 0.25)
    for ax, tests, title, caption in zip(
        axes, zip(*rows, strict=True), titles, captions, strict=True
    ):
        ax.text(0, 1.2, title, transform=ax.transAxes, fontsize=13, color=INK, fontweight="bold")
        ax.text(0, 1.064, caption, transform=ax.transAxes, fontsize=10.5, color=MUTED)
        ax.set_yticks([])
        ax.set_ylim(-0.28, 3.98)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="x", length=0, pad=8, colors=MUTED, labelsize=10)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.grid(axis="x", color="#DFE7EE", linewidth=0.8)
        ax.axvline(0, color="#8492A4", linewidth=1.3)
        ax.axhline(1.85, color="#D3DFE9", linewidth=0.8, linestyle=(0, (3, 4)))
        for i, (t, y) in enumerate(zip(tests, levels, strict=True)):
            color, symbol = (TEAL, "o") if i % 2 == 0 else (NAVY, "s")
            point = 100 * t["delta"]
            lo, hi = (100 * v for v in t["ci95"])
            ax.plot([lo, hi], [y, y], color=color, linewidth=2.5, solid_capstyle="round")
            ax.scatter(
                point,
                y,
                marker=symbol,
                s=66,
                facecolor=color if t["holm"] < 0.05 else "white",
                edgecolor=color,
                linewidth=1.6,
                zorder=3,
            )
            ax.text(
                1.295,
                y,
                f"{point:+.2f}",
                ha="right",
                va="center",
                transform=ax.get_yaxis_transform(),
                fontsize=11.4,
                fontweight="bold",
                color=color,
            )
        ax.margins(x=0.11)
    left = axes[0].get_yaxis_transform()
    for i, y in enumerate(levels):
        axes[0].text(
            -0.14,
            y,
            "SDCC" if i % 2 == 0 else "LCLM",
            transform=left,
            va="center",
            ha="right",
            fontsize=11.7,
            fontweight="bold",
            color=TEAL if i % 2 == 0 else NAVY,
        )
    for y, label, size in ((3, "LoCoMo", "10 段对话"), (0.7, "QASPER", "416 篇论文")):
        axes[0].text(
            -0.84,
            y + 0.12,
            label,
            transform=left,
            va="center",
            fontsize=12.2,
            fontweight="bold",
            color=INK,
        )
        axes[0].text(-0.84, y - 0.30, size, transform=left, va="center", fontsize=10.5, color=MUTED)
    fig.text(
        0.035, 0.935, "局部写入相对整篇写入的变化", fontsize=16.5, color=INK, fontweight="bold"
    )
    fig.text(
        0.963,
        0.935,
        "8× 压缩   /   4 块读出   /   差值单位为百分点",
        ha="right",
        fontsize=10.5,
        color=MUTED,
    )
    fig.text(
        0.035,
        0.102,
        "G 表示整篇写入，L 表示每块单独写入。第一个字母指选块，第二个指实际读入的槽。交互为正，表示读 L 时，切换到 L 选块带来的收益更大。",
        fontsize=10.3,
        color=MUTED,
    )
    fig.text(
        0.035,
        0.047,
        "横线为按对话或论文配对的 95% bootstrap 区间。实心表示在对应检验组内经 Holm 校正后 p < 0.05，空心表示未通过。各列横轴刻度独立。",
        fontsize=10.3,
        color=MUTED,
    )
    fig.savefig(ROOT / "report/replication.png", dpi=185, facecolor="white")
    plt.close(fig)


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
        qa = ROOT / "report/qasper_paired.json"
        if qa.exists() and (ROOT / "aligned" / LOCOMO[1] / "summary.json").exists():
            replication(json.loads(qa.read_text()))


if __name__ == "__main__":
    main()
