"""浏览 exp10 的已完成运行与逐题重放对照。"""

import json

import streamlit as st

from benchmarks.data import LOCOMO_CATEGORIES
from latent_working_memory.dashboard_charts import (
    dashboard_section,
    interactive_line_chart_spec,
    render_vega_chart,
)
from latent_working_memory.v3_3.exploration.exp10_slot_retrieval.analyze import (
    GUARDS,
    LME,
    LOCOMO,
    ROOT,
    TRANSFER,
    read_run,
    recall,
)

LABELS = {
    "fine": "逐 token",
    "pooled": "同倍率",
    "mean": "均值",
    "white": "白化",
    "bm25": "原文 BM25",
    "dense": "原文 Dense",
    "random": "随机",
    "full": "全部",
    "mismatch": "问题错配",
    "oracle": "标注优先",
    "omit": "排除标注块",
}
COLORS = {
    "fine": "#1468A2",
    "pooled": "#65A9DA",
    "mean": "#7563A6",
    "white": "#008670",
    "bm25": "#C5600E",
    "dense": "#D99547",
    "random": "#858D99",
}


BUDGET = {
    "fine1": "逐 token · 1",
    "fine4": "逐 token · 4",
    "fine16": "逐 token · 16",
    "expanded16": "前 4 + 12 背景",
    "near16": "前 4 + 12 邻块",
    "pooled16": "同倍率 · 16",
    "white4": "白化 · 4",
    "white16": "白化 · 16",
    "fine_null4": "逐 token 校正 · 4",
    "white_null4": "白化校正 · 4",
    "white_null16": "白化校正 · 16",
    "bm25_16": "原文 BM25 · 16",
    "random16": "随机 · 16",
    "oracle16": "标注优先 · 16",
}
ALIGNED = {
    "GG": "整篇选块 · 整篇槽",
    "GL": "整篇选块 · 局部槽",
    "LG": "局部选块 · 整篇槽",
    "LL": "局部选块 · 局部槽",
    "full_L": "局部槽全部读入",
}
WRITERS = {"G": "整篇", "N": "原生 1,024", "L": "局部 256"}
CAUSAL = {x + y: f"{a} 选块 · {b} 读出" for x, a in WRITERS.items() for y, b in WRITERS.items()}
UNITS = {
    "decoder_single": "解码器词向量均值 · 单槽",
    "decoder_group": "解码器词向量均值 · 整块",
    "writer_single": "写端 · 单槽",
    "writer_round": "写端 · 每个问题 token 轮流选槽",
    "writer_group": "写端 · 整块",
    "writer_reverse": "写端 · 整块倒序",
    "writer_shuffle": "写端 · 块内打乱",
}
TEXT = {
    "bm25_1x128": "BM25 · 1 × 128",
    "bm25_4x32": "BM25 · 4 × 32",
    "bm25_4x128": "BM25 · 4 × 128",
    "bm25_4x256": "BM25 · 4 × 256",
    "dense_4x256": "Dense · 4 × 256",
    "fine_4x256": "逐 token · 4 × 256",
}


def show_ranking(summary):
    scores = summary["retrieval"]
    colors = {LABELS[key]: color for key, color in COLORS.items()}
    points = [
        {"序列": LABELS[key], "块数": k, "平均召回": scores[key][f"recall{k}"]}
        for key in COLORS
        for k in (1, 2, 4, 8)
    ]
    spec = interactive_line_chart_spec(
        x={"field": "块数", "type": "ordinal", "title": None, "sort": [1, 2, 4, 8]},
        y={
            "field": "平均召回",
            "type": "quantitative",
            "title": None,
            "axis": {"format": ".0%"},
            "scale": {"zero": True},
        },
        colors=colors,
        tooltip=[{"field": "序列"}, {"field": "块数"}, {"field": "平均召回", "format": ".2%"}],
    )
    spec["description"] = "不同检索块数下，每题证据中心召回率的平均值。"
    with dashboard_section(
        "证据中心召回率与检索块数",
        caption=f"仅统计有标注的 {summary['labeled']:,} 题。每条证据按字符中点落在哪一块计分，先在题内平均。单击图例可显隐。",
    ):
        left, right = st.columns([3, 2])
        with left:
            render_vega_chart(points, spec)
        with right:
            st.dataframe(
                [
                    {
                        "排序": LABELS[key],
                        "R@4": f"{scores[key]['recall4']:.1%}",
                        "至少一条": f"{scores[key]['hit4']:.1%}",
                        "全部命中": f"{scores[key]['all4']:.1%}",
                    }
                    for key in COLORS
                ],
                hide_index=True,
                width="stretch",
            )


def show_paired(name):
    tests = ROOT / "report/paired.json"
    if tests.exists():
        items = [t for t in json.loads(tests.read_text()) if t["run"] == name]
        if items:
            label = "LoCoMo F1" if name in LOCOMO else "R@4"
            with dashboard_section(
                f"主比较 · 逐 token 相对对照的 {label} 变化",
                caption="差值与区间单位均为百分点。LoCoMo 按对话配对，LongMemEval 按题配对。每个数据集的六项比较一起做 Holm 校正。",
            ):
                st.dataframe(
                    [
                        {
                            "对照": LABELS[t["control"]],
                            "差值": f"{100 * t['delta']:+.2f}",
                            "95% 区间": " ～ ".join(f"{100 * x:+.2f}" for x in t["ci95"]),
                            "校正后 p": f"{t['holm']:.4g}",
                            "改善题数": t["wins"],
                            "退化题数": t["losses"],
                        }
                        for t in items
                    ],
                    hide_index=True,
                    width="stretch",
                )


def show_samples(rows, plan, metric, metric_label):
    keys = [k for k in LABELS if k in plan["decode"]]
    guard = plan["split"] == "guards"

    def category(r):
        key = r["category"]
        return LOCOMO_CATEGORIES[int(key)] if plan["split"] == "locomo" else key

    with dashboard_section("逐题对照"):
        selectors = st.columns(3)
        cat = selectors[0].selectbox("题型", ["全部", *sorted({category(r) for r in rows})])
        control = selectors[1].selectbox(
            "与逐 token 比较",
            [k for k in keys if k != "fine"],
            format_func=LABELS.get,
            index=[k for k in keys if k != "fine"].index("full"),
        )
        choices = ["全部", "更高", "更低", "相同"]
        direction = selectors[2].selectbox("模板拒答" if guard else metric_label, choices)
        filtered = []
        for r in rows:
            if cat != "全部" and category(r) != cat:
                continue
            y = r["generation"]
            delta = y["fine"][metric] - y[control][metric]
            if direction == "全部" or direction == (
                "更高" if delta > 0 else "更低" if delta < 0 else "相同"
            ):
                filtered.append(r)
        if not filtered:
            st.info("当前条件没有匹配的题目。")
            return
        index = st.selectbox(
            f"题目 · {len(filtered):,} 题",
            range(len(filtered)),
            format_func=lambda i: f"{filtered[i]['id']} · {filtered[i]['query']}",
        )
        row = filtered[index]
        st.write(row["query"])
        if not guard:
            st.write("参考答案", row["reference"])
        evidence = "、".join(map(str, row["centers"])) or "无标注"
        st.caption(
            f"{category(row)} · 全文共 {row['n_blocks']} 块 · 证据中心块编号（从 0 起） {evidence}"
        )
        for col, key in zip(st.columns(2), ("fine", control), strict=True):
            y = row["generation"][key]
            with col.container(border=True):
                st.markdown(f"**{LABELS[key]}** · {metric_label} {y[metric]:.1%}")
                st.text(y["prediction"] or "（空回答）")
                blocks = y["blocks"]
                selected = "完整前缀" if blocks is None else "、".join(map(str, blocks))
                st.caption(f"{y['slots']:,} 槽 · {selected}")
        with st.expander("其余条件与检索顺序"):
            st.dataframe(
                [
                    {
                        "条件": LABELS[key],
                        metric_label: f"{row['generation'][key][metric]:.1%}",
                        "回答": row["generation"][key]["prediction"],
                        "排序前四": str(row["rank"][key][:4]) if key in row["rank"] else "—",
                        "R@4": f"{recall(row, key):.1%}"
                        if row["centers"] and key in row["rank"]
                        else "—",
                    }
                    for key in keys
                    if key not in {"fine", control}
                ],
                hide_index=True,
                width="stretch",
            )

        name = plan["run"]
        show_replays(
            ROOT / "budget" / name, row["id"], BUDGET, "读入块数与证据覆盖", metric, metric_label
        )
        if name in LOCOMO:
            show_replays(
                ROOT / "aligned" / name,
                row["id"],
                ALIGNED if name == LOCOMO[0] else CAUSAL,
                "对齐写入后交叉读出",
                metric,
                metric_label,
            )
            show_replays(
                ROOT / "read_unit" / name,
                row["id"],
                UNITS,
                "固定 128 槽的选取与重排",
                metric,
                metric_label,
            )
        if name == LOCOMO[1]:
            show_replays(ROOT / "text/locomo", row["id"], TEXT, "原文读出", metric, metric_label)


def show_replays(directory, qid, labels, title, metric, metric_label):
    if not (directory / "summary.json").exists():
        return
    with (directory / "details.jsonl").open() as stream:
        outputs = next(r["generation"] for r in map(json.loads, stream) if r["id"] == qid)
    with st.expander(title):
        if labels is UNITS:
            st.caption("区间编号为实际送入解码器的槽编号，按读入顺序列出。")
        if labels is TEXT:
            st.caption("Qwen3-4B-Instruct-2507 读取原文，块编号以 32 个原文 token 为单位。")
        st.dataframe(
            [
                {
                    "条件": label,
                    metric_label: f"{y[metric]:.1%}",
                    "回答": y["prediction"],
                    "原文 token" if labels is TEXT else "读入槽": y["slots"],
                    "区间编号": "全部" if y["blocks"] is None else "、".join(map(str, y["blocks"])),
                }
                for key, label in labels.items()
                if (y := outputs[key])
            ],
            hide_index=True,
            width="stretch",
            height="content",
        )


def show_writing(name):
    if name == LOCOMO[0]:
        path = ROOT / "report/write_window.png"
        if path.exists():
            with dashboard_section("对齐后的写入窗口与交叉读出"):
                st.image(str(path), width="stretch")
    if name == LOCOMO[1]:
        path = ROOT / "aligned" / name / "summary.json"
        if path.exists():
            aligned = json.loads(path.read_text())
            with dashboard_section(
                "LCLM 因果写入窗口与交叉读出",
                caption="同一行读入完全相同的区间。每列给出不同写入窗口下的回答 F1，只有 1,024 是原生设置。",
            ):
                st.dataframe(
                    [
                        {
                            "选块": WRITERS[k],
                            "中心 R@4": f"{aligned['retrieval'][rank]['recall4']:.2%}",
                            **{
                                f"读 {label}": f"{aligned['generation'][k + v]['f1']:.2%}"
                                for v, label in WRITERS.items()
                            },
                        }
                        for k, rank in (("G", "G"), ("N", "w4"), ("L", "w1"))
                    ],
                    width="stretch",
                    hide_index=True,
                )
        path = ROOT / "text/locomo/summary.json"
        if path.exists():
            report = json.loads(path.read_text())
            with dashboard_section(
                "原文读出参照",
                caption="4 × 256 复用本次 LCLM 的选块结果。原文由 Qwen3-4B-Instruct-2507 读取，解码权重不同。",
            ):
                st.dataframe(
                    [
                        {
                            "条件": label,
                            "平均原文 token": f"{report[k]['tokens']:.1f}",
                            "LoCoMo F1": f"{report[k]['text_f1']:.2%}",
                            "相对逐 token 读 4 块软槽，百分点": f"{100 * report[k]['text_minus_lclm_fine']['delta']:+.2f}",
                        }
                        for k, label in TEXT.items()
                    ],
                    hide_index=True,
                    width="stretch",
                )

    path = ROOT / "read_unit" / name / "summary.json"
    if path.is_file():
        units = json.loads(path.read_text())["conditions"]
        with dashboard_section(
            "固定 128 槽的选取与重排",
            caption="SDCC 采用局部对齐写入，LCLM 保持原生。只用完整候选块。标注按 8-token 池的名义范围定位。相邻指相邻两槽在原文中也正好前后相接。",
        ):
            st.dataframe(
                [
                    {
                        "条件": title,
                        "LoCoMo F1": f"{units[k]['f1']:.2%}",
                        "中点池召回": f"{units[k]['recall']:.2%}",
                        "完整覆盖": f"{units[k]['contained']:.2%}",
                        "相邻比例": f"{units[k]['adjacent']:.2%}",
                    }
                    for k, title in UNITS.items()
                ],
                width="stretch",
                hide_index=True,
            )


def show_budgets(name, metric, label):
    summary_file = ROOT / "budget" / name / "summary.json"
    if not summary_file.is_file():
        return
    summary = json.loads(summary_file.read_text())
    path = ROOT / "report/budget_paired.json"
    judged = (
        json.loads(path.read_text())["runs"][name]["rates"]
        if name in LME and path.is_file()
        else {}
    )
    with dashboard_section(
        "改变读入块数",
        caption="固定前 4 块时，补背景会避开所有直接标注，补邻块按距离扩张。"
        "标注优先和补背景均使用证据标注。完整覆盖要求读入每条证据相交的所有块。",
    ):
        st.dataframe(
            [
                {
                    "条件": text,
                    "平均槽数": f"{y['slots']:,.1f}",
                    "中心召回": f"{y['recall']:.2%}",
                    "完整覆盖": f"{y['all_contained']:.2%}",
                    label: f"{y[metric]:.2%}",
                    **({"本地语义复核": f"{judged[k]:.2%}"} if judged else {}),
                    "模板拒答率": f"{y['refusal']:.2%}",
                }
                for k, text in BUDGET.items()
                if (y := summary["conditions"][k])
            ],
            hide_index=True,
            width="stretch",
            height="content",
        )
        st.caption(
            f"重复生成前 4 块时，{summary['same_selection']:,}/{summary['n']:,} 题选块相同，"
            f"其中 {summary['same_prediction_given_selection']:,} 题的回答逐字相同。"
        )


def show_support(name):
    report = json.loads((ROOT / "eval" / name / "summary.json").read_text())
    with dashboard_section(
        "MuSiQue-Ans · 支撑段落选择",
        caption="完整 dev 集，每题固定选 4 段。各列为支撑集合 F1，按题平均。"
        "线性探针仅用 SQuAD 训练集段落拟合，静态嵌入对照直接访问原文。",
    ):
        st.dataframe(
            [
                {
                    "方法": title,
                    **{
                        f"{'全部' if hop == 'all' else hop + ' 跳'} · {group['n']:,} 题": f"{group['methods'][key]['support_f1']:.2%}"
                        for hop, group in report.items()
                    },
                    "全部支撑段落命中率": f"{report['all']['methods'][key]['all']:.2%}",
                }
                for key, title in (
                    ("mean", "均值"),
                    ("pooled", "同倍率"),
                    ("fine", "逐 token"),
                    ("white", "白化"),
                    ("fine_tail", "强匹配"),
                    ("white_tail", "白化强匹配"),
                    ("fine_null", "逐 token 校正"),
                    ("white_null", "白化校正"),
                    ("ridge", "线性探针"),
                    ("shuffled", "打乱配对"),
                    ("static", "原文静态嵌入"),
                    ("bm25", "原文 BM25"),
                    ("dense", "原文 Dense"),
                    ("random", "随机"),
                )
            ],
            hide_index=True,
            width="stretch",
            height="content",
        )


def show_qasper(name):
    _, summary, rows = read_run(name)
    labels = {"G": "整篇", "L": "局部", "B": "原文 BM25"}
    with dashboard_section(
        "论文问答 · 固定选块后交换读入表示",
        caption=f"QASPER test 含 {summary['papers']:,} 篇论文、{summary['n']:,} 题。回答按官方最高参考 F1 计分。中心 R@4 只统计可定位正文段落的 {summary['labeled']:,} 题。",
    ):
        st.dataframe(
            [
                {
                    "选块": label,
                    "段落中心 R@4": f"{summary['recall4'][k]:.2%}",
                    "整篇槽 F1": f"{summary['f1'][k + 'G']:.2%}",
                    "局部槽 F1": f"{summary['f1'][k + 'L']:.2%}",
                }
                for k, label in labels.items()
            ],
            hide_index=True,
            width="stretch",
        )
        st.caption(
            f"选块从整篇改为局部时，读局部槽与读整篇槽的收益差为 {100 * summary['interaction']:+.2f} 个 F1 点。"
        )
    with dashboard_section("逐题读出"):
        index = st.selectbox(
            "问题", range(len(rows)), format_func=lambda i: f"{rows[i]['doc']} · {rows[i]['query']}"
        )
        r = rows[index]
        st.text(r["query"])
        st.text("参考答案  " + "  /  ".join(dict.fromkeys(x["answer"] for x in r["references"])))
        evidence = "、".join(map(str, r["centers"])) or "无匹配"
        st.caption(
            f"全文 {r['n_blocks']} 块 · 匹配的证据中心块编号 {evidence} · 未定位 {r['unmatched']} 段"
        )
        st.dataframe(
            [
                {
                    "选块": labels[k[0]],
                    "读入": labels[k[1]],
                    "F1": f"{v['f1']:.2%}",
                    "回答": v["prediction"],
                    "槽数": v["slots"],
                    "选中块": "、".join(map(str, v["blocks"])),
                }
                for k, v in r["generation"].items()
            ],
            hide_index=True,
            width="stretch",
            height="content",
        )


def show_comparison():
    with dashboard_section(
        "选块依据与读入表示的交叉实验",
        caption="LoCoMo 为 10 段对话，QASPER 为 416 篇论文。LCLM 的整篇与单块写入均改动了原生窗口。",
    ):
        st.image(str(ROOT / "report/replication.png"), width="stretch")
    path = ROOT / "report/coverage_shift.json"
    if path.is_file():
        shifts = json.loads(path.read_text())
        with dashboard_section(
            "局部选块命中了更多证据时，读出是否改善",
            caption="事后按命中标注中心数的增减分组。固定 G 或 L 的块号，只把读入表示从 G 换到 L。差值单位为 F1 点。",
        ):
            group = st.selectbox("局部选块相对整篇选块的命中数", ["增加", "不变", "减少"])
            key = {"增加": "more", "不变": "same", "减少": "fewer"}[group]
            table = []
            for task, title in (("locomo", "LoCoMo"), ("qasper", "QASPER")):
                for method, result in shifts.items():
                    r = result[task][key]
                    lo, hi = r["ci95"]
                    table.append(
                        {
                            "任务": title,
                            "写端": method.upper(),
                            "题数": r["n"],
                            "固定 G": f"{100 * r['read_at_G']:+.2f}",
                            "固定 L": f"{100 * r['read_at_L']:+.2f}",
                            "交互": f"{100 * r['interaction']:+.2f}",
                            "95% 区间": f"[{100 * lo:+.2f}, {100 * hi:+.2f}]",
                        }
                    )
            st.dataframe(table, hide_index=True, width="stretch")
    path = ROOT / "report/position_effects.png"
    if path.is_file():
        with dashboard_section(
            "同一证据在写入序列中的位置",
            caption="仅使用 LongMemEval S 共同池中未参加试跑的 96 题。表格给出证据中点块的实际名次，1 为最优。只测检索。",
        ):
            st.image(str(path), width="stretch")
            table = {}
            for method in ("sdcc", "lclm"):
                data = ROOT / "position" / f"target-{method}" / "details.jsonl"
                for line in data.read_text().splitlines():
                    r = json.loads(line)
                    record = table.setdefault(r["id"], {"题号": r["id"]})
                    for writer in WRITERS:
                        if writer in r["early"]:
                            for side, pos in (("early", "前"), ("late", "后")):
                                record[f"{method.upper()} {writer} · {pos}"] = r[side][writer][
                                    "fine"
                                ]["rank"]
            st.caption(
                "G 为整篇，N 为原生 1,024 个 token，L 为局部 256 个 token。可按列排序或搜索题号。"
            )
            st.dataframe(list(table.values()), hide_index=True, width="stretch")


def main():
    st.set_page_config(page_title="软槽证据寻址", layout="wide")
    st.title("生成式软槽中的证据寻址与重放")
    musique = ("musique-sdcc8", "musique-lclm8")
    qasper = ("qasper-sdcc8", "qasper-lclm8")
    complete = [
        name
        for name in (
            *LME,
            *LOCOMO,
            *TRANSFER,
            *GUARDS,
            "pilot-sdcc8",
            "pilot-lclm8",
            *musique,
            *qasper,
        )
        if (ROOT / "eval" / name / "summary.json").exists()
    ]
    if not complete:
        st.info("没有已完成的运行。")
        return
    if (ROOT / "report/replication.png").is_file():
        complete.insert(0, "跨实验比较")
    name = st.selectbox("运行与比较", complete)
    if name == "跨实验比较":
        show_comparison()
        return
    if name in qasper:
        show_qasper(name)
        return
    if name in musique:
        show_support(name)
        return
    plan, summary, rows = read_run(name)
    review_file = ROOT / "review/summary.json"
    rates = {}
    if name in LME + GUARDS and review_file.is_file():
        rates = json.loads(review_file.read_text())["runs"][name]["rates"]
    if plan["split"] == "locomo":
        metric, label = "f1", "LoCoMo F1"
    elif plan["split"] == "guards":
        metric, label = "template_refusal", "模板拒答率"
    else:
        metric, label = "token_f1", "词级 F1"
    if plan["split"] == "common":
        st.warning("这是确定实验设置时使用的 24 题探索样本。")
    if plan["split"] != "locomo":
        st.caption(
            "LongMemEval 生成只作诊断，未使用官方裁判。模板拒答仅匹配规范化后的 No information available。"
        )
    if rates:
        st.caption(
            "本地语义复核使用 Qwen3-4B-Instruct-2507。匿名复核由 Codex 隐藏来源后评判完整和逐 token 两组。"
            "不可答题统计正确识别信息不足的比例。"
        )
    if summary["labeled"]:
        show_ranking(summary)
    if name == "pilot-sdcc8":
        return
    show_paired(name)
    with dashboard_section(
        f"同一解码器的回答 · {summary['n']:,} 题",
        caption="原文 BM25 与 Dense 仅用原文选块。各条件均读取软槽，按原顺序拼接。标注优先与排除标注块仅用于诊断。",
    ):
        st.dataframe(
            [
                {
                    "条件": label_key,
                    label: f"{y[metric]:.2%}",
                    **(
                        {
                            "匿名复核": f"{rates['blind_' + key]:.2%}"
                            if key in ("full", "fine")
                            else "—",
                            "本地语义复核": f"{rates[key]:.2%}",
                        }
                        if rates
                        else {}
                    ),
                    "平均槽数": f"{y['slots']:,.1f}",
                    "平均生成 token": f"{y['generated_tokens']:.1f}",
                    **(
                        {"模板拒答率": f"{y['template_refusal']:.2%}"}
                        if metric != "template_refusal"
                        else {}
                    ),
                    "耗尽预算且复读": f"{y['budget_repetition']:.2%}",
                }
                for key, label_key in LABELS.items()
                if (y := summary["generation"].get(key))
            ],
            hide_index=True,
            width="stretch",
        )
    show_writing(name)
    show_budgets(name, metric, label)
    show_samples(rows, plan, metric, label)


if __name__ == "__main__":
    main()
