"""KV 选择与读出实验的本地看板。仅展示已提交汇总的运行。"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from latent_working_memory.dashboard_charts import (
    dashboard_section,
    interactive_bar_chart_spec,
    render_vega_chart,
)
from latent_working_memory.kv_trace.statistics import MODELS, completed


ROOT = Path(__file__).resolve().parents[3] / "artifacts" / "kv-trace"
NAMES = dict(zip(MODELS, ("Qwen3 4B", "Qwen2.5 7B", "Llama 3 8B", "Mistral 7B"), strict=True))
STUDIES = {
    "alignment-dev64": "MuSiQue · 完整 dev · 问题选位 · K=64",
    "longbench-hotpotqa256": "LongBench · HotpotQA test · 问题选位 · K=256",
    "longbench-2wikimqa256": "LongBench · 2WikiMQA test · 问题选位 · K=256",
    "alignment-train": "MuSiQue · 训练题探索 · 问题选位 · K=64",
    "access-question256": "MuSiQue · 训练题探索 · 问题选位 · K=256",
    "access-replay256": "MuSiQue · 训练题探索 · 复述选位 · K=256",
}
VIEWS = {
    "full": ("完整缓存", "#526078"),
    "head": ("逐头选位", "#146456"),
    "head_swap": ("同层轮换", "#BA5335"),
    "head_reverse": ("逆层序", "#A34675"),
    "head_shift": ("移一层", "#7959AC"),
    "layer": ("层内共享", "#207BA1"),
    "head_swap_sensitive": ("轮换敏感层", "#A4411E"),
    "head_swap_control": ("轮换对照层", "#E8995B"),
    "head_restore_sensitive": ("恢复敏感层", "#19617B"),
    "head_restore_control": ("恢复对照层", "#73B8C8"),
    "share_js": ("按散度保留三层", "#4B8372"),
    "share_mass": ("按注意力保留三层", "#948052"),
    "share_middle": ("保留中间三层", "#826497"),
}
HYPOTHESES = {
    "H1": ("head", "head_swap"),
    "H2": ("head_swap_control", "head_swap_sensitive"),
    "restore": ("head_restore_sensitive", "head_restore_control"),
}


def read(path):
    return json.loads(path.read_text())


def plot(data, metric, colors, caption):
    spec = interactive_bar_chart_spec(
        x={
            "field": "模型",
            "type": "nominal",
            "sort": list(NAMES.values()),
            "axis": {"title": None, "labelAngle": 0},
        },
        y={"field": metric, "type": "quantitative", "axis": {"title": None}},
        colors=colors,
        tooltip=[{"field": name, "type": "nominal"} for name in ("模型", "序列")]
        + [{"field": metric, "type": "quantitative", "format": ".2f"}],
        legend_max_cols=6,
        description=caption,
    )
    render_vega_chart(data, spec)


def qa_overview(stage, summaries):
    chart_views = {
        "选位与置换": ("full", "head", "head_swap", "head_reverse", "head_shift", "layer"),
        "三层干预和恢复": (
            "head",
            "head_swap_sensitive",
            "head_swap_control",
            "head_swap",
            "head_restore_sensitive",
            "head_restore_control",
        ),
        "共享选位": ("head", "layer", "share_js", "share_mass", "share_middle"),
    }
    with dashboard_section(
        "回答 F1",
        caption="每层每个 KV 头保留 K 个正文位置，指令开头单独保留。轮换只改变选位索引，各层各头均从自己的原缓存读取。数值按 0 至 100 展示。",
    ):
        panel = st.segmented_control(
            "对照",
            list(chart_views),
            default=next(iter(chart_views)),
            selection_mode="single",
            label_visibility="collapsed",
        )
        labels = chart_views[panel or next(iter(chart_views))]
        data = [
            {"模型": NAMES[m], "序列": VIEWS[v][0], "F1": 100 * s["means"][v]["f1"]}
            for m, s in summaries.items()
            for v in labels
        ]
        plot(data, "F1", dict(VIEWS[v] for v in labels), f"{STUDIES[stage]} 的分模型 Answer F1")
    report = ROOT / "compare" / f"{stage}-inference.json"
    if report.is_file():
        inference = read(report)
        with dashboard_section(
            "配对差与 95% 区间",
            caption="MuSiQue 按共享子问题的连通分量抽样，LongBench 按文档抽样。每次抽中同一组的所有题，按总题数加权。Holm 校正分别在两项主比较的模型之间进行。",
        ):
            rows = []
            for key, (left, right) in HYPOTHESES.items():
                for m, stats in inference.items():
                    d = stats[key]
                    rows.append(
                        {
                            "比较": VIEWS[left][0] + " − " + VIEWS[right][0],
                            "模型": NAMES[m],
                            "题数": d["n"],
                            "簇数": stats["clusters"],
                            "ΔF1": round(d["mean"] * 100, 2),
                            "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]",
                            "改善": d["gain"],
                            "受损": d["loss"],
                            "校正 p": f"{d['holm']:.4g}" if "holm" in d else "—",
                        }
                    )
            st.dataframe(rows, hide_index=True, width="stretch")
    with dashboard_section(
        "运行统计",
        caption="注意力保留率为实际问题对正文的概率质量占比。换位占比以逐头选位为基准，分母为所有层和头的正文 KV 槽。独立选位数量与 KV 槽数是两个指标。",
    ):
        rows = []
        for m, s in summaries.items():
            for v in labels:
                d = s["means"][v]
                rows.append(
                    {
                        "模型": NAMES[m],
                        "条件": VIEWS[v][0],
                        "题数": s["pairs"],
                        "F1": 100 * d["f1"],
                        "EM": 100 * d["em"],
                        "正常结束 %": 100 * d["done"],
                        "含模板槽数": d["slots"],
                        "正文位置并集": d.get("unique"),
                        "注意力保留 %": 100 * d["attention"] if v != "full" else 100,
                        "换位 %": 100 * d["changed"] if v != "full" else None,
                    }
                )
        st.dataframe(pd.DataFrame(rows).round(2), hide_index=True, width="stretch")


@st.cache_data(show_spinner=False, max_entries=4)
def qa_rows(path):
    return completed(path)


def drilldown(directory, models):
    with dashboard_section("逐题比较"):
        col1, col2 = st.columns(2)
        model = col1.selectbox("模型", models, format_func=NAMES.get)
        pair = col2.selectbox(
            "比较条件",
            list(HYPOTHESES.values()),
            format_func=lambda x: " / ".join(VIEWS[v][0] for v in x),
        )
        data = qa_rows(directory / model)
        plan = read(directory / model / "plan.json")
        profile = plan["profile"]
        st.caption(
            f"敏感层 {profile['sensitive']}，对照层 {profile['control']}。层号从 0 开始。每个模型使用同一份训练题校准结果。"
        )

        def delta(row):
            return row["results"][pair[0]]["f1"] - row["results"][pair[1]]["f1"]

        direction = st.radio("F1 差", ["全部", "左侧更高", "右侧更高", "相同"], horizontal=True)
        group = [
            r
            for r in data
            if direction == "全部"
            or (direction == "左侧更高" and delta(r) > 0)
            or (direction == "右侧更高" and delta(r) < 0)
            or (direction == "相同" and delta(r) == 0)
        ]
        if not group:
            st.info("所选条件没有对应的题目。")
            return
        picked = st.selectbox(
            f"问题与编号 · {len(group)} 题",
            range(len(group)),
            format_func=lambda i: f"{group[i]['id']} · {group[i]['question']}",
        )
        row = group[picked]
        st.write(row["question"])
        st.caption("参考答案  " + " / ".join(row["references"]))
        for col, view in zip(st.columns(2), pair, strict=True):
            item = row["results"][view]
            with col.container(border=True):
                st.markdown(f"**{VIEWS[view][0]}**")
                st.text(item["prediction"] or "（空输出）")
                stop = "正常结束" if item["done"] else "达到输出上限"
                st.caption(
                    f"F1 {100 * item['f1']:.1f} · {stop} · 注意力保留 {100 * item['attention']:.2f}% · 换位 {100 * item['changed']:.2f}%"
                )
        st.caption("完整缓存输出  " + (row["results"]["full"]["prediction"] or "（空输出）"))


def natural():
    studies = {
        key: [m for m in MODELS if (ROOT / "eval" / key / m / "summary.json").is_file()]
        for key in STUDIES
    }
    active = [key for key, runs in studies.items() if runs]
    if not active:
        st.info("还没有完成的问答评估。")
        return
    stage = st.selectbox("评估设置", active, format_func=STUDIES.get)
    directory = ROOT / "eval" / stage
    models = studies[stage]
    summaries = {m: read(directory / m / "summary.json") for m in models}
    qa_overview(stage, summaries)
    drilldown(directory, models)


def composition():
    available = {
        k: v
        for k, v in (
            ("readout", "原始联合预填"),
            ("anchor", "后表预填时固定前表版本"),
            ("confirm", "句式提示 · 候选对比"),
        )
        if (ROOT / "compare" / f"{k}.json").is_file()
    }
    if not available:
        st.info("尚无完整的四元组分析。")
        return
    col1, col2 = st.columns(2)
    stage = col1.selectbox("读出设置", list(available), format_func=available.get)
    order = col2.radio(
        "原文表序",
        ["ab", "ba"],
        format_func=lambda x: "人物 → 办公室表在前" if x == "ab" else "办公室 → 颜色表在前",
        horizontal=True,
    )
    anchor = st.radio("前表固定版本", ["0", "1"], horizontal=True) if stage == "anchor" else "joint"
    suffix = "sentence" if stage == "confirm" else "label"
    kind = f"{order}_{anchor}_{suffix}"
    stats = read(ROOT / "compare" / f"{stage}.json")
    selected = {m: stats[m][kind] for m in MODELS if m in stats and kind in stats[m]}
    if not selected:
        st.info("此条件还没有完成的分析。")
        return
    contrast = stage == "confirm"
    metric = "chain_prefer" if contrast else "chain"
    sub = "chain_prefer_common" if contrast else "greedy_common"
    title = "四世界候选判断全部正确率" if contrast else "直接组合的首词正确率"
    caption = (
        "在四个世界中正确候选的 logit 均高于交换候选才记为通过。"
        if contrast
        else "对全词表做贪心首词解码，每组四个世界取平均。该指标不要求后续立即终止。"
    )
    with dashboard_section(
        title, caption=caption + " 高组、低组依照独立筛选集上的表现命名，始终使用筛选时的次序。"
    ):
        data = []
        for m, r in selected.items():
            for label, value in [
                ("完整", r["full"][metric]),
                ("高组", r["matched"][metric]["a"]),
                ("低组", r["matched"][metric]["b"]),
            ]:
                data.append({"模型": NAMES[m], "序列": label, "正确率": 100 * value})
        plot(data, "正确率", {"完整": "#526078", "高组": "#146456", "低组": "#BA5335"}, title)
    unit = "四元组" if contrast else "世界"
    with dashboard_section(
        "单跳均正确时的直接组合",
        caption=f"仅保留两种层分配都通过两道单跳题的{unit}。区间对四元组配对重采样，交集大小取决于模型和干预。",
    ):
        items = []
        for m, r in selected.items():
            d = r["matched"]
            if sub not in d:
                continue
            pair = d[sub]
            items.append(
                {
                    "模型": NAMES[m],
                    "总" + unit: r["count"] * (1 if contrast else 4),
                    "交集" + unit: pair["n"],
                    **({} if contrast else {"涉及四元组": pair["quartets"]}),
                    "高组 %": round(100 * pair["a"], 1),
                    "低组 %": round(100 * pair["b"], 1),
                    "相差百分点": round(100 * pair["mean"], 1),
                    "95% 区间": f"[{100 * pair['lo']:.1f}, {100 * pair['hi']:.1f}]",
                }
            )
        st.dataframe(items, width="stretch", hide_index=True)

    with dashboard_section(
        "各层可见的原表",
        caption="从左到右为模型第 0 层到最后一层。A 表包含人物到办公室的映射，B 表包含办公室到颜色的映射。",
    ):
        for m in selected:
            masks = read(ROOT / "compare" / "match" / f"{m}.json")["matched"]
            st.markdown(f"**{NAMES[m]}**")
            st.code(f"高组  {masks['high']}\n低组  {masks['low']}", language=None)


def main():
    st.set_page_config(page_title="KV 选择与读出", layout="wide")
    st.title("KV 选择与读出")
    view = st.radio("实验", ["真实问答", "两表组合"], horizontal=True, label_visibility="collapsed")
    if view == "真实问答":
        natural()
    else:
        composition()


if __name__ == "__main__":
    main()
