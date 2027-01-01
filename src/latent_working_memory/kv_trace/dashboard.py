"""KV 选择与读出实验的本地看板。仅展示已提交汇总的运行。"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from latent_working_memory.dashboard_charts import (
    dashboard_section,
    interactive_bar_chart_spec,
    interactive_line_chart_spec,
    render_vega_chart,
)
from latent_working_memory.kv_trace.statistics import MODELS, completed


ROOT = Path(__file__).resolve().parents[3] / "artifacts" / "kv-trace"
NAMES = dict(zip(MODELS, ("Qwen3 4B", "Qwen2.5 7B", "Llama 3 8B", "Mistral 7B"), strict=True))
NAMES["Qwen3-32B"] = "Qwen3 32B"
STUDIES = {
    "alignment-dev64": "MuSiQue · 完整 dev · 问题选位 · K=64",
    "cycle-dev": "MuSiQue · 完整 dev · 同一组三头反向轮换 · K=64",
    "paragraph-dev": "MuSiQue · 完整 dev · 段内置换 · K=64",
    "longbench-hotpotqa256": "LongBench · HotpotQA test · 问题选位 · K=256",
    "longbench-2wikimqa256": "LongBench · 2WikiMQA test · 问题选位 · K=256",
    "longbench-multifieldqa_en256": "LongBench · MultiFieldQA-en test · 问题选位 · K=256",
    "alignment-train": "MuSiQue · 训练题探索 · 问题选位 · K=64",
    "cycle-train": "MuSiQue · 训练题探索 · 同一组三头反向轮换 · K=64",
    "paragraph-train": "MuSiQue · 训练题探索 · 段内置换 · K=64",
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
    "head_sensitive": ("高扰动方向", "#A4411E"),
    "head_control": ("低扰动方向", "#E8995B"),
    "head_restore_sensitive": ("恢复敏感层", "#19617B"),
    "head_restore_control": ("恢复对照层", "#73B8C8"),
    "share_js": ("按散度保留三层", "#4B8372"),
    "share_mass": ("按注意力保留三层", "#948052"),
    "share_middle": ("保留中间三层", "#826497"),
    "within": ("全部段内交换", "#BA5335"),
    "support": ("仅支撑段", "#A4411E"),
    "rest": ("仅其余段", "#7959AC"),
    "protected": ("保护支撑与答案段", "#207BA1"),
    "matched_support": ("等量换支撑段", "#D3744A"),
    "matched_rest": ("等量换其余段", "#A28FBC"),
}
TOKEN = {
    "stride": "等间隔原文",
    "recent": "近期原文",
    "head_raw": "逐头概率",
    "head_pool": "逐头平滑",
    "shared_pool": "层内共享平滑",
    "depth_stride": "敏感层展开，其余层等间距",
    "depth_pool": "敏感层展开，其余层逐头平滑",
}
HEADS = {
    "global": "全局前 144 头",
    "mirror": "相同层配额的低分头",
    "random": "相同层配额的随机头",
    "local": "按局部输出 RMS 选 144 头",
    "within": "每层前 4 头",
    "opposite": "每层后 4 头",
    "eighth": "全局前 36 头",
    "quarter": "全局前 72 头",
    "three_quarters": "全局前 216 头",
}
SOFT = {
    "soft": "全软记忆",
    "routed": "全部层展开",
    "sensitive": "敏感层展开",
    "control": "互补层展开",
    "gain": "按引入原文的收益",
    "first": "前半层",
    "last": "后半层",
    "middle": "中间层",
    "even": "偶数层",
    "odd": "奇数层",
    "head_js": "按基座轮换散度",
    "head_mass": "按基座注意力损失",
    "quarter": "敏感层前 1/4",
    "three_quarters": "敏感层前 3/4",
    "block_matched": "逐块展开（等期望预算）",
    "block_before": "逐块展开（短前缀）",
    "block_after": "逐块展开（长前缀）",
}
RANKING = {
    "shift_v": "同头内 V 平移",
    "relative": "相对 RMS",
    "flip": "首词翻转",
    "no_attention": "移除注意力",
    "noise_010": "V 加噪 0.10",
    "direct_kl": "直接残差 KL",
    "answer_nll": "自生成答案 NLL",
}
STATIC = {
    "full": "36 层原文",
    "soft": "36 层软记忆",
    "no_doc": "36 层仅系统",
    "quarter": "9 层原文 + 软记忆",
    "quarter_empty": "9 层原文 + 仅系统",
    "quarter_empty_raw_pos": "9 层原文 + 仅系统（原文坐标）",
    "quarter_stride": "9 层原文 + 等间距原文",
    "quarter_recent": "9 层原文 + 最近原文",
    "transfer": "基座选 9 层原文 + 软记忆",
    "half": "18 层原文 + 软记忆",
    "half_empty": "18 层原文 + 仅系统",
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


def qa_overview(stage, summaries, comparisons):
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
    cycle = stage.startswith("cycle-")
    paragraph = stage.startswith("paragraph-")
    if cycle:
        chart_views = {"三头轮换": ("head", "head_control", "head_sensitive")}
    if paragraph:
        chart_views = {
            "段内交换": ("head", "within", "support", "rest", "protected"),
            "相同换位数": ("head", "matched_support", "matched_rest"),
        }
    with dashboard_section(
        "回答 F1",
        caption="每层每个 KV 头保留 K 个正文位置，指令开头单独保留。轮换只改变选位索引，各层各头均从自己的原缓存读取。数值按 0 至 100 展示。",
    ):
        panel = None
        if cycle:
            st.caption(
                "两个方向使用相同的三个头。每层每位置的副本数和改动数相同，高扰动方向保留的原始注意力与平滑分数更多。"
            )
        else:
            if paragraph:
                st.caption(
                    "各头每段的配额相同。保护条件冻结支撑段及含有参考答案或分解答案的段落，仅用于机制诊断。"
                )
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
            caption="MuSiQue 按共享子问题的连通分量抽样，LongBench 按文档抽样。每次抽中同一组的所有题，按总题数加权。Holm 校正按每个主比较分别跨模型进行。",
        ):
            rows = []
            for key, (left, right) in comparisons.items():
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
        if "H1" in comparisons:
            with dashboard_section(
                "延长回复后配对差的保守下界",
                caption="已停止的答案保持不变。对未结束输出分别允许完全改写、保留除末尾几个片段之外的归一化词。片段按空白切分。这里计算假设下的最低分差，未实际延长生成。",
            ):
                table = []
                for key in ("H1", "H2"):
                    left, right = comparisons[key]
                    for m, stats in inference.items():
                        d = stats[key]
                        c = d["cap_bounds"]
                        p = c["prefix_1"]["worst"]
                        table.append(
                            {
                                "比较": VIEWS[left][0] + " − " + VIEWS[right][0],
                                "模型": NAMES[m],
                                "左侧未结束": c["left_hit_limit"],
                                "右侧未结束": c["right_hit_limit"],
                                "实测 ΔF1": 100 * d["mean"],
                                "完全改写": 100 * c["worst"]["mean"],
                                "放开末 3 段": 100 * c["prefix_3"]["worst"]["mean"],
                                "放开末 1 段": 100 * p["mean"],
                                "末 1 段下界的 95% 区间": f"[{100 * p['lo']:.2f}, {100 * p['hi']:.2f}]",
                            }
                        )
                st.dataframe(pd.DataFrame(table).round(2), hide_index=True, width="stretch")
    inclusion = ROOT / "compare" / "mentions.json"
    if inclusion.is_file() and stage in (records := read(inclusion)):
        with st.expander("忽略多余文字后，回答中是否包含完整参考"):
            st.caption(
                "命中要求归一化后连续出现一条非空参考的全部词。多答、互相矛盾的输出也可能命中。"
                "差值按百分点显示。最不利列把左侧未结束的回答判为未命中，右侧判为命中。"
            )
            rows = []
            for m in summaries:
                for key, label in (("all", "逐头 − 同层轮换"), ("triples", "对照 − 敏感")):
                    r = records[stage][m][key]
                    rows.append(
                        {
                            "模型": NAMES[m],
                            "比较": label,
                            "仅左命中": r["gain"],
                            "仅右命中": r["loss"],
                            "命中率差": 100 * r["mean"],
                            "95% 区间": f"[{100 * r['lo']:.2f}, {100 * r['hi']:.2f}]",
                            "都结束的题数": r["both_ended"]["n"],
                            "该组命中率差": 100 * r["both_ended"]["mean"],
                            "最不利": 100 * r["worst"],
                        }
                    )
            st.dataframe(pd.DataFrame(rows).round(2), hide_index=True, width="stretch")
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


def drilldown(directory, models, comparisons):
    with dashboard_section("逐题比较"):
        col1, col2 = st.columns(2)
        model = col1.selectbox("模型", models, format_func=NAMES.get)
        pair = col2.selectbox(
            "比较条件",
            list(comparisons.values()),
            format_func=lambda x: " / ".join(VIEWS[v][0] for v in x),
        )
        data = qa_rows(directory / model)
        plan = read(directory / model / "plan.json")
        if "levels" in plan:
            st.caption(f"候选层 {plan['levels']}。没有满足方向约束的三元组时保留原始选位。")
        elif "profile" in plan:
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
        if "active" in row:
            st.caption(
                f"实际轮换 {row['active']} 层。逐头选位输出  "
                + (row["results"]["head"]["prediction"] or "（空输出）")
            )
        elif "unprotected" in row:
            st.caption(
                f"标注支撑段 {row['support']}。最严格保护下允许交换的段落 {row['unprotected']}。编号从 0 开始。"
            )
        else:
            st.caption("完整缓存输出  " + (row["results"]["full"]["prediction"] or "（空输出）"))
        if len(models) > 1 and st.toggle("并排核对其他模型的同一道题"):
            for other in models:
                if other == model:
                    continue
                result = next(
                    r["results"] for r in qa_rows(directory / other) if r["id"] == row["id"]
                )
                st.markdown(f"**{NAMES[other]}**")
                for col, view in zip(st.columns(2), pair, strict=True):
                    answer = result[view]
                    with col.container(border=True):
                        st.text(answer["prediction"] or "（空输出）")
                        stop = "正常结束" if answer["done"] else "达到输出上限"
                        st.caption(f"{VIEWS[view][0]} · F1 {100 * answer['f1']:.1f} · {stop}")
                if "full" in result:
                    st.caption("完整缓存输出  " + (result["full"]["prediction"] or "（空输出）"))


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
    if stage.startswith("paragraph-"):
        comparisons = {name: ("head", name) for name in ("within", "protected", "support", "rest")}
        comparisons["matched_difference"] = ("matched_rest", "matched_support")
    elif stage.startswith("cycle-"):
        comparisons = {"f1": ("head_control", "head_sensitive")}
    else:
        comparisons = HYPOTHESES
    qa_overview(stage, summaries, comparisons)
    drilldown(directory, models, comparisons)


def composition():
    available = {
        k: v
        for k, v in (
            ("exchange-color", "互换两层 · 24 行颜色"),
            ("exchange-mascot", "互换两层 · 40 行吉祥物"),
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
    target = "吉祥物" if stage == "exchange-mascot" else "颜色"
    order = col2.radio(
        "原文表序",
        ["ab", "ba"],
        format_func=lambda x: "人物 → 办公室表在前" if x == "ab" else f"办公室 → {target}表在前",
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
            joint = d["joint_contribution"]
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
                    **(
                        {}
                        if contrast
                        else {
                            "全体贡献百分点": round(100 * joint["mean"], 1),
                            "贡献 95% 区间": f"[{100 * joint['lo']:.1f}, {100 * joint['hi']:.1f}]",
                        }
                    ),
                }
            )
        st.dataframe(items, width="stretch", hide_index=True)
        if not contrast:
            st.caption(
                "全体贡献以全部世界为分母。分子只统计两组在两个单跳上都正确的世界中，直接答案正确数之差。"
            )

    with dashboard_section(
        "各层可见的原表",
        caption=f"从左到右为模型第 0 层到最后一层。A 表包含人物到办公室的映射，B 表包含办公室到{target}的映射。",
    ):
        for m in selected:
            folder = "exchange" if stage.startswith("exchange-") else "match"
            masks = read(ROOT / "compare" / folder / f"{m}.json")["matched"]
            st.markdown(f"**{NAMES[m]}**")
            st.code(f"高组  {masks['high']}\n低组  {masks['low']}", language=None)


def hybrid_table(r):
    labels = HEADS | {
        "quarter": "前四分之一头",
        "eighth": "前八分之一头",
        "three_quarters": "前四分之三头",
        "local": "基座局部均方差" if "target" in r else "按局部输出 RMS 选一半头",
        "mass": "基座注意力损失",
        "target": "在当前压缩器上校准",
        "target_quarter": "当前压缩器前四分之一头",
        "full": "全部原文",
        "soft": "全软槽",
        "layer": "半数整层展开",
        "layer_quarter": "四分之一整层展开",
        "transfer": "#23 头分配迁移",
        "base_js": "基座轮换选层",
        "head_pool": "按问题逐头裁剪",
        "stride": "其余头读等间距原文",
        "empty": "其余头读系统",
        "global_stride": "其余头读等间距原文",
        "global_empty": "其余头读系统",
        "quarter_stride": "四分之一头 + 等间距原文",
        "quarter_empty": "四分之一头 + 系统",
        "within_opposite": "每层高分减低分",
    }
    rows = []
    for k, label in labels.items():
        if k not in r or k == "global":
            continue
        d = r[k]
        left = (
            "层内高分"
            if k == "within_opposite"
            else "四分之一头"
            if k in ("quarter_stride", "quarter_empty", "layer_quarter", "target_quarter")
            else "半数头"
        )
        rows.append(
            {
                "策略": left,
                "对照": label,
                "策略 F1": 100 * d["a"],
                "对照 F1": 100 * d["b"],
                "ΔF1": 100 * d["mean"],
                "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]",
                "ΔEM": 100 * d["em"]["mean"],
                "校正 p": f"{d['holm']:.4g}" if "holm" in d else "—",
            }
        )
    if "factor" in r:
        for key, label in {
            "mass": "基座注意力损失",
            "local": "基座局部均方差",
            "factor_mass": "按该层配额取高注意力损失",
            "factor_mirror": "按该层配额取低局部误差",
            "factor_within": "每层局部误差最高的四头",
            "factor_layer": "按基座 JS 选半数整层",
            "global": "基座成对交换",
            "target": "在当前压缩器上校准",
            "full": "全部原文",
            "target_quarter": "当前压缩器前四分之一头",
        }.items():
            d = r["factor"][key]
            rows.append(
                {
                    "策略": "分层四分之一头" if key == "target_quarter" else "分层半数头",
                    "对照": label,
                    "策略 F1": 100 * d["a"],
                    "对照 F1": 100 * d["b"],
                    "ΔF1": 100 * d["mean"],
                    "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]",
                    "ΔEM": 100 * d["em"]["mean"],
                    "校正 p": f"{d['holm']:.4g}" if "holm" in d else "—",
                }
            )
    return rows


def soft_memory():
    subjects = {
        "soft-musique_dev": "MuSiQue · 完整 dev",
        "soft-hotpotqa": "LongBench · HotpotQA test",
        "soft-2wikimqa": "LongBench · 2WikiMQA test",
    }
    active = [k for k in subjects if (ROOT / "eval" / k / "summary.json").is_file()]
    if not active:
        st.info("尚无完整的软记忆评估。")
        return
    stage = st.selectbox("评估设置", active, format_func=subjects.get)
    folder = ROOT / "eval" / stage
    plan, summary = read(folder / "plan.json"), read(folder / "summary.json")
    data = summary["means"]
    report = ROOT / "compare" / f"{stage}-inference.json"
    inference = read(report)[plan["model"]] if report.is_file() else {}
    token_stage = stage.replace("soft-", "tokens-")
    token_report = ROOT / "compare" / f"{token_stage}-inference.json"
    controls = {}
    if token_report.is_file():
        controls = read(ROOT / "eval" / token_stage / "summary.json")["means"]
        inference.update(read(token_report)[plan["model"]])
    names = SOFT | (TOKEN if controls else {})
    with dashboard_section(
        "Qwen3 4B · 冻结的 v3.3.1 读者",
        caption="使用 #23 保存的路由，不附加 latent。展开视图读取选中块的原文，其余层使用全软视图。KV 仅计作答前的逻辑前缀，未统计预填、路由、padding、问题和生成。",
    ):
        cols = st.columns(4)
        cols[0].metric("题数", summary["pairs"])
        cols[1].metric("敏感层展开 F1", f"{data['sensitive']['f1'] * 100:.2f}")
        cols[2].metric("前缀 KV 平均 MiB", f"{data['sensitive']['prefix_mib']:.1f}")
        saved = 1 - data["sensitive"]["slots"] / data["routed"]["slots"]
        cols[3].metric("相对全部层展开节省", f"{saved:.1%}")
        st.caption("敏感层编号从 0 开始，按训练集测得的散度降序排列。")
        st.code("  ".join(map(str, plan["raw_layers"]["sensitive"])), language=None)
    with dashboard_section(
        "预算与答案表现",
        caption="差值为敏感层展开减去本行策略。逐块展开按每题的实际槽数对相邻两个路由前缀做随机混合，表中为解析期望。配对区间来自按簇抽样。",
    ):
        rows = []
        for key, label in names.items():
            measure = controls[key] if key in TOKEN else data[key]
            d = inference.get(key)
            rows.append(
                {
                    "展开策略": label,
                    "F1": 100 * measure["f1"],
                    "EM": 100 * measure["em"],
                    "KV 平均 MiB": data["sensitive"]["prefix_mib"]
                    if key in TOKEN
                    else measure["prefix_mib"],
                    "KV 槽数/层/头": measure["slots"],
                    "ΔF1": d["mean"] * 100 if d else None,
                    "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]" if d else "—",
                }
            )
        st.dataframe(pd.DataFrame(rows).round(2), hide_index=True, width="stretch")
        if controls:
            st.caption(
                "原文对照沿用相同路由和批次。每题的 KV 槽数与敏感层展开相同，末尾两项只在其余层用原文子集替代软槽。"
            )
    alt_stage = stage.replace("soft-", "alternatives-")
    alt_report = ROOT / "compare" / f"{alt_stage}-inference.json"
    if alt_report.is_file():
        ranked = read(alt_report)[plan["model"]]
        with dashboard_section(
            "用不同基座信号选层",
            caption="同一批 256 道训练题，各取 18 层展开。差值为跨头轮换 JS 减去所在行。对前三个比较在当前评估集内做 Holm 校正。",
        ):
            table = []
            for key, label in RANKING.items():
                d = ranked[key]
                table.append(
                    {
                        "选层信号": label,
                        "相同层数": d["overlap"],
                        "F1": d["b"] * 100,
                        "ΔF1": d["mean"] * 100,
                        "95% 区间": f"[{d['lo'] * 100:.2f}, {d['hi'] * 100:.2f}]",
                        "ΔEM": d["em"]["mean"] * 100,
                        "校正 p": f"{d['holm']:.4g}" if "holm" in d else "—",
                    }
                )
            st.dataframe(pd.DataFrame(table).round(2), hide_index=True, width="stretch")
    heads_stage = stage.replace("soft-", "heads-")
    head_report = ROOT / "compare" / f"{heads_stage}-inference.json"
    if head_report.is_file():
        peer = read(head_report)[plan["model"]]
        heads = read(ROOT / "eval" / heads_stage / "summary.json")["means"]
        with dashboard_section(
            "同层混合软槽与原文",
            caption="36 层共 288 个 KV 头。全局前 144 头与展开 18 层的逻辑总预算相同。差值均为全局前 144 头减所在行的策略。",
        ):
            table = []
            for key, label in (
                HEADS | {k: SOFT[k] for k in ("routed", "sensitive", "block_matched")} | TOKEN
            ).items():
                value = heads[key] if key in HEADS else controls[key] if key in TOKEN else data[key]
                d = peer.get(key)
                table.append(
                    {
                        "策略": label,
                        "F1": value["f1"] * 100,
                        "KV 槽数/层/头": value["slots"],
                        "KV 平均 MiB": value["prefix_mib"]
                        if key not in TOKEN
                        else data["sensitive"]["prefix_mib"],
                        "ΔF1": d["mean"] * 100 if d else None,
                        "95% 区间": f"[{d['lo'] * 100:.2f}, {d['hi'] * 100:.2f}]" if d else "—",
                    }
                )
            st.dataframe(pd.DataFrame(table).round(2), hide_index=True, width="stretch")
            d = peer["within_opposite"]
            st.caption(
                f"每层前 4 头减每层后 4 头  {d['mean'] * 100:+.2f}  [{d['lo'] * 100:.2f}, {d['hi'] * 100:.2f}]。此比较固定每层每个位置的副本数。"
            )
        names.update({"heads_" + k: v for k, v in HEADS.items()})
    exposure = ROOT / "compare" / "reader-exposure-effects.json"
    if stage == "soft-musique_dev" and exposure.is_file():
        replay = read(exposure)
        cal = replay["rankings"]
        with dashboard_section(
            "校准题与支撑段在监督问答中的重合",
            caption=(
                f"第 1,600 步前的 {replay['draws']:,} 次监督 QA 中出现了 {cal['exposed']} 道校准题。"
                f"已见和未见各取 {cal['balanced']} 题，前 144 头重合 {cal['heads']['balanced']['common']} 个。"
                "下表按评估题的完整支撑段正文是否进入这批训练输入分组。"
            ),
        ):
            table = []
            for key, label in [
                ("none", "未匹配"),
                ("distractors_only", "只用作干扰"),
                ("evidence", "用作证据"),
            ]:
                rec = replay["strata"][key]
                row = {
                    "支撑段": label,
                    "题数": rec["questions"],
                    "144 头 F1": 100 * rec["routed"]["a"],
                }
                for policy, compare_to in (("routed", "全展开"), ("mirror", "同配额低分")):
                    d = rec[policy]
                    row["相对" + compare_to + " ΔF1 [95% 区间]"] = (
                        f"{100 * d['mean']:+.2f} [{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]"
                    )
                table.append(row)
            st.dataframe(pd.DataFrame(table).round(2), hide_index=True, width="stretch")
    gates = ROOT / "compare" / (stage.replace("soft-", "gates-") + "-inference.json")
    if gates.is_file():
        r = read(gates)[plan["model"]]
        with dashboard_section(
            "用门梯度选择原文头",
            caption="均为 144 头展开。前七行相对单头替换 JS，其余按表中顺序相减。已见和未见指校准题是否曾进入读者末阶段的问答训练，两组样本量相等。",
        ):
            table = []
            for key, label in {
                "one": "一个投影平方",
                "four": "四个投影平方平均",
                "absolute": "一个投影绝对值",
                "greedy": "贪心首词",
                "gold": "答案监督",
                "fixed_four": "四投影 · 固定配额",
                "fixed_gold": "答案监督 · 固定配额",
                "four_gold": "四投影 − 监督",
                "js_exposure": "单头 JS · 未见 − 已见",
                "fisher_exposure": "四投影 · 未见 − 已见",
            }.items():
                d = r[key]
                table.append(
                    {
                        "方法": label,
                        "F1": 100 * d["a"],
                        "对照 F1": 100 * d["b"],
                        "ΔF1": 100 * d["mean"],
                        "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]",
                        "校正 p": f"{d['holm']:.4g}" if "holm" in d else "—",
                    }
                )
            st.dataframe(pd.DataFrame(table).round(2), hide_index=True, width="stretch")
    matched = ROOT / "compare" / (stage.replace("soft-", "matched-") + "-inference.json")
    if matched.is_file():
        r = read(matched)[plan["model"]]
        with dashboard_section(
            "相同逐层配额下的选头依据",
            caption="每层原文头数取自 256 题的单头替换。ΔF1 为全局前 144 头减该项，区间按题簇抽样，检验按六项校正。",
        ):
            table = []
            for key, label in {
                "draw_mean": "24 份固定随机名单的平均",
                "local": "读者局部输出 RMS",
                "transfer": "基座成对交换",
                "mass": "基座注意力损失",
                "base_local": "基座局部均方差",
                "few": "读者 16 题单头替换",
            }.items():
                d = r[key]
                table.append(
                    {
                        "排序": label,
                        "F1": 100 * d["b"],
                        "ΔF1": 100 * d["mean"],
                        "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]",
                        "校正 p": f"{d['holm']:.4g}",
                    }
                )
            st.dataframe(pd.DataFrame(table).round(2), hide_index=True, width="stretch")
            d = r["draw_mean"]
            st.caption(
                f"随机名单的 F1 范围 {100 * min(r['draws']):.2f} 至 {100 * max(r['draws']):.2f}，标准差 {100 * r['sd']:.2f}。"
                f"同时重抽名单和题簇时，ΔF1 的 95% 区间为 [{100 * d['joint_lo']:.2f}, {100 * d['joint_hi']:.2f}]。"
            )
    no_route = ROOT / "compare" / (stage.replace("soft-", "unrouted-") + "-inference.json")
    if no_route.is_file():
        result = read(no_route)[plan["model"]]
        with dashboard_section(
            "不使用路由的逐头分配",
            caption=f"高分头读所有块的原文，半数头相对全原文减少 {result['fraction_saved']:.1%} 有效 KV。只有按问题逐头裁剪的基线使用目标问题选位。",
        ):
            st.dataframe(
                pd.DataFrame(hybrid_table(result)).round(2), hide_index=True, width="stretch"
            )
    for scope, name in [("routed", "固定路由"), ("full", "无路由")]:
        transfer = ROOT / "compare" / (stage.replace("soft-", f"pair-{scope}-") + "-inference.json")
        if transfer.is_file():
            result = read(transfer)[plan["model"]]
            with dashboard_section(
                f"从基座迁移头分配 · {name}",
                caption="基座上 128 道训练题。半数头按成对交换的首词分布变化选择，分层方案用整层轮换的 JS 分配层间权重，再按局部输出均方差分给各头。",
            ):
                st.dataframe(
                    pd.DataFrame(hybrid_table(result)).round(2), hide_index=True, width="stretch"
                )
    cost = ROOT / "compare" / (stage.replace("soft-", "packed-") + "-inference.json")
    if cost.is_file():
        result = read(cost)[plan["model"]]
        with dashboard_section(
            "单份作答缓存实测",
            caption=f"{result['batches']} 个抽取批次，共 {result['questions']} 题。每批实际物化一份缓存。解码含读问题和固定 16 个词元，取三次中位数。原生 36 层解码平均 {result['routed_native_ms']:.1f} ms。",
        ):
            measurements = {
                "effective_mib": "有效 KV（MiB）",
                "stored_mib": "含填充 KV（MiB）",
                "ready_mib": "就绪分配增量（MiB）",
                "prepare_peak_mib": "准备峰值增量（MiB）",
                "decode_peak_mib": "解码峰值增量（MiB）",
                "prepare_ms": "原文预填与组装（ms）",
                "decode_ms": "解码（ms）",
            }
            table = []
            for key, label in measurements.items():
                row = {"批均值": label, "36 层": result["sensitive"][key]["b"]}
                for name, head in (("three_quarters", "27 层"), ("sensitive", "18 层")):
                    r = result[name][key]
                    row[head] = r["a"]
                    row[head + " / 36 层"] = (
                        f"{r['ratio']:.2f} [{r['ratio_lo']:.2f}, {r['ratio_hi']:.2f}]"
                    )
                table.append(row)
            st.dataframe(pd.DataFrame(table).round(2), hide_index=True, width="stretch")
            st.caption(
                "方括号为按批次重抽的 95% 区间。分配增量相对加载模型、软记忆和问题后的共同基线，不含初始编码或选块。"
            )
    paged = ROOT / "compare" / (stage.replace("soft-", "paged-") + "-inference.json")
    if paged.is_file():
        result = read(paged)[plan["model"]]
        with dashboard_section(
            "逐头分页缓存实测",
            caption="每层将各个 KV 头放入同一次 FA2 调用。每页 256 个位置，含问题和最多 32 个生成词元的预留空间。差值对照为原始未分页实现的同批次答案。",
        ):
            labels = {
                "routed": "36 层",
                "sensitive": "18 层",
                "global": "144 头",
                "quarter": "72 头",
            }
            table = []
            for key, label in labels.items():
                d = result["global"] if key == "routed" else result[key]
                side = "b" if key == "routed" else "a"
                g = result["agreement"][key]
                table.append(
                    {
                        "配置": label,
                        "有效前缀 MiB": d["effective_mib"][side],
                        "实存页 MiB": d["stored_mib"][side],
                        "准备峰值增量 MiB": d["prepare_peak_mib"][side],
                        "解码峰值增量 MiB": d["decode_peak_mib"][side],
                        "准备 ms": d["prepare_ms"][side],
                        "16 步 ms": d["decode_ms"][side],
                        "答案相同": f"{g['strings']} / {result['questions']}",
                        "ΔF1": 100 * g["f1"]["mean"],
                    }
                )
            st.dataframe(pd.DataFrame(table).round(2), hide_index=True, width="stretch")
    graph = ROOT / "compare" / (stage.replace("soft-", "graph-") + "-inference.json")
    if graph.is_file():
        result = read(graph)[plan["model"]]
        with dashboard_section(
            "直接写页和 CUDA 图重放",
            caption="32 批实测。读题产生首词，随后重放 15 次单词元解码。首次合计含准备、暖机、录图及冷启动解码。固定步数解码中位数取五次重复。",
        ):
            table = []
            for key, label in (("routed", "36 层"), ("global", "144 头"), ("quarter", "72 头")):
                d = result["global"] if key == "routed" else result[key]
                side = "b" if key == "routed" else "a"
                table.append(
                    {
                        "配置": label,
                        "实存页 MiB": d["stored_mib"][side],
                        "准备峰值增量 MiB": d["prepare_peak_mib"][side],
                        "解码峰值增量 MiB": d["decode_peak_mib"][side],
                        "准备 ms": d["prepare_ms"][side],
                        "暖机与录图 ms": d["capture_ms"][side],
                        "首次合计 ms": d["one_use_ms"][side],
                        "首词 ms": d["first_ms"][side],
                        "15 步重放 ms": d["replay_ms"][side],
                        "16 步合计 ms": d["decode_ms"][side],
                    }
                )
            st.dataframe(pd.DataFrame(table).round(2), hide_index=True, width="stretch")
    capacity = ROOT / "compare" / (stage.replace("soft-", "capacity-") + "-inference.json")
    if capacity.is_file():
        with dashboard_section(
            "固定 KV 页预算的解码吞吐",
            caption="按原题序逐题装入，每题从已得到的首词开始固定解码 15 步。吞吐不计预填和主机搬运。单次吞吐另计每批的录图和首次调用。",
        ):
            table = []
            for scenario, row in read(capacity)[plan["model"]].items():
                for key, label in (("routed", "288 头"), ("global", "144 头")):
                    d = row[key]
                    table.append(
                        {
                            "上限": "固定批量" if scenario == "fixed" else scenario,
                            "配置": label,
                            "批数": d["count"],
                            "题/批": d["requests"],
                            "最高页占用 MiB": d["stored_mib"],
                            "峰值增量 MiB": d["peak_mib"],
                            "重放词元/秒": d["throughput"],
                            "单次词元/秒": d["one_use_throughput"],
                            "至停止符相同": f"{d['through_eos']} / {row['questions']}",
                            "固定 16 步相同": f"{d['matched']} / {row['questions']}",
                        }
                    )
            st.dataframe(pd.DataFrame(table).round(2), hide_index=True, width="stretch")
    with dashboard_section("相同路由下的逐题读出"):
        items = qa_rows(folder)
        cols = st.columns([1, 3])
        other = cols[0].selectbox(
            "对照",
            [k for k in names if k not in ("sensitive", "block_matched")],
            index=1,
            format_func=names.get,
        )
        i = cols[1].selectbox(
            "问题与编号",
            range(len(items)),
            format_func=lambda j: f"{items[j]['id']} · {items[j]['question']}",
        )
        item = items[i]
        st.write(item["question"])
        st.caption("参考答案  " + " / ".join(item["references"]))
        st.caption(
            f"共 {item['chunks']} 块，原路由选中的块按激活顺序为 {item['activation_order']}。"
        )
        left = "heads_global" if head_report.is_file() and other != "heads_global" else "sensitive"
        for col, key in zip(st.columns(2), (left, other), strict=True):
            if key.startswith("heads_"):
                r = qa_rows(ROOT / "eval" / heads_stage)[i]["results"][key.removeprefix("heads_")]
            elif key in TOKEN:
                r = qa_rows(ROOT / "eval" / token_stage)[i]["results"][key]
            else:
                r = item["results"][key]
            size = item["results"]["sensitive"]["prefix_mib"] if key in TOKEN else r["prefix_mib"]
            with col.container(border=True):
                st.markdown(f"**{names[key]}**")
                st.text(r["prediction"] or "（空输出）")
                st.caption(f"F1 {100 * r['f1']:.2f} · 前缀 KV {size:.2f} MiB")
    static = stage.replace("soft-", "static-")
    static_report = ROOT / "compare" / f"{static}-inference.json"
    if static_report.is_file():
        with dashboard_section(
            "不使用路由的全文预填",
            caption="每个原文层都读所有原文块。表中以 9 层原文加软记忆减去对应行，18 层移除仅与 18 层加软记忆比较。保留系统时默认仍从原软记忆坐标开始提问。",
        ):
            base = ROOT / "eval" / static
            results = read(base / "summary.json")["means"]
            subs = read(static_report)[plan["model"]]
            sample = qa_rows(base)[i]["results"]
            table = []
            for key, label in STATIC.items():
                q = results[key]
                d = subs.get(key)
                table.append(
                    {
                        "设置": label,
                        "F1": 100 * q["f1"],
                        "EM": 100 * q["em"],
                        "KV 平均 MiB": q["prefix_mib"],
                        "ΔF1": 100 * d["mean"] if d else None,
                        "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]" if d else "—",
                        "校正 p": f"{d['holm']:.4g}" if d and "holm" in d else "—",
                        "当前问题的答案": sample[key]["prediction"],
                    }
                )
            st.dataframe(pd.DataFrame(table).round(2), hide_index=True, width="stretch")
    content = stage.replace("soft-", "content-")
    report = ROOT / "compare" / f"{content}-inference.json"
    if report.is_file():
        with dashboard_section(
            "保持软槽数量和位置，替换文档信息",
            caption="原文层固定。ΔF1 为当前文档的软记忆减去替代条件。末列与上面的样本选择同步。仅换 K 或 V 会打破原来的配对。",
        ):
            scores = read(report)[plan["model"]]
            sample = qa_rows(ROOT / "eval" / content)[i]["results"]
            table = []
            for key, label in {
                "mean": "训练块均值",
                "donor": "其他文档",
                "roll": "同文档块循环移位",
                "mean_key": "只有 K 取均值",
                "mean_value": "只有 V 取均值",
                "half_mean": "训练块均值",
                "half_donor": "其他文档",
            }.items():
                d = scores[key]
                table.append(
                    {
                        "原文层数": 18 if key.startswith("half") else 9,
                        "替代": label,
                        "本题 F1 均值": 100 * d["a"],
                        "替代 F1 均值": 100 * d["b"],
                        "ΔF1": 100 * d["mean"],
                        "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]",
                        "替代 − 仅系统": 100 * d["over_system"]["mean"],
                        "校正 p": f"{d['holm']:.4g}" if "holm" in d else "—",
                        "当前问题的答案": sample[key]["prediction"],
                    }
                )
            st.dataframe(pd.DataFrame(table).round(2), hide_index=True, width="stretch")
            st.caption(
                "相对均值块，按两种加入顺序平均的 F1 贡献为 "
                f"K {100 * scores['key_share']['mean']:+.2f} 分，"
                f"V {100 * scores['value_share']['mean']:+.2f} 分。"
            )


SIGNALS = {
    "js": "轮换首词散度",
    "mass_loss": "注意力损失",
    "score_loss": "平滑分数损失",
    "changed": "替换比例",
    "flip": "首词翻转率",
    "local": "局部输出 RMS",
    "relative": "相对输出误差",
    "last": "末位置 RMS",
    "no_attention": "移除注意力残差",
    "no_mlp": "移除 MLP 残差",
    "shift_v": "打乱 K/V 配对",
    "noise_003": "V 噪声 0.03",
    "noise_010": "V 噪声 0.10",
    "answer_nll": "自生成答案 NLL",
    "first_nll": "自生成首词 NLL",
    "direct_kl": "直接残差近似 KL",
}


def layers():
    base = ROOT / "compare"
    sources = {"transfer": "Qwen3 基座 → #23 软记忆", "sweep": "逐层轮换 → 完整问答"}
    available = [k for k in sources if (base / f"layer-{k}.json").is_file()]
    if not available:
        st.info("尚无完整的层间分析。")
        return
    stage = st.selectbox("评估设置", available, format_func=sources.get)
    result = read(base / f"layer-{stage}.json")
    if stage == "transfer":
        target = "软槽替换散度"
        observed = result["soft_damage"]
        ranks = result["full_rho"]
        stat = result["a_to_b"]["rank"]
        other = result["b_to_a"]["rank"]
    else:
        model = st.selectbox("模型", list(result), format_func=NAMES.get)
        result = result[model]
        outcomes = {"f1": "F1 降幅", "answer_changed": "回答改变率", "first_changed": "首词翻转率"}
        metric = st.radio("读出", list(outcomes), horizontal=True, format_func=outcomes.get)
        target = "留出" + outcomes[metric]
        observed = result["observed"][metric]
        stat = result["rank"][metric]
        ranks = {k: v["rho"] for k, v in stat.items() if k in SIGNALS}
    with dashboard_section(
        "逐层排序",
        caption="层号从 0 开始。每条曲线按本序列的层间排名换算成百分位，数值越高表示该层干预越强。悬停可看原值。",
    ):
        series = {
            target: observed,
            **{SIGNALS[k]: result["signals"][k] for k in ("js", "mass_loss", "flip")},
        }
        colors = dict(zip(series, ("#192F48", "#146456", "#BA5335", "#8E75B1"), strict=True))
        data = [
            {"序列": name, "层": j, "百分位": 100 * rank, "原值": values[j]}
            for name, values in series.items()
            for j, rank in enumerate(pd.Series(values).rank(pct=True))
        ]
        spec = interactive_line_chart_spec(
            x={"field": "层", "type": "quantitative", "axis": {"title": None, "tickMinStep": 1}},
            y={
                "field": "百分位",
                "type": "quantitative",
                "scale": {"domain": [0, 100]},
                "axis": {"title": None},
            },
            colors=colors,
            tooltip=[{"field": k, "type": "nominal"} for k in ("序列", "层")]
            + [
                {"field": "百分位", "format": ".1f", "type": "quantitative"},
                {"field": "原值", "format": ".5f", "type": "quantitative"},
            ],
        )
        spec["description"] = "按层比较各校准信号与" + target + "的百分位"
        render_vega_chart(data, spec)
    with dashboard_section(
        "层间 Spearman 相关",
        caption="按问题簇抽样，完整保留各层。双向迁移时将无重合的两半校准题交换，A 与 B 按子问题簇拆分。",
    ):
        rows = []
        for key, rho in ranks.items():
            d = stat[key]
            row = {"训练题信号": SIGNALS[key], "全部题 ρ": rho}
            if stage == "transfer":
                for name, values in (("A → B", d), ("B → A", other[key])):
                    row[name] = (
                        f"{values['rho']:.3f}  [{values['joint_lo']:.3f}, {values['joint_hi']:.3f}]"
                    )
            else:
                row["校准固定 95% 区间"] = f"[{d['lo']:.3f}, {d['hi']:.3f}]"
                row["两侧重抽 95% 区间"] = f"[{d['joint_lo']:.3f}, {d['joint_hi']:.3f}]"
            rows.append(row)
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")


EXTRA = {
    "papers": "同一篇论文共用 KV · QASPER test",
    "same-paper": "同篇替代问题与头分配 · QASPER test",
    "future": "首问压缩与未知后问 · QASPER test",
    "projection": "旧位置与原投影 · QASPER test",
    "evidence": "后问证据段重叠 · QASPER test",
    "external": "跨篇选位与弃答干预 · QASPER test",
    "joint": "两题同时到达时联合选位 · QASPER test",
    "storage": "相同读取量下的部分共享 · QASPER test",
    "indexed": "双题投影去重与实存 · QASPER test",
    "edits-dev": "同层两位置交换 · MuSiQue dev",
    "margin-dev": "同一对头逐项限制注意力损失 · MuSiQue dev",
    "margin-hotpotqa": "同一对头逐项限制注意力损失 · HotpotQA test",
    "margin-2wikimqa": "同一对头逐项限制注意力损失 · 2WikiMQA test",
    "margin-multifieldqa_en": "同一对头逐项限制注意力损失 · MultiFieldQA-en test",
    "margin-train": "同一对头逐项限制注意力损失 · 训练题探索",
    "first-token-dev": "固定首个生成词元 · MuSiQue dev",
    "edits-train": "同层两位置交换 · 训练题探索",
    "dominated-dev": "每个查询头都损失注意力 · MuSiQue dev",
    "dominated-train": "每个查询头都损失注意力 · 训练题探索",
    "bridge-heads": "逐头原文和软槽 · LatentPress 与 ICAE",
    "bridge-pairs": "从基座交换头迁移 · LatentPress 与 ICAE",
    "orientation-dev": "局部读出与逆置换 · MuSiQue dev",
    "orientation-train": "局部读出与逆置换 · 训练题探索",
    "bridge-dev": "层排序迁移到 LatentPress 和 ICAE · MuSiQue dev",
    "bridge-train": "层排序迁移到 LatentPress 和 ICAE · 训练题探索",
    "likelihood-dev64": "主答案的条件概率与注意力轨迹 · MuSiQue dev",
    "budgets-dev": "问题可见性与预算 · MuSiQue dev",
    "factors-dev": "位置集合、副本数与头分配 · MuSiQue dev",
    "factors-rank": "头内排名与原始分数 · MuSiQue dev",
    "factors-wide": "同一问题配对的 64 与 256 槽 · MuSiQue dev",
    "smoothing-train": "同一问题上的邻域评分 · 训练题探索",
    "smoothing-dev": "同一问题上的邻域评分 · MuSiQue dev",
    "ruler-qa_1": "平滑选位与原始分配 · RULER QA 1 · SQuAD",
    "ruler-qa_2": "平滑选位与原始分配 · RULER QA 2 · HotpotQA",
    "removal-train": "单位置与批量删除 · 训练题探索",
    "removal-dev": "单位置与批量删除 · MuSiQue dev",
    "template-train": "在问题之前用模板重排 · 训练题探索",
    "template-dev": "在问题之前用模板重排 · MuSiQue dev",
    "candidate-dev": "先存候选再读题 · MuSiQue dev",
    "partition-dev": "每层完整覆盖且每位置一份 · MuSiQue dev",
    "partition-train": "每层完整覆盖且每位置一份 · 训练题探索",
    "spare-dev": "独立预存后能重分配的副本 · MuSiQue dev",
    "coverage-dev": "首问选位与旧位置覆盖 · MuSiQue dev",
    "coverage-train": "首问选位与旧位置覆盖 · 训练题探索",
    "scale-dev": "Qwen3 32B 复核 · MuSiQue dev",
    "visibility-dev": "从候选读题到全量分配 · MuSiQue dev",
    "candidate-train": "先存候选再读题 · 训练题探索",
    "spare-train": "独立预存后能重分配的副本 · 训练题探索",
    "scale-train": "Qwen3 32B 复核 · 训练题探索",
    "visibility-train": "从候选读题到全量分配 · 训练题探索",
    "minimax-train": "最小化最大排名亏空 · 训练题探索",
    "minimax-dev": "最小化最大排名亏空 · MuSiQue dev",
    "extended-dev": "128 词元与 32 词元 · MuSiQue dev",
    "extended-hotpotqa": "128 词元与 32 词元 · LongBench HotpotQA test",
    "extended-2wikimqa": "128 词元与 32 词元 · LongBench 2WikiMQA test",
    "factors-hotpotqa": "位置集合、副本数与头分配 · LongBench HotpotQA test",
    "factors-2wikimqa": "位置集合、副本数与头分配 · LongBench 2WikiMQA test",
    "factors-train": "位置集合、副本数与头分配 · 训练题探索",
    "phases-dev": "阅读阶段 · MuSiQue dev",
    "recipient-dev": "固定换入和换出位置 · MuSiQue dev",
    "recipient-hotpotqa": "固定换入和换出位置 · HotpotQA test",
    "recipient-2wikimqa": "固定换入和换出位置 · 2WikiMQA test",
    "phases-train": "阅读阶段 · 训练题探索",
    "recipient-train": "固定换入和换出位置 · 训练题探索",
}


def future_report(results):
    labels = {
        "full": "完整文档",
        "static": "静态复述",
        "free": "自由重选",
        "half": "固定前 128",
        "anchor": "轻量保护",
        "drop10": "可丢 10%",
        "drop0": "保全旧位置",
    }
    with dashboard_section(
        "首问压缩后，能否回答同文的下一问",
        caption="每模型 384 篇论文、1,419 个有向题对。首问只在每头预存的 512 项中选 256 项，后问只访问选好的文档。两次作答互不传递问题或答案。完整文档为独立参照。",
    ):
        colors = {
            "可丢 10% · 首问": "#146456",
            "可丢 10% · 后问": "#72B5A6",
            "保全 · 首问": "#225A98",
            "保全 · 后问": "#7EA9D7",
        }
        contrasts = {
            "first10": "可丢 10% · 首问",
            "later10": "可丢 10% · 后问",
            "first0": "保全 · 首问",
            "later0": "保全 · 后问",
        }
        plot(
            [
                {"模型": NAMES[m], "序列": label, "ΔF1": 100 * r[k]["mean"]}
                for m, r in results.items()
                for k, label in contrasts.items()
            ],
            "ΔF1",
            colors,
            "与自由重选相比的首问和后问 F1 差",
        )
        table = []
        for m, r in results.items():
            for name, label in labels.items():
                first, later = r["first"][name], r["later"][name]
                table.append(
                    {
                        "模型": NAMES[m],
                        "选择": label,
                        "首问 F1": 100 * first["f1"],
                        "后问 F1": 100 * later["f1"],
                        "后问弃答 %": 100 * later["abstain"],
                        "后问自然结束 %": 100 * later["done"],
                        "原位置丢失 %": 100 * r["choices"][name]["loss"]
                        if name != "full"
                        else None,
                        "选位分数保留 %": 100 * r["choices"][name]["retained"]
                        if name != "full"
                        else None,
                    }
                )
        st.dataframe(pd.DataFrame(table).round(2), hide_index=True, width="stretch")
    with dashboard_section(
        "预设差值和答题类型",
        caption="四个主差值的对照为自由重选，最后一项对照为轻量保护。按论文重抽。十项检验联合校正。首问非劣要求四项校正的单侧下界高于 −1 分。",
    ):
        tests = []
        for m, r in results.items():
            for key, label in (contrasts | {"anchor": "保全 − 轻量 · 后问"}).items():
                d = r[key]
                tests.append(
                    {
                        "模型": NAMES[m],
                        "比较": label,
                        "ΔF1": 100 * d["mean"],
                        "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]",
                        "联合 p": f"{d['all_holm']:.4g}",
                        "首问联合下界": 100 * d["family_lower"]
                        if key.startswith("first")
                        else None,
                        "截断最不利": 100 * d["adverse"]["mean"],
                        **{
                            title: (100 * d[g]["mean"] if not key.startswith("first") else None)
                            for g, title in (
                                ("answerable", "后问可答"),
                                ("unanswerable", "后问不可答"),
                                ("mixed", "后问有分歧"),
                            )
                        },
                    }
                )
        st.dataframe(pd.DataFrame(tests).round(2), hide_index=True, width="stretch")
    with dashboard_section(
        "首问收益和后问损伤",
        caption="同一道题在两个角色下对齐。首问高于后问，可能仅来自读到题面。只有后问低于静态复述才表示丢掉了原有能力。自由重选三项各有两模型，共六项联合校正。",
    ):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "模型": NAMES[m],
                        "选择": labels[k],
                        "首问减静态": 100 * d["adapt"]["mean"],
                        "后问减静态": 100 * d["transfer"]["mean"],
                        "后问减静态 95% 区间": f"[{100 * d['transfer']['lo']:.2f}, {100 * d['transfer']['hi']:.2f}]",
                        "首问减后问": 100 * d["specific"]["mean"],
                        **{
                            title: f"{d[j]['holm']:.4g}" if k == "free" else "—"
                            for j, title in (
                                ("adapt", "首问 p"),
                                ("transfer", "后问 p"),
                                ("specific", "两角色差 p"),
                            )
                        },
                    }
                    for m, r in results.items()
                    for k, d in r["relative"].items()
                ]
            ).round(2),
            hide_index=True,
            width="stretch",
        )
    with dashboard_section(
        "一个首问加一个可能的后问",
        caption="每请求总分等于首问 F1 加上后问发生概率乘以后问 F1。假定发生概率独立于问题。每篇论文为一个重采样单位。只计答案质量。",
    ):
        p = st.slider("同篇再问一次的概率 %", 0, 100, 100, step=5) / 100
        policies = [k for k in labels if k != "full"]
        palette = dict(
            zip(
                (labels[k] for k in policies),
                ("#687988", "#9F5332", "#C9885F", "#8768A7", "#73B09F", "#146456"),
                strict=True,
            )
        )
        plot(
            [
                {
                    "模型": NAMES[m],
                    "序列": labels[k],
                    "预期总分": 100 * (r["first"][k]["f1"] + p * r["later"][k]["f1"]),
                }
                for m, r in results.items()
                for k in policies
            ],
            "预期总分",
            palette,
            "后问发生概率改变时的两问总分",
        )
        width = 100 * next(iter(results.values()))["simultaneous_width"]
        st.caption(
            f"在当前概率下，两个模型 16 项总分差的近似 95% 同时区间半宽均为 {width:.2f} 分，覆盖整个概率区间。表中最后三列固定每次都有后问，对 16 项联合校正。"
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "模型": NAMES[m],
                        "策略": labels[k],
                        "对照": labels[c],
                        "当前概率下的差": 100 * (d["start"] + p * d["slope"]),
                        "必有后问总分差": 100 * d["mean"],
                        "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]",
                        "联合 p": f"{d['holm']:.4g}",
                    }
                    for m, r in results.items()
                    for k, v in r["utility"].items()
                    for c, d in v["terms"].items()
                ]
            ).round(2),
            hide_index=True,
            width="stretch",
        )
    reply_changes(
        results,
        {
            "transfer": "自由后问减静态",
            "protection": "保全后问减自由后问",
            "specific": "首问减后问",
        },
    )
    two_question_examples("future", results, labels)


def reply_changes(results, labels):
    with dashboard_section(
        "回答与弃答分别贡献多少",
        caption="同一目标题在两种缓存的分数差，按回答变化分为四项。贡献按全部入组目标题等权，相加为总差。作答分组只能描述变化。",
    ):
        target = st.radio(
            "评分范围",
            ("answerable", "all"),
            horizontal=True,
            format_func={"answerable": "一致可答", "all": "全部配对题"}.get,
        )
        rows = []
        for m, r in results.items():
            for key, label in labels.items():
                d = r["decisions"][key][target]
                rec = {"模型": NAMES[m], "比较": label, "题数": d["questions"]}
                for k, name in (
                    ("both", "都答"),
                    ("opened", "开始作答"),
                    ("closed", "转为弃答"),
                    ("neither", "都弃答"),
                ):
                    rec[name + "题数"] = d[k]["count"]
                    rec[name + "贡献"] = 100 * d[k]["mean"]
                rec["开始作答中零分题数"] = d["zero"]
                rec["开始作答中满分题数"] = d["perfect"]
                rows.append(rec)
        st.dataframe(pd.DataFrame(rows).round(2), hide_index=True, width="stretch")


def external_report(results):
    labels = {"RR": "静态复述", "TT": "空模板", "UU": "外篇问题", "DD": "同篇问题", "QQ": "目标题"}
    shifts = {"task": "空模板减静态", "question": "外篇减空模板", "paper": "同篇减外篇"}
    effects = shifts | {
        "template_assignment": "静态到模板的分配贡献",
        "document_assignment": "外篇到同篇的分配贡献",
    }
    with dashboard_section(
        "是哪一部分信息帮助了后问",
        caption="1,419 个目标问题，外篇问题相对同篇首问有 1,416 个等长。四个相邻差加回本题选位相对静态复述的总变化。读全部候选需要每头 512 项，其余为 256 项。",
    ):
        series = shifts | {"specific": "目标题减同篇"}
        plot(
            [
                {"模型": NAMES[m], "序列": label, "ΔF1": 100 * r[k]["mean"]}
                for m, r in results.items()
                for k, label in series.items()
            ],
            "ΔF1",
            dict(zip(series.values(), ("#146456", "#4B77A1", "#A05A35", "#776AA5"), strict=True)),
            "逐步给出任务模板、外篇问题、同篇问题和目标题时的 F1 增量",
        )
        variants = labels | {
            "RT": "静态份数，模板分配",
            "TR": "模板份数，复述分配",
            "UD": "外篇份数，同篇分配",
            "DU": "同篇份数，外篇分配",
            "store": "读全部候选",
        }
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "模型": NAMES[m],
                        "读出": title,
                        "F1": 100 * d["f1"],
                        "弃答 %": 100 * d["abstain"],
                        "正常结束 %": 100 * d["done"],
                        "相同份数下换位 %": 100 * d["changed"]
                        if k in ("RT", "TR", "UD", "DU")
                        else None,
                        "读取 MiB": d["kv_bytes"] / 2**20,
                    }
                    for m, r in results.items()
                    for k, title in variants.items()
                    for d in (r["means"][k],)
                ]
            ).round(2),
            hide_index=True,
            width="stretch",
        )
    with dashboard_section(
        "分配贡献与整体增量",
        caption="每个分配贡献平均保持两端份数时换头的效果。十项联合校正。目标题减同篇的显著性见首问压缩与未知后问。",
    ):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "模型": NAMES[m],
                        "比较": title,
                        "ΔF1": 100 * d["mean"],
                        "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]",
                        "联合 p": f"{d['all_holm']:.4g}",
                        **{
                            label: 100 * d[g]["mean"]
                            for g, label in (
                                ("adverse", "截断最不利"),
                                ("equal_length", "等长"),
                                ("answerable", "可答"),
                                ("unanswerable", "不可答"),
                                ("mixed", "分歧"),
                                ("abstain", "弃答率差 pp"),
                            )
                        },
                    }
                    for m, r in results.items()
                    for k, title in effects.items()
                    for d in (r[k],)
                ]
            ).round(2),
            hide_index=True,
            width="stretch",
        )
    reply_changes(results, shifts)
    with dashboard_section(
        "只改变回答开头的一个词元",
        caption="在同一份前缀上降低首词 Un 的 logit。正无穷表示该词不能作为第一个回答词元。折线只连接预设的离散设置，横向间距不代表实际差值。",
    ):
        col1, col2, col3 = st.columns(3)
        m = col1.selectbox("模型", list(results), format_func=NAMES.get)
        groups = {
            "answerable": "一致可答",
            "unanswerable": "一致不可答",
            "mixed": "标注有分歧",
            "all": "全部配对题",
        }
        g = col2.selectbox("人工标注", list(groups), format_func=groups.get)
        measures = {"f1": "F1", "abstain": "弃答率 %", "done": "自然结束 %"}
        metric = col3.selectbox("指标", list(measures), format_func=measures.get)
        name = measures[metric]
        data = results[m]["intervention"]["policies"]
        steps = ["0", "0.5", "1", "2", "4", "8", "∞"]
        spec = interactive_line_chart_spec(
            x={
                "field": "惩罚",
                "type": "ordinal",
                "sort": steps,
                "axis": {"title": None, "labelAngle": 0},
            },
            y={"field": name, "type": "quantitative", "axis": {"title": None}},
            colors=dict(
                zip(
                    labels.values(),
                    ("#687988", "#146456", "#4B77A1", "#A05A35", "#776AA5"),
                    strict=True,
                )
            ),
            legend_max_cols=5,
            tooltip=[
                {"field": "序列", "type": "nominal"},
                {"field": "惩罚", "type": "ordinal"},
                {"field": name, "type": "quantitative", "format": ".2f"},
            ],
        )
        spec["description"] = "同一前缀上惩罚首词 Un 时的回答变化"
        render_vega_chart(
            [
                {"序列": label, "惩罚": "∞" if p == "inf" else p, name: 100 * v[g][metric]}
                for k, label in labels.items()
                for p, v in data[k]["curve"].items()
            ],
            spec,
        )
        st.dataframe(
            [
                {
                    "缓存": label,
                    "首词 Un": data[k]["marker"],
                    "判定弃答": data[k]["abstain"],
                    "Un 开头但作答": data[k]["false_positive"],
                    "其他开头但弃答": data[k]["missed"],
                }
                for k, label in labels.items()
            ],
            hide_index=True,
            width="stretch",
        )
    with dashboard_section(
        "禁用 Un 开头后还有多少差距",
        caption="主检验在一致可答的 1,182 题上进行，两模型合计六项联合校正。最后一项是同篇减静态的差在禁止前减去禁止后。",
    ):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "模型": NAMES[model],
                        "比较": title,
                        "ΔF1": 100 * d["mean"],
                        "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]",
                        "联合 p": f"{d['holm']:.4g}",
                        "全部题": 100 * v["all"]["mean"],
                        "不可答题": 100 * v["unanswerable"]["mean"],
                    }
                    for model, r in results.items()
                    for k, title in (
                        ("transfer", "同篇减静态"),
                        ("specific", "目标题减同篇"),
                        ("attenuation", "同篇迁移收益缩小量"),
                    )
                    for v in (r["intervention"]["effects"][k],)
                    for d in (v["answerable"],)
                ]
            ).round(2),
            hide_index=True,
            width="stretch",
        )
    with dashboard_section("逐题比较", caption="比较不同任务信息和首词决定在同一目标题上的影响。"):
        records = {r["id"]: r for r in qa_rows(ROOT / "eval" / "external" / m)}
        key = st.selectbox(
            "目标题", list(records), format_func=lambda k: records[k]["question"] + " · " + k
        )
        r = records[key]
        st.write("同篇首问", records[r["first_id"]]["question"])
        st.write("外篇问题", records[r["external_id"]]["question"])
        st.caption("参考答案  " + " / ".join(v["answer"] for v in r["references"]))
        st.dataframe(
            [
                {
                    "缓存": label,
                    "原回答": d["prediction"],
                    "原 F1": round(100 * d["f1"], 2),
                    "禁用首词后": d["blocked"]["prediction"],
                    "干预 F1": round(100 * d["blocked"]["f1"], 2),
                    "首词分差": round(d["margin"], 3),
                }
                for k, label in labels.items()
                for d in (r["results"][k],)
            ],
            hide_index=True,
            width="stretch",
        )


def evidence_report(results):
    contrasts = {
        "transfer": "自由减静态，重叠减未见重叠",
        "protection": "保全减自由，未见重叠减重叠",
    }
    with dashboard_section(
        "同一篇论文里，两问是否依赖同一段",
        caption="每篇有两组题对的论文贡献一份差。主分析覆盖 75 篇，严格要求全部人工证据可唯一映射时剩 32 篇。四项主检验联合校正。分组只用于事后分析。",
    ):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "模型": NAMES[m],
                        "证据映射": label,
                        "篇": r[t]["paired_papers"],
                        "题对": r[t]["paired_questions"],
                        "组间对比": name,
                        "ΔF1": 100 * d["mean"],
                        "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]",
                        "校正 p": f"{d['holm']:.4g}" if t == "all" else "—",
                    }
                    for t, label in (("all", "各题有证据"), ("strict", "全部可定位"))
                    for m, r in results.items()
                    for k, name in contrasts.items()
                    for d in (r[t][k],)
                ]
            ).round(2),
            hide_index=True,
            width="stretch",
        )
    with dashboard_section(
        "后问得分",
        caption="包含只贡献一组题对的论文，每个后问等权。两端均须一致可答，未见重叠只表示可定位的标注段没有交集。",
    ):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "模型": NAMES[m],
                        "证据映射": label,
                        "共同证据段": name,
                        "篇": d["documents"],
                        "题对": d["questions"],
                        **{
                            title: 100 * d["f1"][key]
                            for key, title in (
                                ("static", "静态"),
                                ("free", "自由"),
                                ("drop0", "保全"),
                                ("drop10", "可丢 10%"),
                            )
                        },
                        "自由减静态": 100 * d["transfer"]["mean"],
                        "保全减自由": 100 * d["protection"]["mean"],
                    }
                    for t, label in (("all", "各题有证据"), ("strict", "全部可定位"))
                    for m, r in results.items()
                    for k, name in (("shared", "有"), ("separate", "未见"))
                    for d in (r[t][k],)
                ]
            ).round(2),
            hide_index=True,
            width="stretch",
        )


def projection_report(results):
    labels = {
        "static": "静态复述",
        "drop0": "保全旧位置",
        "matched": "逐头固定原投影数",
        "home": "逐位置固定份数并优先原头",
        "earlier": "逐头固定原投影数再按复述选",
        "quarter": "首问加 0.25 倍复述",
        "equal": "首问加 1 倍复述",
    }
    with dashboard_section(
        "保留位置和保留原投影有何区别",
        caption="每模型 384 篇论文、1,419 个有向题对。逐头固定原投影数允许旧位置消失。逐位置固定份数时只改变分配。两次回答的对照均为保全旧位置。",
    ):
        contrasts = {
            "first_matched": "固定原投影数 · 首问",
            "later_matched": "固定原投影数 · 后问",
            "first_home": "优先原头 · 首问",
            "later_home": "优先原头 · 后问",
        }
        colors = dict(
            zip(contrasts.values(), ("#146456", "#72B5A6", "#225A98", "#7EA9D7"), strict=True)
        )
        plot(
            [
                {"模型": NAMES[m], "序列": label, "ΔF1": 100 * r[k]["mean"]}
                for m, r in results.items()
                for k, label in contrasts.items()
            ],
            "ΔF1",
            colors,
            "与保全旧位置相比的首问和后问 F1 差",
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "模型": NAMES[m],
                        "比较": label,
                        "ΔF1": 100 * d["mean"],
                        "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]",
                        "八项联合 p": f"{d['all_holm']:.4g}",
                        "弃答率差 pp": 100 * d["abstain"]["mean"],
                        "截断最不利": 100 * d["adverse"]["mean"],
                        **{
                            title: 100 * d[g]["mean"] if k.startswith("later") else None
                            for g, title in (
                                ("answerable", "后问可答"),
                                ("unanswerable", "后问不可答"),
                                ("mixed", "后问有分歧"),
                            )
                        },
                    }
                    for m, r in results.items()
                    for k, label in contrasts.items()
                    for d in (r[k],)
                ]
            ).round(2),
            hide_index=True,
            width="stretch",
        )
    with dashboard_section(
        "质量与缓存内容",
        caption="原投影按复述原配计，换位按与保全解不同的头和位置组合计。首问与复述的分数分别在候选内归一化。两问总分假定后问一定发生。带复述排序的三项只作描述性对照。",
    ):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "模型": NAMES[m],
                        "选择": label,
                        "首问 F1": 100 * r["first"][k]["f1"],
                        "后问 F1": 100 * r["later"][k]["f1"],
                        "后问弃答 %": 100 * r["later"][k]["abstain"],
                        "总分差": 100 * r["total"][k]["mean"] if k in r["total"] else None,
                        "旧位置丢失 %": 100 * s["loss"],
                        "原投影 %": 100 * s["original"],
                        "相对保全换位 %": 100 * s["changed"],
                        "首问分数 %": 100 * s["retained"],
                        "复述分数 %": 100 * s["replay"],
                        "复述分数 KiB": r["replay_bytes"] / 1024
                        if k in ("earlier", "quarter", "equal")
                        else 0,
                    }
                    for m, r in results.items()
                    for k, label in labels.items()
                    for s in (r["choices"][k],)
                ]
            ).round(2),
            hide_index=True,
            width="stretch",
        )
    two_question_examples("projection", results, labels)


def two_question_examples(stage, results, labels):
    with dashboard_section("逐题对照", caption="同一道题作为首问和作为后问的两份回答。"):
        m = st.selectbox("模型", list(results), format_func=NAMES.get)
        items = [r for r in qa_rows(ROOT / "eval" / stage / m) if r["later"]]
        idx = st.selectbox(
            "问题与编号",
            range(len(items)),
            format_func=lambda i: f"{items[i]['id']} · {items[i]['question']}",
        )
        row = items[idx]
        prev = next(q for q in items if q["next_id"] == row["id"])
        st.write("后问所用缓存由这道题选择", prev["question"])
        st.write("被评分的问题", row["question"])
        st.caption("参考答案  " + " / ".join(v["answer"] for v in row["references"]))
        st.dataframe(
            [
                {
                    "选择": labels[name],
                    "当首问时": d["prediction"],
                    "首问 F1": round(100 * d["f1"], 2),
                    "当后问时": row["later"][name]["prediction"],
                    "后问 F1": round(100 * row["later"][name]["f1"], 2),
                }
                for name, d in row["results"].items()
            ],
            hide_index=True,
            width="stretch",
        )


def mechanisms():
    reports = {stage: ROOT / "compare" / f"{stage}-inference.json" for stage in EXTRA}
    active = [s for s, p in reports.items() if p.is_file()]
    if not active:
        st.info("尚无完整的机制对照。")
        return
    stage = st.selectbox("评估设置", active, format_func=EXTRA.get)
    results = read(reports[stage])
    if stage == "external":
        external_report(results)
        return
    if stage == "evidence":
        evidence_report(results)
        return
    if stage in ("future", "projection"):
        (future_report if stage == "future" else projection_report)(results)
        return
    if stage.startswith("ruler-"):
        labels = {
            "after": "PPA − PPP",
            "before": "PPA − AAA",
            "rotate": "PPP − 轮换",
            "reverse": "AAP − AAA",
        }
        colors = {"PPA − PPP": "#146456", "PPA − AAA": "#62ACA1"}
        with dashboard_section(
            "官方子串命中率差",
            caption="A 为原始注意力，P 为宽五均值。PPA 只重新分配 PPP 的固定副本。校正跨两个任务，Llama 3 四项为一组，其他读者十二项为一组。首批 500 题是全体的子集。",
        ):
            plot(
                [
                    {"模型": NAMES[m], "序列": labels[key], "百分点": 100 * r[key]["mean"]}
                    for m, r in results.items()
                    for key in ("after", "before")
                ],
                "百分点",
                colors,
                "百分点",
            )
            effects = []
            for m, r in results.items():
                for key, label in labels.items():
                    d = r[key]
                    entry = {
                        "模型": NAMES[m],
                        "比较": label,
                        "题数": d["n"],
                        "簇": r["clusters"],
                        "差值": 100 * d["mean"],
                        "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]",
                        "仅左侧命中": d["gain"],
                        "仅右侧命中": d["loss"],
                    }
                    if "holm" in d:
                        entry.update(
                            {
                                "校正 p": f"{d['holm']:.4g}",
                                "联合校正 p": f"{d['all_holm']:.4g}",
                                "去重叠后题数": d["clean"]["n"],
                                "去重叠后差值": 100 * d["clean"]["mean"],
                                "前 500 差值": 100 * d["first"]["mean"],
                            }
                        )
                    effects.append(entry)
            st.dataframe(pd.DataFrame(effects).round(2), hide_index=True, width="stretch")
        with dashboard_section(
            "题目平均",
            caption="4K 指生成器总预算。所有读者共用问题与文档，使用各自模板。每头 64 个正文槽，不含指令。",
        ):
            table = [
                {
                    "模型": NAMES[m],
                    "策略": name,
                    "命中 %": 100 * d["hit"],
                    "F1": 100 * d["f1"],
                    "EM": 100 * d["em"],
                    "自然结束 %": 100 * d["done"],
                    "每头槽数": d["slots"],
                    "平均输入": r["mean_tokens"],
                    "最长输入": r["max_tokens"],
                }
                for m, r in results.items()
                for name, d in r["cells"].items()
            ]
            st.dataframe(pd.DataFrame(table).round(2), hide_index=True, width="stretch")
        with dashboard_section("逐题查看"):
            m = st.selectbox("模型", list(results), format_func=NAMES.get)
            samples = sorted(qa_rows(ROOT / "eval" / stage / m), key=lambda r: r["id"])
            idx = st.selectbox("原始问题编号", range(len(samples)))
            row = samples[idx]
            st.write(row["question"])
            st.caption("可接受的参考  " + " / ".join(dict.fromkeys(row["references"])))
            st.dataframe(
                [
                    {
                        "策略": name,
                        "命中": bool(d["hit"]),
                        "回答": d["prediction"],
                        "自然结束": d["done"],
                    }
                    for name, d in row["results"].items()
                ],
                hide_index=True,
                width="stretch",
            )
        return
    if stage == "indexed":
        with dashboard_section(
            "固定读取量时能省多少",
            caption="每模型 64 篇论文各一对问题。每项以各自选位且已去重的存储为基线，正数表示节省。",
        ):
            labels = {"sum": "共用清单", "small": "额外 16", "storage": "额外 64"}
            colors = {"共用清单": "#146456", "额外 16": "#207BA1", "额外 64": "#BA5335"}
            for field, metric in (
                ("storage_bytes", "实存节省 %"),
                ("decode_peak_bytes", "解码峰值节省 %"),
                ("ms", "16 步耗时节省 %"),
            ):
                st.caption(metric)
                plot(
                    [
                        {"模型": NAMES[m], "序列": label, metric: 100 * r[key][field]["mean"]}
                        for m, r in results.items()
                        for key, label in labels.items()
                    ],
                    metric,
                    colors,
                    metric,
                )
        with dashboard_section(
            "投影、索引和工作空间",
            caption="持续存储包括问题缓存和生成预留。录图峰值与后续 16 步的解码峰值均按模型常驻量以上的增量计。",
        ):
            cells = []
            for m, r in results.items():
                for name, d in r["means"].items():
                    cells.append(
                        {
                            "模型": NAMES[m],
                            "策略与布局": name,
                            "KV MiB": d["kv_bytes"] / 2**20,
                            "索引 MiB": d["index_bytes"] / 2**20,
                            "实存 MiB": d["storage_bytes"] / 2**20,
                            "分配 MiB": d["resident_bytes"] / 2**20,
                            "录图峰值 MiB": d["capture_peak_bytes"] / 2**20,
                            "解码峰值 MiB": d["decode_peak_bytes"] / 2**20,
                            "16 步 ms": d["ms"],
                        }
                    )
            st.dataframe(pd.DataFrame(cells).round(3), hide_index=True, width="stretch")
        return
    data = []
    rows = []
    likelihood = stage == "likelihood-dev64"
    if stage == "papers":
        r = next(iter(results.values()))
        caption = "每篇只做一次原文、一次软槽预填。相同文档的问题共享完整页。差值为全局高分 144 头减各策略。"
        colors = {
            "全原文": "#124D43",
            "同配额低分头": "#BA5335",
            "18 层": "#207BA1",
            "局部误差": "#895B9E",
        }
        for k, label in zip(("full", "mirror", "layer", "local"), colors, strict=True):
            data.append({"模型": "QASPER", "序列": label, "ΔF1": 100 * r[k]["mean"]})
        names = {
            "full": "全原文",
            "global": "高分 144 头",
            "layer": "高分 18 层",
            "local": "按局部误差选头",
            "transfer": "按基座交换选头",
            "mirror": "同配额低分头",
            "quarter": "高分 72 头",
            "soft": "全软槽",
        }
        for key, label in names.items():
            d = r["means"][key]
            effect = r.get(key)
            rows.append(
                {
                    "设置": label,
                    "F1": 100 * d["f1"],
                    "ΔF1": 100 * effect["mean"] if effect else None,
                    "95% 区间": f"[{100 * effect['lo']:.2f}, {100 * effect['hi']:.2f}]"
                    if effect
                    else "—",
                    "校正 p": f"{effect['holm']:.4g}" if effect and "holm" in effect else "—",
                    "触顶数": d["capped"],
                    "平均前缀 MiB": d["prefix_mib"],
                    "实存页 MiB/篇": d["stored_mib"],
                    "独立页 MiB/篇": d["private_mib"],
                }
            )
    elif likelihood:
        caption = "只计参考主答案各词元在真实前文下的平均 log 概率，每题等权，不计结束符。首词命中率、生成开头与包含答案均以百分点报告。"
        colors = {"逐头 − 轮换": "#207BA1", "对照 − 敏感": "#146456"}
        trajectories = []
        for m, r in results.items():
            for key, label in zip(("H1", "H2"), colors, strict=True):
                d = r[key]
                data.append({"模型": NAMES[m], "序列": label, "Δ nat": d["mean"]})
                rows.append(
                    {
                        "模型": NAMES[m],
                        "条件": label,
                        "Δ nat": d["mean"],
                        "95% 区间": f"[{d['lo']:.3f}, {d['hi']:.3f}]",
                        "首词 Δ nat": d["first_logp"]["mean"],
                        "首词命中": 100 * d["first_correct"]["mean"],
                        "开头为答案": 100 * d["prefix"]["mean"],
                        "包含答案": 100 * d["contains"]["mean"],
                        "校正 p": f"{d['holm']:.4g}",
                    }
                )
            for name, label in (("full", "完整"), ("native", "原配压缩"), ("intervened", "干预后")):
                for signal, title in (
                    ("raw", "概率"),
                    ("pooled", "平滑分数"),
                    ("removed", "移出原配概率"),
                    ("question", "移出概率 · 题干"),
                    ("template", "移出概率 · 固定指令"),
                    ("last", "移出概率 · 首次预测"),
                ):
                    if signal not in ("raw", "pooled") and name != "native":
                        continue
                    d = r[f"{name}_{signal}"]
                    trajectories.append(
                        {
                            "模型": NAMES[m],
                            "问题轨迹": label,
                            "信号": title,
                            "对照 %": 100 * d["a"],
                            "敏感 %": 100 * d["b"],
                            "差值": 100 * d["mean"],
                            "95% 区间": f"[{100 * d['lo']:.3f}, {100 * d['hi']:.3f}]",
                        }
                    )
    elif stage == "bridge-pairs":
        caption = "LatentPress 使用 Qwen3，ICAE 使用 Mistral。图中按各自基座上的成对交换估计原文需求。表中另列分层方案，按层轮换的 JS 和各头局部输出均方差分配原文。"
        colors = {
            "同配额低分头": "#BA5335",
            "基座注意力损失": "#207BA1",
            "基座局部均方差": "#895B9E",
            "压缩器自身校准": "#124D43",
        }
        for m, r in results.items():
            for key, label in zip(("mirror", "mass", "local", "target"), colors, strict=True):
                data.append({"模型": NAMES[m], "序列": label, "ΔF1": 100 * r[key]["mean"]})
            rows.extend({"模型": NAMES[m], **row} for row in hybrid_table(r))
    elif stage == "bridge-heads":
        caption = "LatentPress 使用 Qwen3，ICAE 使用 Mistral。按各压缩器的训练校准敏感度选半数头。图中差值为此配置减去横向对照。"
        colors = {
            "全部原文": "#124D43",
            "半数整层": "#207BA1",
            "同配额低分头": "#BA5335",
            "同配额随机头": "#895B9E",
        }
        for m, r in results.items():
            for key, label in zip(("full", "layer", "mirror", "random"), colors, strict=True):
                data.append({"模型": NAMES[m], "序列": label, "ΔF1": 100 * r[key]["mean"]})
            rows.extend({"模型": NAMES[m], **row} for row in hybrid_table(r))
    elif stage.startswith("bridge-"):
        caption = "Qwen3 对应 LatentPress，Mistral 对应 ICAE v2 微调权重。用原基座的选位轮换散度选一半层读原文，余下层读软槽。差值为此策略减去各行。"
        colors = {
            "互补层": "#BA5335",
            "按注意力损失": "#207BA1",
            "后半层": "#146456",
            "以稀疏原文替代软槽": "#8E75B1",
        }
        others = {
            "full": "全原文",
            "soft": "全软槽",
            **RANKING,
            "even": "偶数层",
            "middle": "中间层",
            "quarter": "原文 1/4 层",
            "three_quarters": "原文 3/4 层",
            "empty": "其余层仅保留系统",
        }
        labels = dict(zip(("complement", "mass", "last", "stride"), colors, strict=True)) | others
        for m, r in results.items():
            for k, name in labels.items():
                d = r[k]
                if name in colors:
                    data.append({"模型": NAMES[m], "序列": name, "ΔF1": 100 * d["mean"]})
                rows.append(
                    {
                        "模型": NAMES[m],
                        "对照": name,
                        "基座排序 F1": 100 * d["a"],
                        "相同层数": d.get("overlap"),
                        "对照 F1": 100 * d["b"],
                        "ΔF1": 100 * d["mean"],
                        "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]",
                        "ΔEM": 100 * d["em"]["mean"],
                        "校正 p": f"{d['holm']:.4g}" if "holm" in d else "—",
                    }
                )
    elif stage.startswith("phases-"):
        caption = "轮换改成逐头选位时，各阶段的边际增益按六种顺序平均。预测答案阶段从提示末词元开始，前两阶段只提供后缀 KV。三项之和等于所有阶段的总差。"
        labels = {"question": "问题", "instruction": "固定指令", "answer": "预测答案"}
        colors = dict(zip(labels.values(), ("#146456", "#207BA1", "#BA5335"), strict=True))
        for m, r in results.items():
            for key, name in (
                labels | {"total": "三阶段总差", "early_minus_answer": "前两阶段 − 预测"}
            ).items():
                d = r["f1"][key]
                if key in labels:
                    data.append({"模型": NAMES[m], "序列": name, "ΔF1": 100 * d["mean"]})
                rows.append(
                    {
                        "模型": NAMES[m],
                        "阶段": name,
                        "ΔF1": d["mean"] * 100,
                        "95% 区间": f"[{d['lo'] * 100:.2f}, {d['hi'] * 100:.2f}]",
                        "ΔEM": r["em"][key]["mean"] * 100,
                    }
                )
    elif stage.startswith("scale-"):
        caption = "Qwen3 32B 关闭思考模式。K=64，原供体编号与 Qwen3 4B 一致。分配的平均贡献与全层循环置换是两个主比较，校正仅在本模型内进行。"
        names = {
            "support": "位置集合",
            "copies": "副本数",
            "assignment": "头分配",
            "rotation": "原配 − 全层轮换",
        }
        colors = dict(
            zip(names.values(), ("#207BA1", "#BA5335", "#146456", "#8967AC"), strict=True)
        )
        r = results["Qwen3-32B"]
        for key, label in (
            names
            | {
                "total": "真实题 − 供题",
                "on_DD": "固定供体副本",
                "on_QQ": "固定本题副本",
                "donor_rotation": "供体原配 − 轮换",
                "full": "原配 − 完整前缀",
            }
        ).items():
            d = r[key]
            if key in names:
                data.append({"模型": "Qwen3 32B", "序列": label, "ΔF1": 100 * d["mean"]})
            rows.append(
                {
                    "比较": label,
                    "ΔF1": 100 * d["mean"],
                    "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]",
                    "ΔEM": 100 * d["em"]["mean"],
                    "两项 Holm p": f"{d['holm']:.4g}" if "holm" in d else "",
                }
            )
    elif stage.startswith(("candidate-", "visibility-", "spare-", "partition-", "coverage-")):
        if stage.startswith("coverage-"):
            caption = "每头保留同一组 512 项，选 256 项作答。保全要求复述原配在每层覆盖的每个位置至少留一份，仍允许引入新位置。"
            labels = {
                "anchor": "保全 − 轻量",
                "static": "保全 − 复述",
                "free": "保全 − 自由",
                "relax": "可丢 10% − 自由",
                "free_five": "可丢 5% − 自由",
                "free_twenty": "可丢 20% − 自由",
                "novel": "保全 − 固定集合",
            }
            primary = ("anchor", "static", "free", "relax")
        elif stage.startswith("partition-"):
            caption = "每层为每个正文位置恰好保留一份 KV。Q 表示本题，D 表示供题，R 表示复述。标为自由的对照使用同一逐头配额，可重复或遗漏位置。"
            labels = {
                "donor": "Q − D",
                "replay": "Q − R",
                "free_Q": "自由 Q − Q",
                "free_R": "自由 R − R",
                "free_D": "自由 D − D",
                "relative": "R − D",
                "natural": "自由 Q − 自由 D",
                "block": "Q − 连续分段",
                "stripe": "Q − 交错",
                "random": "Q − 随机",
            }
            primary = ("donor", "replay", "free_Q", "free_R")
        elif stage.startswith("candidate-"):
            caption = "每头在提问前保留 512 个正文 KV。除全读外，解码均选 256 个。两种预存都在释放原始 KV 后读题。"
            labels = {
                "fixed": "成对重排 − 复述",
                "pool": "联合自由 − 独立",
                "constraint": "成对重排 − 原并集自由",
                "raw": "未平滑重排 − 复述",
                "smooth": "成对重排 − 未平滑重排",
                "cover": "联合自由 − 均留一份",
                "fill": "联合自由 − 原并集自由",
                "matched": "成对重排 − 独立",
                "solo": "独立 − 复述",
                "gain": "联合自由 − 复述",
                "store": "联合全读 − 独立全读",
                "cost": "联合自由 − 联合全读",
                "RQ": "成对重排 − 全文读题重排",
                "QQ": "成对重排 − 全文读题筛选",
                "full": "成对重排 − 完整缓存",
            }
            primary = ("fixed", "pool", "constraint")
        elif stage.startswith("spare-"):
            caption = "所有头独立预存 512 项，作答只读 256 项。先允许同层任意头交换，再允许改变保留位置的份数，最后也允许改变位置集合。各项按此次序相加得到重选的总差。"
            labels = {
                "assignment": "只换头分配",
                "counts": "再换副本数",
                "positions": "再换位置集合",
                "total": "自由 − 原复述",
                "residual": "自由 − 固定副本",
                "raw": "平滑 − 未平滑",
                "far": "固定副本 − 最大改动",
                "paired": "独立固定副本 − 成对固定副本",
                "union": "独立固定集合 − 成对原并集自由",
                "joint": "独立自由 − 联合自由",
            }
            primary = ("assignment", "counts", "positions")
        else:
            caption = "完整缓存仅用于分析。S 在候选上读题，H 切换到完整读题的各层状态，N 放开归一化分母，F 放开局部平滑范围，A 放开头对。"
            labels = {
                "state": "读题状态 H−S",
                "norm": "归一化 N−H",
                "pool": "平滑范围 F−N",
                "scope": "头间范围 A−F",
                "visible": "完整评分 F−S",
                "total": "总差 A−S",
                "small": "有限候选 S−复述",
                "pair": "完整评分 F−复述",
                "free": "联合自由取位的完整评分收益",
                "solo": "独立取位的完整评分收益",
                "interaction": "完整评分收益之差（联合 − 独立）",
            }
            primary = ("state", "norm", "pool", "scope")
        colors = {
            labels[k]: c for k, c in zip(primary, ("#146456", "#207BA1", "#BA5335", "#8967AC"))
        }
        for m, r in results.items():
            for key, name in labels.items():
                d = r[key]
                if key in primary:
                    data.append({"模型": NAMES[m], "序列": name, "ΔF1": 100 * d["mean"]})
                rows.append(
                    {
                        "模型": NAMES[m],
                        "比较": name,
                        "左侧": 100 * d["a"],
                        "右侧": 100 * d["b"],
                        "ΔF1": 100 * d["mean"],
                        "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]",
                        "跨模型 Holm p": f"{d['holm']:.4g}" if key in primary else "",
                        "合并 Holm p": f"{d['all_holm']:.4g}" if key in primary else "",
                    }
                )
    elif stage.startswith("removal-"):
        caption = "P 以注意力评分，V 以单位置移除后的输出变化评分。两个分数均在正文上平滑。误差减少为固定各层读题状态后，重新归一化得到的相对平方误差下降的百分点。正数表示改善。"
        labels = {
            "on_PP": "PPV − PPP",
            "on_VV": "VVV − VVP",
            "support": "位置集合",
            "copies": "副本数",
            "assignment": "头分配",
            "total": "VVV − PPP",
        }
        colors = {"PPV − PPP": "#207BA1", "VVV − VVP": "#BA5335"}
        for m, r in results.items():
            for tag, label in labels.items():
                entry = {"模型": NAMES[m], "比较": label}
                for field, key in (("ΔF1", "PV_"), ("误差减少", "reduction_")):
                    d = r[key + tag]
                    entry[field] = 100 * d["mean"]
                    entry[field + " 95% 区间"] = f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]"
                    if "holm" in d:
                        entry[field + " 校正 p"] = f"{d['holm']:.4g}"
                        entry[field + " 联合校正 p"] = f"{d['all_holm']:.4g}"
                if label in colors:
                    data.append({"模型": NAMES[m], "序列": label, "ΔF1": entry["ΔF1"]})
                rows.append(entry)
    elif stage.startswith("smoothing-"):
        caption = "A 为直接注意力，P 为宽五均值，F 在 P 上向后传播高分。三个字母依次指选择位置、决定份数、分配给头的规则。每个模型的所有条件只用同一题的分数。"
        labels = {
            "AP_after": "PPA − PPP",
            "AP_before": "PPA − AAA",
            "PF_after": "FFP − FFF",
            "PF_before": "FFP − PPP",
        }
        colors = dict(
            zip(labels.values(), ("#146456", "#62ACA1", "#994122", "#D78858"), strict=True)
        )
        for m, r in results.items():
            for key, label in labels.items():
                data.append({"模型": NAMES[m], "序列": label, "ΔF1": 100 * r[key]["mean"]})
            for left, right in ("AP", "PF"):
                for tag, name in {
                    "total": "总变化",
                    "support": "位置集合",
                    "copies": "副本数",
                    "assignment": "头分配",
                    "after": labels[left + right + "_after"],
                    "before": labels[left + right + "_before"],
                }.items():
                    d = r[left + right + "_" + tag]
                    rows.append(
                        {
                            "模型": NAMES[m],
                            "评分": left + " → " + right,
                            "比较": name,
                            "ΔF1": 100 * d["mean"],
                            "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]",
                            "校正 p": f"{d['holm']:.4g}" if "holm" in d else "—",
                            "联合校正 p": f"{d['all_holm']:.4g}" if "all_holm" in d else "—",
                        }
                    )
    elif stage.startswith("template-"):
        caption = "只用空白作答模板 T 重新分配复述 R 选定的各层位置副本，再读取真实问题。下表为 RT 减各方案。RQ 和 QQ 使用真实题面。"
        labels = {"RR": "复述", "TT": "单独模板", "mix": "分数等权混合", "RQ": "按本题重排"}
        colors = dict(
            zip(labels.values(), ("#146456", "#207BA1", "#BA5335", "#8560A4"), strict=True)
        )
        for m, r in results.items():
            for key, name in (
                labels
                | {
                    "raw": "模板未平滑",
                    "smooth": "复述平滑",
                    "rank": "模板排名",
                    "minimax": "模板最小亏空",
                    "QQ": "本题直接选位",
                    "full": "全缓存",
                }
            ).items():
                d = r[key]
                if key in labels:
                    data.append({"模型": NAMES[m], "序列": name, "ΔF1": 100 * d["mean"]})
                rows.append(
                    {
                        "模型": NAMES[m],
                        "比较": name,
                        "RT F1": 100 * d["a"],
                        "对照 F1": 100 * d["b"],
                        "ΔF1": 100 * d["mean"],
                        "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]",
                        "校正 p": f"{d['holm']:.4g}" if "holm" in d else "—",
                        "联合校正 p": f"{d['all_holm']:.4g}" if "holm" in d else "—",
                    }
                )
    elif stage.startswith("minimax-"):
        caption = "DDQ 采用供体题的位置和份数，按本题分配给各头。最小亏空先压低最坏一头的排名亏空，再最小化所有入选位置的名次之和。"
        labels = {
            "rank": "最小亏空 − 总排名",
            "pooled": "最小亏空 − 平滑分数",
            "donor": "最小亏空 − 供体原配",
        }
        colors = dict(zip(labels.values(), ("#146456", "#207BA1", "#BA5335"), strict=True))
        for m, r in results.items():
            for key, name in (
                labels
                | {
                    "question": "本题原配 − 最小亏空 QQD",
                    "rank_reverse": "QQD 最小亏空 − 总排名",
                    "assignment": "分配平均贡献",
                }
            ).items():
                d = r[key]
                if key in labels:
                    data.append({"模型": NAMES[m], "序列": name, "ΔF1": 100 * d["mean"]})
                rows.append(
                    {
                        "模型": NAMES[m],
                        "比较": name,
                        "ΔF1": 100 * d["mean"],
                        "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]",
                        "校正 p": f"{d['holm']:.4g}" if "holm" in d else "—",
                    }
                )
    elif stage.startswith("margin-"):
        caption = (
            "H 最大化各项注意力损失中的最小值。B 与 H 每次都在同一层、同一对头互换两个位置，"
            "B 的各项损失至多为 H 的一半，并尽量降低预测的首词间距。R 在该头对的合格集合里随机选择。"
        )
        labels = {"f1": "H − B", "random": "R − B", "bounded": "原配 − B", "heavy": "原配 − H"}
        colors = dict(
            zip(labels.values(), ("#BA5335", "#146456", "#225783", "#6E99BF"), strict=True)
        )
        for m, r in results.items():
            for key, name in (labels | {"global": "全局注意力 − 全局间距"}).items():
                d = r[key]
                if key in labels:
                    data.append({"模型": NAMES[m], "序列": name, "ΔF1": 100 * d["mean"]})
                rows.append(
                    {
                        "模型": NAMES[m],
                        "比较": name,
                        "ΔF1": 100 * d["mean"],
                        "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]",
                        "ΔEM": 100 * d["em"]["mean"],
                        "截断最不利": 100 * d["cap_bounds"]["worst"]["mean"],
                        "校正 p": f"{d['holm']:.4g}" if "holm" in d else "—",
                    }
                )
        policies = {
            "native": "原配",
            "bounded": "B",
            "heavy": "H",
            "random": "R",
            "margin": "全局间距",
            "mass": "全局注意力",
        }
    elif stage == "first-token-dev":
        caption = (
            "F 为完整文档，N 为原配，R 为同层轮换。首字母指定首个生成词元的来源，"
            "次字母指定独立计算问题状态并继续作答的读者。贡献对两种切换顺序取平均。"
        )
        labels = {
            "N_fixed": "NN − NR",
            "F_fixed": "FN − FR",
            "R_fixed": "RN − RR",
            "RN_first": "轮换到原配 · 首词",
            "RN_reader": "轮换到原配 · 读者",
        }
        colors = dict(
            zip(
                labels.values(),
                ("#195D54", "#278574", "#72B7A4", "#AE512C", "#32658E"),
                strict=True,
            )
        )
        for m, r in results.items():
            for key, name in (
                labels | {"NF_first": "原配到完整 · 首词", "NF_reader": "原配到完整 · 读者"}
            ).items():
                d = r[key]
                if key in labels:
                    data.append({"模型": NAMES[m], "序列": name, "ΔF1": 100 * d["mean"]})
                rows.append(
                    {
                        "模型": NAMES[m],
                        "比较": name,
                        "ΔF1": 100 * d["mean"],
                        "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]",
                        "ΔEM": 100 * d["em"]["mean"],
                        "截断最不利": 100 * d["worst"]["mean"],
                        "校正 p": f"{d['holm']:.4g}" if "holm" in d else "—",
                    }
                )
    elif stage.startswith(("edits-", "dominated-")):
        if stage.startswith("dominated-"):
            caption = (
                "每题至多交换同一层的两个位置。条件依次要求每个受影响的 KV 头、组内每个查询头、"
                "每一次注意力计算的分数都下降。三个约束逐级加强。随机对照使用相同的层和两个头。"
            )
            labels = {
                "joint": "按 KV 头 − 原配",
                "heads": "按查询头 − 原配",
                "rows": "逐行 − 原配",
                "random": "合格随机 − 原配",
                "heads_random": "按查询头 − 合格随机",
            }
            colors = dict(
                zip(
                    labels.values(),
                    ("#196257", "#268777", "#6BB6A0", "#A75539", "#225783"),
                    strict=True,
                )
            )
        else:
            caption = "使用完整前缀的首词分布作参考。每次交换同层两个头各持有的一条 KV，保持每个位置的副本数。"
            labels = {
                "one_vs_random": "单次 − 同头随机",
                "one": "单次 − 原配",
                "four": "四次 − 原配",
                "sixteen": "十六次 − 原配",
                "selected": "按 KL 选择 − 原配",
                "selected_vs_first": "按 KL 选择 − 直接给首词",
            }
            colors = dict(
                zip(
                    labels.values(),
                    ("#BA5335", "#146456", "#248576", "#65AC9C", "#185779", "#598FB5"),
                    strict=True,
                )
            )
        for m, r in results.items():
            for key, name in labels.items():
                d = r[key]
                data.append({"模型": NAMES[m], "序列": name, "ΔF1": 100 * d["mean"]})
                rows.append(
                    {
                        "模型": NAMES[m],
                        "比较": name,
                        "ΔF1": 100 * d["mean"],
                        "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]",
                        "ΔEM": 100 * d["em"]["mean"],
                        "逐字改变 %": 100 * (1 - d["same"] / r["questions"]),
                        "校正 p": f"{d['holm']:.4g}" if "holm" in d else "—",
                    }
                )
    elif stage in ("joint", "storage"):
        caption = "同文 420 对互供问题。每层每头合用 256 个正文条目，分用则各读 128 个。按题重配固定联合副本数，但需要更多存储。"
        names = {
            "fair": "最小最大亏空 − 总和",
            "split": "总和 − 分用",
            "individual": "按题重配 − 总和",
            "ranks": "名次 − 总和",
            "max": "逐位置最大值 − 总和",
            "native": "总和 − 各自原配",
            "menu": "总和 − 四选一",
            "random": "总和 − 随机共用",
            "recovery": "按题重配 − 各自原配",
        }
        if stage == "storage":
            caption = "两题都已知，每题每头均读 256 个正文位置。16 或 64 表示每头多出的投影存储预算。全局方案允许各头借用，均分方案逐头限额。"
            names = {
                "shared": "全局 64 − 共同清单",
                "pool": "全局 64 − 候选重排",
                "uniform": "全局 64 − 均分",
                "core": "全局 64 − 公共核心",
                "native": "全局 64 − 各自原配",
                "small": "全局 16 − 共同清单",
                "size": "全局 64 − 全局 16",
                "small_pool": "全局 16 − 候选重排",
                "small_uniform": "全局 16 − 均分",
                "small_core": "全局 16 − 公共核心",
                "local_pool": "均分 64 − 候选重排",
                "local_core": "均分 64 − 公共核心",
            }
        colors = dict(zip(list(names.values())[:3], ("#146456", "#207BA1", "#BA5335"), strict=True))
        for m, r in results.items():
            for key, label in names.items():
                d = r[key]
                if label in colors:
                    data.append({"模型": NAMES[m], "序列": label, "ΔF1": 100 * d["mean"]})
                rows.append(
                    {
                        "模型": NAMES[m],
                        "比较": label,
                        "ΔF1": 100 * d["mean"],
                        "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]",
                        "改善": d["gain"],
                        "变差": d["loss"],
                        "校正 p": f"{d['holm']:.4g}" if "holm" in d else "—",
                    }
                )
    elif stage == "same-paper":
        caption = (
            "同一篇论文中，让每个问题恰好充当另一个问题的供体。每层每头保留 256 个正文位置。"
            "首字母决定每个位置留下多少份，次字母决定哪些头读取它。D 为供体，Q 为本题。"
            "比较使用 384 篇论文的 1,419 题。"
        )
        labels = {"on_donor": "DQ − DD", "on_question": "QQ − QD", "assignment": "头分配平均贡献"}
        colors = dict(zip(labels.values(), ("#146456", "#207BA1", "#BA5335"), strict=True))
        for m, r in results.items():
            for key, name in (
                labels
                | {
                    "counts": "副本数平均贡献",
                    "total": "QQ − DD",
                    "interaction": "两次分配效应之差",
                }
            ).items():
                d = r[key]
                if key in labels:
                    data.append({"模型": NAMES[m], "序列": name, "ΔF1": 100 * d["mean"]})
                rows.append(
                    {
                        "模型": NAMES[m],
                        "贡献或差值": name,
                        "ΔF1": 100 * d["mean"],
                        "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]",
                        "同长题数": r["equal_length"],
                        "同长 ΔF1": 100 * d["same"]["mean"],
                        "截断最不利": 100 * d["worst"]["mean"],
                        "校正 p": f"{d['holm']:.4g}" if "holm" in d else "—",
                    }
                )
    elif stage.startswith(("factors-", "extended-")):
        budget = 256 if stage.endswith(("-hotpotqa", "-2wikimqa", "-wide")) else 64
        caption = f"同一份预填，K={budget}。每次替换一个决定的评分来源，从替代问题 D 切换到真实问题 Q。三个贡献按全部六种顺序平均。"
        if stage == "factors-rank":
            caption += "两端按原始分数选位，中间步骤最小化各头保留位置的名次之和。"
        if stage.startswith("extended-"):
            caption += "回答上限为 128 词元。"
        labels = {"support": "位置集合", "copies": "副本数", "assignment": "头分配"}
        colors = dict(zip(labels.values(), ("#146456", "#207BA1", "#BA5335"), strict=True))
        for m, r in results.items():
            for key, name in (
                labels | {"on_DD": "DDQ − DDD", "on_QQ": "QQQ − QQD", "total": "QQQ − DDD"}
            ).items():
                d = r[key]
                if key in labels:
                    data.append({"模型": NAMES[m], "序列": name, "ΔF1": 100 * d["mean"]})
                rows.append(
                    {
                        "模型": NAMES[m],
                        "贡献或差值": name,
                        "ΔF1": 100 * d["mean"],
                        "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]",
                        "同长题数": r["equal_length"],
                        "同长 ΔF1": 100 * d["same"]["mean"],
                        "ΔEM": 100 * d["em"]["mean"],
                        "截断最不利": 100 * d["worst"]["mean"],
                        "校正 p": f"{d['holm']:.4g}" if "holm" in d else "—",
                    }
                )
    elif stage.startswith("budgets-"):
        caption = "每层每头从正文选取 K 个位置。差值是逐头减去同层轮换。随机对照逐题逐层抽取无固定点的置换。"
        colors = {
            "问题 K64": "#124D43",
            "问题 K256": "#248576",
            "问题 K512": "#65AC9C",
            "复述 K64": "#8B361B",
            "复述 K256": "#BF592F",
            "复述 K512": "#D59269",
        }
        for m, r in results.items():
            for key, label in (("question", "问题"), ("replay", "复述")):
                for k in (64, 256, 512):
                    d = r[f"{key}_{k}"]
                    name = f"{label} K{k}"
                    data.append({"模型": NAMES[m], "序列": name, "ΔF1": 100 * d["mean"]})
                    rows.append(
                        {
                            "模型": NAMES[m],
                            "选位": name,
                            "逐头 F1": 100 * d["a"],
                            "轮换 F1": 100 * d["b"],
                            "ΔF1": 100 * d["mean"],
                            "95% 区间": f"[{d['lo'] * 100:.2f}, {d['hi'] * 100:.2f}]",
                            "随机对照 ΔF1": 100 * d["random"]["mean"] if "random" in d else None,
                            "正文并集 %": 100 * d["coverage"]["body"],
                            "完整覆盖支撑段 %": 100 * d["coverage"]["all_support"],
                        }
                    )
    else:
        caption = "固定供体头、换入和换出的每个位置。差值为低敏感头受影响时的 F1 减去高敏感头受影响时的 F1。严格约束要求低敏感头损失更多注意力与平滑分数。"
        colors = {"仅匹配进出词": "#207BA1", "加注意力约束": "#146456"}
        orientation = stage.startswith("orientation-")
        if orientation:
            caption = "同层取置换和逆置换，逐位置换出数相同。低误差减高误差为正时，局部注意力输出变化大的一侧最终 F1 更低。主比较要求低误差侧的两种概率损失都更大。"
            colors = {
                "仅匹配位置改动": "#207BA1",
                "两种成本差不超过 2%": "#8967AC",
                "低误差侧成本更高": "#146456",
            }
        for m, r in results.items():
            settings = ("free", "tight", "strict") if orientation else ("free", "strict")
            for key, label in zip(settings, colors, strict=True):
                d = r[key]
                data.append({"模型": NAMES[m], "序列": label, "ΔF1": 100 * d["mean"]})
                rows.append(
                    {
                        "模型": NAMES[m],
                        "筛选条件": label,
                        "ΔF1": 100 * d["mean"],
                        "95% 区间": f"[{d['lo'] * 100:.2f}, {d['hi'] * 100:.2f}]",
                        "实际换位层数": d["active"],
                        "替换比例 %": 100 * d["moved"],
                        "对照概率损失 %": 100 * d["attention"]["a"],
                        "敏感概率损失 %": 100 * d["attention"]["b"],
                        "校正 p": f"{d['holm']:.4g}" if "holm" in d else "—",
                        **({"局部误差未解释 %": 100 * r["unexplained"]} if orientation else {}),
                    }
                )
    title, measure = ("每词元的配对对数概率差", "Δ nat") if likelihood else ("配对 F1 差", "ΔF1")
    with dashboard_section(title, caption=caption):
        plot(data, measure, colors, EXTRA[stage] + " 的" + title)
    with dashboard_section(
        "估计值与 95% 区间",
        caption="按子问题连通分量或文档整组重抽 10,000 次，层和头仅是干预单位。",
    ):
        st.dataframe(
            pd.DataFrame(rows).round(3 if likelihood else 2), hide_index=True, width="stretch"
        )
    if stage == "papers":
        with dashboard_section(
            "按标注是否可答分组",
            caption="分组由全部人工标注决定。弃答要求规范化后整条回答为 Unanswerable。",
        ):
            table = []
            for k, label in names.items():
                row = {"设置": label}
                for kind, group_label in [
                    ("answerable", "可答"),
                    ("unanswerable", "不可答"),
                    ("mixed", "有分歧"),
                ]:
                    rec = r["groups"][kind]
                    row[f"{group_label} F1（{rec['questions']} 题）"] = 100 * rec[k]["f1"]
                    row[group_label + "弃答 %"] = 100 * rec[k]["abstain"]
                table.append(row)
            st.dataframe(pd.DataFrame(table).round(2), hide_index=True, width="stretch")
        raw_path = ROOT / "compare" / "paper-hard-inference.json"
        if raw_path.is_file():
            baseline = next(iter(read(raw_path).values()))
            raw_labels = {
                "stride": "等距 · 长短头",
                "short_replay": "复述 · 长短头",
                "short_swap": "复述轮换 · 长短头",
                "even_replay": "复述 · 均分",
                "even_swap": "复述轮换 · 均分",
            }
            with dashboard_section(
                "建缓存时不看问题，全部头只保留原文",
                caption="长短头逐头匹配 144 头混合表示的长度，均分只匹配总量。每种复述另在等长组内轮换位置。差值为混合表示减去各项。",
            ):
                table = []
                for key, label in raw_labels.items():
                    effect = baseline[key]
                    stats = baseline["means"][key]
                    table.append(
                        {
                            "原文选位": label,
                            "F1": 100 * stats["f1"],
                            "ΔF1": 100 * effect["mean"],
                            "95% 区间": f"[{100 * effect['lo']:.2f}, {100 * effect['hi']:.2f}]",
                            "校正 p": f"{effect['holm']:.4g}" if "holm" in effect else "—",
                            "有效 MiB/篇": stats["prefix_mib"],
                            "实存 MiB/篇": stats["stored_mib"],
                            "未结束题数": stats["capped"],
                        }
                    )
                st.dataframe(pd.DataFrame(table).round(2), hide_index=True, width="stretch")
                effects = []
                for key, label in (("short", "长短头"), ("even", "均分")):
                    d = baseline["rotations"][key]
                    effects.append(
                        f"{label} {100 * d['mean']:+.2f} [{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]"
                    )
                st.caption("复述原配减轮换的 F1 及 95% 区间  " + "，".join(effects))
        extra = ROOT / "compare" / "cascade-inference.json"
        if extra.is_file():
            kernel = next(iter(read(extra).values()))
            with dashboard_section(
                "按文档末尾拆分共享前缀",
                caption="文档单独存储一份，每题另存后缀。ΔF1 为分段读出减整页读出，节省量相对同一选头设置的实际分页缓存。",
            ):
                table = []
                for k, d in kernel["kernels"].items():
                    effect = d["f1"]
                    table.append(
                        {
                            "策略": names[k],
                            "整页 MiB/篇": d["stored"]["b"],
                            "分段 MiB/篇": d["stored"]["a"],
                            "存储减少 %": 100 * d["savings"]["mean"],
                            "逐字相同": d["strings"],
                            "停止相同": d["stops"],
                            "ΔF1": 100 * effect["mean"],
                            "95% 区间": f"[{100 * effect['lo']:.2f}, {100 * effect['hi']:.2f}]",
                        }
                    )
                st.dataframe(pd.DataFrame(table).round(2), hide_index=True, width="stretch")
        reuse = {"分页": r["reuse_success"]}
        if extra.is_file():
            reuse["分段"] = kernel["reuse_success"]
        with dashboard_section(
            "同一篇论文的多次提问",
            caption=f"保留同一篇中至少两道标注一致可答的题，共 {reuse['分页']['papers']} 篇。损失与新增按论文计，比较 144 头相对全原文。保留率仅在原先至少答对一题的论文里计算。",
        ):
            table = []
            for label, record in reuse.items():
                for f in ("1.0", "0.5"):
                    d = record[f]
                    p = d["preserved"]
                    table.append(
                        {
                            "读出": label,
                            "成功标准": f"F1 ≥ {f}",
                            "原有成功论文": d["eligible"],
                            "全保留 %": 100 * p["mean"],
                            "95% 区间": f"[{100 * p['lo']:.1f}, {100 * p['hi']:.1f}]",
                            "仅损失": d["loss_only"],
                            "仅新增": d["gain_only"],
                            "同时增减": d["both"],
                            "无变化": d["unchanged"],
                            "损失题数": d["lost"],
                            "其中转弃答": d["to_abstain"],
                            "新增题数": d["gained"],
                        }
                    )
            st.dataframe(pd.DataFrame(table).round(2), hide_index=True, width="stretch")
        with dashboard_section("同一问题的回答"):
            samples = qa_rows(ROOT / "eval" / "papers")
            idx = st.selectbox(
                "问题与论文",
                range(len(samples)),
                format_func=lambda j: f"{samples[j]['document_id']} · {samples[j]['question']}",
            )
            row = samples[idx]
            st.write(row["question"])
            st.caption("参考答案  " + " / ".join(a["answer"] for a in row["references"]))
            variants = {"分页": row["results"]}
            if raw_path.is_file():
                names = names | raw_labels
                raw = qa_rows(ROOT / "eval" / "paper-hard")[idx]["results"]
                variants["原文选位"] = {k: raw[k] for k in raw_labels}
            if extra.is_file():
                variants["分段"] = qa_rows(ROOT / "eval" / "cascade")[idx]["results"]
            st.dataframe(
                [
                    {
                        "读出": label,
                        "策略": names[k],
                        "回答": d["prediction"],
                        "F1": round(100 * d["f1"], 2),
                        "匹配类型": d["kind"],
                        "弃答": d["abstain"],
                        "正常结束": d["done"],
                    }
                    for label, entries in variants.items()
                    for k, d in entries.items()
                ],
                hide_index=True,
                width="stretch",
            )
        return
    if likelihood:
        with dashboard_section(
            "轮换造成的损失",
            caption="前两项固定相应轨迹的问题状态，在完整文档上重算保留量差。移出原配概率以实际可见的原配正文为分母，只计算移出的副本。",
        ):
            st.dataframe(pd.DataFrame(trajectories).round(3), hide_index=True, width="stretch")
    if stage.startswith("partition-"):
        with dashboard_section(
            "每层覆盖和预测表现",
            caption="正文和支撑词元的覆盖均先在每层统计，再对层和题目取平均。槽改变率与 Q 比较。前缀 KV 百分比含固定指令，按有效长度计算。",
        ):
            labels = {
                "Q": "本题 Q",
                "D": "供题 D",
                "R": "复述 R",
                "block": "连续分段",
                "stripe": "交错",
                "random": "随机",
                "free_Q": "自由 Q",
                "free_D": "自由 D",
                "free_R": "自由 R",
            }
            cells = [
                {
                    "模型": NAMES[m],
                    "分配": desc,
                    "F1": 100 * r["cells"][k]["f1"],
                    "EM": 100 * r["cells"][k]["em"],
                    "完结 %": 100 * r["cells"][k]["done"],
                    "正文 %": 100 * r["cells"][k]["fraction"],
                    "支撑词元 %": 100 * r["cells"][k]["support_layer"],
                    "注意力 %": 100 * r["cells"][k]["attention"],
                    "槽改变 %": 100 * r["cells"][k]["changed"],
                    "前缀 KV %": 100 * r["prefix_ratio"],
                }
                for m, r in results.items()
                for k, desc in labels.items()
            ]
            st.dataframe(pd.DataFrame(cells).round(2), hide_index=True, width="stretch")
    if stage.startswith("coverage-"):
        with dashboard_section(
            "收紧最低保留比例的代价",
            caption="按题平均，每层分别限定旧位置最多丢失的比例。选位分数按预存候选的分数总和归一。下界为相对自由重选的单侧 95% 簇自助下界，已作八项联合校正。",
        ):
            detail = []
            for m, r in results.items():
                for key, label in (
                    ("free", "自由重选"),
                    ("drop20", "可丢 20%"),
                    ("drop10", "可丢 10%"),
                    ("drop5", "可丢 5%"),
                    ("drop0", "保全"),
                    ("anchor", "轻量"),
                ):
                    d = r["means"][key]
                    effect = {"drop0": "free", "drop10": "relax"}.get(key)
                    detail.append(
                        {
                            "模型": NAMES[m],
                            "选择": label,
                            "丢失 %": 100 * d["loss"],
                            "新增位置": d["extra"],
                            "选位分数 %": 100 * d["retained"],
                            "F1": 100 * d["f1"],
                            "自然结束 %": 100 * d["done"],
                            "联合下界": 100 * r[effect]["family_lower"] if effect else None,
                        }
                    )
            st.dataframe(pd.DataFrame(detail).round(2), hide_index=True, width="stretch")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "模型": NAMES[m],
                            "题数": r["questions"],
                            "候选 MiB": r["store_kv_bytes"] / 2**20,
                            "索引 MiB": r["index_bytes"] / 2**20,
                            "读取 MiB": r["means"]["free"]["kv_bytes"] / 2**20,
                            "问题打分 ms": 1000 * r["score_seconds"],
                            "四档求解 ms": 1000 * r["path_seconds"],
                            "轻量 ms": 1000 * r["anchor_seconds"],
                        }
                        for m, r in results.items()
                    ]
                ).round(3),
                hide_index=True,
                width="stretch",
            )
    if stage.startswith("spare-"):
        with dashboard_section(
            "预存投影能支持多少改变",
            caption="原复述位置的备选投影必须由另一头预先存好。能单独换出要求存在一次合法分配把该项换走。所有条目可能无法同时换出。",
        ):
            info = [
                {
                    "模型": NAMES[m],
                    "有备选 %": 100 * r["alternative"],
                    "能单独换出 %": 100 * r["reachable"],
                    "同时最多换出 %": 100 * r["means"]["far"]["changed"],
                    "按问题实际换出 %": 100 * r["means"]["fixed"]["changed"],
                    "候选不同题数": r["changed_store"],
                    "分配 ms/题": 1000 * r["assign_seconds"],
                    "KV MiB": r["store_kv_bytes"] / 2**20,
                    "位置与标记 MiB": (r["positions_bytes"] + r["membership_bytes"]) / 2**20,
                }
                for m, r in results.items()
            ]
            st.dataframe(pd.DataFrame(info).round(3), hide_index=True, width="stretch")
    if stage.startswith("scale-"):
        with dashboard_section(
            "八种分配",
            caption="三个字母依次决定位置集合、每位置副本数、最后的头分配。Q 代表本题，D 代表供题。",
        ):
            info = [
                {
                    "条件": k,
                    "F1": 100 * d["f1"],
                    "EM": 100 * d["em"],
                    "正常停止 %": 100 * d["done"],
                    "保留注意力 %": 100 * d["attention"],
                    "每层位置数": d["support"],
                    "槽位变化 %": 100 * d["changed"],
                }
                for k, d in results["Qwen3-32B"]["cells"].items()
            ]
            st.dataframe(pd.DataFrame(info).round(2), hide_index=True, width="stretch")
    if stage.startswith("candidate-"):
        with dashboard_section(
            "预存与读题开销",
            caption="每题原文坐标、投影及归属标记单列。读题峰值为相对原候选的额外分配，按批量均摊。重排时间对应每层每对保持副本数的方案，独立筛选直接按头取前 256 项。",
        ):
            stats = []
            for m, r in results.items():
                mem = r["candidate_bytes"]
                t = r["selection_seconds"]
                for which, label in (("solo", "独立"), ("joint", "成对")):
                    aux = (
                        mem[which + "_index"]
                        + mem["lengths"]
                        + (mem["joint_mask"] if which == "joint" else 0)
                    )
                    stats.append(
                        {
                            "模型": NAMES[m],
                            "存法": label,
                            "预存 KV MiB": mem[which + "_kv"] / 2**20,
                            "坐标与归属 MiB": aux / 2**20,
                            "作答 KV MiB": r["means"]["RR"]["kv_bytes"] / 2**20,
                            "读题峰值增量 MiB": mem[which + "_score_peak"] / 2**20,
                            "读题 ms": 1000 * t[which + "_score"],
                            "分配 ms": 1000 * t[which + "_pick"],
                        }
                    )
            st.dataframe(pd.DataFrame(stats).round(3), hide_index=True, width="stretch")
    if stage.startswith(("candidate-", "visibility-")):
        with dashboard_section(
            "各条件实际作答和位置变化",
            caption="以原复述选择为基准。换位率按头计算，副本迁移率汇总每个头对在同一位置留下的份数后计算。全读条件的分母为 512，其余为 256。",
        ):
            cells = [
                {
                    "模型": NAMES[m],
                    "条件": name,
                    "F1": 100 * d["f1"],
                    "正常结束 %": 100 * d["done"],
                    "按头换位 %": 100 * d["changed"],
                    "头对副本迁移 %": 100 * d["moved"],
                }
                for m, r in results.items()
                for name, d in r["means"].items()
                if "moved" in d
            ]
            st.dataframe(pd.DataFrame(cells).round(2), hide_index=True, width="stretch")
    if stage.startswith(("smoothing-", "removal-")):
        with dashboard_section(
            "同题 15 种掩码" if stage.startswith("smoothing-") else "同题 8 种掩码",
            caption="槽改变率与该掩码首字母对应的原配比较。支撑段覆盖率统计在任意层和头中出现过的支撑词元。",
        ):
            cells = [
                {
                    "模型": NAMES[m],
                    "策略": name,
                    "F1": 100 * d["f1"],
                    "EM": 100 * d["em"],
                    "完结 %": 100 * d["done"],
                    "注意力 %": 100 * d["attention"],
                    "每层位置数": d["support"],
                    "槽改变 %": 100 * d["changed"],
                    **({"相对平方误差 %": 100 * d["error"]} if "error" in d else {}),
                    "支撑段覆盖 %": 100 * d["support_union"],
                    "全部覆盖题 %": 100 * d["all_support"],
                }
                for m, r in results.items()
                for name, d in r["cells"].items()
            ]
            st.dataframe(pd.DataFrame(cells).round(2), hide_index=True, width="stretch")
    if stage.startswith("template-"):
        with dashboard_section(
            "问题到来前的缓存构建",
            caption="每题作答缓存只统计物化的前缀 K、V。时间为整组输入的总秒数，未计预填，RT 分配含求解和跨设备传输。",
        ):
            stats = [
                {
                    "模型": NAMES[m],
                    "模板词元": r["probe_length"],
                    "KV MiB": r["kv_bytes"] / 2**20,
                    "复述": r["seconds"]["replay"],
                    "模板": r["seconds"]["template"],
                    "RT 分配": r["seconds"]["assignment"],
                    "RT 重排 %": 100 * r["means"]["RT"]["changed"],
                    "RT 正常停止 %": 100 * r["means"]["RT"]["done"],
                }
                for m, r in results.items()
            ]
            st.dataframe(pd.DataFrame(stats).round(2), hide_index=True, width="stretch")
    if stage.startswith("minimax-"):
        with dashboard_section(
            "每层最坏排名亏空",
            caption="正文位置副本数和每头容量不变。前后两栏为普通排名解与最小亏空解的层均最坏亏空。优化器计时仅含第二次 CPU 求解。",
        ):
            table = []
            for m, r in results.items():
                for side in ("DDQ", "QQD"):
                    d = r[side]
                    table.append(
                        {
                            "模型": NAMES[m],
                            "目标": side,
                            "可变配额": d["quota"]["mean"],
                            "优化前": d["before"]["mean"],
                            "优化后": d["after"]["mean"],
                            "改善层 %": 100 * d["improved"]["mean"],
                            "改动槽 %": 100 * d["swaps"]["mean"],
                            "优化器秒": d["solver_seconds"],
                            "总排名 F1": 100 * r["means"]["rank_" + side]["f1"],
                            "最小亏空 F1": 100 * r["means"]["minimax_" + side]["f1"],
                        }
                    )
            st.dataframe(pd.DataFrame(table).round(2), hide_index=True, width="stretch")
    if stage.startswith("margin-"):
        with dashboard_section(
            "首词改变与完整答案",
            caption="首词与答案均和原配比较。间距是原配前两名的 logit 之差，其他条件仍用原来两个词元。",
        ):
            changes = []
            estimates = []
            for m, r in results.items():
                d = r["flip"]
                estimates.append(
                    {
                        "模型": NAMES[m],
                        "活跃题": r["active"],
                        "首词改变率 B − H（百分点）": 100 * d["mean"],
                        "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]",
                        "校正 p": f"{d['holm']:.4g}",
                        "最大损失比": r.get("largest_ratio"),
                    }
                )
                for k, name in policies.items():
                    z = r["means"][k]
                    changes.append(
                        {
                            "模型": NAMES[m],
                            "条件": name,
                            "F1": 100 * z["f1"],
                            "首词改变 %": 100 * z["flip"],
                            "回答改变 %": 100 * z["changed"],
                            "F1 改变 %": 100 * z["score"],
                            "正常结束 %": 100 * z["done"],
                            "平均间距": z["gap"],
                        }
                    )
            st.dataframe(pd.DataFrame(estimates).round(4), hide_index=True, width="stretch")
            st.dataframe(pd.DataFrame(changes).round(2), hide_index=True, width="stretch")
        with dashboard_section(
            "净变化背后的逐题得失",
            caption="按原配的首词是否变化分解题数。文字不同以评测规范化后为准。绝对变化是逐题 F1 差的绝对值对全体题求平均。B 减 H 的区间按同一批题簇重抽。",
        ):
            impact = []
            breakdown = []
            for m, r in results.items():
                t = r["turnover"]
                d = t["absolute"]
                impact.append(
                    {
                        "模型": NAMES[m],
                        "B 绝对变化": 100 * d["a"],
                        "H 绝对变化": 100 * d["b"],
                        "差值": 100 * d["mean"],
                        "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]",
                        "原配、B、H 均结束": t["both_ended"],
                    }
                )
                for key, label in (("bounded", "B"), ("heavy", "H")):
                    a = t[key]
                    p = a["parts"]
                    breakdown.append(
                        {
                            "模型": NAMES[m],
                            "交换": label,
                            "首词改变": a["first"],
                            "原文相同": p["identical"],
                            "仅格式不同": p["format"],
                            "文字不同且同分": p["equal_score"],
                            "其中均零分": a["both_zero"],
                            "首词变且提分": p["improved"],
                            "首词变且降分": p["worse"],
                            "首词相同但分数改变": a["later"],
                            "新增 EM": a["em_gains"],
                            "丢失 EM": a["em_losses"],
                        }
                    )
            st.dataframe(pd.DataFrame(impact).round(2), hide_index=True, width="stretch")
            st.dataframe(pd.DataFrame(breakdown), hide_index=True, width="stretch")
    if stage == "first-token-dev":
        with dashboard_section(
            "首词一致与差值来源",
            caption="一致与不一致两组分别对另一组的差值置零，分母均为全部题数，相加得到总差值。",
        ):
            contributions = []
            for m, r in results.items():
                for key, label in (
                    ("RN", "轮换到原配"),
                    ("NF", "原配到完整"),
                    ("RF", "轮换到完整"),
                ):
                    d = r[key + "_agreement"]
                    contributions.append(
                        {
                            "模型": NAMES[m],
                            "比较": label,
                            "首词相同题数": d["n"],
                            "首词相同 %": 100 * d["n"] / r["questions"],
                            "相同组贡献": 100 * d["same"]["mean"],
                            "不同组贡献": 100 * d["different"]["mean"],
                            "总 ΔF1": 100 * r[key + "_total"]["mean"],
                        }
                    )
            st.dataframe(pd.DataFrame(contributions).round(2), hide_index=True, width="stretch")
    if stage.startswith("dominated-"):
        with dashboard_section(
            "首词分布与交换次数",
            caption="KL 用完整读出作参考，单位为 nat。各条件的平均值涵盖未触发交换的题。损失列按实际交换的题取中位数，单位为百万分之一的注意力概率。",
        ):
            outcomes = []
            for m, r in results.items():
                for k, title in (
                    ("joint", "按 KV 头"),
                    ("heads", "按查询头"),
                    ("rows", "逐行"),
                    ("random", "合格随机"),
                ):
                    d = r[k]
                    outcomes.append(
                        {
                            "模型": NAMES[m],
                            "限制": title,
                            "有交换": d["swaps"],
                            "F1 上升": d["gains"],
                            "F1 下降": d["losses"],
                            "原配 KL": r["means"]["native"]["kl"],
                            "交换 KL": r["means"][k]["kl"],
                            "最小 KV 头损失": 1e6 * d["moves"]["common_drop"]["median"]
                            if d["swaps"]
                            else None,
                            "最小查询头损失": 1e6 * d["moves"]["group_drop"]["median"]
                            if d["swaps"]
                            else None,
                        }
                    )
            st.dataframe(pd.DataFrame(outcomes).round(3), hide_index=True, width="stretch")
    if stage.startswith("edits-"):
        with dashboard_section(
            "首词分布对实际交换的响应",
            caption="切线项衡量按实际 logit 变化线性估计的 KL 差。方向变号指切线项非负。过冲指方向正确，但加上非负的曲率项后实测 KL 未降。各列按题统计。",
        ):
            table = []
            for m, r in results.items():
                for key in ("one", "four", "sixteen"):
                    x = r["means"][key]
                    y = r[key]["finite_response"]
                    table.append(
                        {
                            "模型": NAMES[m],
                            "每题改动 KV": x["changed"],
                            "预计 ΔKL": x["predicted"],
                            "切线项": x["tangent"],
                            "曲率项": x["curvature"],
                            "实测 ΔKL": r[key]["kl"]["mean"],
                            "有交换": y["active"],
                            "方向变号": y["wrong_direction"],
                            "过冲": y["overshoot"],
                            "实测改善": y["improved"],
                            "首词改变 %": 100 * (1 - x["same_native"]),
                        }
                    )
            st.dataframe(pd.DataFrame(table).round(4), hide_index=True, width="stretch")
    if stage in ("factors-rank", "factors-wide") or stage.startswith("extended-"):
        description = {
            "factors-rank": "头内排名减平滑分数，两个端点的答案不变。",
            "factors-wide": "每头 256 槽减 64 槽，两个预算使用同一替代题。增益差为固定 DD 的收益减去固定 QQ 的收益。",
        }
        with dashboard_section(
            "相对原始三项估计的变化",
            caption=description.get(
                stage, "128 词元减 32 词元，逐题核对前 32 词元的解码与停止标志。"
            ),
        ):
            diffs = []
            contrasts = {
                "support": "位置集合",
                "copies": "副本数",
                "assignment": "头分配",
                "on_DD": "DDQ − DDD",
                "on_QQ": "QQQ − QQD",
                "total": "QQQ − DDD",
            }
            if stage == "factors-wide":
                contrasts["gap"] = "增益差"
            for m, r in results.items():
                for key, label in contrasts.items():
                    d = r[key]["change"]
                    diffs.append(
                        {
                            "模型": NAMES[m],
                            "贡献或差值": label,
                            "变化": 100 * d["mean"],
                            "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]",
                            "校正 p": f"{d['holm']:.4g}" if "holm" in d else "—",
                            **({"联合校正 p": f"{d['all_holm']:.4g}"} if "all_holm" in d else {}),
                        }
                    )
            st.dataframe(pd.DataFrame(diffs).round(2), hide_index=True, width="stretch")
    if stage.startswith(("factors-", "extended-")):
        with dashboard_section(
            "位置集合和副本规则分别如何影响头分配收益",
            caption="DD 到 QQ 各列固定位置与副本数，比较本题分配相对供体分配的 F1 增量。换集合和换副本规则两列分别把一项从 D 换到 Q，测量增量的变化，对另一项等权平均。两列之差等于 QD 减 DQ。区间为逐项配对估计。",
        ):
            shifts = []
            for m, r in results.items():
                d = r["interaction_gap"]
                shifts.append(
                    {
                        "模型": NAMES[m],
                        **{k: 100 * r["on_" + k]["mean"] for k in ("DD", "DQ", "QD", "QQ")},
                        "换集合": 100 * r["support_assignment"]["mean"],
                        "换副本规则": 100 * r["copies_assignment"]["mean"],
                        "两者之差": 100 * d["mean"],
                        "95% 区间": f"[{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]",
                    }
                )
            st.dataframe(pd.DataFrame(shifts).round(2), hide_index=True, width="stretch")
        with dashboard_section(
            "八种受控选择的生成效果",
            caption="三个字母依次决定当前层保留哪些位置、每个位置有几份、哪些头读取这些副本。D 只用于评分，最终始终回答真实问题。",
        ):
            cells = [
                {
                    "模型": NAMES[m],
                    "选择器": name,
                    "F1": 100 * d["f1"],
                    "EM": 100 * d["em"],
                    "正常结束 %": 100 * d["done"],
                    "每层非零位置": d["support"],
                    "重新分配副本 %": 100 * d["copies_changed"],
                    "改变槽 %": 100 * d["changed"],
                    "保留注意力 %": 100 * d["attention"],
                }
                for m, r in results.items()
                for name, d in r["cells"].items()
            ]
            st.dataframe(pd.DataFrame(cells).round(2), hide_index=True, width="stretch")
        with dashboard_section(
            "固定集合与副本数后，问题分数还剩多少差异",
            caption="随机重排包含固定点。Q 和 D 的优势是各自分配保留的真实问题目标分数减去随机重排期望，单位为总分的百分点。分数期望只评价选位规则。",
        ):
            table = [
                {
                    "模型": NAMES[m],
                    "集合与副本": key,
                    "Q 优势": 100 * d["q_advantage"],
                    "D 优势": 100 * d["d_advantage"],
                    "优势比 D/Q %": 100 * d["d_fraction"],
                    "两者差异槽 %": 100 * d["change"],
                    "随机改动槽 %": 100 * d["random_change"],
                }
                for m, r in results.items()
                for key, d in r["margins"].items()
            ]
            st.dataframe(pd.DataFrame(table).round(2), hide_index=True, width="stretch")
    if stage.startswith("budgets-"):
        with dashboard_section(
            "问题选位相对复述选位的收益",
            caption="Q 为题目评分，R 为文档复述评分。第一位决定每个位置保留几份，第二位决定分给哪些头。交叉策略按第二项的总分优化。两个贡献对切换顺序取平均，合计为 QQ 减 RR。",
        ):
            effects = []
            cells = []
            for m, r in results.items():
                for k in (64, 256):
                    d = r[f"cross_{k}"]
                    cells.append(
                        {
                            "模型": NAMES[m],
                            "K": k,
                            **{key + " F1": 100 * d[key]["f1"] for key in ("RR", "RQ", "QR", "QQ")},
                            "RQ 换位 %": 100 * d["RQ"]["changed"],
                            "QR 换位 %": 100 * d["QR"]["changed"],
                        }
                    )
                    for name, label in (
                        ("on_replay", "固定复述副本"),
                        ("on_question", "固定问题副本"),
                        ("allocation", "头分配贡献"),
                        ("multiplicity", "副本贡献"),
                        ("interaction", "交互项"),
                        ("total", "总差"),
                    ):
                        v = d[name]
                        effects.append(
                            {
                                "模型": NAMES[m],
                                "K": k,
                                "比较": label,
                                "ΔF1": 100 * v["mean"],
                                "95% 区间": f"[{100 * v['lo']:.2f}, {100 * v['hi']:.2f}]",
                                "ΔEM": 100 * v["em"]["mean"],
                                "截断最不利": 100 * v["worst"]["mean"],
                                "校正 p": f"{v['holm']:.4g}" if "holm" in v else "—",
                            }
                        )
            st.dataframe(pd.DataFrame(cells).round(2), hide_index=True, width="stretch")
            st.dataframe(pd.DataFrame(effects).round(2), hide_index=True, width="stretch")
    if stage in ("joint", "storage"):
        with dashboard_section(
            "两题的投影并集与作答质量",
            caption="并集仅计逐层逐头、去重后的正文 KV，以一份每头 256 个位置的缓存为 100%。每道题保留份额相对本题原配的差为亏空。",
        ):
            cells = [
                {
                    "模型": NAMES[m],
                    "条件": k,
                    "F1": 100 * v["f1"],
                    "停止 %": 100 * v["done"],
                    "每题每头": int(v["quota"]),
                    "并集 %": 100 * v["union"],
                    "平均亏空 %": 100 * v["loss"],
                    "题对较大亏空 %": 100 * v["worst"],
                    "相对总和改动 %": 100 * v["change"],
                }
                for m, r in results.items()
                for k, v in r["means"].items()
            ]
            st.dataframe(pd.DataFrame(cells).round(3), hide_index=True, width="stretch")
            for m, r in results.items():
                if stage == "storage":
                    d = r["diagnostics"]
                    st.caption(
                        f"{NAMES[m]} · 每头均分 64 时的上限是 320，全局方案平均有 {100 * d['over_heads64']:.1f}% 的头超过该值。并集相对各自原配每题对节约 {100 * r['size_saving']['mean']:.2f} 个单份缓存百分点。"
                    )
                    continue
                st.caption(
                    f"{NAMES[m]} · Fair 全部题对的最优性差距上界最大为 {100 * r['max_gap']:.6f} 个百分点。Ranks 平均共同前缀深度 {r['mean_depth']:.1f}。"
                )
    if stage == "same-paper":
        with dashboard_section(
            "同篇问题的四种组合",
            caption="每个条件对应同一批 1,419 题。另有 32 篇仅一题，逐题记录只含全原文和 QQ。",
        ):
            cells = [
                {
                    "模型": NAMES[m],
                    "条件": key,
                    "F1": 100 * d["f1"],
                    "正常结束 %": 100 * d["done"],
                    "弃答 %": 100 * d["abstain"],
                    "改动槽 %": 100 * d["changed"] if key != "full" else None,
                    "保留注意力 %": 100 * d["attention"] if key != "full" else None,
                }
                for m, r in results.items()
                for key, d in r["means"].items()
            ]
            st.dataframe(pd.DataFrame(cells).round(2), hide_index=True, width="stretch")
    diagnostic_path = ROOT / "compare" / f"isotonic-{stage.split('-')[0]}.json"
    bounds = (
        read(diagnostic_path)
        if stage in ("budgets-dev", "template-dev") and diagnostic_path.is_file()
        else {}
    )
    if bounds:
        with dashboard_section(
            "同一题下，覆盖与注意力能否解释所有分配",
            caption="每道题单独选择最有利的预测函数，先取它在各分配间最大的 F1 绝对误差，再对题取平均。A 是真实问题在完整前缀上的保留注意力比例，允许误差最小的单调不减映射。反例要求低 A 侧精确答对，高 A 侧 F1 为零，两侧都正常结束。",
        ):
            info = []
            for model, panels in bounds.items():
                for panel, p in panels.items():
                    source, k = panel.split("_")
                    info.append(
                        {
                            "模型": NAMES[model],
                            "副本": "问题" if source == "question" else "复述",
                            "K": int(k),
                            "分配数": len(p["conditions"]),
                            "仅固定量": 100 * p["fixed"]["mean"],
                            "允许 A": 100 * p["A"]["mean"],
                            "95% 区间": f"[{100 * p['A']['lo']:.2f}, {100 * p['A']['hi']:.2f}]",
                            "两边均结束时的下界": 100 * p["A_finished"]["mean"],
                            "反例 ≥0.1 个百分点": p["small_count"],
                            "反例 ≥1 个百分点": p["large_count"],
                        }
                    )
            st.dataframe(pd.DataFrame(info).round(2), hide_index=True, width="stretch")
            with st.expander("只比较原配与交叉分配，两个方向各有多少题"):
                st.caption(
                    "上表在所有分配中找任意一对。这里每题只比较同一对选择器，要求双方正常结束，按保留注意力 A 区分高低。最后两列只计 A 至少相差 1 个百分点的题。"
                )
                pairs = []
                for model, panels in bounds.items():
                    for panel, p in panels.items():
                        source, k = panel.split("_")
                        rec = p["fixed_pair"]
                        pairs.append(
                            {
                                "模型": NAMES[model],
                                "副本": "问题" if source == "question" else "复述",
                                "K": int(k),
                                "均结束": rec["finished"],
                                "相差 ≥1 个百分点": rec["separated"],
                                "低侧全对、高侧零分": rec["lower_exact"],
                                "高侧全对、低侧零分": rec["higher_exact"],
                            }
                        )
                st.dataframe(pd.DataFrame(pairs), hide_index=True, width="stretch")
    with dashboard_section("逐题查看"):
        m = st.selectbox("模型", list(results), format_func=NAMES.get)
        samples = qa_rows(ROOT / "eval" / stage / m)
        selected = None
        if bounds:
            filters = {"all": "全部问题和条件"}
            for panel, p in bounds[m].items():
                if p["large_count"]:
                    source, k = panel.split("_")
                    rule = "问题" if source == "question" else "复述"
                    filters[panel] = (
                        f"{rule}副本 K={k} · 注意力逆序至少 1 个百分点（{p['large_count']} 题）"
                    )
            if len(filters) > 1:
                key = st.selectbox("查看范围", list(filters), format_func=filters.get)
                if key != "all":
                    selected = bounds[m][key]["conditions"]

                    def witness(item):
                        choices = [
                            item["results"][k] for k in selected if item["results"][k]["done"]
                        ]
                        low = min((x["attention"] for x in choices if x["em"] == 1), default=1.0)
                        high = max((x["attention"] for x in choices if x["f1"] == 0), default=0.0)
                        return high - low >= 0.01

                    samples = [item for item in samples if witness(item)]
                    if len(samples) != bounds[m][key]["large_count"]:
                        raise ValueError("逐题反例与汇总数量不符")
        idx = st.selectbox(
            "问题与编号",
            range(len(samples)),
            format_func=lambda j: f"{samples[j]['id']} · {samples[j]['question']}",
        )
        row = samples[idx]
        st.write(row["question"])
        if selected:
            st.caption("参考答案  " + " / ".join(row["references"]))
            display = []
            for k in sorted(selected, key=lambda s: row["results"][s]["attention"]):
                r = row["results"][k]
                display.append(
                    {
                        "条件": k,
                        "保留注意力 %": round(100 * r["attention"], 4),
                        "答案": r["prediction"],
                        "F1": round(100 * r["f1"], 2),
                        "精确匹配": bool(r["em"]),
                        "正常结束": bool(r["done"]),
                    }
                )
            st.dataframe(display, hide_index=True, width="stretch")
            return
        if stage in ("joint", "storage"):
            other = next(q for q in samples if q["id"] == row["donor_id"])
            st.write("配对问题", other["question"])
            for title, question in (("本题", row), ("另一题", other)):
                st.caption(
                    title + "参考答案  " + " / ".join(v["answer"] for v in question["references"])
                )
            st.dataframe(
                [
                    {
                        "条件": key,
                        "本题答案": rec["prediction"],
                        "本题 F1": round(100 * rec["f1"], 2),
                        "另一题答案": other["results"][key]["prediction"],
                        "另一题 F1": round(100 * other["results"][key]["f1"], 2),
                        "并集 %": round(100 * rec["union"], 2),
                    }
                    for key, rec in row["results"].items()
                ],
                hide_index=True,
                width="stretch",
            )
            return
        if stage == "same-paper":
            st.caption("参考答案  " + " / ".join(v["answer"] for v in row["references"]))
            if row["donor_id"] is not None:
                donor = next(d for d in samples if d["id"] == row["donor_id"])
                st.write("同篇供体问题", donor["question"])
                st.caption(
                    f"问题后缀长度为本题 {row['query_tokens']}、供体 {row['donor_length']} 词元。"
                )
            else:
                st.caption("这篇论文只有一个问题。")
            choices = row["results"] | row["exchange"]
            st.dataframe(
                [
                    {
                        "条件": key,
                        "答案": choices[key]["prediction"],
                        "F1": round(choices[key]["f1"] * 100, 2),
                        "正常结束": choices[key]["done"],
                        "弃答": choices[key]["abstain"],
                    }
                    for key in ("full", "DD", "DQ", "QD", "QQ")
                    if key in choices
                ],
                hide_index=True,
                width="stretch",
            )
            return
        st.caption("参考答案  " + " / ".join(row["references"]))
        if stage.startswith("margin-"):
            table = []
            scores = []
            for k, name in policies.items():
                d = row["results"][k]
                table.append(
                    {
                        "条件": name,
                        "首词改变": d["flip"],
                        "间距": d["gap"],
                        "答案": d["prediction"],
                        "F1": 100 * d["f1"],
                        "正常结束": d["done"],
                    }
                )
                s = d["swap"]
                if s:
                    layer, a, b, i, j = s["move"]
                    for head, source, target, loss in (
                        (a, i, j, s["loss"][0]),
                        (b, j, i, s["loss"][1]),
                    ):
                        scores.append(
                            {
                                "条件": name,
                                "层": layer,
                                "头": head,
                                "换出": source,
                                "换入": target,
                                "原始": 1e6 * loss[0],
                                "平滑": 1e6 * loss[1],
                                **{f"查询头 {t}": 1e6 * v for t, v in enumerate(loss[2:])},
                            }
                        )
            st.dataframe(pd.DataFrame(table).round(3), hide_index=True, width="stretch")
            st.caption("各项注意力损失以百万分之一为单位。位置与层从 0 开始，查询头按组内顺序。")
            st.dataframe(pd.DataFrame(scores).round(3), hide_index=True, width="stretch")
            return
        if stage == "first-token-dev":
            st.dataframe(
                [
                    {
                        "首词来源": k[0],
                        "首词 ID": row["first"][k[0]],
                        "读者": k[1],
                        "答案": d["prediction"],
                        "F1": round(100 * d["f1"], 2),
                        "正常结束": d["done"],
                    }
                    for k, d in sorted(row["results"].items())
                ],
                hide_index=True,
                width="stretch",
            )
            return
        if stage.startswith("dominated-"):
            st.caption(
                "位置从 0 开始。最小损失指组内各查询头按有效后缀平均的注意力概率损失的最小值，单位为百万分之一。"
            )
            for k, d in row["results"].items():
                change = d["swap"]
                if change:
                    layer, first, second, i, j = change["move"]
                    st.caption(
                        f"{k} · 第 {layer} 层，头 {first} 在位置 {i} 与头 {second} 的位置 {j} 交换，最小损失 {1e6 * change['group_drop']:.2f}。"
                    )
            st.dataframe(
                [
                    {
                        "条件": k,
                        "答案": d["prediction"],
                        "F1": 100 * d["f1"],
                        "正常结束": d["done"],
                        "首词 KL": d["kl"],
                    }
                    for k, d in row["results"].items()
                ],
                hide_index=True,
                width="stretch",
            )
            return
        if stage.startswith("edits-"):
            pick = row["results"]["selected"]["policy"]
            st.caption(f"首词 KL 选择 {pick}。位置以本题文档前缀首个词元为 0。")
            st.dataframe(
                [
                    {
                        "策略": k,
                        "回答": d["prediction"],
                        "F1": 100 * d["f1"],
                        "EM": 100 * d["em"],
                        "正常结束": d["done"],
                        **({"首词 KL": d["kl"], "改动 KV": d["changed"]} if k != "first" else {}),
                    }
                    for k, d in row["results"].items()
                ],
                hide_index=True,
                width="stretch",
            )
            st.dataframe(
                pd.DataFrame(
                    row["results"]["sixteen"]["moves"],
                    columns=["层", "头 A", "头 B", "A 移出位置", "B 移出位置"],
                ),
                hide_index=True,
                width="stretch",
            )
            return
        if likelihood:
            original = qa_rows(ROOT / "eval" / "alignment-dev64" / m)[idx]
            st.dataframe(
                [
                    {
                        "条件": VIEWS[k][0],
                        "生成答案": original["results"][k]["prediction"],
                        "每词元 log 概率": v["mean_logp"],
                        "首词 log 概率": v["first_logp"],
                        "首词命中": v["first_correct"],
                    }
                    for k, v in row["results"].items()
                ],
                hide_index=True,
                width="stretch",
            )
            return
        if stage.startswith(("factors-", "extended-", "scale-")):
            st.caption(
                f"真实问题后缀 {row['query_tokens']} 个词元，替代问题后缀 {row['donor_length']} 个词元。替代题 {row['donor_id']}"
            )
        if stage.startswith("phases-"):
            st.caption(
                "依次为问题、固定指令、预测答案。N 为逐头，R 为轮换，F 为完整正文，Z 为只保留开头模板。"
            )
        st.dataframe(
            [
                {
                    "条件": k,
                    "答案": v["prediction"],
                    "F1": round(v["f1"] * 100, 2),
                    "EM": 100 * v["em"],
                    "正常结束": v["done"],
                    "前缀槽数": v["slots"],
                }
                for k, v in row["results"].items()
            ],
            hide_index=True,
            width="stretch",
        )


def main():
    st.set_page_config(page_title="KV 选择与读出", layout="wide")
    st.title("KV 选择与读出")
    view = st.radio(
        "实验",
        ["真实问答", "逐层定位", "机制对照", "两表组合", "软记忆展开"],
        horizontal=True,
        label_visibility="collapsed",
    )
    if view == "真实问答":
        natural()
    elif view == "逐层定位":
        layers()
    elif view == "机制对照":
        mechanisms()
    elif view == "两表组合":
        composition()
    else:
        soft_memory()


if __name__ == "__main__":
    main()
