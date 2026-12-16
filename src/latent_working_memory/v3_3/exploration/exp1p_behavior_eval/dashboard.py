"""按运行与题群比较外显行为、干扰梯度和逐题回答。"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

import streamlit as st

# Streamlit 将脚本目录置于首位，须避免同目录 benchmarks.py 遮蔽仓库的 benchmarks 包。
if sys.path[0] == str(Path(__file__).parent):
    sys.path.append(sys.path.pop(0))

from latent_working_memory.dashboard_charts import (
    dashboard_section,
    interactive_bar_chart_spec,
    interactive_line_chart_spec,
    render_vega_chart,
)
from latent_working_memory.dashboard_sidebar import (
    sidebar_checkbox_card,
    sidebar_grouped_selector,
    sidebar_overview_card,
    sidebar_view_card,
)
from latent_working_memory.v3_3.exploration.exp1_collapse_mechanism.dashboard import _hex, _series_hue
from latent_working_memory.v3_3.exploration.exp1p_behavior_eval import EXPERIMENT_ARTIFACT_ROOT
from latent_working_memory.v3_3.exploration.exp1p_behavior_eval.summarize import (
    COHORTS,
    FIDELITY,
    artifact_paths,
    collect,
)


VIEWS = ("总览与退化对比", "干扰梯度曲线", "逐题回答对照")
DASHES = {"full": [1, 0], "text": [6, 4], "slice": [2, 3]}
RATES = {
    "judge_accuracy": "裁判准确率", "abnormal_rate": "异常率",
    "first_eos_rate": "首步 EOS 率", "repetition_rate": "预算复读率",
    "semantic_refusal_rate": "语义拒答率", "template_refusal_rate": "模板拒答率",
    "max_new_tokens_rate": "预算耗尽率",
    "budget_exceeds_window_rate": "预算超窗率", "actual_exceeds_window_rate": "实际超窗率",
}
METRICS = {
    **RATES, "token_f1": "Token F1", "delta_eos": "ΔEOS", "distinct_trigram_ratio": "三元组独特比例",
    "reader_tokens": "输入长度", "reader_window": "读端窗口", "generated_tokens": "生成长度",
    "soft_tokens": "软槽数",
    "history_tokens": "历史长度", "encoder_tokens": "编码长度",
    "effective_compression_ratio": "有效压缩倍数", "extra_score": "附加分",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=EXPERIMENT_ARTIFACT_ROOT)
    return parser.parse_args(argv)


@st.cache_data(show_spinner="正在读取评测结果…", max_entries=2)
def _load(root, signature, include_records):
    return collect(root, include_records=include_records)


def _option_label(option):
    return f"D={option[0]} · {option[1]}"


def _level_key(level):
    return float("inf") if level == "all" else level


def _run_label(c):
    method = c["model"] if c["method"] == "full_context" else c["method"].upper()
    position = "" if c["position"] == "chronological" else f" · {c['position']}"
    return f"{method} {c['compression']} · {c['source']}{position}"


def _select_entries(data, cohort):
    entries = {}
    runs = {}
    for path, item in data["conditions"].items():
        if cohort not in item["cohorts"]:
            continue
        run = str(Path(path).parent)
        c = runs[run] = item["condition"]
        entries[path] = {
            "run": run, "option": (c["distractors"], c["variant"]), "condition": c,
            "stats": item["cohorts"][cohort], "records": item.get("records"),
        }
    labels = {run: _run_label(c) for run, c in runs.items()}
    counts = Counter(labels.values())
    for index, (run, label) in enumerate(labels.items(), 1):
        if counts[label] > 1:
            labels[run] = f"{label} · {runs[run]['model']} (#{index})"
    selected = sidebar_grouped_selector(
        list(runs), title="运行", group_key_fn=lambda r: runs[r]["method"],
        group_label_fn=str.upper, item_label_fn=labels.__getitem__,
        child_label_fn=lambda r: labels[r].removeprefix(runs[r]["method"].upper() + " "),
        key_fn=lambda r: f"run:{r}", help_fn=str, key_prefix="exp1p-run",
        footer_fn=lambda chosen: f"当前选中 · {len(chosen)} / {len(runs)} 个运行",
    )
    if not selected:
        st.info("请勾选至少一个运行。")
        return {}
    visible = {p: e for p, e in entries.items() if e["run"] in selected}
    options = sorted({e["option"] for e in visible.values()},
                     key=lambda o: (_level_key(o[0]), list(DASHES).index(o[1])))
    choices = sidebar_checkbox_card("干扰与变体", options, "option", _option_label, bulk_actions=True)
    if not choices:
        st.info("请勾选至少一个干扰与变体条件。")
        return {}
    return {
        p: {**e, "label": labels[e["run"]]}
        for p, e in sorted(visible.items(), key=lambda kv: (kv[1]["run"], options.index(kv[1]["option"])))
        if e["option"] in choices
    }


def _chart(entries, metric, bars=False):
    title = METRICS[metric]
    points, colors, dashes = [], {}, {}
    groups = defaultdict(list)
    levels = set()
    count = {"judge_accuracy": "judged_samples", "semantic_refusal_rate": "refusal_samples"}.get(
        metric, "samples"
    )
    for e in entries.values():
        value = e["stats"][metric]
        if value is None:
            continue
        d, variant = e["option"]
        series = f"{e['label']} · {variant}"
        levels.add(d)
        points.append({"序列": series, "干扰": f"D={d}", "值": value, "题数": e["stats"][count]})
        if series not in colors:
            c = e["condition"]
            hue = _series_hue(c["method"], c["checkpoint"], c["compression"])
            hue += {"chronological": 0, "front": 0.08, "middle": 0.16, "back": 0.24}[c["position"]]
            lightness = {"full": 0.38, "text": 0.64, "slice": 0.51}[variant]
            colors[series] = _hex(hue, lightness + (0.06 if c["source"] == "oracle" else 0))
            dashes[series] = DASHES[variant]
            groups[e["run"]].append(series)
    order = [f"D={d}" for d in sorted(levels, key=_level_key)]
    y = {"field": "值", "type": "quantitative", "title": None}
    if metric in RATES:
        y.update(scale={"domain": [0, 1]}, axis={"format": ".0%"})
    options = dict(
        x={"field": "干扰", "type": "ordinal", "sort": order, "axis": {"labelAngle": 0}, "title": None},
        y=y, colors=colors, legend_groups=list(groups.values()),
        tooltip=[{"field": "序列"}, {"field": "干扰"}, {"field": "题数"},
                 {"field": "值", "type": "quantitative", "format": ".1%" if metric in RATES else ".4g"}],
    )
    spec = (interactive_bar_chart_spec(**options) if bars else
            interactive_line_chart_spec(**options, dashes=dashes))
    spec["description"] = f"横轴为干扰会话数 D，纵轴为{title}（{metric}）"
    st.markdown(f"**{title}**")
    render_vega_chart(points, spec)


def _panels(entries, metrics, bars=False):
    available = [m for m in metrics if any(e["stats"][m] is not None for e in entries.values())]
    for i in range(0, len(available), 2):
        row = available[i:i + 2]
        for column, metric in zip(st.columns(len(row)), row, strict=True):
            with column:
                _chart(entries, metric, bars)


def _table(rows):
    metrics = {k: v for k, v in METRICS.items() if any(s[k] is not None for _, s in rows)}
    st.dataframe(
        [{**label, "题数": s["samples"], "已裁判": s["judged_samples"], "拒答判定题数": s["refusal_samples"],
          **{title: s[key] for key, title in metrics.items()}} for label, s in rows],
        column_config={title: st.column_config.NumberColumn(format="percent") for title in RATES.values()},
        hide_index=True, width="stretch",
    )


def _overview(data, entries, cohort):
    with dashboard_section("条件汇总", caption="异常指首步 EOS 或耗尽预算且复读。裁判与语义拒答只统计已有判定的题目。"):
        _table([({"运行": e["label"], "条件": _option_label(e["option"])}, e["stats"])
                for e in entries.values()])
    with dashboard_section("退化对比"):
        _panels(entries, ("abnormal_rate", "judge_accuracy"), bars=True)
    with dashboard_section("同题配对差值", caption="仅比较两侧都已勾选的条件，按左减右逐题作差后取均值。"):
        rows = []
        for pair in data["paired"]:
            target, baseline = entries.get(pair["target"]), entries.get(pair["baseline"])
            if target and baseline and cohort in pair["cohorts"]:
                label = f"{_option_label(target['option'])} − {_option_label(baseline['option'])}"
                rows.append(({"运行": target["label"], "配对": label}, pair["cohorts"][cohort]))
        if rows:
            _table(rows)
        else:
            st.info("当前选择下没有可配对的条件。")
    slices = [{"运行": e["label"], "条件": _option_label(e["option"]),
               **{title: fidelity[k] for k, title in FIDELITY.items()}}
              for e in entries.values() if (fidelity := e["stats"]["slice_fidelity"])]
    if slices:
        with dashboard_section("证据切片保真度"):
            st.dataframe(slices, hide_index=True, width="stretch")


def _curves(entries):
    with dashboard_section("生成行为", caption="横轴按干扰会话数 D 排序，all 代表全部可用干扰。"):
        _panels(entries, ("abnormal_rate", "delta_eos", "first_eos_rate", "repetition_rate"))
    with dashboard_section("评分与拒答"):
        _panels(entries, ("judge_accuracy", "semantic_refusal_rate", "token_f1", "template_refusal_rate"))
    with dashboard_section("长度与超窗"):
        _panels(entries, ("reader_tokens", "generated_tokens", "budget_exceeds_window_rate",
                          "actual_exceeds_window_rate"))


def _answers(entries, cohort):
    questions = defaultdict(list)
    for e in entries.values():
        for row in e["records"]:
            if cohort == "all" or cohort == row["cohort"]:
                questions[row["question_id"]].append((e, row))
    with dashboard_section("题目与参考答案"):
        qid = st.selectbox("题目", list(questions))
        sample = questions[qid][0][1]
        st.text(sample["metadata"]["question"])
        st.caption(f"{COHORTS[sample['cohort']]} · 参考答案 {sample['reference']}")
    with dashboard_section("回答对照"):
        cards = questions[qid]
        for i in range(0, len(cards), 3):
            batch = cards[i:i + 3]
            for col, (e, row) in zip(st.columns(len(batch)), batch, strict=True):
                with col.container(border=True):
                    st.markdown(f"**{e['label']} · {_option_label(e['option'])}**")
                    st.caption(f"输入 {row['reader_tokens']} · 生成 {row['generated_tokens']} "
                               f"({row['stop_reason']}) · ΔEOS {row['delta_eos']:+.2f}")
                    st.code(row["hypothesis"] or "〈空回答〉", language=None, wrap_lines=True)
                    labels = [f"Token F1 {row['token_f1']:.3f}"]
                    if row["first_eos"]:
                        labels.append("首步 EOS")
                    if row["budget_repetition"]:
                        labels.append("预算复读")
                    if row["actual_exceeds_window"]:
                        labels.append("实际超窗")
                    if row["judge_correct"] is not None:
                        labels.append("判对" if row["judge_correct"] else "判错")
                    if row["semantic_refusal"] is not None:
                        labels.append("语义拒答" if row["semantic_refusal"] else "未拒答")
                    st.caption(" · ".join(labels))


def main(argv=None):
    root = parse_args(argv).input_root.expanduser().resolve()
    st.set_page_config(page_title="exp1p · 外显行为评测", layout="wide")
    st.title("exp1p · 外显行为评测")
    overview = sidebar_overview_card()
    view = sidebar_view_card(VIEWS)
    paths = sorted(artifact_paths(root))
    data = _load(root, [(p, p.stat().st_mtime_ns) for p in paths], include_records=view == VIEWS[2])
    conditions = data["conditions"]
    overview.caption(f"{len({Path(p).parent for p in conditions})} 个运行 · {len(conditions)} 个条件")
    if data["incomplete_runs"]:
        overview.warning("未完成运行\n\n" + "\n\n".join(data["incomplete_runs"]))
    if not conditions:
        st.info(f"目录 `{root}` 下暂无已完成的评测。")
        return
    cohorts = [key for key in COHORTS if any(key in c["cohorts"] for c in conditions.values())]
    cohort = sidebar_view_card(cohorts, label="题群", format_func=COHORTS.__getitem__)
    entries = _select_entries(data, cohort)
    if not entries:
        return
    if view == VIEWS[0]:
        _overview(data, entries, cohort)
    elif view == VIEWS[1]:
        _curves(entries)
    else:
        _answers(entries, cohort)


if __name__ == "__main__":
    main()
