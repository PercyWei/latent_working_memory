"""按运行与题群比较外显行为、干扰梯度和逐题回答。"""

import argparse
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import sys

import streamlit as st

# Streamlit 将脚本目录置于首位，须避免同目录 benchmarks.py 遮蔽仓库的 benchmarks 包。
if sys.path[0] == str(Path(__file__).parent):
    sys.path.append(sys.path.pop(0))

from benchmarks.dashboard_ui import ordered_groups, select_question
from latent_working_memory.dashboard_charts import (
    GROUPED_BAR_CONFIG,
    dashboard_section,
    grouped_bar_x_encoding,
    grouped_bar_x_offset_encoding,
    interactive_bar_chart_spec,
    interactive_line_chart_spec,
    render_vega_chart,
    zero_bar_indicator_layers,
)
from latent_working_memory.dashboard_sidebar import (
    sidebar_checkbox_card,
    sidebar_grouped_selector,
    sidebar_nav_card,
    sidebar_overview_card,
    sidebar_view_card,
)
from latent_working_memory.v3_3.exploration import compression_factor, run_order_key
from latent_working_memory.v3_3.exploration.dashboard_pools import (
    disambiguate_pool_labels,
    select_pool_conditions,
)
from latent_working_memory.v3_3.exploration.exp1_collapse_mechanism.dashboard import (
    QUESTION_TYPE_LABELS,
    _hex,
    _series_hue,
)
from latent_working_memory.v3_3.exploration.exp1p_behavior_eval import EXPERIMENT_ARTIFACT_ROOT
from latent_working_memory.v3_3.exploration.exp1p_behavior_eval.summarize import (
    COHORTS,
    FIDELITY,
    artifact_paths,
    collect,
)


VIEWS = ("总览与指标对比", "逐题回答对照")
COHORT_ORDER = ("answerable", "guard", "all")
VARIANT_LABELS = {"full": "di=orig", "text": "di=text", "slice": "slice"}
DASHES = {"full": [1, 0], "text": [6, 4], "slice": [2, 3]}
TASK_METRICS = {"judge_accuracy": "裁判准确率", "token_f1": "Token F1"}
BEHAVIOR_METRICS = {
    "abnormal_rate": "异常率", "first_eos_rate": "首步 EOS 率",
    "repetition_rate": "复读率", "delta_eos": "ΔEOS",
}
LENGTH_METRICS = {"reader_tokens": "输入长度", "generated_tokens": "生成长度"}
METRICS = {
    **TASK_METRICS,
    "semantic_refusal_rate": "拒答率", "template_refusal_rate": "模板拒答率",
    "non_template_refusal_rate": "非模板拒答率",
    **BEHAVIOR_METRICS, **LENGTH_METRICS,
    "actual_exceeds_window_rate": "实际超窗率",
    "max_new_tokens_rate": "预算耗尽率", "distinct_trigram_ratio": "三元组独特比例",
    "reader_window": "读端窗口", "soft_tokens": "soft token 数",
    "history_tokens": "历史长度", "encoder_tokens": "编码长度",
    "effective_compression_ratio": "有效压缩倍数", "extra_score": "附加分",
}
RATES = {k: v for k, v in METRICS.items() if k == "judge_accuracy" or k.endswith("_rate")}
ANSWER_FLAGS = {"first_eos": "首步 EOS", "budget_repetition": "复读", "template_refusal": "模板拒答"}
_ACTIVE_SECTIONS: ContextVar[list[tuple[str, str]] | None] = ContextVar(
    "active_sections", default=None,
)


@contextmanager
def _section(title=None, *, caption=None):
    sections = _ACTIVE_SECTIONS.get()
    anchor = None
    if title and sections is not None:
        anchor = f"section-{len(sections) + 1}"
        sections.append((title, anchor))
    with dashboard_section(title, caption=caption, anchor=anchor):
        yield


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=EXPERIMENT_ARTIFACT_ROOT)
    return parser.parse_args(argv)


@st.cache_data(show_spinner="正在读取评测结果…", max_entries=2)
def _load(root, signature, include_records):
    return collect(root, include_records=include_records)


def _variant_label(variant):
    return VARIANT_LABELS.get(variant, variant)


def _option_label(option):
    return f"D={option[0]} · {_variant_label(option[1])}"


def _level_key(level):
    return float("inf") if level == "all" else level


def _method_label(method):
    return {"full_context": "Full-context", "latentpress": "LatentPress"}.get(method, method.upper())


def _run_label(c):
    position = "" if c["position"] == "chronological" else f" · {c['position']}"
    if c["method"] == "full_context":
        return f"{c['model']} full_context · {c['source']}{position}"
    comp = c["compression"]
    factor = compression_factor(comp)
    suffix = f" ({factor:g}×)" if factor is not None else ""
    return f"{_method_label(c['method'])} {comp}{suffix} · {c['source']}{position}"


def _run_child_label(run, label, method):
    return label if label == run else label.removeprefix(f"{_method_label(method)} ")


def _legend_run_titles(entries):
    conditions = {e["run"]: e["condition"] for e in entries}
    models = {c["model"] for c in conditions.values() if c.get("model")}
    sources = {c["source"] for c in conditions.values() if c.get("source")}
    titles = {}
    compressions = defaultdict(set)
    for run, c in conditions.items():
        method = c["method"]
        if method == "full_context":
            titles[run] = "Full-context" if len(models) <= 1 else f"{c['model']} full_context"
        else:
            comp = c["compression"]
            factor = compression_factor(comp)
            compression = f"{factor:g}×" if factor is not None else comp
            titles[run] = f"{_method_label(method)} {compression}"
            compressions[titles[run]].add(comp)

    for run, c in conditions.items():
        if len(compressions[titles[run]]) > 1:
            titles[run] = f"{_method_label(c['method'])} {c['compression']}"
        if len(sources) > 1 and c.get("source"):
            titles[run] += f" · {c['source']}"
        if c.get("position") and c["position"] != "chronological":
            titles[run] += f" · {c['position']}"
    return disambiguate_pool_labels(titles, conditions)


def _series_color(c):
    """以 exp7p 的 D=all 为基准，同一序列跨干扰档位保持同色。"""
    method, comp, variant = c["method"], c["compression"], c["variant"]
    if method in ("lclm", "latentpress", "sdcc", "gmsa", "cocom", "pisco", "icae"):
        if method == "sdcc":
            hue = 0.08
            lightness = {
                "dynamic": 0.28, "ratio0.25": 0.38, "ratio0.125": 0.49, "ratio0.0625": 0.60,
            }.get(comp, 0.45)
        elif method == "icae":
            hue = 0.62 if "mistral" in c["checkpoint"].lower() else 0.83
            lightness = {"cr4": 0.35, "cr8": 0.48, "cr16": 0.60}.get(comp.partition("_w")[0], 0.45)
        elif method == "gmsa":
            hue = 0.72
            lightness = {
                "cr4": 0.30, "cr8": 0.40, "cr16": 0.50, "cr32": 0.60,
            }.get(comp.partition("_w")[0], 0.45)
        elif method == "cocom":
            hue = 0.28
            lightness = {
                "cr4": 0.30, "cr8": 0.40, "cr16": 0.50, "cr128": 0.60,
            }.get(comp.partition("_w")[0], 0.45)
        else:
            if method == "lclm":
                hue = _series_hue("lclm", "0.6b-4b-LCLM-16x", "cr16")
            else:
                hue = {"latentpress": 0.50, "pisco": 0.92}[method]
            lightness = {"cr4": 0.33, "cr8": 0.47, "cr16": 0.60}.get(comp.partition("_w")[0], 0.45)
        if variant == "text":
            lightness += 0.20
        elif variant == "slice":
            lightness += 0.10
    else:
        hue = _series_hue(method, c["checkpoint"], comp)
        lightness = 0.40
        if variant == "text":
            lightness += 0.26
        elif variant == "slice":
            lightness += 0.13
    hue += {"chronological": 0, "front": 0.08, "middle": 0.16, "back": 0.24}[c["position"]]
    if c["source"] == "oracle":
        lightness += 0.04
    return _hex(hue, min(0.82, max(0.20, lightness)))


def _invert_runs(available_runs):
    for run in available_runs:
        key = f"run:{run}"
        st.session_state[key] = not st.session_state[key]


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
            "stats": item["cohorts"][cohort], "cohorts": item["cohorts"], "records": item.get("records"),
        }
    ordered_runs = sorted(runs, key=lambda r: run_order_key(r, runs[r]))
    run_order = {run: i for i, run in enumerate(ordered_runs)}
    labels = disambiguate_pool_labels({run: _run_label(runs[run]) for run in ordered_runs}, runs)
    selected = sidebar_grouped_selector(
        ordered_runs, title="运行", group_key_fn=lambda r: runs[r]["method"],
        group_label_fn=_method_label, item_label_fn=labels.__getitem__,
        child_label_fn=lambda r: _run_child_label(r, labels[r], runs[r]["method"]),
        key_fn=lambda r: f"run:{r}", help_fn=lambda r: None if labels[r] == r else r,
        key_prefix="exp1p-run",
        footer_fn=lambda chosen: f"当前选中 · {len(chosen)} / {len(runs)} 个运行",
    )
    if len(ordered_runs) > 1:
        st.sidebar.button("反选", key="exp1p-run-invert", type="tertiary",
                          on_click=_invert_runs, args=(ordered_runs,))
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
        for p, e in sorted(visible.items(), key=lambda kv: (run_order[kv[1]["run"]], options.index(kv[1]["option"])))
        if e["option"] in choices
    }


def _chart_data(entries, metric=None, cohort=None):
    valid = [
        (e, stats) for e in entries.values()
        if (stats := (e["stats"] if cohort is None else e["cohorts"].get(cohort))) is not None
        and (metric is None or stats[metric] is not None)
    ]
    titles = _legend_run_titles(e for e, _ in valid)
    multi_variant = len({e["option"][1] for e, _ in valid}) > 1
    series_field = "序列" if multi_variant else "设置"
    rows, colors, dashes = [], {}, {}
    groups = defaultdict(list)
    group_titles_map, display_labels = {}, {}
    levels = set()
    for e, stats in valid:
        d, variant = e["option"]
        title = titles[e["run"]]
        vlabel = _variant_label(variant)
        series = f"{title} · {vlabel}" if multi_variant else title
        levels.add(d)
        rows.append(({series_field: series, "干扰": f"D={d}"}, stats))
        if series not in colors:
            c = e["condition"]
            colors[series] = _series_color(c)
            dashes[series] = DASHES[variant]
            if multi_variant:
                groups[e["run"]].append(series)
                group_titles_map[e["run"]] = title
                display_labels[series] = vlabel
            else:
                groups[c["method"]].append(series)

    # ordered_groups 只接受与色标顺序一致的分组，先对齐交错输入的序列顺序。
    domain = [label for group in groups.values() for label in group]
    colors = {label: colors[label] for label in domain}
    dashes = {label: dashes[label] for label in domain}
    if multi_variant:
        legend_groups = list(groups.values())
        legend_group_titles = [group_titles_map[run] for run in groups]
        legend_display_labels = display_labels
    else:
        legend_groups = ordered_groups(groups.values(), colors)
        legend_group_titles = legend_display_labels = None
    order = [f"D={d}" for d in sorted(levels, key=_level_key)]
    x = {"field": "干扰", "type": "ordinal", "sort": order, "axis": {"labelAngle": 0}, "title": None}
    return rows, x, colors, dashes, series_field, legend_groups, legend_group_titles, legend_display_labels


def _chart(entries, metric, bars, height, legend_max_cols):
    title = METRICS[metric]
    (rows, x, colors, dashes, series_field, legend_groups,
     legend_group_titles, legend_display_labels) = _chart_data(entries, metric)
    effective_max_cols = max(legend_max_cols, 3) if legend_group_titles else legend_max_cols
    count = "judged_samples" if metric == "judge_accuracy" else "samples"
    points = [{**label, "值": stats[metric], "题数": stats[count]} for label, stats in rows]
    y = {"field": "值", "type": "quantitative", "title": None}
    if metric in RATES:
        y.update(scale={"domain": [0, 1]}, axis={"format": ".0%"})
    options = dict(
        x=x, y=y, series_field=series_field, colors=colors, height=height, legend_max_cols=effective_max_cols,
        legend_groups=legend_groups, legend_group_titles=legend_group_titles,
        legend_display_labels=legend_display_labels,
        y_references=(0,) if metric == "delta_eos" else (),
        tooltip=[{"field": series_field}, {"field": "干扰"}, {"field": "题数"},
                 {"field": "值", "type": "quantitative", "format": ".1%" if metric in RATES else ".4g"}],
    )
    spec = (interactive_bar_chart_spec(**options) if bars else
            interactive_line_chart_spec(**options, dashes=dashes))
    spec["description"] = f"横轴为干扰会话数 D，纵轴为{title}（{metric}）"
    st.markdown(f"**{title}**")
    render_vega_chart(points, spec)


def _refusal_chart(entries, target_cohort, *, height, legend_max_cols):
    (rows, x, colors, _, series_field, legend_groups,
     legend_group_titles, legend_display_labels) = _chart_data(entries, cohort=target_cohort)
    points = []
    for label, stats in rows:
        total = stats["semantic_refusal_rate"]
        if total is None:
            total = tmpl = stats["template_refusal_rate"]
            non_tmpl, count = 0.0, stats["samples"]
        else:
            tmpl = stats["template_in_semantic_refusal_rate"]
            non_tmpl, count = stats["non_template_refusal_rate"], stats["refusal_samples"]
        bar = {**label, "总拒答率": total, "题数": count}
        points.append({**bar, "拒答构成": "模板拒答", "段占比": tmpl, "y0": 0.0, "y1": tmpl})
        if non_tmpl:
            points.append({**bar, "拒答构成": "非模板拒答", "段占比": non_tmpl, "y0": tmpl, "y1": total})

    title = f"拒答率（{COHORTS[target_cohort]}）"
    st.markdown(f"**{title}**")
    y = {"field": "总拒答率", "type": "quantitative", "title": None,
         "scale": {"domain": [0, 1]}, "axis": {"format": ".0%"}}
    tooltip = [
        {"field": series_field}, {"field": "干扰"}, {"field": "拒答构成"},
        {"field": "段占比", "type": "quantitative", "format": ".1%"},
        {"field": "总拒答率", "type": "quantitative", "format": ".1%"}, {"field": "题数"},
    ]
    if len(colors) == 1:
        color = {
            "field": "拒答构成", "type": "nominal",
            "scale": {"domain": ["模板拒答", "非模板拒答"], "range": ["#2b6cb0", "#ed8936"]},
            "legend": {"title": None, "orient": "top", "direction": "horizontal"},
        }
        offset = grouped_bar_x_offset_encoding({"field": series_field, "type": "nominal", "sort": list(colors)})
        encoding = {"x": grouped_bar_x_encoding(x), "xOffset": offset, "color": color, "tooltip": tooltip}
        spec = {
            "height": height,
            "autosize": {"type": "fit-x", "contains": "padding", "resize": True},
            # 零值层关闭图例，独立色标避免覆盖主柱的构成图例。
            "resolve": {"scale": {"color": "independent"}},
            "layer": [
                {"mark": {"type": "bar"}, "encoding": encoding},
                *zero_bar_indicator_layers(x, offset, "总拒答率", color, tooltip=tooltip),
            ],
            "config": {"view": {"stroke": None}, **GROUPED_BAR_CONFIG},
        }
    else:
        st.caption("实心=模板拒答 · 浅色框=非模板拒答")
        effective_max_cols = max(legend_max_cols, 3) if legend_group_titles else legend_max_cols
        spec = interactive_bar_chart_spec(
            x=x, y=y, series_field=series_field, colors=colors, tooltip=tooltip, height=height,
            legend_max_cols=effective_max_cols, legend_groups=legend_groups,
            legend_group_titles=legend_group_titles, legend_display_labels=legend_display_labels,
        )
        encoding = spec["layer"][0]["layer"][0]["encoding"]
        upper = {"field": "拒答构成", "equal": "非模板拒答"}
        encoding.update(
            fillOpacity={"condition": {"test": upper, "value": 0.32}, "value": 1.0},
            stroke=encoding["color"],
            strokeWidth={"condition": {"test": upper, "value": 1.2}, "value": 0},
        )
    # 仅主柱按区间绘制。零值层按总拒答率过滤，整柱为零时只有一条模板记录。
    encoding.update(y={**y, "field": "y1"}, y2={"field": "y0"})
    spec["description"] = f"横轴为干扰会话数 D，纵轴为{title}，按模板拒答和非模板拒答堆叠"
    render_vega_chart(points, spec)


def _charts_per_row(entries) -> int:
    bar_count = len(entries)
    n_levels = len({e["option"][0] for e in entries.values()})
    n_series = len({(e["run"], e["option"][1]) for e in entries.values()})
    if bar_count <= 8 and n_levels <= 4 and n_series <= 4:
        return 4
    if bar_count <= 20 and n_levels <= 8 and n_series <= 10:
        return 2
    return 1


def _panels(entries, metrics, bars, refusal_cohorts=()):
    available = [m for m in metrics if any(e["stats"][m] is not None for e in entries.values())]
    available.extend(c for c in refusal_cohorts if any(c in e["cohorts"] for e in entries.values()))
    per_row = _charts_per_row(entries)
    for i in range(0, len(available), per_row):
        row = available[i:i + per_row]
        cols = min(per_row, len(row))
        height = {1: 280, 2: 250, 3: 240, 4: 240}[cols]
        for column, metric in zip(st.columns(cols), row, strict=True):
            with column:
                if metric in refusal_cohorts:
                    _refusal_chart(entries, metric, height=height, legend_max_cols=4 // cols)
                else:
                    _chart(entries, metric, bars, height, legend_max_cols=4 // cols)


def _table(rows):
    metrics = {
        k: v for k, v in METRICS.items()
        if any((s[k] if k == "actual_exceeds_window_rate" else s[k] is not None) for _, s in rows)
    }
    st.dataframe(
        [{**label, "题数": s["samples"], "已裁判": s["judged_samples"], "拒答判定题数": s["refusal_samples"],
          **{title: s[key] for key, title in metrics.items()}} for label, s in rows],
        column_config={title: st.column_config.NumberColumn(format="percent") for title in RATES.values()},
        hide_index=True, width="stretch",
    )


def _overview(data, entries, cohort):
    exceeded = [
        f"{e['label']} · {_option_label(e['option'])}（{e['stats']['actual_exceeds_window']} 题）"
        for e in entries.values() if e["stats"]["actual_exceeds_window"] > 0
    ]
    if exceeded:
        st.warning("以下条件存在实际超窗：" + "；".join(exceeded))
    bars = True
    if len({e["option"][0] for e in entries.values()}) >= 3:
        bars = st.radio("图表类型", ("分组柱状图", "折线图"), horizontal=True) == "分组柱状图"
    with _section(
        "任务表现与拒答",
        caption="拒答率固定按可答题（误拒，越低越好）与不可答题（应拒，越高越好）分别以堆叠柱状图展示，"
                "单柱由「模板拒答」与「非模板拒答」组成（未裁判条件仅展示模板拒答）。",
    ):
        _panels(entries, TASK_METRICS, bars, refusal_cohorts=("answerable", "guard"))
    with _section(
        "异常与退化行为",
        caption="异常率定义为首步 EOS 或复读（耗尽生成预算且 token 三元组独特率低于 0.2）的题目占比；ΔEOS > 0 触发首步空串。",
    ):
        _panels(entries, BEHAVIOR_METRICS, bars)
    with _section("长度统计"):
        _panels(entries, LENGTH_METRICS, bars)
    with _section("条件汇总", caption="D=all 代表全部可用干扰。裁判与语义拒答只统计已有判定的题目。"):
        _table([({"运行": e["label"], "条件": _option_label(e["option"])}, e["stats"])
                for e in entries.values()])
    with _section("同题配对差值", caption="仅比较两侧都已勾选的条件，按左减右逐题作差后取均值。"):
        run_order = {run: i for i, run in enumerate(dict.fromkeys(e["run"] for e in entries.values()))}
        rows = []
        for pair in data["paired"]:
            target, baseline = entries.get(pair["target"]), entries.get(pair["baseline"])
            if target and baseline and cohort in pair["cohorts"]:
                label = f"{_option_label(target['option'])} − {_option_label(baseline['option'])}"
                rows.append((run_order[target["run"]], {"运行": target["label"], "配对": label}, pair["cohorts"][cohort]))
        rows.sort(key=lambda item: item[0])
        if rows:
            _table([(meta, stats) for _, meta, stats in rows])
        else:
            st.info("当前选择下没有可配对的条件。")
    slices = [{"运行": e["label"], "条件": _option_label(e["option"]),
               **{title: fidelity[k] for k, title in FIDELITY.items()}}
              for e in entries.values() if (fidelity := e["stats"]["slice_fidelity"])]
    if slices:
        with _section("证据切片保真度"):
            st.dataframe(slices, hide_index=True, width="stretch")


def _select_question(questions):
    metadata = {qid: cards[0][1]["metadata"] for qid, cards in questions.items()}
    types = {kind: QUESTION_TYPE_LABELS.get(kind, kind) for meta in metadata.values()
             if (kind := meta.get("question_type"))}
    columns = st.columns([1, 1, 2] if types else [1, 2])
    category = None
    if types:
        category = columns[0].selectbox("题型", [None, *types], format_func=lambda k: types.get(k, "全部"))

    statuses = ["全部", *ANSWER_FLAGS.values(), "判错", "判对"]
    flags = defaultdict(set)
    for qid, cards in questions.items():
        judged_runs = set()
        for entry, row in cards:
            flags[qid].update(label for key, label in ANSWER_FLAGS.items() if row[key])
            if row["judge_correct"] is not None:
                judged_runs.add(entry["run"])
                flags[qid].add("判对" if row["judge_correct"] else "判错")
        if len(judged_runs) > 1:
            if "存在分歧" not in statuses:
                statuses.append("存在分歧")
            if {"判错", "判对"} <= flags[qid]:
                flags[qid].add("存在分歧")
    status = columns[-2].selectbox("状态与判定", statuses)
    keyword = columns[-1].text_input("关键词", placeholder="题号或问题关键词").strip().casefold()
    ids = [
        qid for qid, meta in metadata.items()
        if (category is None or meta.get("question_type") == category)
        and (status == "全部" or status in flags[qid])
        and (keyword in qid.casefold() or keyword in meta["question"].casefold())
    ]

    def question_label(qid):
        meta = metadata[qid]
        kind = types.get(meta.get("question_type"))
        label = f"[{kind}] · " if kind else ""
        question = meta["question"]
        return f"{qid} · {label}{question[:70]}{'…' if len(question) > 70 else ''}"

    return select_question(questions, ids, format_func=question_label)


def _answers(entries, cohort):
    questions = defaultdict(list)
    for e in entries.values():
        for row in e["records"]:
            if cohort == "all" or cohort == row["cohort"]:
                questions[row["question_id"]].append((e, row))
    with _section("题目与参考答案"):
        qid = _select_question(questions)
        if qid is None:
            return
        sample = questions[qid][0][1]
        st.text(sample["metadata"]["question"])
        st.caption(f"{COHORTS[sample['cohort']]} · 参考答案 {sample['reference']}")
    with _section("回答对照"):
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
                    if row["judge_correct"] is not None:
                        labels.append(":green[正确]" if row["judge_correct"] else ":red[错误]")
                    if row["semantic_refusal"] is not None:
                        labels.append("语义拒答" if row["semantic_refusal"] else "未拒答")
                    labels.extend(label for key, label in ANSWER_FLAGS.items() if row[key])
                    if row["actual_exceeds_window"]:
                        labels.append("实际超窗")
                    st.markdown(" · ".join(labels))


def _toggle_glossary():
    st.session_state["sidebar-glossary-expanded"] = not st.session_state.get(
        "sidebar-glossary-expanded", True,
    )


def _sidebar_glossary():
    expanded = st.session_state.setdefault("sidebar-glossary-expanded", True)
    with st.sidebar.container(border=True, gap="xxsmall"):
        with st.container(
            horizontal=True, horizontal_alignment="distribute",
            vertical_alignment="center", gap="xsmall",
        ):
            st.markdown("**符号说明**", width="content")
            st.button(
                "▾" if expanded else "▸", key="sidebar-glossary-toggle",
                type="tertiary", width="content",
                help="收起符号说明" if expanded else "展开符号说明",
                on_click=_toggle_glossary,
            )
        if expanded:
            st.caption(
                "`干扰量`：`D=all` 全干扰 · `D=0` 无干扰  \n"
                "`干扰表示`：`di=orig` 原输入 · `di=text` 干扰换文本 · `slice` 证据切片  \n"
                "`退化指标`：`ΔEOS` 首步 EOS 余量（> 0 触发首步空串）"
            )


def main(argv=None):
    root = parse_args(argv).input_root.expanduser().resolve()
    st.set_page_config(page_title="exp1p · 外显行为评测", layout="wide")
    st.title("exp1p · 外显行为评测")
    _sidebar_glossary()
    overview = sidebar_overview_card()
    include_records = st.session_state.get("view:selected", VIEWS[0]) == VIEWS[1]
    paths = sorted(artifact_paths(root))
    data = _load(root, [(p, p.stat().st_mtime_ns) for p in paths], include_records=include_records)
    if data["incomplete_runs"]:
        overview.warning("未完成运行\n\n" + "\n\n".join(data["incomplete_runs"]))
    conditions = select_pool_conditions(data["conditions"], overview)
    if not conditions:
        st.info(f"目录 `{root}` 下暂无已完成的评测。")
        return
    cohorts = [key for key in COHORT_ORDER if any(key in c["cohorts"] for c in conditions.values())]
    view, render_outline = sidebar_nav_card(VIEWS)
    cohort = sidebar_view_card(cohorts, label="题群", format_func=COHORTS.__getitem__)
    run_samples = {}
    for path, item in conditions.items():
        if cohort not in item["cohorts"]:
            continue
        run = str(Path(path).parent)
        c = item["condition"]
        if run not in run_samples or (c["distractors"], c["variant"]) == ("all", "full"):
            run_samples[run] = item["cohorts"][cohort]["samples"]
    counts = run_samples.values()
    low, high = min(counts, default=0), max(counts, default=0)
    count = str(low) if low == high else f"{low}–{high}"
    overview.caption(f"{COHORTS[cohort]} · {len(run_samples)} 个运行 · 每运行 {count} 题")
    entries = _select_entries({**data, "conditions": conditions}, cohort)
    if not entries:
        return
    sections = []
    token = _ACTIVE_SECTIONS.set(sections)
    try:
        if view == VIEWS[0]:
            _overview(data, entries, cohort)
        else:
            _answers(entries, cohort)
    finally:
        _ACTIVE_SECTIONS.reset(token)
    render_outline(sections)


if __name__ == "__main__":
    main()
