"""按原始问题 ID 对照 LongMemEval-S 和 Oracle 的准确率与逐题回答。"""

from collections import Counter, defaultdict
from colorsys import hls_to_rgb
import json

import streamlit as st

from benchmarks.comparison_dashboard import parse_run_paths
from benchmarks.comparison_runs import prepare_runs
from benchmarks.dashboard_data import load_details
from benchmarks.longmemeval.data import QUESTION_TYPES
from latent_working_memory.dashboard_charts import (
    dashboard_section,
    interactive_bar_chart_spec,
    render_vega_chart,
)


SETTINGS = {"longmemeval_s_cleaned": "S", "longmemeval_oracle": "Oracle"}
SCOPE_TITLES = {key: f"LongMemEval-{label}" for key, label in SETTINGS.items()}
QUESTION_TYPE_LABELS = {
    "single-session-user": "单会话·用户",
    "single-session-preference": "单会话·偏好",
    "single-session-assistant": "单会话·助手",
    "multi-session": "跨会话",
    "temporal-reasoning": "时间推理",
    "knowledge-update": "知识更新",
}
METRIC_NAMES = ("总体准确率", *(QUESTION_TYPE_LABELS[kind] for kind in QUESTION_TYPES), "不可回答")
COHORTS = {"all": "全部", "answerable": "可答题", "unanswerable": "不可答题"}
VIEWS = ("总览与准确率对比", "逐题回答对照")
NO_POINTS = "当前筛选下暂无有效数据点。"


def comparison_scores(metrics):
    """为公共看板和 checkpoint 看板提供相同顺序与标签的主图指标。"""
    groups = {group["question_type"]: group["score"] for group in metrics["groups"]}
    return {"总体准确率": metrics["score"],
            **{QUESTION_TYPE_LABELS[kind]: groups[kind] for kind in QUESTION_TYPES},
            "不可回答": metrics["abstention"]["score"]}


def load_run(label, directory):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if summary["benchmark"] not in SETTINGS or summary["metrics"]["metric"] != "accuracy":
        raise ValueError(f"{label} 需要 LongMemEval 的评分结果")
    path = directory / "details.jsonl"
    stat = path.stat()
    rows = load_details(path, (stat.st_size, stat.st_mtime_ns))
    records = {row["question_id"]: row for row in rows}
    if not rows or len(records) != len(rows) or any(not qid.strip() for qid in records):
        raise ValueError(f"{label} 的逐题结果为空或题号重复")
    if len(rows) != summary["metrics"]["samples"] or len(rows) != summary["data"]["samples"]:
        raise ValueError(f"{label} 的逐题记录与已评分题数不一致")
    return {"label": label, "directory": directory, "summary": summary, "records": records}


def load_runs(runs):
    """读取各设置的结果，核对同一设置的数据身份和各运行的题目对齐关系。"""
    loaded = [load_run(label, directory) for label, directory in runs]
    first = loaded[0]["records"]
    scope_data, scope_records = {}, {}
    for run in loaded:
        summary, records = run["summary"], run["records"]
        scope = summary["benchmark"]
        data = {key: summary["data"][key] for key in
                ("source_commit", "benchmark", "filename", "samples", "fingerprint")}
        if data["benchmark"] != scope or scope_data.setdefault(scope, data) != data:
            raise ValueError(f"{run['label']} 的同设置数据与其他运行不一致")
        same_scope = scope_records.setdefault(scope, records)
        if first.keys() != records.keys() or any(
            row["reference"] != first[qid]["reference"] or
            row["metadata"]["question"] != first[qid]["metadata"]["question"] or
            row["metadata"]["question_type"] != first[qid]["metadata"]["question_type"]
            for qid, row in records.items()
        ):
            raise ValueError(f"{run['label']} 的题目或参考答案与其他运行不一致")
        if any(row["metadata"]["question_date"] != same_scope[qid]["metadata"]["question_date"]
               for qid, row in records.items()):
            raise ValueError(f"{run['label']} 的同设置提问日期与其他运行不一致")
    return loaded


@st.cache_data(show_spinner="正在加载评估结果…", max_entries=4)
def _load_prepared_cached(items, signature):
    prepared = prepare_runs(load_runs(items))
    for run in prepared:
        if run["scope"] not in SETTINGS:
            raise ValueError(f"{run['alias']} 的 benchmark 与当前看板不一致。")
    return prepared


def load_prepared_runs(paths):
    """缓存整组运行，任一汇总或逐题结果变化时重新校验并排序。"""
    items = tuple(paths.items() if isinstance(paths, dict) else paths)
    signature = []
    for _, directory in items:
        for name in ("summary.json", "details.jsonl"):
            path = directory / name
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue  # 缺失文件由 load_runs 按读取顺序报错。
            signature.append((str(path), stat.st_size, stat.st_mtime_ns))
    return _load_prepared_cached(items, tuple(signature))


def _config_entries(prepared):
    """同配置在各设置内独立编号，按出现次序配对，保留未配对的运行。"""
    repeats = Counter()
    configs = {}
    for run in prepared:
        method, scope = run["method"], run["scope"]
        summary = run["summary"]
        judge = summary["judge"]["model"]
        identity = (method, run["checkpoint_id"], run["setting_sort"], judge)
        key = (*identity, repeats[identity, scope])
        repeats[identity, scope] += 1
        if key not in configs:
            configs[key] = {
                "id": "lme-config:" + json.dumps(key, ensure_ascii=False),
                "method": method, "checkpoint_id": run["checkpoint_id"],
                "checkpoint": run["checkpoint"], "setting": run["setting"],
                "setting_sort": run["setting_sort"],
                "stage": summary["settings"]["stage"] if method == "icae" else None,
                "judge": judge, "color": run["color"], "color_group": run["color_group"],
                "runs": {},
            }
        configs[key]["runs"][scope] = run
    return list(configs.values())


def _assign_compact_labels(configs):
    """同一方法优先以参数区分，仅在冲突时补充阶段、模型、裁判和运行别名。"""
    by_method = defaultdict(list)
    for cfg in configs:
        by_method[cfg["method"]].append(cfg)
    for method, group in by_method.items():
        settings = {cfg["setting"] for cfg in group}
        distinct_settings = len(settings) == len(group) and all(settings)
        distinct_stages = method == "icae" and len({
            (cfg["stage"], cfg["setting"]) for cfg in group
        }) == len(group)
        for cfg in group:
            if distinct_settings:
                cfg["label"] = f"{method} · {cfg['setting']}"
            elif distinct_stages:
                cfg["label"] = f"icae · {cfg['stage']} · {cfg['setting']}"
            else:
                parts = (method, cfg["checkpoint"], cfg["setting"])
                cfg["label"] = " · ".join(part for part in parts if part)

    for suffix in ("judge", "alias"):
        counts = Counter(cfg["label"] for cfg in configs)
        for cfg in configs:
            if counts[cfg["label"]] > 1:
                value = cfg["judge"] if suffix == "judge" else next(iter(cfg["runs"].values()))["alias"]
                cfg["label"] += f" · {value}"

    for cfg in configs:
        method, label = cfg["method"], cfg["label"]
        cfg["short_label"] = label.removeprefix(f"{method} · ") if len(by_method[method]) > 1 else label
        help_lines = []
        if cfg["checkpoint_id"] not in label:
            help_lines.append(f"checkpoint / 模型 · {cfg['checkpoint_id']}")
        for scope, task in SETTINGS.items():
            if scope in cfg["runs"]:
                help_lines.append(f"{task} · {cfg['runs'][scope]['directory']}")
        cfg["help"] = "  \n".join(help_lines)


def _ordered_groups(groups, domain):
    """仅当多组图例能按原顺序完整划分可见序列时启用分组。"""
    if not groups:
        return None
    visible = set(domain)
    groups = [[label for label in group if label in visible] for group in groups]
    groups = [group for group in groups if group]
    if (len(groups) > 1 and max(map(len, groups)) > 1
            and [label for group in groups for label in group] == list(domain)):
        return groups
    return None


def _legend_groups(runs, label_key="chart_label"):
    if runs and all("color_group" in run for run in runs):
        grouped = defaultdict(list)
        for run in runs:
            grouped[run["color_group"]].append(run[label_key])
        return _ordered_groups(list(grouped.values()), [run[label_key] for run in runs])
    by_method = defaultdict(list)
    for run in runs:
        by_method[run["summary"]["method"]].append(run[label_key])
    return _ordered_groups(list(by_method.values()), [run[label_key] for run in runs])


def _render_metric_bars(chart, colors, legend_groups, y, tooltip, description,
                        height=320, y_references=()):
    if not chart:
        st.info(NO_POINTS)
        return
    labels = dict.fromkeys(row["运行"] for row in chart)
    palette = {label: colors[label] for label in labels}
    spec = interactive_bar_chart_spec(
        x={"field": "指标", "type": "nominal", "sort": list(METRIC_NAMES),
           "axis": {"title": None, "labelAngle": 0}},
        y=y, colors=palette, series_field="运行", tooltip=tooltip,
        height=height, y_references=y_references, description=description,
        legend_groups=_ordered_groups(legend_groups, palette),
    )
    render_vega_chart(chart, spec)


def _render_accuracy_chart(runs, colors, *, title_label, legend_groups=None,
                           label_key="chart_label", height=320):
    chart = []
    for run in runs:
        summary = run["summary"]
        entry = {"运行": run[label_key], "设置": SETTINGS[summary["benchmark"]]}
        if run.get("checkpoint"):
            entry["checkpoint / 模型"] = run["checkpoint"]
        for metric, score in comparison_scores(summary["metrics"]).items():
            if score is not None:
                chart.append({**entry, "指标": metric, "准确率": score})
    fields = ["运行", "设置"]
    if any(run.get("checkpoint") for run in runs):
        fields.append("checkpoint / 模型")
    _render_metric_bars(
        chart, colors, legend_groups,
        y={"field": "准确率", "type": "quantitative", "title": None,
           "scale": {"domain": [0, 1]}, "axis": {"format": ".0%"}},
        tooltip=[{"field": name} for name in (*fields, "指标")] + [
            {"field": "准确率", "type": "quantitative", "format": ".2%"},
        ],
        height=height, description=f"横轴为指标，纵轴为{title_label}准确率（0%–100%）",
    )


def _percent_columns(names):
    return {name: st.column_config.NumberColumn(format="percent", step=0.0001) for name in names}


def _render_accuracy_table(runs, *, label_key="label"):
    table = []
    for run in runs:
        summary = run["summary"]
        metrics = summary["metrics"]
        entry = {"运行": run[label_key], "设置": SETTINGS[summary["benchmark"]], "方法": summary["method"]}
        if run.get("checkpoint"):
            entry.update({"checkpoint / 模型": run["checkpoint"], "评估设置": run.get("setting") or "—"})
        table.append({
            **entry, "裁判": summary["judge"]["model"], "题数": metrics["samples"],
            "不可回答题数": metrics["abstention"]["samples"], **comparison_scores(metrics),
            "题型宏平均": metrics["task_averaged_accuracy"],
        })
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config=_percent_columns((*METRIC_NAMES, "题型宏平均")))
    st.caption("不可回答题属于六类题型中的子集，也计入所属题型及总体准确率。")


def _render_paired_delta_section(paired_configs):
    chart, rows = [], []
    for cfg in paired_configs:
        s = cfg["runs"]["longmemeval_s_cleaned"]
        oracle = cfg["runs"]["longmemeval_oracle"]
        s_metrics, oracle_metrics = s["summary"]["metrics"], oracle["summary"]["metrics"]
        s_scores, oracle_scores = comparison_scores(s_metrics), comparison_scores(oracle_metrics)
        deltas = {}
        for metric, score in s_scores.items():
            baseline = oracle_scores[metric]
            if score is None or baseline is None:
                continue
            deltas[metric] = score - baseline
            chart.append({
                "运行": cfg["label"], "checkpoint / 模型": cfg["checkpoint"], "指标": metric,
                "差值": deltas[metric], "Oracle": baseline, "S": score,
            })
        s_macro = s_metrics["task_averaged_accuracy"]
        oracle_macro = oracle_metrics["task_averaged_accuracy"]
        transitions = Counter(
            (row["autoeval_label"]["label"], oracle["records"][qid]["autoeval_label"]["label"])
            for qid, row in s["records"].items()
        )
        rows.append({
            "运行": cfg["label"], "Oracle 总体": oracle_metrics["score"], "S 总体": s_metrics["score"],
            "Δ总体": deltas.get("总体准确率"),
            "Δ题型宏平均": s_macro - oracle_macro if s_macro is not None and oracle_macro is not None else None,
            "Δ不可回答": deltas.get("不可回答"),
            "同对": transitions[True, True], "仅 Oracle 对": transitions[False, True],
            "仅 S 对": transitions[True, False], "同错": transitions[False, False],
        })

    with dashboard_section(
        "同配置 S − Oracle 差值",
        caption="仅统计同时包含 S 与 Oracle 结果的已选配置；差值为 S 准确率减 Oracle 准确率。",
    ):
        _render_metric_bars(
            chart, {cfg["label"]: cfg["color"] for cfg in paired_configs},
            _legend_groups(paired_configs, "label"),
            y={"field": "差值", "type": "quantitative", "title": None, "axis": {"format": "+.0%"}},
            y_references=(0,),
            tooltip=[{"field": name} for name in ("运行", "checkpoint / 模型", "指标")] + [
                {"field": "差值", "type": "quantitative", "format": "+.2%"},
                {"field": "Oracle", "type": "quantitative", "format": ".2%"},
                {"field": "S", "type": "quantitative", "format": ".2%"},
            ],
            description="横轴为指标，纵轴为同配置 S 减 Oracle 的准确率差值，参考线为 0",
        )
        st.dataframe(rows, hide_index=True, width="stretch", column_config=_percent_columns(
            ("Oracle 总体", "S 总体", "Δ总体", "Δ题型宏平均", "Δ不可回答")
        ))


def _select_question(runs):
    records = runs[0]["records"]
    verdicts = {"all": "全部"}
    if len(runs) > 1:
        verdicts.update(disagree="存在分歧", all_wrong="全部错误", all_correct="全部正确")
    else:
        verdicts.update(wrong="错误", correct="正确")

    filters = st.columns([1.2, 1.0, 1.1, 1.7])
    category = filters[0].selectbox(
        "题型", [None, *QUESTION_TYPES],
        format_func=lambda kind: "全部" if kind is None else QUESTION_TYPE_LABELS[kind],
    )
    cohort = filters[1].selectbox("题群", list(COHORTS), format_func=COHORTS.__getitem__)
    verdict = filters[2].selectbox("判定筛选", tuple(verdicts), format_func=verdicts.__getitem__)
    keyword = filters[3].text_input("关键词筛选", placeholder="题号或问题关键词").strip().casefold()

    correct_counts = {}
    for qid, row in records.items():
        metadata = row["metadata"]
        if category is not None and metadata["question_type"] != category:
            continue
        if cohort != "all" and (cohort == "unanswerable") != ("_abs" in qid):
            continue
        if keyword and keyword not in qid.casefold() and keyword not in metadata["question"].casefold():
            continue
        correct = sum(run["records"][qid]["autoeval_label"]["label"] for run in runs)
        if verdict == "disagree" and correct in (0, len(runs)):
            continue
        if verdict in ("all_wrong", "wrong") and correct != 0:
            continue
        if verdict in ("all_correct", "correct") and correct != len(runs):
            continue
        correct_counts[qid] = correct

    ids = list(correct_counts)
    st.caption(f"符合筛选条件：{len(ids)} / {len(records)} 题")
    if not ids:
        st.info("当前筛选条件下没有题目。")
        return None, 0

    def question_label(qid):
        metadata = records[qid]["metadata"]
        kind = QUESTION_TYPE_LABELS[metadata["question_type"]]
        return (f"{qid} · [{kind}{' · 不可答' if '_abs' in qid else ''}] · "
                f"{correct_counts[qid]}/{len(runs)} 对 · {metadata['question']}")

    qid = st.selectbox("题目", ids, format_func=question_label)
    return qid, correct_counts[qid]


def _render_answers_content(runs, *, label_key="label"):
    with dashboard_section():
        qid, correct = _select_question(runs)
    if qid is None:
        return
    question = runs[0]["records"][qid]
    metadata = question["metadata"]
    kind = QUESTION_TYPE_LABELS[metadata["question_type"]]
    st.caption(f"题号 {qid} · {kind} · {'不可答' if '_abs' in qid else '可答'} · "
               f"当前选中运行 {correct}/{len(runs)} 对")
    st.text(metadata["question"])
    st.caption("参考答案")
    st.code(str(question["reference"]), language=None, wrap_lines=True)
    for start in range(0, len(runs), 3):
        batch = runs[start:start + 3]
        for column, run in zip(st.columns(len(batch)), batch, strict=True):
            row = run["records"][qid]
            card_label = run[label_key]
            verdict = ":green[正确]" if row["autoeval_label"]["label"] else ":red[错误]"
            task = SETTINGS[run["summary"]["benchmark"]]
            date = row["metadata"]["question_date"]
            with column.container(border=True):
                st.markdown(f"**{card_label}**")
                st.markdown(f"判定 {verdict} · 设置 {task} · 提问日期 {date}")
                if run.get("checkpoint") and run["checkpoint"] not in card_label:
                    st.caption(run["checkpoint"])
                st.code(row["hypothesis"], language=None, wrap_lines=True)


def _render_run_configs(runs, label_key="label"):
    with st.expander("运行配置"):
        for run in runs:
            st.markdown(f"**{run[label_key]}**")
            st.json({"目录": str(run["directory"]), "模型配置": run["summary"]["settings"],
                     "评分配置": run["summary"]["judge"]}, expanded=False)


def show_scores(runs, colors=None, show_chart=True):
    """方法看板可直接使用 load_runs 的原始结果与自定义配色。"""
    if show_chart:
        if colors is None:
            colors, groups = {}, {}
            for run in runs:
                summary = run["summary"]
                identity = (summary["method"], json.dumps(summary["settings"], sort_keys=True),
                            summary["judge"]["model"])
                group = groups.setdefault(identity, len(groups))
                hue = (0.60 + group * 0.618) % 1
                lightness = 0.42 if SETTINGS[summary["benchmark"]] == "S" else 0.66
                rgb = hls_to_rgb(hue, lightness, 0.60)
                colors[run["label"]] = "#" + "".join(f"{round(v * 255):02x}" for v in rgb)
        _render_accuracy_chart(runs, colors, title_label="LongMemEval", label_key="label",
                               legend_groups=_legend_groups(runs, "label"))
    st.subheader("准确率统计")
    _render_accuracy_table(runs)


def show_answers(runs):
    st.subheader("逐题回答对照")
    _render_answers_content(runs)


def show_runs(runs):
    """展示一组（运行标签，已评分设置目录），供公共与各方法看板共用。"""
    try:
        runs = load_runs(runs)
    except (OSError, KeyError, ValueError) as error:
        st.error(f"无法读取评估结果。{error}")
        return
    with dashboard_section("准确率对比"):
        show_scores(runs)
        _render_run_configs(runs)
    with dashboard_section("逐题回答对照"):
        _render_answers_content(runs)


def _sidebar_checkboxes(title, options, key_prefix, label_fn):
    with st.sidebar.container(border=True):
        st.markdown(f"**{title}**")
        return [
            option for option in options
            if st.checkbox(label_fn(option), value=True, key=f"{key_prefix}:{option}")
        ]


def _sidebar_configs(configs, *, selected_scopes, total_runs):
    def set_selected(keys, selected):
        for key in keys:
            st.session_state[key] = selected

    def toggle_method(parent_key, keys):
        set_selected(keys, st.session_state[parent_key])

    def toggle_expand(key):
        st.session_state[key] = not st.session_state[key]

    by_method = defaultdict(list)
    for cfg in configs:
        st.session_state.setdefault(cfg["id"], True)
        by_method[cfg["method"]].append(cfg)

    with st.sidebar.container(border=True):
        with st.container(horizontal=True, horizontal_alignment="distribute",
                          vertical_alignment="center", gap="xsmall"):
            st.markdown("**参与比较的配置**", width="content")
            if len(configs) > 1:
                keys = [cfg["id"] for cfg in configs]
                with st.container(horizontal=True, vertical_alignment="center",
                                  gap="xsmall", width="content"):
                    st.button("全选", type="tertiary", width="content",
                              on_click=set_selected, args=(keys, True))
                    st.button("清空", type="tertiary", width="content",
                              on_click=set_selected, args=(keys, False))

        for method, group in by_method.items():
            if len(group) == 1:
                cfg = group[0]
                st.checkbox(cfg["label"], key=cfg["id"], help=cfg["help"], persist_state="page")
                continue
            parent_key = f"lme-method:{method}"
            expanded_key = f"lme-expand:{method}"
            child_keys = [cfg["id"] for cfg in group]
            count = sum(st.session_state[key] for key in child_keys)
            st.session_state[parent_key] = count == len(child_keys)
            expanded = st.session_state.setdefault(expanded_key, False)
            with st.container(horizontal=True, horizontal_alignment="distribute",
                              vertical_alignment="center", gap="xsmall"):
                st.checkbox(f"**{method}**（{count}/{len(child_keys)}）", key=parent_key,
                            on_change=toggle_method, args=(parent_key, child_keys))
                st.button("▾" if expanded else "▸", key=f"lme-toggle:{method}", type="tertiary",
                          width="content", help="收起子项" if expanded else "展开子项",
                          on_click=toggle_expand, args=(expanded_key,))
            if expanded:
                with st.columns([1, 16], gap="small")[1]:
                    for cfg in group:
                        st.checkbox(cfg["short_label"], key=cfg["id"], help=cfg["help"],
                                    persist_state="page")

        selected = [cfg for cfg in configs if st.session_state[cfg["id"]]]
        selected_runs = sum(
            1 for cfg in selected for scope in selected_scopes if scope in cfg["runs"]
        )
        st.caption(f"当前选中 · {selected_runs} / {total_runs} 份结果")
    return selected


def main(argv=None):
    paths = parse_run_paths("LongMemEval", argv)
    st.set_page_config(page_title="LongMemEval · 运行比较", layout="wide")
    st.title("LongMemEval · 运行比较")
    with st.sidebar.container(border=True):
        with st.container(horizontal=True, horizontal_alignment="distribute",
                          vertical_alignment="center", gap="xsmall"):
            st.markdown("**数据概览**", width="content")
            if st.button("刷新数据", type="tertiary", width="content"):
                st.cache_data.clear()
        overview_caption = st.empty()
    try:
        prepared = load_prepared_runs(paths)
        configs = _config_entries(prepared)
    except (OSError, KeyError, ValueError) as error:
        st.error(f"无法读取评估结果。{error}")
        return

    _assign_compact_labels(configs)
    methods = {cfg["method"] for cfg in configs}
    available_scopes = [scope for scope in SETTINGS if any(scope in cfg["runs"] for cfg in configs)]
    overview_caption.caption(
        f"已加载 · {len(prepared)} 份结果 · {len(methods)} 个方法  \n"
        f"{' / '.join(SETTINGS[scope] for scope in available_scopes)} · {len(prepared[0]['records'])} 题"
    )
    with st.sidebar.container(border=True):
        st.markdown("**看板视图**")
        view = st.radio("看板视图", VIEWS, label_visibility="collapsed")
    selected_scopes = available_scopes
    if len(available_scopes) > 1:
        selected_scopes = _sidebar_checkboxes(
            "评估设置", available_scopes, key_prefix="lme-scope", label_fn=SCOPE_TITLES.__getitem__,
        )
        if not selected_scopes:
            st.info("请在左侧勾选至少一个评估设置。")
            return
    available_configs = [
        cfg for cfg in configs if any(scope in cfg["runs"] for scope in selected_scopes)
    ]
    selected_configs = _sidebar_configs(
        available_configs, selected_scopes=selected_scopes, total_runs=len(prepared),
    )
    if not selected_configs:
        st.info("请在左侧勾选至少一个运行配置。")
        return

    active_scopes = [
        scope for scope in selected_scopes if any(scope in cfg["runs"] for cfg in selected_configs)
    ]
    selected_runs_by_scope = {scope: [] for scope in active_scopes}
    selected_runs = []
    for cfg in selected_configs:
        for scope in active_scopes:
            if scope not in cfg["runs"]:
                continue
            label = cfg["label"]
            run = {
                **cfg["runs"][scope], "color": cfg["color"], "chart_label": label,
                "card_label": f"{label} · {SETTINGS[scope]}" if len(active_scopes) > 1 else label,
            }
            selected_runs_by_scope[scope].append(run)
            selected_runs.append(run)
    st.caption("悬停图例可高亮对应序列，单击图例可切换显隐；侧边栏可按设置与配置筛选。")

    if view == VIEWS[0]:
        for scope, runs in selected_runs_by_scope.items():
            with dashboard_section(f"{SCOPE_TITLES[scope]} · 准确率"):
                colors = {run["chart_label"]: run["color"] for run in runs}
                _render_accuracy_chart(runs, colors, title_label=SCOPE_TITLES[scope],
                                       legend_groups=_legend_groups(runs))
        if len(active_scopes) == 2:
            paired = [cfg for cfg in selected_configs if len(cfg["runs"]) == 2]
            if paired:
                _render_paired_delta_section(paired)
        with dashboard_section("准确率统计"):
            _render_accuracy_table(selected_runs, label_key="chart_label")
            _render_run_configs(selected_runs, label_key="card_label")
    else:
        with dashboard_section("逐题回答对照"):
            _render_answers_content(selected_runs, label_key="card_label")


if __name__ == "__main__":
    main()
