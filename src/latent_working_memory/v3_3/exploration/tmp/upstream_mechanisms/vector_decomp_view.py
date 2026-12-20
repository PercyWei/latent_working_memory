"""纯向量均值与方差分解，使用上游看板传入的分节、配色和绘图函数。"""

import math
from operator import itemgetter

import streamlit as st

from latent_working_memory.dashboard_charts import (
    interactive_bar_chart_spec,
    interactive_layer_drilldown_spec,
    interactive_line_chart_spec,
    interactive_linked_line_grid_spec,
    linked_grid_panel_size,
    measure_container_width,
    render_vega_chart,
)
from latent_working_memory.v3_3.exploration import REGIONS
from latent_working_memory.v3_3.exploration.exp7p_unified_xray_probe.summarize import (
    REGION_LABELS,
    REGION_PREFIX,
)


_DI = "distractor_soft"
_PROJECTIONS = {"k": "K（RoPE 前）", "v": "V"}
_SLOT_TARGETS = {"raw": "L0 原始 H", "normed": "L0 RMSNorm(H)", "k": "逐层 K（RoPE 前）", "v": "逐层 V"}
_H_LABELS = {"raw": "输入 H", "normed": "归一化输入 H"}
_P_DEF = "用区域均值向量的平方模除以各位置向量平方模的均值。"
_P_READ = "越接近 1，各位置向量越被同一个公共方向主导，token 之间携带的个体差异占比越小；越接近 0，个体差异占比越大。"
_RANK_DEF = "将中心化协方差矩阵的特征值归一化为概率，取其信息熵的指数。"
_RANK_READ = "数值越高，去均值后的个体内容分布在越多正交方向上，表达维度越丰富（均匀分布在 d 个方向上时等于 d）；越低，表示个体差异集中在少数方向上。"
_COS_DEF = "计算 di=orig 与同题 di=text 在同一区域的均值向量余弦。"
_COS_READ = "接近 1 表示公共偏置方向与纯文本接近；接近 0 表示几乎无关（正交）；为负表示方向相反（夹角大于 90°）。"
_MEAN_COS_READ = "平均余弦越接近 1，方向越一致。均值接近 0 也可能来自正负余弦相抵。"
_PERP_DEF = "取 di=orig 均值中与 di=text 均值正交的分量，将其模长除以 di=orig 中心化能量的平方根。"
_PERP_READ = "远大于 1 表示偏离纯文本方向的公共偏置远强于 token 自身的内容波动；远小于 1 表示自身内容波动占主导（虚线 1 为两者相等）。"
_L0_TABLE_HELP = {
    "mean_norm": "L0 干扰区平均 L2 模长 · l0_hidden.{space}.distractor_soft.mean_norm",
    "p_global": "L0 干扰区全局均值能量比 · l0_hidden.{space}.distractor_soft.p_global",
    "erank_centered": "L0 干扰区中心化有效秩 · l0_hidden.{space}.distractor_soft.erank_centered",
    "mean_cos_vs_text": "L0 干扰区均值与 di=text 余弦 · l0_hidden.{space}.distractor_soft.mean_cos_vs_text",
    "r_perp": "L0 干扰区正交偏置信噪比 · l0_hidden.{space}.distractor_soft.r_perp",
    "phase_period": "编码相位周期 · l0_hidden.raw_slots.phase_period",
    "between_share": "L0 干扰区槽间方差占比 · l0_hidden.{space}_slots.between_share",
    "erank_within_slot": "L0 干扰区槽内中心化有效秩 · l0_hidden.{space}_slots.erank_within_slot",
}


def _l0_bars(entries, settings, ui, space, field, title, definition, read, reference=None):
    st.markdown(f"**{title}**")
    log = field == "erank_centered" and st.checkbox("对数纵轴", key="vd_l0_erank_log")
    points = []
    for key, entry in entries.items():
        for region in REGIONS:
            value = entry["l0_hidden"][space][region][field]
            if value is None or (log and value <= 0):
                continue
            points.append({"设置": settings[key]["short_label"], "区域": REGION_PREFIX[region], field: value})
    if not points:
        return
    colors, groups = ui.palette(settings, points)
    labels = [REGION_PREFIX[r] for r in REGIONS]
    y = {"field": field, "type": "quantitative", "scale": {"zero": True}}
    tooltip = [
        {"field": "设置"}, {"field": "区域"},
        {"field": field, "type": "quantitative", "format": ".2~%" if field == "p_global" else ".5g"},
    ]
    if field == "p_global":
        y["axis"] = {"format": ".1~%"}
    spec = interactive_bar_chart_spec(
        x={
            "field": "区域", "type": "nominal", "sort": labels,
            "scale": {"domain": labels}, "axis": {"labelAngle": 0},
        },
        y=y, colors=colors, series_field="设置", legend_groups=groups, height=300, tooltip=tooltip,
        y_references=() if reference is None else (reference,),
    )
    ui.render_bars(
        points, spec,
        f"横轴为区域，纵轴为{title}（l0_hidden.{space}.<region>.{field}）",
        reference, log,
    )
    ui.caption(definition, read)


def _l0_di_bars(entries, settings, ui, space, field, title, definition, read, reference):
    st.markdown(f"**{title}**")
    points = [
        {"设置": settings[key]["short_label"], field: value}
        for key, entry in entries.items()
        if (value := entry["l0_hidden"][space][_DI][field]) is not None
    ]
    if not points:
        return
    labels = [p["设置"] for p in points]
    colors, groups = ui.palette(settings, points)
    spec = interactive_bar_chart_spec(
        x={
            "field": "设置", "type": "nominal", "sort": labels,
            "scale": {"domain": labels, "paddingInner": 0.35, "paddingOuter": 0.2},
            "axis": {"labelAngle": -35 if len(labels) > 4 else 0},
        },
        y={"field": field, "type": "quantitative", "scale": {"zero": True}},
        colors=colors, series_field="设置", legend_groups=groups, height=300,
        tooltip=[
            {"field": "设置"},
            {"field": field, "type": "quantitative", "format": ".5g"},
        ],
        y_references=(reference,),
    )
    for layer in spec["layer"][0]["layer"]:
        layer.get("encoding", {}).pop("xOffset", None)
    ui.render_bars(
        points, spec,
        f"横轴为设置，纵轴为{title}（l0_hidden.{space}.{_DI}.{field}）",
        reference, False,
    )
    ui.caption(definition, read)


def _l0(entries, settings, ui):
    space = st.radio(
        "表示空间", ("raw", "normed"), horizontal=True, key="vd_l0_space",
        format_func={"raw": "原始 H", "normed": "归一化 RMSNorm(H)"}.__getitem__,
    )
    prefix = _H_LABELS[space]
    left, right = st.columns(2, border=True)
    with left:
        _l0_bars(entries, settings, ui, space, "p_global", f"L0 {prefix} 的全局均值能量比", _P_DEF, _P_READ)
    with right:
        _l0_bars(entries, settings, ui, space, "erank_centered", f"L0 {prefix} 的中心化有效秩", _RANK_DEF, _RANK_READ)
    paired = {key: entry for key, entry in entries.items() if entry["has_text"]}
    if paired:
        left, right = st.columns(2, border=True)
        with left:
            _l0_di_bars(
                paired, settings, ui, space, "mean_cos_vs_text",
                f"L0 干扰区{prefix} 均值与 di=text 的余弦相似度",
                "计算干扰区在 di=orig 与同题 di=text 下的均值向量余弦。",
                _COS_READ, 0.0,
            )
        with right:
            _l0_di_bars(
                paired, settings, ui, space, "r_perp",
                f"L0 干扰区{prefix} 的正交偏置信噪比",
                "取干扰区 di=orig 均值中与 di=text 均值正交的分量，将其模长除以 di=orig 中心化能量的平方根。",
                _PERP_READ, 1.0,
            )
    with st.expander("干扰区 L0 明细表", expanded=False):
        rows = []
        for key, entry in entries.items():
            hidden = entry["l0_hidden"]
            di = hidden[space][_DI]
            slots = hidden[f"{space}_slots"] or {}
            rows.append({
                "设置": settings[key]["short_label"],
                "mean_norm": di["mean_norm"], "p_global": di["p_global"],
                "erank_centered": di["erank_centered"],
                "mean_cos_vs_text": di["mean_cos_vs_text"], "r_perp": di["r_perp"],
                "phase_period": entry["phase_period"], "between_share": slots.get("between_share"),
                "erank_within_slot": slots.get("erank_within_slot"),
            })
        column_config = {
            "设置": st.column_config.TextColumn(pinned=True),
            **{
                col: st.column_config.NumberColumn(help=desc.format(space=space))
                for col, desc in _L0_TABLE_HELP.items()
            },
        }
        st.dataframe(rows, hide_index=True, width="stretch", column_config=column_config)


def _kv(entries, settings, ui):
    left, right = st.columns(2)
    proj = left.radio(
        "投影", ("k", "v"), format_func=_PROJECTIONS.__getitem__, horizontal=True, key="vd_kv_proj",
    )
    region = right.selectbox(
        "区域", REGIONS, index=REGIONS.index(_DI), format_func=REGION_LABELS.__getitem__,
        key="vd_kv_region",
    )
    layers = {}
    for key, entry in entries.items():
        rows = []
        for row in entry["layers"]:
            text = row[f"{proj}_text"][region] if entry["has_text"] else {}
            rows.append({
                "layer": row["layer"], **row[proj][region],
                "p_global_text": text.get("p_global"), "erank_centered_text": text.get("erank_centered"),
            })
        layers[key] = rows

    proj_label, region_label = _PROJECTIONS[proj], REGION_LABELS[region]
    base_path = f"layers[i].{proj}.{region}"
    left, right = st.columns(2, border=True)
    with left:
        title = f"{region_label} {proj_label} 的全局均值能量比"
        st.markdown(f"**{title}**")
        metrics = {"p_global": "di=orig"}
        if st.checkbox("叠加 di=text（虚线）", key="vd_kv_p_text"):
            metrics["p_global_text"] = "di=text"
        if ui.layer_chart(layers, settings, f"{title}（{base_path}.p_global）", metrics, zero=True, pct=True):
            ui.caption(_P_DEF + "分子和分母分别跨头求和后再相除。", _P_READ)
    with right:
        title = f"{region_label} {proj_label} 的中心化有效秩"
        st.markdown(f"**{title}**")
        metrics = {"erank_centered": "di=orig"}
        if st.checkbox("叠加 di=text（虚线）", key="vd_kv_erank_text"):
            metrics["erank_centered_text"] = "di=text"
        if ui.layer_chart(layers, settings, f"{title}（{base_path}.erank_centered）", metrics):
            ui.caption(_RANK_DEF + "逐头计算后对有效头取平均。", _RANK_READ)

    paired = {key: rows for key, rows in layers.items() if entries[key]["has_text"]}
    if not paired:
        return
    concat = st.checkbox("跨头拼接（concat）", key="vd_kv_concat")
    mode = "先拼接各头的向量再计算。" if concat else "逐头计算后对有效头取平均。"
    left, right = st.columns(2, border=True)
    with left:
        title = f"{region_label} {proj_label} 均值与 di=text 的余弦相似度"
        st.markdown(f"**{title}**")
        field = "mean_cos_vs_text_concat" if concat else "mean_cos_vs_text"
        if ui.layer_chart(paired, settings, f"{title}（{base_path}.{field}）", {field: ""}, reference=0.0):
            ui.caption(_COS_DEF + mode, _COS_READ if concat else _MEAN_COS_READ)
    with right:
        title = f"{region_label} {proj_label} 的正交偏置信噪比"
        st.markdown(f"**{title}**")
        field = "r_perp_concat" if concat else "r_perp_head_mean"
        log = st.checkbox("对数纵轴", key="vd_kv_rperp_log")
        if ui.layer_chart(paired, settings, f"{title}（{base_path}.{field}）", {field: ""}, reference=1.0, log=log):
            ui.caption(
                _PERP_DEF + mode,
                _PERP_READ if concat else "虚线为 1。曲线高于虚线表示各头的正交分量与波动尺度之比平均大于 1。",
            )


def _slot_heat_points(entry, proj):
    points = []
    for row in entry["layers"]:
        layer = row["layer"]
        slots = row[f"{proj}_slots"]
        for i in range(entry["phase_period"]):
            share = slots["per_slot_variance_share"][i]
            if share is None:
                continue
            points.append({
                "层号": f"L{layer}", "layer": layer, "槽位": i, "方差贡献占比": share,
            })
    return points


def _slot_attn_points(phase):
    points = []
    for layer_key, shares in sorted(phase["layers_attn_share"].items(), key=lambda kv: int(kv[0])):
        layer = int(layer_key)
        for i, share in enumerate(shares):
            if share is not None:
                points.append({
                    "层号": f"L{layer}", "layer": layer, "槽位": i, "注意力占比": share,
                })
    return points


def _slot_heatmap_spec(period, layer_ids, value_field, fmt, vmax, scale_mode, description):
    slots = list(range(period))
    return {
        "description": description,
        "mark": {"type": "rect"},
        "encoding": {
            "x": {
                "field": "槽位", "type": "ordinal", "sort": slots, "title": None,
                "scale": {"domain": slots},
                "axis": {
                    "values": list(range(0, period, 32 if period >= 128 else 16)),
                    "labelAngle": 0, "ticks": True,
                },
            },
            "y": {
                "field": "layer", "type": "ordinal", "sort": layer_ids, "title": None,
                "scale": {"domain": layer_ids},
                "axis": {
                    "values": [i for i in layer_ids if i % 5 == 0 or i == layer_ids[-1]],
                    "labelExpr": "'L' + datum.label",
                },
            },
            "color": {
                "field": value_field, "type": "quantitative",
                "scale": {
                    "type": "sqrt" if scale_mode == "平方根" else "linear",
                    "domain": [0, vmax], "scheme": "orangered",
                },
                "legend": {
                    "title": None, "format": fmt, "orient": "right",
                    # 两图按 99.999% 预留等宽色标，末尾零宽空格防止 Vega 测宽时裁掉补白。
                    "labelFont": "monospace",
                    "labelExpr": r"pad(datum.label, 7, ' ', 'right') + '\u200b'",
                },
            },
            "tooltip": [
                {"field": "层号", "type": "nominal"},
                {"field": "槽位", "type": "ordinal"},
                {"field": value_field, "type": "quantitative", "format": fmt},
            ],
        },
        "height": 260, "autosize": {"type": "fit-x", "contains": "padding", "resize": True},
        "background": "transparent", "config": {"view": {"stroke": None}},
    }


def _slot_heatmaps(periodic, phases, settings, proj, ui):
    keys = list(periodic)
    default_idx = max(
        range(len(keys)),
        key=lambda idx: max(
            (row[f"{proj}_slots"]["between_share"] or 0.0 for row in periodic[keys[idx]]["layers"]),
            default=0.0,
        ),
    )
    c1, c2 = st.columns([1.6, 1.0])
    key = c1.selectbox(
        "设置", keys, index=default_idx,
        format_func=lambda k: (
            f"{settings[k]['short_label']}（P={periodic[k]['phase_period']}，"
            f"均匀基线 {1 / periodic[k]['phase_period']:.2%}）"
        ),
        key="vd_slot_heat_setting",
    )
    scale_mode = c2.radio(
        "色阶", ["平方根", "线性"], horizontal=True, key="vd_slot_heat_scale",
    )
    var_datasets = {k: _slot_heat_points(entry, proj) for k, entry in periodic.items()}
    vmax_var = max((p["方差贡献占比"] for points in var_datasets.values() for p in points), default=0) or 1e-6
    attn_datasets = {
        k: _slot_attn_points(phase) for k, phase in phases.items()
        if k in periodic and phase.get("layers_attn_share")
    }
    vmax_attn = max((p["注意力占比"] for points in attn_datasets.values() for p in points), default=0) or 1e-6
    entry = periodic[key]
    period = entry["phase_period"]
    layer_ids = [row["layer"] for row in entry["layers"]]

    st.markdown(f"**{_PROJECTIONS[proj]} 各槽位方差贡献占比**")
    var_spec = _slot_heatmap_spec(
        period, layer_ids, "方差贡献占比", ".3~%", vmax_var, scale_mode,
        f"横轴为周期槽位，纵轴为层号，颜色为方差贡献占比（layers[i].{proj}_slots.per_slot_variance_share）",
    )
    render_vega_chart(var_datasets[key], var_spec)

    st.markdown("**各槽位注意力占比**")
    if key in attn_datasets and attn_datasets[key]:
        attn_spec = _slot_heatmap_spec(
            period, layer_ids, "注意力占比", ".2~%", vmax_attn, scale_mode,
            "横轴为周期槽位，纵轴为层号，颜色为干扰区各槽位注意力占比（exp7p_phase_l0.layers_attn_share）",
        )
        render_vega_chart(attn_datasets[key], attn_spec)
    else:
        st.info("当前设置尚未接入 exp7p 的全层周期槽位注意力数据。")
    ui.caption(
        "上下两图共用所选设置与色阶、各自沿已选周期设置统一色标上限（横轴为周期槽位，纵轴为层号）。"
        "上图为各槽方差贡献占比（同行之和等于该层槽间方差占比）；"
        "下图为各槽占该层干扰区总注意力的比例（同行之和为 100%，均匀基线 1/P）。",
        "颜色越深，该层该槽位的方差贡献或注意力占比越高；整行接近均匀浅色说明无明显固定槽位异常。"
        "单行孤立深点反映少数槽位突发偏离或抢占，跨层纵向深带反映固定槽段在多层持续偏离；"
        "上下同列同时变深说明向量偏离与注意力集中落于同一批槽位，仅上图深而下图均匀则说明该偏离未转化为注意力倾斜。",
    )


def _slot_charts(rows, source, setting, target, slot_path, ui):
    period = len(rows)
    x = {
        "field": "槽位", "type": "quantitative", "axis": {"format": "d", "tickMinStep": 1},
        "scale": {"domain": [0, period - 1], "nice": False},
    }
    target_label = _SLOT_TARGETS[target]
    left, right = st.columns(2, border=True)
    with left:
        title = f"{target_label} 各槽位均值模长"
        st.markdown(f"**{title}**")
        points = [
            {"槽位": r["槽位"], "指标": "槽均值模长", "模长": r["槽均值模长"]}
            for r in rows if r["槽均值模长"] is not None
        ]
        if points:
            colors = {"槽均值模长": setting["color"]}
            rms = source[f"{target}_slots"]["per_slot_rms_norm"]
            if any(value is not None for value in rms):
                colors["槽内 RMS 模长"] = "#808894"
                points.extend(
                    {"槽位": i, "指标": "槽内 RMS 模长", "模长": value}
                    for i, value in enumerate(rms) if value is not None
                )
            mean_energy = source[target][_DI]["mean_energy"]
            global_norm = math.sqrt(mean_energy) if mean_energy is not None else None
            spec = interactive_line_chart_spec(
                x=x, y={"field": "模长", "type": "quantitative", "scale": {"zero": True}},
                colors=colors, series_field="指标",
                dashes={"槽均值模长": [], "槽内 RMS 模长": [6, 4]}, height=300,
                tooltip=[
                    {"field": "槽位"}, {"field": "指标"},
                    {"field": "模长", "type": "quantitative", "format": ".5g"},
                ],
                y_references=() if global_norm is None else (global_norm,),
            )
            if global_norm is not None:
                spec["layer"][0]["layer"][0]["data"] = {"values": [{}]}
            ui.render(
                points, spec,
                f"横轴为相位槽位，纵轴为{title}（{slot_path}.per_slot_mean_norm / per_slot_rms_norm）",
                axis_titles={"x": "相位槽位"},
            )
            ui.caption(
                "实线为各槽均值向量的 L2 模长 ||μ_s||，虚线为槽内 token 的均方根（RMS）模长，"
                "水平虚线为干扰区全局均值模长 ||μ||（K/V 按跨头拼接计算）。",
                "实线明显高于水平虚线，说明该槽均值的幅值异常偏大（幅值驱动的槽间偏移）；"
                "实线紧贴虚线表示该槽内各样本方向高度一致、几乎不随内容变化，实线远低于虚线则说明槽内方向分散。",
            )
        else:
            st.info(
                "当前本地产物尚未采集各槽位均值模长（per_slot_mean_norm）；"
                "重跑 collect_vector_decomp.py 与 prepare.py 后自动展示。"
            )
    with right:
        title = f"{target_label} 各槽位均值方向余弦"
        st.markdown(f"**{title}**")
        colors = {"与全局均值余弦": setting["color"], "与 di=text 均值余弦": "#808894"}
        points = [
            {"槽位": r["槽位"], "参照": label, "余弦": r[label]}
            for label in colors for r in rows if r[label] is not None
        ]
        if points:
            present = {p["参照"] for p in points}
            spec = interactive_line_chart_spec(
                x=x, y={"field": "余弦", "type": "quantitative", "scale": {"zero": False}},
                colors={k: v for k, v in colors.items() if k in present}, series_field="参照",
                dashes={"与全局均值余弦": [], "与 di=text 均值余弦": [6, 4]}, height=300,
                tooltip=[
                    {"field": "槽位"}, {"field": "参照"},
                    {"field": "余弦", "type": "quantitative", "format": ".5g"},
                ],
                y_references=(0.0,),
            )
            spec["layer"][0]["layer"][0]["data"] = {"values": [{}]}
            ui.render(
                points, spec,
                f"横轴为相位槽位，纵轴为{title}（{slot_path}.per_slot_cos_vs_mean / per_slot_cos_vs_text_mean）",
                axis_titles={"x": "相位槽位"},
            )
            definition = "实线为各槽均值与 di=orig 干扰区全局均值的方向余弦，虚线为与同题 di=text 干扰区全局均值的方向余弦"
            if target in _PROJECTIONS:
                ui.caption(
                    definition + "，逐头计算后对有效头取平均（水平虚线为 0）。",
                    "实线接近 1 表示该槽与全局均值同向（若方差贡献高则主要源于左图模长差异）；"
                    "实线跌向 0 或为负表示方向明显偏转甚至反向（逐头平均接近 0 也可能源于跨头正负相抵）。"
                    "虚线反映各槽偏离纯文本公共方向的程度。",
                )
            else:
                ui.caption(
                    definition + "（水平虚线为 0）。",
                    "实线接近 1 表示该槽与全局均值同向（若方差贡献高则主要源于左图模长差异）；"
                    "实线跌向 0 或为负（夹角 > 90°）表示该槽方向相对全局均值明显偏转甚至反向。"
                    "虚线反映各槽偏离纯文本公共方向的程度。",
                )


def _slot_profile(periodic, settings, proj, ui):
    choice, space, depth = st.columns(3)
    key = choice.selectbox(
        "设置", list(periodic), format_func=lambda k: settings[k]["short_label"], key="vd_slot_setting",
    )
    entry = periodic[key]
    target = space.selectbox(
        "表示", list(_SLOT_TARGETS), index=list(_SLOT_TARGETS).index(proj),
        format_func=_SLOT_TARGETS.__getitem__, key="vd_slot_target",
    )
    if target in _PROJECTIONS:
        layers = {row["layer"]: row for row in entry["layers"]}
        last = max(layers)
        index = depth.slider("层号", 0, last, 0, key="vd_slot_layer") if last else 0
        if index not in layers:
            st.info("当前设置在该层没有槽位数据。")
            return
        source = layers[index]
        slot_path = f"layers[{index}].{target}_slots"
    else:
        source = entry["l0_hidden"]
        slot_path = f"l0_hidden.{target}_slots"
    slots = source[f"{target}_slots"]
    text_cos = slots["per_slot_cos_vs_text_mean"]
    rows = [
        {
            "槽位": i, "曝光比例": entry["slot_exposure"][i], "方差贡献占比": share,
            "槽均值模长": slots["per_slot_mean_norm"][i],
            "与全局均值余弦": slots["per_slot_cos_vs_mean"][i],
            "与 di=text 均值余弦": text_cos[i] if text_cos is not None else None,
            "偏移能量": slots["per_slot_shift_energy"][i],
        }
        for i, share in enumerate(slots["per_slot_variance_share"])
    ]
    _slot_charts(rows, source, settings[key], target, slot_path, ui)
    ranked = sorted(
        (r for r in rows if r["方差贡献占比"] is not None), key=itemgetter("方差贡献占比"), reverse=True,
    )
    st.markdown("**Top-10 槽位明细**")
    st.dataframe(
        ranked[:10], hide_index=True, width="stretch",
        column_config={
            "曝光比例": st.column_config.NumberColumn(
                format="%.6g", help="槽位曝光比例 · l0_hidden.raw_slots.exposure",
            ),
            "方差贡献占比": st.column_config.NumberColumn(
                format="%.6g", help=f"槽位方差贡献占比 · {slot_path}.per_slot_variance_share",
            ),
            "槽均值模长": st.column_config.NumberColumn(
                help=f"槽均值向量 L2 模长 · {slot_path}.per_slot_mean_norm",
            ),
            "与全局均值余弦": st.column_config.NumberColumn(
                help=f"槽均值与 di=orig 干扰区全局均值余弦 · {slot_path}.per_slot_cos_vs_mean",
            ),
            "与 di=text 均值余弦": st.column_config.NumberColumn(
                help=f"槽均值与 di=text 干扰区全局均值余弦 · {slot_path}.per_slot_cos_vs_text_mean",
            ),
            "偏移能量": st.column_config.NumberColumn(
                help=f"槽均值相对全局均值的平方距离 · {slot_path}.per_slot_shift_energy",
            ),
        },
    )


def _slots(entries, phases, settings, ui):
    periodic = {key: entry for key, entry in entries.items() if entry["phase_period"] is not None}
    if not periodic:
        st.info("当前选中设置均无周期槽位结构。")
        return
    proj = st.radio(
        "表示", ("k", "v"), format_func=_PROJECTIONS.__getitem__, horizontal=True, key="vd_slot_proj",
    )
    layers = {
        key: [{"layer": row["layer"], **row[f"{proj}_slots"]} for row in entry["layers"]]
        for key, entry in periodic.items()
    }
    proj_label = _PROJECTIONS[proj]
    slot_path = f"layers[i].{proj}_slots"
    left, right = st.columns(2, border=True)
    with left:
        title = f"{proj_label} 槽间方差占比"
        st.markdown(f"**{title}**")
        if ui.layer_chart(
            layers, settings, f"{title}（{slot_path}.between_share）",
            {"between_share": ""}, zero=True, pct=True,
        ):
            ui.caption(
                "按各槽在干扰区的曝光比例加权槽均值与干扰区全局均值的平方距离，求和后除以干扰区中心化总能量。",
                "越接近 100%，去均值后的向量波动越由固定槽位位置主导（强槽位伪影），槽内随原文内容变化的份额越小；"
                "越接近 0%，波动主要由原文内容差异贡献，固定槽位效应越弱。",
            )
    with right:
        title = f"{proj_label} 去槽均值前后有效秩"
        st.markdown(f"**{title}**")
        metrics = {"erank_centered": "全局中心化", "erank_within_slot": "槽内中心化"}
        if ui.layer_chart(
            layers, settings,
            f"{title}（{slot_path}.erank_centered / erank_within_slot）",
            metrics,
        ):
            ui.caption(
                "实线扣除干扰区全局均值，虚线扣除各位置所属槽位的均值，分别逐头计算协方差有效秩后取平均。",
                "有效秩越高，去均值后的变化分布在越多正交方向上。"
                "虚线明显高于实线，说明固定槽位差异沿少数方向压低了整体有效秩、扣除各槽均值后槽内内容维度得以恢复；"
                "两条线接近重合，说明固定槽位差异对谱维度几乎无压缩。",
            )
    with st.container(border=True):
        st.markdown("**全层逐槽位方差与注意力分布**")
        _slot_heatmaps(periodic, phases, settings, proj, ui)
    with st.expander("单层槽位明细（模长 · 方向 · Top-10）", expanded=False):
        _slot_profile(periodic, settings, proj, ui)


_MLP_COLUMNS = (
    ("m_energy", "MLP 写入向量的平均平方模"),
    ("cross_term", "写入前 H 与 MLP 写入向量的平均交叉项"),
    ("delta_energy", "写入前后 H 的能量增量"),
    ("m_energy_ratio_vs_text", "相对 di=text 的写入能量比"),
    ("m_norm_max_to_mean", "题内最大与平均写入模长之比"),
    ("m_within_q_p_global", "题内写入均值能量比"),
    ("m_last_top10_channel_energy_share", "末位 Top-10 通道能量占比"),
    ("m_qmean_p_global", "跨题平均写入向量的均值能量比"),
    ("m_last_p_global", "跨题末位写入向量的均值能量比"),
    ("m_all_pos_cos_vs_text_mean", "问题区全部位置相对 di=text 写入余弦"),
    ("m_last_pos_cos_vs_text_mean", "问题区末位相对 di=text 写入余弦"),
)


def _mlp_axis_points(points, field, use_log, title):
    if not use_log:
        return points, False
    positive = [p for p in points if p[field] > 0]
    if not positive:
        st.caption(f"{title}没有正值，使用线性纵轴。")
        return points, False
    if len(positive) < len(points):
        st.caption(f"{title}的对数纵轴仅显示正值。")
    return positive, True


def _mlp_strength(layers, settings, ui, limits):
    st.markdown("**MLP 写入强度与分布**")
    overview_points, energy_rank_points, norm_rank_points = [], [], []
    for key, rows in layers.items():
        label = settings[key]["short_label"]
        for row in rows:
            layer = row["layer"]
            if row["m_energy"] is not None:
                overview_points.append({"层号": layer, "设置": label, "写入能量": row["m_energy"]})
            energy_rank_points.extend(
                {"层号": layer, "题序": rank, "设置": label, "写入能量": value}
                for rank, value in enumerate(row["m_question_energies_sorted"], start=1)
                if value is not None
            )
            means = row["m_within_q_ranked_norm_mean"]
            counts = row["m_within_q_ranked_norm_counts"]
            full_count = max(counts, default=0)
            norm_rank_points.extend(
                {"层号": layer, "位次": rank, "设置": label, "写入模长": value}
                for rank, (value, count) in enumerate(zip(means, counts, strict=True), start=1)
                if count == full_count and full_count > 0 and value is not None
            )

    if not overview_points:
        st.info("当前筛选下没有该指标的有效数据。")
        return
    definition = "逐位置计算问题区 MLP 写入向量的平方模长，题内取均值后再跨题等权平均。"
    has_energy_rank, has_norm_rank = bool(energy_rank_points), bool(norm_rank_points)
    if not has_energy_rank and not has_norm_rank:
        st.markdown("**全层写入能量**")
        log = st.checkbox("对数纵轴", value=True, key="vd_mlp_energy_log")
        desc = "全层写入能量（layers[i].ques_mlp.m_energy）"
        if ui.layer_chart(layers, settings, desc, {"m_energy": ""}, zero=True, log=log, limits=limits):
            ui.caption(definition, "曲线越高，该层的平均写入能量越大。可对照相邻层定位能量突增的位置。")
        st.info(
            "当前本地产物尚未采集跨题写入能量排序与题内 token 模长排序（m_question_energies_sorted / "
            "m_within_q_ranked_norm_mean）；重跑 collect_vector_decomp.py 与 prepare.py 后自动启用单击全层图联动的双排序曲线。"
        )
        return

    ctrl_top, ctrl_bot = st.columns(2)
    overview_log = ctrl_top.checkbox("全层写入能量使用对数纵轴", value=True, key="vd_mlp_energy_log")
    dist_log = ctrl_bot.checkbox("单层排序分布使用对数纵轴", value=True, key="vd_mlp_dist_log")
    overview_points, overview_log = _mlp_axis_points(overview_points, "写入能量", overview_log, "全层写入能量")
    indices = sorted({p["层号"] for p in overview_points})
    default_layer = 6 if 6 in indices else indices[0]
    width = measure_container_width("vd-mlp-strength-drilldown")
    panel_width, panel_height = linked_grid_panel_size(width, columns=2 if has_energy_rank and has_norm_rank else 1)
    colors, groups = ui.palette(settings, overview_points)
    lo, hi = limits
    overview_x = ui.layer_x()
    overview_x["scale"]["domain"] = [lo - 0.5, hi + 0.5]
    overview_y = {
        "field": "写入能量", "type": "quantitative", "title": None,
        "scale": {"type": "log"} if overview_log else {"zero": True},
    }
    layer_expr = (
        "(isDefined(selected_layer) && isDefined(selected_layer['层号']) && "
        f"length(selected_layer['层号']) > 0 ? selected_layer['层号'][0] : {default_layer})"
    )
    details = []
    for dataset, points, title, x_field, y_field, x_title in (
        ("mlp_q_energy_rank", energy_rank_points, "跨题写入能量排序", "题序", "写入能量", "题序（按写入能量降序）"),
        ("mlp_t_norm_rank", norm_rank_points, "题内 token 模长排序", "位次", "写入模长", "位次（按题内模长降序）"),
    ):
        if not points:
            continue
        values, use_log = _mlp_axis_points(points, y_field, dist_log, title)
        max_rank = max(p[x_field] for p in values)
        details.append({
            "dataset": dataset, "values": values,
            "title_expr": f"'{title}（L' + {layer_expr} + '）'",
            "x": {
                "field": x_field, "type": "quantitative", "title": x_title, "axis": {"tickMinStep": 1},
                "scale": {"domain": [0.5, 1.5] if max_rank == 1 else [1, max_rank], "nice": False},
            },
            "y": {
                "field": y_field, "type": "quantitative", "title": None,
                "scale": {"type": "log"} if use_log else {"zero": True},
            },
            "tooltip": [
                {"field": "设置"}, {"field": "层号"}, {"field": x_field, "type": "quantitative"},
                {"field": y_field, "type": "quantitative", "format": ".5g"},
            ],
        })
    spec = interactive_layer_drilldown_spec(
        overview_x=overview_x, overview_y=overview_y, colors=colors, details=details,
        overview_title="全层写入能量（单击任意层联动下方分布）",
        overview_tooltip=[
            {"field": "设置"}, {"field": "层号"}, {"field": "写入能量", "type": "quantitative", "format": ".5g"},
        ],
        select_field="层号", default_select=default_layer, series_field="设置", legend_groups=groups,
        panel_width=panel_width, panel_height=panel_height,
        description="上方为全层 MLP 写入能量（单击选定层号），下方联动展示该层的跨题写入能量排序与题内 token 模长排序"
                    "（layers[i].ques_mlp.m_energy / m_question_energies_sorted / m_within_q_ranked_norm_mean）",
    )
    spec["background"] = "transparent"
    render_vega_chart(overview_points, spec, width="content")
    ui.caption(
        definition,
        "单击全层曲线上的点或所在层的色带，查看该层的排序分布。竖直虚线标出选中层，顶部图例控制所有曲线。",
    )
    left_cap, right_cap = st.columns(2)
    with left_cap:
        if has_energy_rank:
            ui.caption(
                "跨题写入能量排序按每题的平均写入能量降序排列。各设置独立排序，题序 1 对应能量最高的题。",
                "若曲线在大部分题序上都处于高位，说明多数题的写入能量都较高。若只有最左端明显升高，少数题就可能拉高均值。",
            )
        else:
            st.caption("当前筛选下没有跨题写入能量排序数据。")
    with right_cap:
        if has_norm_rank:
            ui.caption(
                "题内 token 模长排序先将每题问题区各 token 的写入模长降序排列，再对所有题共同覆盖的位次取平均。"
                "位次 1 为各题最大模长的均值。",
                "若前一两个位次后模长迅速回落，说明强写入集中在少数 token。曲线越平缓，各位置的模长越接近。",
            )
        else:
            st.caption("当前筛选下没有题内 token 模长排序数据。")


def _mlp_vs_text(layers, settings, ui, limits):
    st.markdown("**相对 di=text 写入偏离**")
    fields = ("m_energy_ratio_vs_text", "m_all_pos_cos_vs_text_mean", "m_last_pos_cos_vs_text_mean")
    if not any(row[field] is not None for rows in layers.values() for row in rows for field in fields):
        st.info("当前选中设置没有 di=text 对照，暂不展示相对 di=text 写入偏离。")
        return
    log = st.checkbox("能量比使用对数纵轴", value=True, key="vd_mlp_ratio_log")
    left, right = st.columns(2)
    with left:
        st.markdown("**能量比**")
        desc = "相对 di=text 能量比（layers[i].ques_mlp.m_energy_ratio_vs_text）"
        if ui.layer_chart(
            layers, settings, desc, {"m_energy_ratio_vs_text": ""}, zero=True, reference=1.0, log=log, limits=limits,
        ):
            ui.caption(
                "di=orig 平均 MLP 写入能量除以同设置同题 di=text 平均写入能量（水平虚线为 1）。",
                "接近 1 表示写入幅值与等长纯文本干扰一致；远大于 1 表示软干扰触发异常能量放大。",
            )
    with right:
        st.markdown("**写入方向余弦**")
        metrics = {"m_all_pos_cos_vs_text_mean": "全部位置", "m_last_pos_cos_vs_text_mean": "末位"}
        desc = "相对 di=text 写入方向余弦（layers[i].ques_mlp.m_all_pos_cos_vs_text_mean / m_last_pos_cos_vs_text_mean）"
        if ui.layer_chart(layers, settings, desc, metrics, reference=0.0, limits=limits):
            ui.caption(
                "以同题 di=text 为对照，逐位置计算问题区 MLP 写入向量的方向余弦；实线为全部位置平均，虚线为末位位置（水平虚线为 0）。",
                "接近 1 表示写入方向与等长纯文本干扰一致；跌向 0 表示近似正交，为负表示方向相反。"
                "与左图对照可区分“方向早崩+脉冲失控”和“偶发高能量但方向仍稳”。",
            )


def _mlp_cross(layers, settings, ui, limits):
    st.markdown("**跨题写入一致性**")
    panels = {"中心化有效秩": "erank_centered", "异题余弦": "pair_cos"}
    panel_order = tuple(panels)
    points = []
    colors, dashes, groups, labels = {}, {}, {}, {}
    for key, rows in layers.items():
        label = settings[key]["short_label"]
        for name, suffix, dash in (("qmean", "题内均值", []), ("last", "末位", [6, 4])):
            series = f"{label} · {suffix}"
            values = [
                {"指标": panel, "序列": series, "层号": row["layer"], "值": value}
                for panel, metric in panels.items() for row in rows
                if (value := row[f"m_{name}_{metric}"]) is not None
            ]
            if not values:
                continue
            points.extend(values)
            colors[series] = settings[key]["color"]
            dashes[series] = dash
            groups.setdefault(label, []).append(series)
            labels[series] = suffix
    if not points:
        st.info("当前筛选下没有该指标的有效数据。")
        return
    width = measure_container_width("vd-mlp-cross-grid")
    panel_width, panel_height = linked_grid_panel_size(width, columns=len(panel_order))
    lo, hi = limits
    x = ui.layer_x()
    x["scale"]["domain"] = [lo - 0.5, hi + 0.5]
    y = {"field": "值", "type": "quantitative", "title": None, "scale": {"zero": False}}
    spec = interactive_linked_line_grid_spec(
        x=x, y=y, colors=colors, panel_field="指标", panel_order=panel_order, series_field="序列",
        dashes=dashes, legend_groups=list(groups.values()), legend_group_titles=list(groups),
        legend_display_labels=labels, columns=len(panel_order), panel_width=panel_width, panel_height=panel_height,
        tooltip=[
            {"field": "指标"}, {"field": "序列"}, {"field": "层号"},
            {"field": "值", "type": "quantitative", "format": ".4g"},
        ],
        description="横轴为层号，左图为跨题中心化有效秩、右图为异题余弦（layers[i].ques_mlp.m_qmean_* / m_last_*）",
    )
    spec["background"] = "transparent"
    render_vega_chart(points, spec, width="content")
    ui.caption(
        "实线取每题问题区平均 MLP 写入向量，虚线取每题末位写入向量；左图扣除跨题均值后计算协方差有效秩，"
        "右图对不同题的非零向量两两计算方向余弦后取平均。左右两图共用交互图例并按层号联动高亮。",
        "左图越高，跨题差异分布在越多正交方向上；骤降至接近 1 说明方差被单一方向主导。"
        "结合右图可区分两类成因：左图跌向 1 且右图接近 1 为全题锁死同一方向，左图跌向 1 但右图骤降为少数极端题的大模长脉冲主导协方差。",
    )


def _mlp(entries, settings, ui):
    layers = {
        key: [{"layer": row["layer"], **row["ques_mlp"]} for row in entry["layers"]]
        for key, entry in entries.items()
    }
    last = max((row["layer"] for rows in layers.values() for row in rows), default=0)
    lo, hi = (
        st.slider(
            "层号范围", 0, last, (0, last), format="L%d", key="vd_mlp_layer_range",
        )
        if last else (0, 0)
    )
    scoped = {
        key: [row for row in rows if lo <= row["layer"] <= hi]
        for key, rows in layers.items()
    }
    with st.container(border=True):
        _mlp_strength(scoped, settings, ui, limits=(lo, hi))
    with st.container(border=True):
        _mlp_vs_text(scoped, settings, ui, limits=(lo, hi))
    with st.container(border=True):
        _mlp_cross(scoped, settings, ui, limits=(lo, hi))

    with st.expander("单层 MLP 写入明细表", expanded=False):
        indices = sorted({row["layer"] for rows in layers.values() for row in rows})
        index = st.selectbox(
            "层号", indices, index=indices.index(6) if 6 in indices else 0, key="vd_mlp_table_layer",
        )
        rows = [
            {"设置": settings[key]["short_label"], **{col: row[col] for col, _ in _MLP_COLUMNS}}
            for key, series in layers.items() for row in series if row["layer"] == index
        ]
        column_config = {
            "设置": st.column_config.TextColumn(pinned=True),
            **{
                col: st.column_config.NumberColumn(help=f"{desc} · layers[{index}].ques_mlp.{col}")
                for col, desc in _MLP_COLUMNS
            },
        }
        st.dataframe(rows, hide_index=True, width="stretch", column_config=column_config)


def _render_section(group, settings, ui, render, title, caption, suffix=" · 纯向量分解"):
    entries = ui.selected(group.get("vector_decomp", {}), settings)
    if not entries:
        return
    with ui.section(f"{title}{suffix}", caption=caption):
        render(entries, settings, ui)


def render_vector_l0(group, settings, ui):
    _render_section(
        group, settings, ui, _l0, "均值与方差分解",
        caption="按四区（sys / ev / di / ques）汇总 D=all、di=orig 的输入向量。与 di=text 的方向对照仅展示干扰区。",
        suffix="",
    )


def render_vector_slots(group, settings, ui):
    entries = ui.selected(group.get("vector_decomp", {}), settings)
    if not entries:
        return
    phases = ui.selected(group.get("exp7p_phase_l0", {}), settings)
    with ui.section(
        "干扰区周期槽位分解",
        caption="本节在 D=all、di=orig 下按编码周期槽位对干扰区位置分组，对比槽间/槽内向量方差分解与全层各槽位注意力分布。",
    ):
        _slots(entries, phases, settings, ui)


def render_vector_mlp(group, settings, ui):
    _render_section(
        group, settings, ui, _mlp, "问题区 MLP 写入分解",
        caption="本节在 D=all、di=orig 下拆解问题区 MLP 对 H 的写入向量，依次从写入强度与分布、"
                "相对 di=text 的幅度与方向偏离、跨题写入一致性三个维度刻画异常脉冲（默认展示全层，可通过下方滑块调整层号范围）。",
        suffix="",
    )


def render_vector_kv(group, settings, ui):
    _render_section(
        group, settings, ui, _kv, "全层 K / V 均值与方差分解",
        caption="按层汇总所选区域的 K 或 V 向量。实线为 di=orig，叠加的虚线为 di=text。",
    )
