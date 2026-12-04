# 20261204_exp2_浅层输出模长与方向同向性分解

创建时间：20261204 16:13:37 Asia/Shanghai

最后修订时间：20261205 00:06:57 Asia/Shanghai

沿用[共用子集与输入构造](../README.md)，逐层分解回答前最后一个输入词元 `T` 的注意力输出。比较 `full` 软干扰与 `text` 等长普通词对照，测量浅层输出放大的来源和 `L6 → L7` 的几何变化。两种条件共享同题同档的证据槽与物理位置，`text` 仅替换干扰位置的嵌入。每个 checkpoint 默认使用自己的 80 道可答题，`k=0` 在同一时间轴提供问题后缀基准。仅执行前缀预填和一次问题后缀前向。

## 物理分解与指标

四区为系统头 `sink_or_system`、证据 `evidence_soft`、干扰 `distractor_soft` 与问题后缀 `question_suffix`。头 $h$ 读取 KV 头 $g(h)$。设 $s_{h,j}$ 为 `T` 读取位置 $j$ 的缩放点积，$\alpha_{h,j}$ 为应用因果与滑动窗口掩码后在全序列上归一化的权重。区域 $r$ 对应的物理位置集合为 $\mathcal I_r$。

$$
\begin{aligned}
\mathbf o_{h,r} &= \sum_{j\in\mathcal I_r}\alpha_{h,j}\mathbf v_{g(h),j}, &
A_{h,r} &= \sum_{j\in\mathcal I_r}\alpha_{h,j},\\
W_{h,r} &= \sum_{j\in\mathcal I_r}\alpha_{h,j}\|\mathbf v_{g(h),j}\|_2, &
S^{\mathrm{attn}}_{h,r} &= W_{h,r}/A_{h,r},\\
R^{\mathrm{attn}}_{h,r} &= \|\mathbf o_{h,r}\|_2/W_{h,r}, &
\|\mathbf o_{h,r}\|_2 &= A_{h,r}S^{\mathrm{attn}}_{h,r}R^{\mathrm{attn}}_{h,r}.
\end{aligned}
$$

$S^{\mathrm{attn}}$ 衡量注意力加权下的 Value 模长，$R^{\mathrm{attn}}$ 衡量加权 Value 方向的同向程度。先逐头计算，再对头取均值。无权几何在每个 KV 头内使用区域全部实际位置。`unweighted_v_norm` 为平均 Value 模长，`unweighted_r_bias` 为 Value 均值向量模长与平均 Value 模长之比。两项再对 KV 头取均值。

设 $P$ 是 `o_proj` 的线性部分，$\mathbf p_{h,r}=P(\operatorname{block}_h(\mathbf o_{h,r}))$，其中 `block` 将指定头放在拼接空间的相应位置，其余位置置零。诊断调用原投影模块，包含当前启用的 LoRA。模块带偏置时减去零输入的投影结果。

$$
\begin{aligned}
\mathbf o_r^{\mathrm{post}} &= \sum_h \mathbf p_{h,r}, &
B_r &= \sum_h \|\mathbf o_{h,r}\|_2,\\
G_r &= \frac{\sum_h \|\mathbf p_{h,r}\|_2}{B_r}, &
C_r &= \frac{\|\sum_h \mathbf p_{h,r}\|_2}{\sum_h \|\mathbf p_{h,r}\|_2},\\
\|\mathbf o_r^{\mathrm{post}}\|_2 &= B_r G_r C_r.
\end{aligned}
$$

$G_r$ 衡量 `o_proj` 对各头模长之和的增益，$C_r$ 衡量投影后各头的方向同向性。`top1_head_share`、`top4_head_share` 按逐头投影模长占其总和的最大一项与四项计算。干扰区另存逐头 `head_pre_norm`、`head_post_norm`、`head_mass`、`head_s_attn`、`head_r_attn`。各比值的分母为零时，分解因子记为 0。

| 指标 | 口径 |
|---|---|
| 残差流模长 | 每层 `input_layernorm` 前逐词元 L2 模长的区域均值。长前缀分块原生预填，只累加模长与计数。|
| Q 方向与漂移 | Q 指问题后缀的残差流隐态。`q_intra_cosine` 是同层后缀内不同位置的两两余弦均值。`q_drift_cosine_mean` 与 `q_drift_cosine_last` 分别取同题同位置相对于 `k=0` 的平均余弦和 `T` 余弦。`q_norm_ratio_vs_k0` 使用两个条件的后缀平均模长之比。|
| 注意力与得分 | `mass` 为区域 $A$。`lse` 为区域得分的 log-sum-exp，`lse_all` 覆盖全序列。`eff_per_token_logit` 为区域 `lse` 减去区域实际位置数的自然对数。`mean_logit` 和 `max_logit` 基于窗口内位置。各项先逐头计算，再取头均值。|
| 整体注意力输出 | `total_pre_o_norm` 为 `T` 的整体输出逐头 L2 均值，`total_post_o_norm` 为 `T` 经 `o_proj` 后含偏置的整体 L2，模长归约沿用共用探针口径。区域分解和整体校验使用同一套 FP32 末位注意力得分、Value 聚合与投影诊断。查询残差流按模型精度传播。|

空区域写入 `null`，例如 `k=0` 的干扰区。区域全部落在滑动窗口外时，注意力占比为 0，得分统计写入 `null`，无权几何仍覆盖该区域。

汇总对相同运行、干扰档、题号和层的 `full` 与 `text` 配对。在模长及分解因子均为正的配对上，使用 $\Delta\ln X=\ln X_{\mathrm{full}}-\ln X_{\mathrm{text}}$，因此 $\Delta\ln\|\mathbf o_r^{\mathrm{post}}\|_2=\Delta\ln B_r+\Delta\ln G_r+\Delta\ln C_r$。先求每对的差值再取均值，相应输出倍率是几何均值。`L6 → L7` 的变化使用同题两层的差值。

## A100 运行

在已同步的 A100 仓库中运行，模型使用 BF16、原生 FlashAttention 2 前缀预填并关闭 autocast。ICAE 的解码端禁用 LoRA，SDCC 的解码端沿用 checkpoint 的 LoRA。下例复用各自的复现环境，两个方法依次使用物理 GPU 0。

```bash
cd /data/percyw/projects/latent_working_memory
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

pkg=latent_working_memory.v3_3.exploration.exp2_shallow_norm_decomp
manifest=artifacts/v3-3/exploration/subset.json
out=artifacts/v3-3/exploration/exp2_shallow_norm_decomp
sdcc_name=ctxcomp-semi-dynamic-mean_pooling-doclen=1200to64-ratios=0.5_0.03125-enc=Qwen3-4B-Instruct-2507-lora-dec=Qwen3-4B-Instruct-2507-lora
icae=(--method icae --model-path ~/models/Mistral-7B-Instruct-v0.2
      --checkpoint ~/models/reproductions/icae/mistral_7b_ft_icae.safetensors)
sdcc=(--method sdcc --model-path ~/models/Qwen3-4B-Instruct-2507
      --checkpoint ~/models/reproductions/sdcc/semi-dynamic/"$sdcc_name")
```

快测各取 20 题，使用独立的输出根目录。

```bash
CUDA_VISIBLE_DEVICES=0 ~/envs/icae-v2/bin/python -u -m "$pkg.run" "${icae[@]}" \
  --manifest "$manifest" --output-root "${out}_smoke" --levels 0 8 all --max-questions 20
CUDA_VISIBLE_DEVICES=0 ~/envs/sdcc/bin/python -u -m "$pkg.run" "${sdcc[@]}" \
  --manifest "$manifest" --output-root "${out}_smoke" --levels 0 8 all --max-questions 20
uv run --frozen python -m "$pkg.summarize" --input-root "${out}_smoke"
```

全量运行各使用子集中的 80 题。`--clock` 默认 `s`，可选择 `oracle`。`--levels` 可选 `0 2 4 8 16 32 all`。支持省略 `0` 以仅保存指定档位，此时仍按题计算 `k=0` 的漂移基准。SDCC 默认使用动态倍率，可用 `--ratio 0.125` 指定固定 8× 池化。

```bash
CUDA_VISIBLE_DEVICES=0 ~/envs/icae-v2/bin/python -u -m "$pkg.run" "${icae[@]}" \
  --manifest "$manifest" --output-root "$out" --clock s --levels 0 8 all
CUDA_VISIBLE_DEVICES=0 ~/envs/sdcc/bin/python -u -m "$pkg.run" "${sdcc[@]}" \
  --manifest "$manifest" --output-root "$out" --clock s --levels 0 8 all
uv run --frozen python -m "$pkg.summarize" --input-root "$out"
```

运行目录为 `<output-root>/longmemeval/<method>/<checkpoint>/<compression>_<clock>/`，包含 `plan.json` 和条件目录 `<clock>_k<k>_<variant>/`。每个条件保存 `condition.json` 和逐题 `records.jsonl`，`k=0` 仅有 `full`。全部条件发布后写入运行级 `done.json`。汇总将未完成的条件列入 `incomplete_conditions`，在 `<input-root>/report/` 写出 `summary.json` 和 `report.md`。报告按 checkpoint 展示逐层总览、`full/text` 的三个投影因子，以及 `L6 → L7` 两侧的注意力打分和 Q 漂移。

## 交互式看板

在仓库根目录使用项目的 `.venv/` 启动 Streamlit 看板。默认产物根目录为 `artifacts/v3-3/exploration/exp2_shallow_norm_decomp`。本地只有该目录下的 `report/summary.json` 时，也可浏览跨模型对比、投影因子归因、`L6 → L7` 跳变与四区构成。也可用 `--input-root` 直接指定 `summary.json` 的路径。

```bash
dashboard=src/latent_working_memory/v3_3/exploration/exp2_shallow_norm_decomp/scripts/dashboard.sh
"$dashboard"
```

在服务器上或使用已复制到本地的完整产物时，将 `--input-root` 指向包含条件目录和 `records.jsonl` 的实验根目录，可同时查看逐头热力图和逐题诊断。侧边栏可选择是否包含运行中的条件，也可刷新最新落盘数据。

```bash
"$dashboard" --input-root /path/to/exp2_shallow_norm_decomp
```
