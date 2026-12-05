# 20261204_exp2_浅层输出模长与方向同向性分解

创建时间：20261204 16:13:37 Asia/Shanghai

最后修订时间：20261205 17:15:45 Asia/Shanghai

沿用[共用子集与输入构造](../README.md)，对回答前最后一个输入 token `T` 的注意力读出与残差流做单步逐层解剖。仅执行前缀预填和一次问题后缀前向，不做自回归生成。

## 实验目的与对照设计

本实验聚焦以下两个核心诊断问题：

1. **浅层输出模长放大的来源**：相对等长普通 token 对照，软干扰在浅层造成的注意力输出模长差异，究竟来自注意力占比、Value 模长、区域内 Value 方向同向性，还是来自 `o_proj` 的线性增益或投影后的跨头同向性。
2. **`L6 → L7` 两侧的几何与打分变化**：干扰信号经浅层持续注入问题后缀后，如何改变各区域残差流模长、问题隐态的模长与方向漂移，以及中浅层（尤其是 `L6 → L7` 跃迁前后）各区域的注意力打分竞争。

每条输入沿序列划分为四个物理区域：`sink_or_system`（系统头）、`evidence_soft`（证据 soft token）、`distractor_soft`（干扰区）与 `question_suffix`（问题后缀，末尾为 `T`）。每个 checkpoint 默认使用自己的 80 道可答题，并通过以下两组对照隔离干扰来源与剂量效应：

- **`full`（软干扰）vs `text`（普通 token 对照）**：同一道题在相同干扰档位下共享完全一致的证据 soft token、总长度与物理位置，`text` 仅将干扰位置替换为等长普通 token embedding，从而剥离序列长度效应，单独分离 soft embedding 的影响。
- **`k=0` 与多档干扰（如 `k=8`、`k=all`）**：`k=0` 在同一时间轴提供每道题无干扰时的干净问题后缀基准，用于衡量不同干扰规模下问题后缀隐态的模长膨胀与方向漂移。

## 物理分解与指标

在任意单层 Transformer 中，信号从前缀流向末位 token `T` 依次经过三个阶段：**单头内部读取 Value → 经 `o_proj` 合并所有注意力头 → 写回残差流并影响下一层表示与打分**。各项分解与诊断指标按这三个阶段组织。

以下记号覆盖单层中的四个物理区域。设查询头数为 $H_q$、KV 头数为 $H_{\mathrm{kv}}$，查询头 $h \in \{1,\dots,H_q\}$ 读取 KV 头 $g(h) \in \{1,\dots,H_{\mathrm{kv}}\}$。设 $s_{h,j}$ 为 `T` 读取位置 $j$ 的缩放点积，$\alpha_{h,j}$ 为应用因果与滑动窗口掩码后在全序列上归一化的权重。区域 $r$ 对应的物理位置集合为 $\mathcal I_r$。

### 阶段 1：单头读出分解与 Value 几何特征

#### 1）注意力读出分解

在进入 `o_proj` 之前，查询头 $h$ 从区域 $r$ 读出的向量 $\mathbf o_{h,r}$ 是区域内 Value 向量的注意力加权和，其 L2 模长可以严格恒等地分解为三个因子的乘积：

$$
\begin{aligned}
\mathbf o_{h,r} &= \sum_{j\in\mathcal I_r}\alpha_{h,j}\mathbf v_{g(h),j}, \\
A_{h,r} = \sum_{j\in\mathcal I_r}\alpha_{h,j},\quad
S^{\mathrm{attn}}_{h,r} &= \frac {\sum_{j\in\mathcal I_r}\alpha_{h,j}\|\mathbf v_{g(h),j}\|_2} {A_{h,r}},\quad
R^{\mathrm{attn}}_{h,r} = \frac {\|\mathbf o_{h,r}\|_2} {\sum_{j\in\mathcal I_r}\alpha_{h,j}\|\mathbf v_{g(h),j}\|_2}, \\
\|\mathbf o_{h,r}\|_2 &= A_{h,r}S^{\mathrm{attn}}_{h,r}R^{\mathrm{attn}}_{h,r}.
\end{aligned}
$$

这三个因子分别刻画“看了多少、每根向量有多长、方向是否抵消”：

- **$A_{h,r} \in [0, 1]$（单头注意力占比）**：
  - 区域 $r$ 内各位置归一化注意力权重之和，衡量查询头 $h$ 分配给该区域的总注意力份额（四个区域之和为 1）。
  - $A_{h,r}$ 趋近于 0 表示该头几乎不关注区域 $r$；$A_{h,r}$ 越趋近于 1，说明注意力越集中在该区域，其信号在读出中占据的权重越高。
- **$S^{\mathrm{attn}}_{h,r}$（单头加权 Value 模长）**：
  - 区域内各位置 Value 模长的注意力加权和除以区域总权重 $A_{h,r}$，衡量被查询头 $h$ 实际关注位置的单 token Value 典型长度。
  - $S^{\mathrm{attn}}_{h,r}$ 较小表示被读取的 Value 幅度平缓；$S^{\mathrm{attn}}_{h,r}$ 偏大则说明被关注位置的 Value 本身更长（可能源于区域整体 Value 模长偏大，或注意力偏向高模长位置），即便注意力占比不变也会放大读出模长。
- **$R^{\mathrm{attn}}_{h,r} \in [0, 1]$（单头加权 Value 同向性）**：
  - 向量和模长与模长加权和之比（三角不等式比值），衡量加权 Value 向量之间的方向一致程度。
  - $R^{\mathrm{attn}}$ 较小 较小表示区域中各位置方向分散、互相抵消；$R^{\mathrm{attn}}$ 趋近于 1 则说明各位置方向高度一致、几乎不发生抵消。

上述乘积恒等式在每个查询头 $h$ 内成立。我们对全部 $H_q$ 个查询头取算术均值：

- **区域注意力占比**（`mass`，记作 $\bar A_r$）：$\bar A_r = \frac{1}{H_q}\sum_{h=1}^{H_q} A_{h,r}$
- **区域加权 Value 模长**（`s_attn`，记作 $\bar S^{\mathrm{attn}}_r$）：$\bar S^{\mathrm{attn}}_r = \frac{1}{H_q}\sum_{h=1}^{H_q} S^{\mathrm{attn}}_{h,r}$
- **区域加权 Value 同向性**（`r_attn`，记作 $\bar R^{\mathrm{attn}}_r$）：$\bar R^{\mathrm{attn}}_r = \frac{1}{H_q}\sum_{h=1}^{H_q} R^{\mathrm{attn}}_{h,r}$
- **区域投影前平均模长**（`pre_o_norm`，记作 $\bar O^{\mathrm{pre}}_r$）：$\bar O^{\mathrm{pre}}_r = \frac{1}{H_q}\sum_{h=1}^{H_q} \|\mathbf o_{h,r}\|_2$

#### 2）Value 几何特征

为进一步区分异常是源自注意力权重 $\alpha_{h,j}$ 挑出了特殊位置，还是该区域 Value 集合本身具有固有几何偏置，实验同步在每个 KV 头 $g \in \{1,\dots,H_{\mathrm{kv}}\}$ 内对区域 $r$ 的全部实际位置 $\mathcal I_r$ 做等权统计：

$$
\bar{\mathbf v}_{g,r} = \frac{1}{|\mathcal I_r|}\sum_{j\in\mathcal I_r}\mathbf v_{g,j}, \qquad
\bar v_{g,r} = \frac{1}{|\mathcal I_r|}\sum_{j\in\mathcal I_r}\|\mathbf v_{g,j}\|_2, \qquad
\rho_{g,r} = \frac{\|\bar{\mathbf v}_{g,r}\|_2}{\bar v_{g,r}} = \frac{\left\|\sum_{j\in\mathcal I_r}\mathbf v_{g,j}\right\|_2}{\sum_{j\in\mathcal I_r}\|\mathbf v_{g,j}\|_2}.
$$

这三个量分别刻画区域内未加权 Value 集合本身的指向、平均长度与同向程度：

- **$\bar{\mathbf v}_{g,r}$（单 KV 头区域均值向量）**：
  - 区域 $r$ 内全部实际位置的 Value 向量求和后除以位置数 $|\mathcal I_r|$，反映不经注意力加权时该区域 Value 集合的整体指向与净合成结果。
  - 若各位置方向分散、彼此抵消，$\bar{\mathbf v}_{g,r}$ 的模长会显著缩小甚至趋近于 0；若区域内存在共同指向偏置，$\bar{\mathbf v}_{g,r}$ 则保留较大模长，其方向即该区域的公共偏置方向。
- **$\bar v_{g,r}$（单 KV 头无权 Value 模长）**：
  - 区域 $r$ 内全部实际位置的 Value 模长求和后除以位置数 $|\mathcal I_r|$，衡量区域内单位置 Value 本身的平均长度，对应注意力权重均匀时的 $S^{\mathrm{attn}}_{h,r}$。
  - $\bar v_{g,r}$ 越大，说明该区域 Value 固有的向量幅度越大；将其与 $S^{\mathrm{attn}}_{h,r}$ 对照，若两者接近说明读出幅度由区域整体尺度决定，若 $S^{\mathrm{attn}}_{h,r}$ 明显高于 $\bar v_{g,r}$ 则说明注意力偏向挑选了区域内高模长位置。
- **$\rho_{g,r} \in [0, 1]$（单 KV 头无权 Value 同向性）**：
  - 均值向量模长与平均模长之比（等价于向量和模长与模长和之比），对应注意力权重均匀时的 $R^{\mathrm{attn}}_{h,r}$。
  - 各位置方向分散互相抵消时较小，方向高度一致时趋近于 1。

再对全部 $H_{\mathrm{kv}}$ 个 KV 头取算术均值，得到与 $\bar S^{\mathrm{attn}}_r$、$\bar R^{\mathrm{attn}}_r$ 直接对照的两项指标：

- **区域无权 Value 模长**（`unweighted_v_norm`，记作 $\bar V^{\mathrm{unw}}_r$）：
  $$
  \bar V^{\mathrm{unw}}_r = \frac{1}{H_{\mathrm{kv}}}\sum_{g=1}^{H_{\mathrm{kv}}}\bar v_{g,r} = \frac{1}{H_{\mathrm{kv}}|\mathcal I_r|}\sum_{g=1}^{H_{\mathrm{kv}}}\sum_{j\in\mathcal I_r}\|\mathbf v_{g,j}\|_2
  $$
- **区域无权 Value 方向偏置比**（`unweighted_r_bias`，记作 $\bar R^{\mathrm{unw}}_r$）：
  $$
  \bar R^{\mathrm{unw}}_r = \frac{1}{H_{\mathrm{kv}}}\sum_{g=1}^{H_{\mathrm{kv}}}\rho_{g,r} = \frac{1}{H_{\mathrm{kv}}}\sum_{g=1}^{H_{\mathrm{kv}}}\frac{\|\bar{\mathbf v}_{g,r}\|_2}{\bar v_{g,r}}
  $$

### 阶段 2：经 `o_proj` 合并多头后的三因子分解与配对归因

各注意力头算出 $\mathbf o_{h,r}$ 后，拼接通过输出投影 `o_proj` 写回残差流。设 $P$ 是 `o_proj` 的线性部分，$\mathbf p_{h,r}=P(\operatorname{block}_h(\mathbf o_{h,r}))$，其中 `block` 将指定头放在拼接空间的相应位置，其余位置置零。诊断调用原投影模块，包含当前启用的 LoRA；模块带偏置时减去零输入的投影结果。区域 $r$ 投影后的总输出为 $\mathbf o_r^{\mathrm{post}} = \sum_h \mathbf p_{h,r}$，其 L2 模长同样可严格恒等地拆为三个因子的乘积：

$$
\begin{aligned}
\mathbf o_r^{\mathrm{post}} &= \sum_h \mathbf p_{h,r}, &
B_r &= \sum_h \|\mathbf o_{h,r}\|_2,\\
G_r &= \frac{\sum_h \|\mathbf p_{h,r}\|_2}{B_r}, &
C_r &= \frac{\|\sum_h \mathbf p_{h,r}\|_2}{\sum_h \|\mathbf p_{h,r}\|_2},\\
\|\mathbf o_r^{\mathrm{post}}\|_2 &= B_r G_r C_r.
\end{aligned}
$$

这三个因子分别检验投影前后各环节是否提供了异常放大：

- **$B_r$（投影前各头模长之和）**：所有头在进入 `o_proj` 前的原始输出模长总和（$B_r = H_q \bar O^{\mathrm{pre}}_r$），直接汇总自阶段 1 各头的 $A_{h,r}S^{\mathrm{attn}}_{h,r}R^{\mathrm{attn}}_{h,r}$。
- **$G_r$（`o_proj` 逐头增益）**：投影后各头模长之和与投影前模长之和的比值，检验 `o_proj` 权重本身是否平均拉伸或压缩了各头的输出向量。
- **$C_r \in [0, 1]$（投影后跨头方向同向性）**：与阶段 1 的 $R^{\mathrm{attn}}$ 对偶，衡量角度从“区域内跨位置”转为“投影后跨注意力头”；检验各头投影向量相加合并时，是同向共振（$C_r \to 1$）还是彼此抵消。

为量化同题同层上 `full` 相对 `text` 输出模长倍率的精确归因，汇总对相同运行、干扰档、题号和层的 `full` 与 `text` 配对。由于 $\|\mathbf o_r^{\mathrm{post}}\|_2 = B_r G_r C_r$ 为乘积关系，在模长及三因子均为正的配对上取比值的自然对数 $\Delta\ln X=\ln X_{\mathrm{full}}-\ln X_{\mathrm{text}}$，乘法即转化为精确加法：

$$
\Delta\ln\|\mathbf o_r^{\mathrm{post}}\|_2=\Delta\ln B_r+\Delta\ln G_r+\Delta\ln C_r.
$$

判读符号含义时：$\Delta\ln X > 0$ 表示 `full` 在该因子上高于 `text`，正向推高输出倍率；$\Delta\ln X \approx 0$ 表示两侧相近，该因子并非放大来源；$\Delta\ln X < 0$ 表示 `full` 更低，在实际合成中起抵消或压低作用。汇总时先求每对的对数差再取均值，相应输出倍率是几何均值，等于三项平均对数差之和的指数。

为判断放大是由少数异常头主导还是普遍存在于多数头中，实验同时计算 `top1_head_share` 与 `top4_head_share`，即逐头投影后模长 $\|\mathbf p_{h,r}\|_2$ 中最大一项与前四项之和占 $\sum_h \|\mathbf p_{h,r}\|_2$ 的比例；干扰区另存逐头 `head_pre_norm`、`head_post_norm`、`head_mass`、`head_s_attn`、`head_r_attn` 以供逐头分布诊断。

### 阶段 3：残差流演化、`Q` 漂移与注意力打分

前两阶段定位了读出信号强度的内部来源；写回残差流后，本阶段指标进一步跟踪各区域隐态幅度的逐层变化、问题后缀表示的偏移程度，以及后续层（尤其是 `L6 → L7` 同题两层差值）的注意力打分竞争格局。

| 指标组 | 口径与符号 | 诊断目的 |
|---|---|---|
| 残差流模长 | 每层 `input_layernorm` 前逐 token L2 模长的区域均值。长前缀分块原生预填，只累加模长与计数。 | 跟踪四区隐态幅度随深度的演化与跨层跃迁。 |
| Q 方向与漂移 | Q 指问题后缀的残差流隐态。`q_norm_ratio_vs_k0` 取同题当前与 `k=0` 的后缀平均模长之比；`q_drift_cosine_mean` 与 `q_drift_cosine_last` 分别取同题同位置相对于 `k=0` 的平均余弦和 `T` 余弦；`q_intra_cosine` 是同层后缀内不同位置的两两余弦均值。 | 检验干扰注入后问题隐态是否发生模长膨胀、语义方向偏离，以及内部各位置是否向单一方向塌缩。 |
| 注意力与得分 | `mass` 为阶段 1 定义的区域注意力占比 $\bar A_r$。`lse` 为区域得分的 log-sum-exp，`lse_all` 覆盖全序列。`eff_per_token_logit` 为区域 `lse` 减去区域实际位置数的自然对数。`mean_logit` 和 `max_logit` 基于窗口内位置。各项先逐头计算，再取头均值。 | 衡量各区在 softmax 分母中的总竞争权重（`lse`），并借助 `eff_per_token_logit` 剥离区域长度差异以比较单位置平均吸引力。 |
| 整体输出与口径 | `total_pre_o_norm` 为 `T` 的整体输出逐头 L2 均值，`total_post_o_norm` 为 `T` 经 `o_proj` 后含偏置的整体 L2，模长归约沿用共用探针口径。区域分解和整体校验使用同一套 FP32 末位注意力得分、Value 聚合与投影诊断；查询残差流按模型精度传播。 | 对全序列注意力的总输出模长提供一致性校验，并记录 `L6 → L7` 同题差值基线。 |

边界处理上，各比值指标的分母为零时相应分解因子记为 `0`；空区域写入 `null`（例如 `k=0` 时的干扰区）；当区域全部落在滑动窗口外时，注意力占比为 `0`，得分统计写入 `null`，Value 几何特征仍覆盖该区域的全部实际位置。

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
