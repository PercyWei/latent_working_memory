# 20261204_exp2_浅层输出模长与方向同向性分解

创建时间：20261204 16:13:37 Asia/Shanghai

最后修订时间：20261222 16:19:58 Asia/Shanghai

使用[LongMemEval 对齐文件与题池](../README.md)，对回答前最后一个输入 token `T` 的注意力读出与残差流做单步逐层解剖。仅执行前缀预填和一次问题后缀前向，不做自回归生成。

## 实验目的与对照设计

本实验聚焦以下两个核心诊断问题：

1. **浅层输出模长放大的来源**：相对等长普通 token 对照，软干扰在浅层造成的注意力输出模长差异，究竟来自注意力占比、Value 模长、区域内 Value 方向同向性，还是来自 `o_proj` 的线性增益或投影后的跨头同向性。
2. **`L6 → L7` 两侧的几何与打分变化**：干扰信号经浅层持续注入问题后缀后，如何改变各区域残差流模长、问题隐态的模长与方向漂移，以及中浅层（尤其是 `L6 → L7` 跃迁前后）各区域的注意力打分竞争。

每条输入沿序列划分为四个物理区域：`sink_or_system`（系统头）、`evidence_soft`（证据区）、`distractor_soft`（干扰区）与 `question_suffix`（问题后缀，末尾为 `T`）。每个 checkpoint 默认使用自己的 80 道可答题，并通过以下两组对照隔离干扰来源与剂量效应：

- **`full`（软干扰）vs `text`（普通 token 对照）**：同一道题在相同干扰会话数下共享完全一致的证据区、总长度与物理位置，`text` 仅将干扰位置替换为等长普通 token embedding，从而剥离序列长度效应，单独分离 soft embedding 的影响。
- **干扰会话数 `D`（如 `D=0`、`D=8`、`D=all`）**：`D=0` 提供同一题、同一数据来源的无干扰问题后缀基准，用于衡量不同干扰规模下问题后缀隐态的模长膨胀与方向漂移。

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
  - $R^{\mathrm{attn}}$ 较小表示区域中各位置方向分散、互相抵消；$R^{\mathrm{attn}}$ 趋近于 1 则说明各位置方向高度一致、几乎不发生抵消。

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

### 阶段 2：多头输出时的放大归因与头分布

#### 1）多头输出合成

各查询头算出 $\mathbf o_{h,r}$ 后，按头拼接并通过输出投影 `o_proj` 写回残差流。设 $P$ 为 `o_proj` 的线性部分（包含当前启用的 LoRA；模块带偏置时，减去零输入的投影结果以剥离偏置），$\mathbf p_{h,r}=P(\operatorname{block}_h(\mathbf o_{h,r}))$，其中 `block` 将第 $h$ 个头放在拼接空间的相应位置、其余位置置零（即 $\operatorname{block}_h(\mathbf o_{h,r}) = [\mathbf 0, \dots, \mathbf 0, \mathbf o_{h,r}, \mathbf 0, \dots, \mathbf 0]$）。区域 $r$ 投影后的总输出 $\mathbf o_r^{\mathrm{post}}$ 为各头投影向量之和，其 L2 模长可以严格恒等地分解为三个因子的乘积：

$$
\begin{aligned}
\mathbf o_r^{\mathrm{post}} &= \sum_{h=1}^{H_q} \mathbf p_{h,r}, \\
B_r = \sum_{h=1}^{H_q} \|\mathbf o_{h,r}\|_2,\quad
G_r &= \frac{\sum_{h=1}^{H_q} \|\mathbf p_{h,r}\|_2}{B_r}, &
C_r = \frac{\left\|\sum_{h=1}^{H_q} \mathbf p_{h,r}\right\|_2}{\sum_{h=1}^{H_q} \|\mathbf p_{h,r}\|_2}, \\
\|\mathbf o_r^{\mathrm{post}}\|_2 &= B_r G_r C_r.
\end{aligned}
$$

这三个因子分别检验进入投影前的总信号量、`o_proj` 线性增益与跨头方向同向性：

- **$B_r$（投影前各头模长之和）**：
  - 全部 $H_q$ 个查询头在进入 `o_proj` 前的区域读出模长之和，即各头 $A_{h,r}S^{\mathrm{attn}}_{h,r}R^{\mathrm{attn}}_{h,r}$ 的累加总和（满足 $B_r = H_q \bar O^{\mathrm{pre}}_r$）。
  - $B_r$ 越大，说明信号在进入 `o_proj` 之前就已经具备越高的原始输出幅度；若区域出力异常主要体现在 $B_r$，则根源位于阶段 1 的注意力分配或 Value 几何。
- **$G_r$（`o_proj` 逐头增益）**：
  - 投影后各头向量模长之和 $\sum_{h=1}^{H_q}\|\mathbf p_{h,r}\|_2$ 除以投影前模长之和 $B_r$，衡量 `o_proj` 的线性权重平均对单头读出向量产生的拉伸或压缩倍数。
  - $G_r \approx 1$ 表示 `o_proj` 整体接近等距变换；若 $G_r$ 在软干扰条件下显著高于普通 token 对照，说明 `o_proj` 权重对特定读出方向存在异常线性放大。
- **$C_r \in [0, 1]$（投影后跨头方向同向性）**：
  - 全部查询头投影输出向量之和的模长 $\|\sum_{h=1}^{H_q}\mathbf p_{h,r}\|_2$ 与各自模长之和 $\sum_{h=1}^{H_q}\|\mathbf p_{h,r}\|_2$ 之比，与阶段 1 的 $R^{\mathrm{attn}}$ 对偶，将同向性考察从“区域内跨位置”转为“投影后跨注意力头”。
  - $C_r$ 较小说明各头经过 `o_proj` 映射到残差流后方向分散、彼此抵消；$C_r$ 趋近于 1 则说明多个注意力头在投影后朝相同方向产生共振叠加。

层内各区域的投影分解展示指标如下（$O^{\mathrm{post}}_r$、$B_r$、$G_r$、$C_r$ 均基于单层多头合并结果直接定义）：

- **区域投影后输出模长**（`post_o_norm`，记作 $O^{\mathrm{post}}_r$）：$O^{\mathrm{post}}_r = \|\mathbf o_r^{\mathrm{post}}\|_2 = B_r G_r C_r$
- **投影前各头模长之和**（`b`）：$B_r = \sum_{h=1}^{H_q}\|\mathbf o_{h,r}\|_2$
- **`o_proj` 逐头增益**（`g`）：$G_r = \frac{\sum_{h=1}^{H_q}\|\mathbf p_{h,r}\|_2}{B_r}$
- **投影后跨头方向同向性**（`c`）：$C_r = \frac{\|\sum_{h=1}^{H_q}\mathbf p_{h,r}\|_2}{\sum_{h=1}^{H_q}\|\mathbf p_{h,r}\|_2}$

#### 2）`full` / `text` 配对归因

为量化同一道题在 `full`（软干扰）与 `text`（等长普通 token 对照）之间输出模长差异的贡献来源，汇总针对相同运行、干扰会话数、题号和层（以及合并 `L4–L6` 三层的配对观测）构建同题配对。设有效配对集合 $\mathcal P_r$ 为满足两侧 $O^{\mathrm{post}}_r, B_r, G_r, C_r > 0$ 的配对集合，对任意配对 $i \in \mathcal P_r$ 与正因子 $X \in \{O^{\mathrm{post}}_r, B_r, G_r, C_r\}$，定义自然对数差：

$$
\Delta\ln X^{(i)} = \ln X^{(i)}_{\mathrm{full}} - \ln X^{(i)}_{\mathrm{text}} = \ln \frac{X^{(i)}_{\mathrm{full}}}{X^{(i)}_{\mathrm{text}}}, \qquad
\Delta\ln O^{\mathrm{post},(i)}_r = \Delta\ln B^{(i)}_r + \Delta\ln G^{(i)}_r + \Delta\ln C^{(i)}_r.
$$

- **$\Delta\ln X^{(i)}$（单对因子的对数差）**：
  - 取 `full` 与 `text` 比值的自然对数，把原恒等式中的三因子乘积关系精确拆解为严格可加的三项贡献之和。
  - $\Delta\ln X^{(i)} > 0$ 表示 `full` 在该因子上高于 `text`，正向推高输出倍率；$\Delta\ln X^{(i)} \approx 0$ 表示两侧接近，该因子并非放大来源；$\Delta\ln X^{(i)} < 0$ 表示 `full` 更低，在实际合并中起抵消或压低作用。

对有效配对集合 $\mathcal P_r$ 先逐对求对数差再取算术均值，得到配对汇总与归因展示指标：

- **因子平均对数差**（`delta_ln_b`、`delta_ln_g`、`delta_ln_c`、`delta_ln_post_o_norm`，记作 $\overline{\Delta\ln X}$）：
  $$
  \overline{\Delta\ln X} = \frac{1}{|\mathcal P_r|}\sum_{i\in\mathcal P_r}\Delta\ln X^{(i)}, \qquad X \in \{B_r, G_r, C_r, O^{\mathrm{post}}_r\}
  $$
- **输出模长几何倍率**（`post_o_ratio`，记作 $\mathrm{Ratio}^{\mathrm{post}}_r$）：
  $$
  \mathrm{Ratio}^{\mathrm{post}}_r = \exp\!\left(\overline{\Delta\ln O^{\mathrm{post}}_r}\right) = \left(\prod_{i\in\mathcal P_r}\frac{O^{\mathrm{post},(i)}_{r,\mathrm{full}}}{O^{\mathrm{post},(i)}_{r,\mathrm{text}}}\right)^{1/|\mathcal P_r|}
  $$
- **因子乘积几何倍率**（`factor_ratio`，记作 $\mathrm{Ratio}^{\mathrm{fac}}_r$）：
  $$
  \mathrm{Ratio}^{\mathrm{fac}}_r = \exp\!\left(\overline{\Delta\ln B_r} + \overline{\Delta\ln G_r} + \overline{\Delta\ln C_r}\right) = \mathrm{Ratio}^{\mathrm{post}}_r
  $$

汇总中另外提供合并 `L4–L6` 三层配对观测的对应行，用于比较浅层区间各因子的稳定贡献。

#### 3）逐头输出集中度与逐头记录

为区分异常输出是由少数几个极端注意力头主导，还是均匀分布在全部注意力头中，按投影后单头模长 $\|\mathbf p_{h,r}\|_2$ 从大到小排序为 $p_{(1),r} \ge p_{(2),r} \ge \dots \ge p_{(H_q),r}$，记总和 $P^{\mathrm{sum}}_r = \sum_{h=1}^{H_q}\|\mathbf p_{h,r}\|_2$，计算前 $k$ 项占比：

$$
s^{\mathrm{top}k}_r = \frac{\sum_{m=1}^{\min(k, H_q)} p_{(m),r}}{P^{\mathrm{sum}}_r}, \qquad k \in \{1, 4\}.
$$

- **$s^{\mathrm{top1}}_r$ / $s^{\mathrm{top4}}_r \in [0, 1]$（投影后前 1 头 / 前 4 头集中度）**：
  - 将逐头投影后模长排序并取最大 1 项或前 4 项之和除以全部头模长之和，衡量区域投影输出能量在不同查询头之间的集中程度。
  - 若数值接近均匀分配基准（约 $1/H_q$ 与 $4/H_q$），说明多数注意力头表现一致；若显著偏高甚至趋近于 1，则表明区域投影输出由个别异常头高度主导。

层内展示指标对应如下（归因表中同时按 `full / text` 顺序列出配对均值）：

- **前 1 头输出占比**（`top1_head_share`）：$s^{\mathrm{top1}}_r = \frac{p_{(1),r}}{P^{\mathrm{sum}}_r}$
- **前 4 头输出占比**（`top4_head_share`）：$s^{\mathrm{top4}}_r = \frac{\sum_{m=1}^{\min(4, H_q)} p_{(m),r}}{P^{\mathrm{sum}}_r}$

此外，针对干扰区 `distractor_soft` 另行逐头保留 5 项逐查询头与 2 项逐 KV 头数组字段（共 7 项，仅作逐头热力图与分布诊断，不参与标量汇总；未采集时记为 `null`）：
`head_mass`（$\{A_{h,r}\}_{h=1}^{H_q}$）、`head_s_attn`（$\{S^{\mathrm{attn}}_{h,r}\}_{h=1}^{H_q}$）、`head_r_attn`（$\{R^{\mathrm{attn}}_{h,r}\}_{h=1}^{H_q}$）、`head_pre_norm`（$\{\|\mathbf o_{h,r}\|_2\}_{h=1}^{H_q}$）、`head_post_norm`（$\{\|\mathbf p_{h,r}\|_2\}_{h=1}^{H_q}$）、`kv_head_unweighted_v_norm`（$\{\bar v_{g,r}\}_{g=1}^{H_{\mathrm{kv}}}$）与 `kv_head_unweighted_r_bias`（$\{\rho_{g,r}\}_{g=1}^{H_{\mathrm{kv}}}$）。

### 阶段 3：残差流演化、`Q` 漂移与注意力打分

前两阶段分别从单头读出与 `o_proj` 合并的角度定位了输出信号强度的来源；当注意力输出写回残差流后，本阶段指标进一步跟踪各区域隐态幅度的逐层演化、问题后缀表示相对干净基准的偏移程度，以及中浅层（尤其是 `L6 → L7` 同题两层差值）各区域的注意力打分竞争格局。

#### 1）四区残差流模长

设 $\mathbf h_j$ 为进入当前层 `input_layernorm` 之前位置 $j$ 的残差流隐状态向量（按模型精度传播）。长前缀在分块原生预填时仅在各层前向钩子中累加区域模长与位置计数，与问题后缀的统计按相同公式汇总区域平均残差模长：

$$
\bar H_r = \frac{1}{|\mathcal I_r|}\sum_{j\in\mathcal I_r}\|\mathbf h_j\|_2.
$$

- **区域残差流模长**（`residual_norm`，记作 $\bar H_r$；问题后缀同步记作 `q_norm`）：
  - 对区域 $r$ 内全部实际位置的残差流向量先逐位置取 FP32 L2 模长，再对区域内位置数 $|\mathcal I_r|$ 取算术均值，衡量进入该层前不同区域残差流隐态的典型幅度。
  - $\bar H_r$ 随层数平稳增长反映常规的层间残差累积；若某一区域在相邻层间（如 `L6 → L7`）发生数倍至十余倍的剧烈跃升，则指示该区域出现了巨幅激活（Massive Activation）现象。

#### 2）问题后缀 `Q` 的模长膨胀、方向漂移与内部塌缩

记当前条件下问题后缀 `question_suffix` 进入当前层 `input_layernorm` 前的 FP32 残差流隐态为 $\mathbf q_1,\dots,\mathbf q_n$（其中 $n=|\mathcal I_Q|$，末尾 $\mathbf q_n$ 对应末位 token `T`），并记同一道题在 `D=0` 无干扰基准、同一层的对应隐态为 $\mathbf q_1^{(0)},\dots,\mathbf q_n^{(0)}$（均值为 $\bar H_Q^{(0)}$）。围绕幅度膨胀、方向偏离和内部坍缩计算四项指标：

$$
\begin{aligned}
\gamma_Q &= \frac{\bar H_Q}{\bar H_Q^{(0)}}, \\
\bar c_Q^{\mathrm{drift}} &= \frac{1}{n}\sum_{i=1}^{n}\cos(\mathbf q_i, \mathbf q_i^{(0)}),\quad
c_T^{\mathrm{drift}} = \cos(\mathbf q_n, \mathbf q_n^{(0)}), \\
c_Q^{\mathrm{intra}} &= \frac{1}{n(n-1)}\sum_{1 \le i \ne j \le n}\cos(\mathbf q_i, \mathbf q_j).
\end{aligned}
$$

- **Q 模长比（相对 `D=0`）**（`q_norm_ratio_vs_d0`，记作 $\gamma_Q$）：
  - 当前层问题后缀的平均残差模长 $\bar H_Q$ 除以同一道题 `D=0` 基准下的平均模长 $\bar H_Q^{(0)}$，衡量干扰注入后问题隐态相对干净基准的幅度变化倍数。
  - $\gamma_Q \approx 1$ 表示问题后缀幅度基本未受干扰影响；$\gamma_Q$ 显著大于 1 说明问题后缀本身发生了明显的模长膨胀。
- **Q 逐位置漂移余弦 / 末位 token `T` 漂移余弦**（`q_drift_cosine_mean` / `q_drift_cosine_last`，记作 $\bar c_Q^{\mathrm{drift}}$ / $c_T^{\mathrm{drift}}$）：
  - 在相同位置索引上一一计算当前隐态 $\mathbf q_i$ 与 `D=0` 基准 $\mathbf q_i^{(0)}$ 的余弦相似度（向量逐元素完全相同时记为 1），分别对全部 $n$ 个位置取均值或单取末位 token `T` 的值，衡量问题隐态在语义方向上的保持程度。
  - 余弦接近 1 说明问题隐态方向基本未受浅层干扰污染；数值大幅跌落则说明浅层干扰已经把问题表征推离原有语义流形。
- **Q 内部余弦**（`q_intra_cosine`，记作 $c_Q^{\mathrm{intra}}$）：
  - 对同层问题后缀内全部不同位置对 $(i \ne j)$ 的归一化隐态计算两两余弦相似度并取均值（仅在 $n > 1$ 时计算，$n \le 1$ 记为 `null`），衡量问题后缀不同 token 位置之间的方向重合程度。
  - $c_Q^{\mathrm{intra}}$ 保持适中说明不同位置各自保留差异化语义；若在干扰下明显升高，则说明问题内部各位置正失去区分度、向单一公共方向塌缩。

#### 3）注意力打分与去长度竞争指标

在每层对末位 token `T` 沿用 FP32 重算缩放点积得分 $s_{h,j}$（被因果或滑动窗口掩码屏蔽的位置记为 $-\infty$），设区域 $r$ 内当前查询头窗口可见的位置集合为 $\mathcal I_r^{\mathrm{vis}} = \{j \in \mathcal I_r : s_{h,j} > -\infty\}$。围绕 softmax 分母竞争权重、去长度吸引力与窗口内得分分布定义以下指标：

$$
\begin{aligned}
\mathrm{LSE}_{h,\mathrm{all}} &= \ln\sum_{j} e^{s_{h,j}}, &
\mathrm{LSE}_{h,r} &= \ln\sum_{j\in\mathcal I_r} e^{s_{h,j}}, &
A_{h,r} &= \exp(\mathrm{LSE}_{h,r} - \mathrm{LSE}_{h,\mathrm{all}}), \\
\overline{\mathrm{LSE}}_{\mathrm{all}} &= \frac{1}{H_q}\sum_{h=1}^{H_q}\mathrm{LSE}_{h,\mathrm{all}}, &
\overline{\mathrm{LSE}}_r &= \frac{1}{H_q}\sum_{h=1}^{H_q}\mathrm{LSE}_{h,r}, &
\bar\ell_r^{\mathrm{eff}} &= \overline{\mathrm{LSE}}_r - \ln|\mathcal I_r|, \\
\bar m_r &= \frac{1}{H_q}\sum_{h=1}^{H_q}\frac{1}{|\mathcal I_r^{\mathrm{vis}}|}\sum_{j\in\mathcal I_r^{\mathrm{vis}}} s_{h,j}, &
\bar M_r &= \frac{1}{H_q}\sum_{h=1}^{H_q}\max_{j\in\mathcal I_r} s_{h,j}.
\end{aligned}
$$

- **整体 LSE / 区域 LSE**（`lse_all` / `lse`，记作 $\overline{\mathrm{LSE}}_{\mathrm{all}}$ / $\overline{\mathrm{LSE}}_r$）：
  - 对全序列或区域 $r$ 的指数得分之和取自然对数（log-sum-exp），先逐查询头计算再对 $H_q$ 取均值，直接对应各区域在 softmax 归一化分母中贡献的对数竞争体量（区域注意力占比由 $\mathrm{LSE}_{h,r}-\mathrm{LSE}_{h,\mathrm{all}}$ 的指数决定）。
  - 区域 $\overline{\mathrm{LSE}}_r$ 越接近整体 $\overline{\mathrm{LSE}}_{\mathrm{all}}$，说明该区域在注意力竞争中越占主导地位；当某区域主导 softmax 分母时，其余区域的注意力份额会被整体压低。
- **逐 token 有效 logit**（`eff_per_token_logit`，记作 $\bar\ell_r^{\mathrm{eff}}$）：
  - 从区域平均 $\overline{\mathrm{LSE}}_r$ 中减去区域实际位置数的自然对数 $\ln|\mathcal I_r|$（等价于将 $\sum_{j\in\mathcal I_r}e^{s_{h,j}}/|\mathcal I_r|$ 取对数后跨头平均），从而严格剥离“区域长度差异”对 LSE 的放大，使上万个 token 的干扰区与数十个 token 的系统头或问题区能在同一尺度下比较。
  - $\bar\ell_r^{\mathrm{eff}}$ 越高，代表该区域平均每个物理位置本身的注意力吸引力越强（即使该区域总 token 数很少）；结合总 LSE 与 $\bar\ell_r^{\mathrm{eff}}$，即可分辨高注意力究竟源自单位置高打分还是大量位置堆叠。
- **窗口内平均 / 最大打分**（`mean_logit` / `max_logit`，记作 $\bar m_r$ / $\bar M_r$）：
  - 仅在窗口可见位置 $\mathcal I_r^{\mathrm{vis}}$ 上先逐头求算术平均 logit 与最大 logit，再对查询头取均值，辅助观察区域打分是由整体平移抬高还是由少数尖峰位置拉高（`mass` 为阶段 1 定义的区域注意力占比 $\bar A_r$，此处复用同一套打分计算）。

针对 `L6 → L7` 跃迁分析，汇总同时按同题收集 `L4–L8` 逐层指标，并在同题第 6 层与第 7 层均可观测时逐项计算 **`L7 − L6` 同题差值**，再对有效题目取均值。

#### 4）整体注意力输出校验与数值边界口径

在拆解四个物理区域之外，探针同时记录末位 token `T` 对整个可见序列（全序列合并）的整体注意力输出模长，作为区域分解的一致性校验基准：

$$
\bar O^{\mathrm{total,pre}} = \frac{1}{H_q}\sum_{h=1}^{H_q}\left\|\sum_j \alpha_{h,j}\mathbf v_{g(h),j}\right\|_2, \qquad
O^{\mathrm{total,post}} = \left\|\mathrm{o\_proj}\!\left(\operatorname{concat}_{h=1}^{H_q}\sum_j \alpha_{h,j}\mathbf v_{g(h),j}\right)\right\|_2.
$$

- **整体投影前平均模长**（`total_pre_o_norm`，记作 $\bar O^{\mathrm{total,pre}}$）：
  - 末位 token `T` 读取整个可见序列后，在进入 `o_proj` 前逐查询头输出向量的 L2 模长均值（对应全序列尺度的 $\bar O^{\mathrm{pre}}$）。
  - 可与各区域的阶段 1 输出对比，观察局部异常放大在多大程度上拉高了全局读出幅度。
- **整体投影后输出模长**（`total_post_o_norm`，记作 $O^{\mathrm{total,post}}$）：
  - 末位 token `T` 经 `o_proj`（含当前启用 LoRA 与原始偏置，模长归约沿用共用探针口径）后写回残差流的总注意力输出 L2 模长。
  - 若把四区各自扣除偏置的投影输出 $\mathbf o_r^{\mathrm{post}}$ 相加并补回偏置，与该整体输出严格一致，从而在数值上验证区域分解的完备性。

数值精度与边界口径遵循以下约定：

- **数值精度**：区域分解与整体校验共用同一套 FP32 末位注意力得分、Value 聚合与投影诊断；查询残差流则沿用模型前向精度传播。
- **零分母处理**：阶段 1 与阶段 2 中各比值指标的分母为零时，相应分解因子（及占比）统一记为 `0`。
- **空区域**：序列中不存在该区域时整区记录写入 `null`（例如 `D=0` 时的干扰区 `distractor_soft`）。
- **滑动窗口外区域**：当区域全部位置落在当前层滑动窗口外时，注意力占比 `mass` 记为 `0`，得分统计（`lse`、`eff_per_token_logit`、`mean_logit`、`max_logit`）写入 `null`；阶段 1 的 Value 几何特征仍覆盖该区域的全部实际位置。

## A100 运行

在已同步的 A100 仓库中运行，模型使用 BF16、原生 FlashAttention 2 前缀预填并关闭 autocast。ICAE 的解码端禁用 LoRA，SDCC 的解码端沿用 checkpoint 的 LoRA。下例复用各自的复现环境，两个方法依次使用物理 GPU 0。

```bash
cd /data/percyw/projects/latent_working_memory
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

pkg=latent_working_memory.v3_3.exploration.exp2_shallow_norm_decomp
root=artifacts/v3-3/exploration
lme=(--alignment "$root/longmemeval_alignment.json" --pools-dir "$root/pools")
out="$root/exp2_shallow_norm_decomp"
sdcc_name=ctxcomp-semi-dynamic-mean_pooling-doclen=1200to64-ratios=0.5_0.03125-enc=Qwen3-4B-Instruct-2507-lora-dec=Qwen3-4B-Instruct-2507-lora
icae=(--method icae --model-path ~/models/Mistral-7B-Instruct-v0.2
      --checkpoint ~/models/reproductions/icae/mistral_7b_ft_icae.safetensors)
sdcc=(--method sdcc --model-path ~/models/Qwen3-4B-Instruct-2507
      --checkpoint ~/models/reproductions/sdcc/semi-dynamic/"$sdcc_name")
```

快测各取 20 题，使用独立的输出根目录。

```bash
CUDA_VISIBLE_DEVICES=0 ~/envs/icae-v2/bin/python -u -m "$pkg.run" "${icae[@]}" \
  "${lme[@]}" --output-root "${out}_smoke" --levels 0 8 all --max-questions 20
CUDA_VISIBLE_DEVICES=0 ~/envs/sdcc/bin/python -u -m "$pkg.run" "${sdcc[@]}" \
  "${lme[@]}" --output-root "${out}_smoke" --levels 0 8 all --max-questions 20
uv run --frozen python -m "$pkg.summarize" --input-root "${out}_smoke"
```

全量运行使用所选题池中的全部可答题。默认使用当前 checkpoint 的独立题池（`independent`）。跨模型对照可用 `--pool common-a120-g30` 选择与模型判分无关的共同题池（`common`）。`--source` 指定数据来源，默认 `s`，也可选择 `oracle`。`--levels` 指定干扰会话数，可选 `0 2 4 8 16 32 all`。省略 `0` 时仅保存指定条件，仍按题计算 `D=0` 的漂移基准。SDCC 默认使用动态倍率，可用 `--ratio 0.125` 指定固定 8× 池化。

```bash
CUDA_VISIBLE_DEVICES=0 ~/envs/icae-v2/bin/python -u -m "$pkg.run" "${icae[@]}" \
  "${lme[@]}" --output-root "$out" --source s --levels 0 8 all
CUDA_VISIBLE_DEVICES=0 ~/envs/sdcc/bin/python -u -m "$pkg.run" "${sdcc[@]}" \
  "${lme[@]}" --output-root "$out" --source s --levels 0 8 all
uv run --frozen python -m "$pkg.summarize" --input-root "$out"
```

运行目录为 `<output-root>/longmemeval/<分组>/<method>/<checkpoint>/<compression>_<source>/`。独立题池归入 `independent`，借用其他 checkpoint 的独立题池时运行名追加 `__pool-<pool_name>`。共同题池以题池名分组。目录包含 `plan.json` 和条件目录 `<source>_d<distractors>_<variant>/`。每个条件保存 `condition.json` 和逐题 `records.jsonl`。条件元数据以 `source` 和 `distractors` 分别记录数据来源和干扰会话数。`D=0` 仅有 `full`。全部条件发布后写入运行级 `done.json`。汇总将未完成的条件列入 `incomplete_conditions`，在 `<input-root>/report/` 写出 `summary.json` 和 `report.md`。报告按 checkpoint 展示逐层总览、`full/text` 的三个投影因子，以及 `L6 → L7` 两侧的注意力打分和 Q 漂移。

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
