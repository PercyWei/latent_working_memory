# 20261206_exp3_soft_token_geometry_软上下文压缩几何特征与模态偏置解剖

创建时间：20261206 16:12:00 Asia/Shanghai

最后修订时间：20261222 16:19:58 Asia/Shanghai

使用[LongMemEval 对齐文件与题池](../README.md)，对 `ICAE`（`Mistral-7B` / `Qwen3-4B`）与 `SDCC`（`Qwen3-4B`）编码产生的 soft token 进行全层、高精度（FP64）几何刻画与 2-Fold Out-of-Sample `K/V` 静态偏置拆解，仅执行前缀预填与单步问题前向，不做自回归生成。

## 实验目的与对照设计

本实验围绕以下四个核心诊断问题展开：

1. **高共线性的本质分解（模块 1）**：soft token 极高的方向同向性究竟源自**跨文档、跨题目的全局静态模态偏置**，还是源自**文档级内容差异**、**段内固定位置模板（`ICAE`）**或**会话内局部平滑度（`SDCC`）**。
2. **低秩谱、流形偏离与残差惯性（模块 2）**：soft token 塌缩在多少有效维度的子空间内、相对自然文本及静态词表流形偏离多远；不同模长尺度的 soft token 在全层传播中呈现何种**残差惯性**或流形回归轨迹。
3. **2-Fold `K/V` 静态穿透与精确 RoPE 打分拆解（模块 3）**：仅凭对侧折无重叠会话估计的静态模态均值向量及 Top-k 主方向，在多大程度上直接解释了软干扰在 `V` 端的相干叠加与在 `K` 端的异常单 token 有效 logit，以及静态 `K` 偏置在 RoPE 高/低频通道上的能量分布。
4. **证据区与干扰区区分度（模块 4）**：编码器对证据区与干扰区是否施加了几乎一致的模态偏置；剥离静态模态偏置后，证据区在逐 token 有效 logit 与注意力占比上能否从背景软干扰中恢复区分度，以及 `SDCC` 整篇双向编码在 `D=0` 与 `D=all` 之间模态中心是否发生漂移。

数据来源通过 `--source` 选择 `s` 或 `oracle`，干扰会话数 $D$ 通过 `--levels` 指定。`D=all` 使用对齐文件中该题的全部干扰会话。两组对照与双折划分如下。

- **会话对齐的等长普通文本对照（`full` vs `text`）**：先为 `evidence_soft` 与 `distractor_soft` 的每个前缀位置分配互斥的唯一归属会话（解决 `SDCC` 边界共池化 token 的归属重叠），再在 `text` 对照中对每个干扰会话 $d$ 从其自身正文抽取前 $N_d$ 个真实 token embedding 进行同位置替换，确保 `between-session` 与 `within-session` 方差分解具有严格对齐的会话边界与长度。
- **词表静态 embedding 参照（`vocab_baseline`）**：直接统计解码器词表输入矩阵（`ICAE` 扣除追加的 memory token 词表项）的全局能量占比、有效秩与 Top-16 主子空间基，作为 `L0` 空间流形基准。
- **2-Fold 无重叠 Out-of-Sample 估计**：所选可答题按奇偶交替分为 Fold 0 与 Fold 1。运行前预扫描全量干扰会话 `sha1` 摘要，在拟合每折静态模态基时排除跨折共现会话；Pass 1A/1B 与 Pass 2A 之间直接复用内存中的 Fold 0 `BF16` 记忆缓存，避免重复编码。

## 物理分解与指标

全实验追踪四个逐层表征空间：`hidden`（各层输入残差流，其中 `L0` 即初始输入 embedding）、`normed`（`input_layernorm` 输出）、`k_pre_rope`（经精确逆 RoPE 还原且已含 Qwen3 `k_norm` / LoRA 的旋转前 Key）与 `v`（经 `v_proj` 得到的 Value）。高维一阶和与二阶矩均在 FP64 下流式精确累计。

### 模块 1：正交多阶能量分解与局部平滑度

对任意空间内属于会话 $d \in \mathcal{D}$（含 $N_d$ 个互斥 token，$N = \sum_d N_d$）的向量 $\mathbf{x}_{d,j}$，定义全局均值 $\boldsymbol{\mu}_{\text{global}} = \frac{1}{N}\sum_{d,j}\mathbf{x}_{d,j}$ 与会话均值 $\boldsymbol{\mu}_d = \frac{1}{N_d}\sum_{j=1}^{N_d}\mathbf{x}_{d,j}$，则总二阶能量严格满足正交三阶分解：

$$
\underbrace{\frac{1}{N}\sum_{d,j}\|\mathbf{x}_{d,j}\|_2^2}_{E_{\text{total}}}
= \underbrace{\|\boldsymbol{\mu}_{\text{global}}\|_2^2}_{E_{\text{global}}}
+ \underbrace{\frac{1}{N}\sum_{d}N_d\|\boldsymbol{\mu}_d - \boldsymbol{\mu}_{\text{global}}\|_2^2}_{E_{\text{between}}}
+ \underbrace{\frac{1}{N}\sum_{d,j}\|\mathbf{x}_{d,j} - \boldsymbol{\mu}_d\|_2^2}_{E_{\text{within}}}.
$$

- **三阶占比与信噪比**：`p_global`（$E_{\text{global}}/E_{\text{total}}$）、`p_between`（$E_{\text{between}}/E_{\text{total}}$）、`p_within`（$E_{\text{within}}/E_{\text{total}}$），三者之和严格为 1；内容信噪比 `snr` 定义为 $E_{\text{between}} / E_{\text{global}}$；`cross_session_mean_cosine` 衡量不同会话均值向量 $\boldsymbol{\mu}_d$ 之间的平均两两余弦。
- **`ICAE` 四阶段内位置分解**：利用每段 128 个 memory token 的位置索引 $p \in \{0,\dots,127\}$，在消除会话均值的设计矩阵上正交投影，将 $E_{\text{within}}$ 进一步分解为跨文档固定的段内位置模板项 `p_pos` 与真正内容相关的局部残差项 `p_residual`（$p_{\text{global}} + p_{\text{between}} + p_{\text{pos}} + p_{\text{residual}} = 1$）。
- **局部平滑度**：`within_session_pairwise_cosine` 为同会话内所有无序 token 对的单位向量余弦均值；`adj_cosine_lag{1,4,16}` 分别度量同会话内间隔 1、4、16 个位置的相邻单位向量余弦均值。

### 模块 2：低秩谱、流形偏离与残差惯性

- **低秩谱指标**：基于全量（Fold 0 + Fold 1 合并）FP64 二阶矩 $\mathbf{M} = \frac{1}{N}\sum \mathbf{x}\mathbf{x}^\top$ 与中心协方差 $\boldsymbol{\Sigma} = \mathbf{M} - \boldsymbol{\mu}\boldsymbol{\mu}^\top$ 求特征值分解：
  - **有效秩**（`effective_rank_raw` / `effective_rank_centered`）：将非负特征值归一化为概率分布 $\tilde\lambda_i$ 后计算 $\exp(-\sum_i \tilde\lambda_i \ln \tilde\lambda_i)$。
  - **累计方差占比**（`top{1,4,16}_var_*`，KV 头空间为 `top{1,4,8}_var_*`）：前 $k$ 大特征值能量占比之和。
- **流形偏离**：相对同位置 `text` 对照（以及在 `L0 hidden` 额外相对 `vocab_baseline`），统计均值方向余弦 `mean_cosine_vs_{text,vocab}`、均值模长比 `mean_norm_ratio_vs_{text,vocab}`，以及 Top-16（KV 空间取最大可用秩）中心主子空间之间 SVD 主夹角余弦均值 `subspace_cos_mean_vs_*`、最小主夹角余弦 `subspace_cos_top1_vs_*` 与平均主夹角（度）`subspace_angle_mean_vs_*`。
- **残差惯性（`hidden` 全层）**：对每个区域统计相对 `L0` 输入的方向保留度 `cos_to_l0`、相对单层残差更新比 `rel_layer_delta`（$\|\mathbf{h}^{(\ell+1)} - \mathbf{h}^{(\ell)}\|_2 / \|\mathbf{h}^{(\ell)}\|_2$）以及残差模长 `residual_norm`。

### 模块 3：2-Fold Out-of-Sample `K/V` 静态穿透与 RoPE 打分拆解

对另一折无重叠会话拟合静态基 $(\boldsymbol{\mu}^{\text{oos}}, U_8^{\text{oos}})$，其中 $U_8^{\text{oos}}$ 为中心协方差前 8 个正交主方向：

- **`V` 端嵌套去偏**：`v_r_bias_raw` 为原始区域偏置比；`v_r_bias_debias_mean` 投影去除 $\boldsymbol{\mu}_V^{\text{oos}}$ 方向；`v_r_bias_debias_top4` 与 `v_r_bias_debias_top8` 依次正交去除 $\boldsymbol{\mu}_V^{\text{oos}}$ 与 $U_{V,4}^{\text{oos}}$ / $U_{V,8}^{\text{oos}}$ 张成的嵌套子空间，所有变体统一以原始 `v_norm_raw` 作为偏置比的分母。
- **`K` 端精确 RoPE 线性打分拆解**：因旋转变换对旋转前 Key 严格线性，末位查询 token `T` 对位置 $j$ 的缩放点积严格分解为：

$$
s_{h,j} = \underbrace{\frac{\langle \mathrm{RoPE}_T(\mathbf{q}_T),\, \mathrm{RoPE}_j(\boldsymbol{\mu}_K^{\text{oos}})\rangle}{\sqrt{d_h}}}_{s^{\text{bias}}_{h,j}} + \underbrace{\frac{\langle \mathrm{RoPE}_T(\mathbf{q}_T),\, \mathrm{RoPE}_j(\mathbf{k}_j^{\text{pre}} - \boldsymbol{\mu}_K^{\text{oos}})\rangle}{\sqrt{d_h}}}_{s^{\text{content}}_{h,j}}.
$$

同时进一步提取扣除 $\boldsymbol{\mu}_K^{\text{oos}} + P_{U_{K,4}^{\text{oos}}}(\mathbf{k}_j^{\text{pre}} - \boldsymbol{\mu}_K^{\text{oos}})$ 后的 `debias_top4` 打分；对 `raw`、`bias_only`、`debias_mean`、`debias_top4` 统计区域 `lse_*`、`eff_per_token_logit_*` 与 `mean_logit_*`；并在全序列中仅替换软区域打分（保留 `sink_or_system`、`question_suffix` 及因果/滑动窗口掩码不变），离线重算全层注意力占比 `mass_raw`、`mass_debias_mean` 与 `mass_debias_top4`。

- **RoPE 频带拆解**：依据 HuggingFace `rotate_half` 约定将第 $i$ 个频率精确对应维度对 $(i, i + d_h/2)$，按频率从高到低四等分统计 $\boldsymbol{\mu}_K^{\text{oos}}$ 的能量占比 `mu_k_rope_band_energy`（4 元素和为 1），并将 `s_bias` 拆为前半高频 `bias_high_freq` 与后半低频 `bias_low_freq`，计算 `bias_lse_{high,low}_freq` 与 `bias_mean_logit_{high,low}_freq`。

### 模块 4：证据区与干扰区区分度

- 跨四个空间追踪同题、同层证据区均值与干扰区均值的余弦 `ev_di_mean_cosine`。
- 追踪静态去偏前后证据区相对干扰区的逐 token 有效 logit 差 `ev_minus_di_eff_{raw,debias_mean,debias_top4}` 与证据区注意力占比 `ev_mass_{raw,debias_mean,debias_top4}`。
- 对 `D=0 full` 同时使用 `D=all full` 对侧折静态基评估其 `evidence_soft` 去偏效果，并在 `geometry.json` 记录 `d0_vs_dall_mean_cosine`。

## A100 运行

在已同步的 A100 仓库中运行，模型以 `BF16` 加载、开启原生 FlashAttention 2 并关闭全局 `autocast`。按项目 GPU 约定，仅使用物理 GPU 0 / 1：

```bash
cd /data/percyw/projects/latent_working_memory
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

pkg=latent_working_memory.v3_3.exploration.exp3_soft_token_geometry
root=artifacts/v3-3/exploration
lme=(--alignment "$root/longmemeval_alignment.json" --pools-dir "$root/pools")
out="$root/exp3_soft_token_geometry"
sdcc_name=ctxcomp-semi-dynamic-mean_pooling-doclen=1200to64-ratios=0.5_0.03125-enc=Qwen3-4B-Instruct-2507-lora-dec=Qwen3-4B-Instruct-2507-lora
qwen_icae_name=qwen3-4b-instruct-2507_finetune-e2_mem128-cr4

mistral_icae=(--method icae --model-path ~/models/Mistral-7B-Instruct-v0.2
              --checkpoint ~/models/reproductions/icae/mistral_7b_ft_icae.safetensors)
qwen_icae=(--method icae --model-path ~/models/Qwen3-4B-Instruct-2507
           --checkpoint ~/models/reproductions/icae/"$qwen_icae_name.safetensors")
sdcc=(--method sdcc --model-path ~/models/Qwen3-4B-Instruct-2507
      --checkpoint ~/models/reproductions/sdcc/semi-dynamic/"$sdcc_name")
```

快测可加 `--max-questions 8 --output-root "${out}_smoke"` 核对端到端与显存占用。默认使用当前 checkpoint 的独立题池（`independent`）。跨模型对照可用 `--pool common-a120-g30` 选择与模型判分无关的共同题池（`common`）。全量运行使用池内全部可答题（`--chunk-size` 可在 80GB A100 上调至 `16384`，`--gram-device auto` 会在可用显存不足时自动转用 GPU 预归约 + CPU FP64 存储）：

```bash
CUDA_VISIBLE_DEVICES=0 ~/envs/icae-v2/bin/python -u -m "$pkg.run" "${mistral_icae[@]}" \
  "${lme[@]}" --output-root "$out" --source s --levels 0 all --chunk-size 8192
CUDA_VISIBLE_DEVICES=0 ~/envs/icae-v2/bin/python -u -m "$pkg.run" "${qwen_icae[@]}" \
  "${lme[@]}" --output-root "$out" --source s --levels 0 all --chunk-size 8192
CUDA_VISIBLE_DEVICES=0 ~/envs/sdcc/bin/python -u -m "$pkg.run" "${sdcc[@]}" \
  "${lme[@]}" --output-root "$out" --source s --levels 0 all --chunk-size 8192

uv run --frozen python -m "$pkg.summarize" --input-root "$out"
```

运行目录为 `<output-root>/longmemeval/<分组>/<method>/<checkpoint>/<compression>_<source>/`。独立题池归入 `independent`，借用其他 checkpoint 的独立题池时运行名追加 `__pool-<pool_name>`。共同题池以题池名分组。每个运行目录输出 `plan.json`、`geometry.json` 与 `done.json`。各条件以 `{source}_d{distractors}_{variant}` 命名，如 `s_d0_full`、`s_dall_full` 与 `s_dall_text`，目录内保存 `condition.json` 和 `records.jsonl`。`summarize` 在 `<input-root>/report/` 生成 `summary.json` 与 `report.md`。

## 交互式看板

在仓库根目录通过 `.venv/` 启动本地 Streamlit 看板（默认加载 `artifacts/v3-3/exploration/exp3_soft_token_geometry`，支持多模型同图对比、原始运行目录实时加载以及直接指向 `summary.json`）：

```bash
dashboard=src/latent_working_memory/v3_3/exploration/exp3_soft_token_geometry/scripts/dashboard.sh
"$dashboard"
```

需要指向独立归档或服务器复制目录时传入 `--input-root`：

```bash
"$dashboard" --input-root /path/to/exp3_soft_token_geometry
```
