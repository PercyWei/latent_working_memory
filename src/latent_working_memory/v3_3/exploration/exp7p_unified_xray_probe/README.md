# 20261216_exp7p_四区统一探针与末层异题坍缩

创建时间：20261216 16:38:51 Asia/Shanghai

最后修订时间：20261217 21:28:35 Asia/Shanghai

exp7p 在 LongMemEval 的同一批题上做单步前向，观察干扰会话如何改变问题表征和末位注意力。采集、汇总、看板都使用本实验的产物，无需生成回答或运行行为评测。

相对 [exp7](../exp7_unified_xray_probe/README.md)，exp7p 将残差流隐态 H、键 K、值 V 与投影输出 O 的统计扩展到系统区、证据区、干扰区和问题区。在问题区，逐层比较层输入、注意力（Attn）写入和前馈网络（MLP）写入相对同题 D=0 的方向与模长，并追踪不同题目的末位 H 从各层输入到最终输出的相似度。

## 运行

从仓库根目录执行。先按[共用说明](../README.md)准备 Oracle、S、对齐文件和可答题池。模型复用各方法的推理环境，使用 BF16、FlashAttention 2，关闭全局 autocast。下面以 LCLM 压缩模式为例。

```bash
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0,1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
pkg=latent_working_memory.v3_3.exploration.exp7p_unified_xray_probe
out=artifacts/v3-3/exploration/exp7p_unified_xray_probe

~/envs/lclm/bin/python -u -m "$pkg.run" \
  --method lclm --checkpoint ~/models/reproductions/lclm/0.6b-4b-LCLM-8x \
  --source s --levels 0 all --chunk-size 8192 --output-root "$out"

uv run --frozen python -m "$pkg.summarize" --input-root "$out"
src/latent_working_memory/v3_3/exploration/exp7p_unified_xray_probe/scripts/dashboard.sh --input-root "$out"
```

- 单卡设 `CUDA_VISIBLE_DEVICES=0`。双卡直接运行同一命令，进程按题轮转分片，主进程合并各卡的几何统计和分折 K/V 均值所需的和与计数。各卡使用全局对侧折均值离线回填，最终按题池顺序写出。
- 未显式设置 `PYTORCH_CUDA_ALLOC_CONF` 时，`run.py` 默认启用 `expandable_segments:True`，以减少不同长度输入造成的显存碎片。
- `--source` 可选 `s` 或 `oracle`，分别使用 S 或 Oracle 的核心会话与提问日期，干扰均来自 S。默认从 `data/benchmarks/longmemeval` 读数据。可用 `--pool-checkpoint` 指定共用题池，`--max-questions` 和 `--max-guards` 分别限制可答题和不可答题数。
- `--levels` 可选干扰会话数 D 为 `0`、`8`、`all` 的任意不重复组合，默认 `0 all`。每题先计算 D=0 基准，只有选中 0 才写出该条件。每条件预填一次前缀，逐层处理问题区。`--chunk-size` 控制预填、逆旋转、分区统计、问题区注意力的 KV 扫描和离线偏置打分的块长。
- `full` 沿用方法原始输入。非零 D 的压缩条件另测 `text`，将各干扰会话的槽位等长替换为对应正文的普通词嵌入，共用边界优先归入证据区。原生 `--method full_context` 与 LCLM 的 `--lclm-mode full_context` 只测 `full`。ICAE、SDCC、LatentPress 的模型参数见[共用说明](../README.md)。

## 符号约定

下表中，`x` 为层输入经 `input_layernorm` 归一化后的隐态。区域缩写用于字段名和公式下标。

| 符号 | 含义 |
|---|---|
| `H` | 残差流隐态，包括层输入 `H_in`、注意力写入后隐态 `H_mid` 和层输出 `H_out` |
| `Q` | 注意力 Query（`W_Q x`），末位记作 `Q_T`。exp7p 未单独统计 Q 向量几何 |
| `K` | 注意力 Key（`W_K x`） |
| `V` | 注意力 Value（`W_V x`） |
| `O` | 注意力经 `W_O` 投影后的输出 |
| `A` | 注意力打分或归一化后的权重分布 |
| `sys`、`ev`、`di`、`ques` | 依次表示系统区、证据区、干扰区、问题区 |
| `ctx` | 历史区 |
| `T` | 问题区末位 token 的位置 |

## 指标口径

四区的共享标识 `sink_or_system`、`evidence_soft`、`distractor_soft`、`question_suffix` 分别对应 `sys`、`ev`、`di`、`ques`。下表省略四区通用指标的区域前缀，汇总时写作 `di_mass`、`ev_k_pre_rope_erank_centered` 等。

以问题区末位的 `Q_T` 为查询，滑窗仅限制可见位置。空区或完全遮蔽区的注意力质量和投影模长为 0，未定义的打分和几何量记为 `null`。

| 对象 | 指标与计算方式 |
|---|---|
| H | L0 统计各区 token 数、平均模长、`norm_ratio_vs_vocab` 与中心化主子空间平均主夹角余弦 `subspace_cos_vs_vocab`（前 16 个主夹角余弦均值，无符号 `[0, 1]`，0 表示正交，1 表示重合；因词表为等权均匀采样，读数应横向对比 `full` 与 `text` / `full_context`）。子空间维数取 16 与隐层宽度的较小值，样本不足两个或中心能量不超过原能量的 1e-12 时余弦留空。逐层 `h_cos_vs_l0` 逐位置直接计算当前层输入与 L0 的方向余弦（不去均值，值域 `[-1, 1]`）后取均值。 |
| K 几何 | 在旋转位置编码（RoPE）之前统计各区均值能量占比 `k_pre_rope_p_global` 和中心协方差谱熵的指数 `k_pre_rope_erank_centered`。Qwen3 在 K 归一化后取值。`di_k_pre_rope_mean_cos_vs_text` 比较同 D 的 full 与 text 干扰区 K 均值方向。 |
| A | `mass` 为各头分给该区的注意力质量均值。`eff` 为头均 log-sum-exp（LSE）减区域总长度的自然对数。`mean_logit` 只计可见位置。`jensen_gap` 为头均 LSE 减可见长度的自然对数，再减可见平均 logit。`ev_minus_di_eff` 为证据区减干扰区的 eff。 |
| V/O | `v_r_bias_raw` 在区域全部位置上逐 KV 头计算均值向量模长与平均模长之比，再对头平均。`post_o_norm` 使用全序列归一化的权重对该区 V 加权，拼接各头后经去偏置的 `o_proj` 取 L2 模长。`post_o_norm_all` 先求四区向量和，再与四区向量一同批量投影。 |

### 干扰区归因

D=all 使用双折样本外估计（OOS）。同源题及其 `_abs` 题进入同一折，分题群平衡其余题。拟合时排除与对侧折任一会话内容相同的干扰会话，读出时保留全部位置。full 与 text 分别拟合。对侧折无有效样本时 OOS 项留空。

- 用对侧折的 RoPE 前 K 均值在各可见位置重新旋转打分，得到 `di_eff_bias_only`、`di_mean_logit_bias_only` 和原 Top-10 位置的偏置分数。`di_v_r_bias_debias_mean` 从本题 V 均值中扣除沿对侧折均值方向的投影，分母沿用原始平均模长。
- 七项微观指标为 Top-10 质量占比 `di_c10`、有效位置占比 `di_r_eff`、头间集合交并比 `di_top10_head_jaccard`、相对可见均值的偏置和残差增量 `di_top10_bias_lift`、`di_top10_residual_lift`、会话首末位置命中率 `di_top10_session_boundary_rate` 和平均距离 T−j（token）`di_top10_mean_rel_distance`。各头按干扰区质量加权，头对按质量乘积加权。
- 对有固定周期的槽位，`distractor_phase_lift` 记录各相位的累计注意力质量与可见曝光之比，均匀分布基准为 1。

### 问题区 H 动力学与末层坍缩

问题区的 Attn 和 MLP 写入量分别为 `ΔH_attn = H_mid − H_in` 和 `ΔH_mlp = H_out − H_mid`，均在 FP32 下相减。

| 逐层字段 | 逐题定义 |
|---|---|
| `ques_h_norm` | `H_in` 在问题区各位置的平均 L2 模长 |
| `ques_h_cosine_vs_d0`、`ques_h_norm_ratio_vs_d0` | `H_in` 相对基准的方向余弦、模长比 |
| `ques_h_attn_delta_cos_vs_d0`、`ques_h_attn_delta_norm_ratio_vs_d0` | `ΔH_attn` 相对基准的方向余弦、模长比 |
| `ques_h_mlp_delta_cos_vs_d0`、`ques_h_mlp_delta_norm_ratio_vs_d0` | `ΔH_mlp` 相对基准的方向余弦、模长比 |

相对指标以同题同层 D=0 full 的对应向量为基准。方向余弦按位置对齐，逐位置截到 [−1, 1] 后求平均。模长比为当前条件与基准各自的逐位置平均 L2 模长之比，分母为 0 时留空。D=0 自身的六项相对指标均留空。先逐题计算，再跨题平均。`max_ques_h_norm_ratio` 记录各层平均 `ques_h_norm_ratio_vs_d0` 的最大值及其层号，包含 L0。无有效值或做同题配对差分时留空。

对深度为 L 的模型，第 0 至 L−1 层取问题区末位输入 H 经 `input_layernorm` 后的向量，最终输出取末层末位 H 经模型最终 `norm` 后的向量。各层和最终输出分别在 CPU 上以 FP64 直接保存非零向量，合并分片或题群后再计算以下两项指标。两项均排除零向量，有效题数 n 少于 2 时均留空。

- 异题平均余弦（逐层 `ques_last_ln_h_pair_cos`，最终 `final_last_ln_h_pair_cos`）对所有有效异题对等权平均。记各向量单位化后的和为 s，平均余弦为 (‖s‖² − n) / (n(n − 1))。
- 中心化有效秩（逐层 `ques_last_ln_h_erank_centered`，最终 `final_last_ln_h_erank_centered`）保留归一化层输出的原始模长，跨题去均值后，将奇异值平方归一化为概率分布。有效秩为该分布的熵的指数，理论上限为 `n − 1`。中心化后的能量不超过原能量的 `1e-12` 时，有效秩留空。

## 产物与看板

运行目录为 `<output-root>/longmemeval/<method>/<checkpoint>/<compression>_<source>/`。已有目录拒绝覆盖。条件目录名为 `<source>_d<D>_<variant>`。

| 路径 | 内容 |
|---|---|
| `plan.json`、`done.json` | 配置、题号、题群、折分配与重合会话，完成后的题数、条件数、记录数和耗时 |
| `<条件>/condition.json`、`<条件>/records.jsonl` | 条件配置与逐题记录。区域、会话使用绝对位置的左闭右开区间。四区统计按共享标识嵌套在 `layers[i].regions[name]` 下。各层另存问题区 H 平均模长、层输入与 Attn/MLP 写入的方向余弦和模长比、全序列投影模长。基准隐态和末位向量不写入逐题记录 |
| `geometry.json` | 词表基线、分条件与题群的 L0 和 K 几何、相位。末位归一化输入 H 的中心化有效秩 `ques_last_ln_h_erank_centered` 与异题余弦 `ques_last_ln_h_pair_cos` 按层号索引。最终归一化输出记录 `final_last_ln_h_erank_centered`、`final_last_ln_h_pair_cos`、有效题对数 `final_hidden_pairs` 与零向量数 `zero_final_hidden_states` |
| `<output-root>/report/summary.json`、`report/report.md` | 已完成运行的逐层汇总、层切片和同题差值，另列未完成运行 |

`report/summary.json` 在 `geometry[run]` 下原样保留 `geometry.json` 的嵌套结构。`conditions` 和 `paired` 中各题群的逐层结果 `layers` 与层切片 `slices` 使用扁平字段，区域指标统一为 `<区域缩写>_<精确指标>`。例如几何统计中的 `k_pre_rope_mean_cos_vs_text` 在条件汇总中写作 `di_k_pre_rope_mean_cos_vs_text`，`records.jsonl` 中的原始 `cos_to_l0` 在汇总层写作 `<区域缩写>_h_cos_vs_l0`。指标命名与看板短名遵循 [诊断指标命名与看板展示约定](../../../../../notes/v3-3/exploration/20261217_diagnostic_metric_naming_and_dashboard_conventions.md)。

汇总分全部题、可答题、不可答题。逐题指标按有效题等权，L0 和 K 几何合并 token 统计后计算。配对按同一运行和题号计算 D=all 的 `full_minus_text` 与 full 的 `dall_minus_d0`，只有双方均有定义的值参与差分。

看板可传实验根目录或直接传 `report/summary.json`。顶部的「实验摘要」默认折叠，供五个视图共用。视图依次为「残差流（H）」「键（K）与打分偏置」「注意力（A）」「值（V）与输出投影（O）」「同题配对」。四区网格共用图例并联动高亮层号。「问题区 H 演化」中，末位归一化输入 H 的中心化有效秩在左，异题余弦在右。所选范围包含该运行的最后一层且最终输出至少有一项指标有效时，在层号 L 处追加最终归一化输出的有效读数。
