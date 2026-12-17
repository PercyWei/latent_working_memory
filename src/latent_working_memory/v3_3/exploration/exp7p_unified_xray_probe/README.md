# 20261216_exp7p_四区统一探针与末层异题坍缩

创建时间：20261216 16:38:51 Asia/Shanghai

最后修订时间：20261217 11:13:40 Asia/Shanghai

exp7p 在 LongMemEval 的同一批题上做单步前向，观察干扰会话如何改变问题表征和末位注意力。采集、汇总、看板都使用本实验的产物，无需生成回答或运行行为评测。

相对 [exp7](../exp7_unified_xray_probe/README.md)，exp7p 将输入残差 H、键 K、值 V 与输出投影 O 的统计扩展到系统区、证据区、干扰区和问题区。问题区 Q 同时追踪层内注意力（Attn）和前馈网络（MLP）的相对放大比，以及末层不同题目间的相似度。干扰区微观分析保留七项指标，相邻层变化统一报告相对 D=0 的比值。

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
- `--levels` 可选干扰会话数 D 为 `0`、`8`、`all` 的任意不重复组合，默认 `0 all`。每题先计算 D=0 基准，只有选中 0 才写出该条件。每条件预填一次前缀，逐层处理问题后缀。`--chunk-size` 控制预填、逆旋转、分区统计、问题后缀注意力的 KV 扫描和离线偏置打分的块长。
- `full` 沿用方法原始输入。非零 D 的压缩条件另测 `text`，将各干扰会话的槽位等长替换为对应正文的普通词嵌入，共用边界优先归证据。原生 `--method full_context` 与 LCLM 的 `--lclm-mode full_context` 只测 `full`。ICAE、SDCC、LatentPress 的模型参数见[共用说明](../README.md)。

## 指标口径

四区标识依次为 `sink_or_system`、`evidence_soft`、`distractor_soft`、`question_suffix`。下表中的区域指标在逐层汇总中带区域后缀。以问题区末位 T 为查询，滑窗仅限制可见位置。空区或完全遮蔽区的注意力质量和投影模长为 0，未定义的打分和几何量记为 `null`。

| 对象 | 指标与计算方式 |
|---|---|
| H | L0 统计各区 token 数、平均模长、相对词表模长比与中心化主子空间平均夹角（度）。子空间维数取 16 与隐层宽度的较小值。样本不足两个或中心能量不超过原能量的 1e-12 时夹角留空。`cos_to_l0` 逐位置比较当前层输入与 L0 后取均值。 |
| K 几何 | 在旋转位置编码（RoPE）之前统计各区均值能量占比 `k_pre_rope_p_global` 和中心协方差谱熵的指数 `k_pre_rope_erank_centered`。Qwen3 在 K 归一化后取值。`k_pre_rope_mean_cos_vs_text` 比较同 D 的 full 与 text 干扰区 K 均值方向。 |
| K 打分 | `mass` 为各头分给该区的注意力质量均值。`eff` 为头均 log-sum-exp（LSE）减区域总长度的自然对数。`mean_logit` 只计可见位置。`jensen_gap` 为头均 LSE 减可见长度的自然对数，再减可见平均 logit。`core_minus_di_eff` 为证据区减干扰区的 eff。 |
| V/O | `v_r_bias_raw` 在区域全部位置上逐 KV 头计算均值向量模长与平均模长之比，再对头平均。`post_o_norm` 使用全序列归一化的权重对该区 V 加权，拼接各头后经去偏置的 `o_proj` 取 L2 模长。`post_o_norm_all` 先求四区向量和，再与四区向量一同批量投影。 |

### 干扰区归因

D=all 使用双折样本外估计（OOS）。同源题及其 `_abs` 题进入同一折，分题群平衡其余题。拟合时排除与对侧折任一会话内容相同的干扰会话，读出时保留全部位置。full 与 text 分别拟合。对侧折无有效样本时 OOS 项留空。

- 用对侧折的 RoPE 前 K 均值在各可见位置重新旋转打分，得到 `di_eff_bias_only`、`mean_logit_bias_only` 和原 Top-10 位置的偏置分数。`v_r_bias_debias_mean` 从本题 V 均值中扣除沿对侧折均值方向的投影，分母沿用原始平均模长。
- 七项微观指标为 Top-10 质量占比 `c10`、有效位置占比 `r_eff`、头间集合交并比 `top10_head_jaccard`、相对可见均值的偏置和残差增量 `top10_bias_lift`、`top10_residual_lift`、会话首末位置命中率 `top10_session_boundary_rate` 和平均距离 T−j（token）`top10_mean_rel_distance`。各头按干扰区质量加权，头对按质量乘积加权。
- 对有固定周期的槽位，`distractor_phase_lift` 记录各相位的累计注意力质量与可见曝光之比，均匀分布基准为 1。

### 问题区动力学与末层坍缩

`q_norm` 为问题区层输入的逐位置平均模长。`q_cosine_vs_d0` 逐位置对齐同题 D=0 后求平均余弦。记层输入、注意力残差相加后和 MLP 残差相加后的平均模长分别除以同题 D=0 对应值，得到 γ入、γ中、γ出。D=0 自身的相对指标均留空。

| 汇总字段 | 逐题定义 |
|---|---|
| `q_norm_ratio_vs_d0` | γ入 |
| `q_attn_rel_step_ratio` | γ中 / γ入 |
| `q_mlp_rel_step_ratio` | γ出 / γ中 |
| `q_norm_rel_step_ratio` | 当前层 γ入 / 上一层 γ入，L0 留空 |

第 ℓ 层两个层内放大比的乘积等于第 ℓ+1 层相邻层相对比。此恒等式适用于逐题读数，各项分别跨题平均后不保证成立。末层也执行完整的 Attn 和 MLP。`max_q_norm_rel_step` 标记跨题平均后相邻层相对比最大的到达层及其值。

每题只取末层输出最后一个 token 经模型最终归一化后的向量。排除零向量后以 FP64 累计单位向量和 s 及有效题数 n。异题平均余弦为 (‖s‖² − n) / (n(n − 1))，少于两题时留空。合并题群或分片时先合并向量和与计数，包含跨题群、跨分片的题对。

## 产物与看板

运行目录为 `<output-root>/longmemeval/<method>/<checkpoint>/<compression>_<source>/`。已有目录拒绝覆盖。条件目录名为 `<source>_d<D>_<variant>`。

| 路径 | 内容 |
|---|---|
| `plan.json`、`done.json` | 配置、题号、题群、折分配与重合会话，完成后的题数、条件数、记录数和耗时 |
| `<条件>/condition.json`、`<条件>/records.jsonl` | 条件配置与逐题记录。区域、会话使用绝对位置的左闭右开区间。各层保存四区头统计、Q 的输入和层内比值、全序列投影模长。基准隐态和末层向量不写入逐题记录 |
| `geometry.json` | 词表基线、分条件与题群的 L0 和 K 几何、相位、末层异题余弦 `final_hidden_pair_cosine`、有效题对数 `final_hidden_pairs` 与零向量数 `zero_final_hidden_states` |
| `<output-root>/report/summary.json`、`report/report.md` | 已完成运行的逐层汇总、层切片和同题差值，另列未完成运行 |

汇总分全部题、可答题、不可答题。逐层指标按有效题等权，几何量合并 token 统计后计算。配对按同一运行和题号计算 D=all 的 `full_minus_text` 与 full 的 `dall_minus_d0`，只有双方均有定义的值参与差分。看板可传实验根目录或直接传 `report/summary.json`，四个视图分别展示 H/Q、K 宏观与配对、K 微观与相位、V/O。四区网格共用图例并联动高亮层号。
