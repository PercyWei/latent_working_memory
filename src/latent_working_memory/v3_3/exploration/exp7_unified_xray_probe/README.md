# 20261214_exp7_unified_xray_probe_软上下文统一诊断

创建时间：20261214 20:33:18 Asia/Shanghai

最后修订时间：20261215 15:36:14 Asia/Shanghai

在同一批 LongMemEval 问题上测量输入几何、残差方向、问题区隐态变化和末位注意力。探针只执行系统区和历史上下文区的预填与问题区的前向计算。生成行为可从 [exp1](../exp1_collapse_mechanism/README.md) 的汇总表联动查看。

## 运行与汇总

从仓库根目录运行。先按[共用说明](../README.md)准备对齐文件与题池。正式运行复用各方法的 GPU 环境和模型加载入口，权重为 BF16，标准 attention 使用 FlashAttention 2，关闭全局 autocast。

原生纯文本基线使用根目录的 `.venv/`，传入 `--method full_context --model-path <基座目录> --pool-checkpoint <题池名>`，不传 `--checkpoint`。下例与 LatentPress 共用基座模型和题池。

```bash
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
pkg=latent_working_memory.v3_3.exploration.exp7_unified_xray_probe
root=artifacts/v3-3/exploration
out="$root/exp7_unified_xray_probe"

uv run --frozen python -u -m "$pkg.run" \
  --method full_context --model-path ~/models/Qwen3-4B-Instruct-2507 \
  --pool-checkpoint qwen3-4b-cr8 --source s --levels 0 all --output-root "$out"

~/envs/icae-v2/bin/python -u -m "$pkg.run" \
  --method icae --model-path ~/models/Mistral-7B-Instruct-v0.2 \
  --checkpoint ~/models/reproductions/icae/mistral_7b_ft_icae.safetensors \
  --source s --levels 0 all --chunk-size 8192 --output-root "$out"

~/envs/lclm/bin/python -u -m "$pkg.run" \
  --method lclm --checkpoint ~/models/reproductions/lclm/0.6b-4b-LCLM-8x \
  --lclm-mode compressed --source s --levels 0 all --output-root "$out"

~/envs/latentpress/bin/python -u -m "$pkg.run" \
  --method latentpress --model-path ~/models/Qwen3-4B-Instruct-2507 \
  --checkpoint artifacts/reproductions/latentpress/train/qwen3-4b-cr8 \
  --enc-window 512 --source s --levels 0 all --output-root "$out"

uv run --frozen python -m "$pkg.summarize" --input-root "$out"
```

多卡运行时，将示例中的 `CUDA_VISIBLE_DEVICES=0` 改为 `CUDA_VISIBLE_DEVICES=0,1`，直接启动同一命令，无需 `torchrun`。程序按题池顺序轮转分题，每张参与的卡只加载一次模型。双折 OOS 的划分与卡数无关。主进程在 CPU 上合并各卡的分折 K/V 统计量和分题群几何统计量，各卡再用全局对侧折均值并行回填。输出保留原题序，在浮点误差范围内与单卡结果一致。仅一张可见卡或仅一道题时使用单进程。

SDCC 使用 `~/envs/sdcc/bin/python`，传入 `--method sdcc --model-path <解码器目录> --checkpoint <权重目录>`。默认动态压缩，指定 `--ratio` 可固定保留比例。LCLM 纯文本对照使用同一 checkpoint 和 `--lclm-mode full_context`，详见 [LCLM 统一诊断](../../../../../reproductions/lclm/README.md#统一诊断)。

| 参数 | 选择与默认值 |
|---|---|
| `--benchmark-data` | 默认 `data/benchmarks/longmemeval`，需要 S 和 Oracle 两份数据 |
| `--alignment`、`--pools-dir` | 默认分别为 `artifacts/v3-3/exploration/` 下的 `longmemeval_alignment.json` 和 `pools/` |
| `--pool-checkpoint` | 可指定共用的可答题池，默认按当前 checkpoint 取题。原生纯文本基线以基座目录名作为 checkpoint 名 |
| `--max-questions`、`--max-guards` | 分别截取前 N 道可答题和不可答题。默认全部，通常为 80 和 20。前者至少为 1，后者可为 0 |
| `--source` | 默认 `s`。`oracle` 使用 Oracle 核心会话与提问日期，两种来源的干扰均来自 S |
| `--levels` | 干扰会话数 D，可从 `0`、`8`、`all` 中选择，不能重复。默认 `0 all` |
| `--enc-window` | 仅 LatentPress 可用。默认 512，正数须为 checkpoint 压缩倍率的整数倍，0 表示整篇编码。各卡使用相同窗长 |
| `--chunk-size` | 默认 8,192，至少为 1，控制预填、逆 RoPE 与离线偏置打分的块长 |
| `--output-root` | 默认 `artifacts/v3-3/exploration/exp7_unified_xray_probe`。运行目录已存在时拒绝覆盖，另选题池或子集时请更换输出根目录 |

需要联动 exp1 时运行下列命令。

```bash
uv run --frozen python -m "$pkg.summarize" --input-root "$out" \
  --exp1-summary "$root/exp1_collapse_mechanism/report/summary.json"
```

联动表匹配模型、checkpoint、压缩设置、题池、来源、D 和变体，只读 LongMemEval 时间顺序、无干预的条件。行为表保留 exp1 原有题群和样本数，尤其要留意子集大小与 `text` 替换范围的差异。exp1 按整个干扰区替换，exp7 按会话替换。

## 交互式看板

在仓库根目录启动本地 Streamlit 看板。默认读取 `artifacts/v3-3/exploration/exp7_unified_xray_probe`。可按运行、干扰条件和层号筛选，在「总览、H 历史上下文与 Q 问题区」「K 宏观四区分配与同题配对」「K 微观集中度、Top-10 归因与相位」「V/O 静态偏置与投影输出」四个视图间切换。

侧栏「题群」默认选择「全部」，可切换到「可答题」或「不可答题」。选择「全部」时，exp1 行为联动表仍分行列出可答题和不可答题，保留各自的题数与指标。

```bash
dashboard=src/latent_working_memory/v3_3/exploration/exp7_unified_xray_probe/scripts/dashboard.sh
"$dashboard"
```

`--input-root` 可指定实验目录或直接指定 `report/summary.json`。读取目录时，若汇总缺失或原始记录更新，看板在内存中重新汇总。指定文件时直接读取该文件。两种方式都不会写入报告。

```bash
"$dashboard" --input-root "$out"
"$dashboard" --input-root "$out/report/summary.json" \
  --exp1-summary "$root/exp1_collapse_mechanism/report/summary.json"
```

`--exp1-summary` 可指定 exp1 的行为汇总。省略此参数且当前数据未包含行为结果时，看板自动查找与 exp7 目录同级的 `exp1_collapse_mechanism/report/summary.json`。

## 输入、对照与分折

按解码器绝对位置划分四区，依次为系统区 `sink_or_system`、证据区 `evidence_soft`、干扰区 `distractor_soft` 和问题区 `question_suffix`。历史上下文区 = 证据区 + 干扰区。不可答题的证据区指对齐的 Oracle 会话。记问题区末位为 T，位置从 0 开始。

- `full` 使用方法原始输入。非零 D 的压缩模式另测 `text`，将每场干扰的槽替换为该场正文的普通 token embedding，按需截断或循环补齐。边界共槽优先归证据区，同区内按会话顺序唯一归属。证据区内容、位置和总长度保持不变。
- D=0 只测 `full`。原生纯文本基线（`--method full_context`）和 LCLM 纯文本对照（`--lclm-mode full_context`）在所有干扰级别都只测 `full`。每题先取一次 D=0 的各层问题隐态。即使只传 `--levels all` 也会建立基准，仅当所选级别包含 0 时写入该条件的记录。
- 双折样本外估计（OOS）先把同时入选的 `id` 与 `id_abs` 按题干 ID 排序，整对交替分折。其余可答题、不可答题依次补入该题群较少的折，平局选 Fold 0。
- 取两折 D=all 全部会话的 SHA-1 集合交集，哈希输入为各轮角色与正文组成的有序对列表，包含核心会话。只从拟合样本中剔除命中交集的干扰会话，原题读出仍覆盖全部位置。D=all 的 `full` 和 `text` 各自按折、层和 KV 头拟合，折内两类题的有效干扰 token 共同估计均值。每题只使用对侧折的均值。对侧无有效样本时四项 OOS 指标均为 `null`。

## 采集与指标

每题每条件对系统区和历史上下文区做一次分块原生预填，对问题区做一次逐层前向。预填时只注册层输入 pre-hook，处理问题区时只拼接当前层的 KV。跨题累计使用 FP64，末位分数和干扰区输出投影使用 FP32。离线回填仅需每题每层的 CPU 端 V 均值、平均原始模长和已旋转的 BF16 末位查询，无需再次运行解码器。全量指标严格对应前向数据流中的四类物理对象（`H → K → V/O → Q`）：

### 1. H 端（历史上下文区）：L0 输入几何与相对 L0 方向余弦

- **L0 输入几何**：每个条件和题群仅在 L0 为证据区和干扰区各累计一张 Gram 矩阵。`norm_ratio_vs_vocab` 是逐 token 平均 L2 模长之比。中心化后的 Top-16 主子空间与读端词表对应子空间通过 SVD 求平均主夹角，单位为度。
- **相对 L0 方向余弦**：`cos_to_l0` 是干扰区内当前层输入残差与 L0 输入的逐位置平均余弦。

### 2. 注意力路由与打分分布（`K` 端 / Softmax）

- **宏观 · 四区分配（各头等权均值）**：
  - 逆旋转位置编码（RoPE）后，按题群、层和区域在 CPU 上累计 K 的和、Gram 矩阵与 token 数。证据区和干扰区的 `k_pre_rope_p_global` 为均值能量占比 $\min(1,n\|\bar K\|_F^2/\sum_j\|K_j\|_F^2)$。
  - `k_pre_rope_erank_centered` 衡量去均值后的 K 分布维度。逐 KV 头计算中心协方差矩阵的有效秩（归一化特征值的熵取指数），对方差非零的头取平均。
  - `k_pre_rope_mean_cos_vs_text` 比较非零 D 的 `full` 与同 D 的 `text` 对照，逐 KV 头计算干扰区 K 均值向量的余弦并取平均。没有对应对照时为 `null`。
  - 令 $L_{h,r}$ 表示头 $h$ 在区域 $r$ 可见位置的 log-sum-exp（LSE）。区域质量 $A_{h,r}=\exp(L_{h,r}-\operatorname{LSE}_{r'}L_{h,r'})$，四区质量取头均值。`eff` 为区域头均 LSE 减**区域总位置数**的自然对数，`core_minus_di_eff` 为证据区与干扰区的 `eff` 之差（证据区减干扰区）。干扰区 `jensen_gap` 则从头均 LSE 减去**可见位置数**的自然对数和可见平均 logit（$= D_{\mathrm{KL}}(u\|p)$）。全遮蔽区质量为零，LSE、分布和 Top-10 留空。
  - **离线仅偏置打分**：`di_eff_bias_only` 与 `mean_logit_bias_only` 使用 FP32 的 RoPE 正弦和余弦，将对侧折 K 均值旋转至每个可见干扰位置，再与记录的末位查询做 FP32 缩放点积，按块从同一批分数计算 LSE、均值和原始 Top-10 对应的偏置分数。
- **微观 · 干扰区内部结构与定位（按 $A_{h,\mathrm{di}}$ 加权）**：
  - 集中度和位置指标先在每题每层按 $w_h=A_{h,\mathrm{di}}/\sum_g A_{g,\mathrm{di}}$ 加权，聚焦真正读入干扰区的头，再跨题等权（总干扰质量为零时跳过该观测）：

| 指标 | 头内定义与聚合 |
|---|---|
| `c1`、`c5`、`c10` | 干扰区内归一化后前 k 个位置的概率之和。可见数不足 k 时取全部 |
| `delta_lse_drop10` | 逐头计算 $-\ln(\max(1-C_h(10),10^{-12}))$ 再加权 |
| `n_eff`、`r_eff` | 干扰区内分布的熵取指数，分别报告有效位置数与其占可见数的比例（$-\ln r_{\mathrm{eff}} = D_{\mathrm{KL}}(p\|u)$） |
| `top10_head_jaccard` | 各无序头对的 Top-10 位置集合交并比，以两头质量乘积归一化加权 |
| `top10_bias_lift`、`top10_residual_lift` | 分别计算偏置分数和残差分数（原始减偏置）的增量，取原始 Top-10 位置的均值减去干扰区所有可见位置的均值 |
| `top10_session_boundary_rate`、`top10_mean_rel_distance` | 每头 Top-10 内等权，统计命中所属会话首末位置的比例和相对问题区末位的平均距离 $T-j$，单位为 token |

  - **周期槽位相位分布**：ICAE 相位随会话重置，段内周期为 128。LCLM 压缩模式和 LatentPress 分窗编码均从历史上下文区首槽起算，周期为编码窗长除以压缩倍率。LatentPress 的相位类型为 `latentpress_window`，窗长 512、倍率 8× 时周期为 64 槽。LatentPress 整篇编码、SDCC 和两种纯文本模式均无周期。对每题先按 $w_h$ 合成干扰区内位置分布，各相位分别累计概率质量与该相位占可见干扰位置的比例（可见曝光）。相位比值 `phase_lift` 为两项累计量之比，均匀分布下为 1，无曝光的相位为 `null`。

### 3. V/O 端（干扰区）：静态偏置与投影输出

- **V 静态偏置**：原始偏置比 `v_r_bias_raw` 在每个 KV 头上取均值向量模长与平均原始模长之比，再对头平均。双折样本外去均值后的偏置比 `v_r_bias_debias_mean` 在 FP64 下从该题均值向量中扣除对侧折均值方向上的投影，分母保持不变。
- **输出投影模长**：`post_o_norm` 将各头对干扰区 V 的全序列归一化加权输出拼接后，用当前生效的 `o_proj`（含 LoRA，扣除偏置）投影一次，取 L2 模长。

### 4. Q 端（问题区）：相对 D=0 变化与相邻层模长比

- `q_norm` 是问题区各位置输入残差的平均 L2 模长 $\bar{H}_Q$。`q_cosine_vs_d0` 对齐同题 D=0 后逐位置求余弦再取均值，`q_norm_ratio_vs_d0` 取两个平均模长之比 $\gamma_Q$。D=0 自身的这两项及 `q_norm_rel_step_ratio` 均为 `null`。
- 汇总对所有相邻层（$\ell \ge 1$）逐题计算相邻层 Q 模长比 `q_norm_step_ratio`（$\bar{H}_Q^{(\ell)} / \bar{H}_Q^{(\ell-1)}$）与相对 D=0 的相邻层 Q 模长比 `q_norm_rel_step_ratio`（$\gamma_Q^{(\ell)} / \gamma_Q^{(\ell-1)}$）。两项在 L0 均为 `null`。`max_q_norm_rel_step` 记录跨题平均后的最大相邻层 Q 相对模长比及其所在层。

## 产物与解读

`geometry.json`、`summary.json`、`report.md` 和看板统一提供**全部**（`all`，每题等权）、**可答题**（`answerable`）和**不可答题**（`guard`）三个题群，仅列出有样本的题群。逐题记录只标记原始题群。「全部」的逐层指标和同题差值对所有有效题目直接取均值。L0 和 K 几何由所有题目的 token 统计量合并后计算，相位比值用累计质量除以累计可见曝光。

运行目录为 `<output-root>/longmemeval/<method>/<checkpoint>/<compression>_<source>/`。

| 文件 | 内容 |
|---|---|
| `plan.json`、`done.json` | 输入配置、题号与题群、折分配、重合会话哈希，以及完成后的题数、条件数、记录数和耗时 |
| `<source>_d<D>_<variant>/condition.json`、`records.jsonl` | 条件配置与逐题记录。顶层 `session_spans` 与 `regions` 均用解码器绝对位置的左闭右开区间列表。`context` 保留方法元数据，记录编码长度、读端历史长度、实际软槽数和前两者之比。`text` 仅证据区计软槽，纯文本为 0 |
| `geometry.json` | 词表的 token 数、平均模长和均值向量模长。按条件和题群保存 L0 几何、逐层 RoPE 前 K 均值能量占比与中心有效秩、干扰区 K 均值与 `text` 的余弦，以及相位质量、可见曝光与相位比值曲线 |

汇总扫描 `<input-root>` 下已完成的运行，在 `report/` 中写入 `summary.json` 与 `report.md`。按条件、题群保留全层结果，并列出 L0、L1、L2、L4–L6、L7、L8+。同一运行内按题号计算 D=all 的 full − text，以及 full 的 D=all − D=0。只有两侧均有定义的值参与差分。报告正文不变时保留原修订时间。

```bash
uv run --frozen pytest tests/v3_3/test_exp7_unified_xray_probe.py tests/v3_3/test_exp7_dashboard.py \
  tests/v3_3/test_latentpress_exploration.py -q
```
