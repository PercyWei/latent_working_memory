# 20261216_exp7p_上游表示机理统一探针

创建时间：20261216 16:38:51 Asia/Shanghai

最后修订时间：20261222 16:19:58 Asia/Shanghai

exp7p 对 LongMemEval 做单步前向，追踪干扰会话从入口表示、注意力注入到问题区写入的变化，并比较各层键（K）和值（V）的几何与方向。实验按系统区 `sys`、证据区 `ev`、干扰区 `di` 和问题区 `ques` 统计，无需生成回答。

## 运行

从仓库根目录执行。先按[共用说明](../README.md)准备 Oracle、S、对齐文件和题池。以下示例使用 LCLM 的推理环境，按题分配到两张卡。单卡时设 `CUDA_VISIBLE_DEVICES=0`。

```bash
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0,1 TOKENIZERS_PARALLELISM=false
pkg=latent_working_memory.v3_3.exploration.exp7p_unified_xray_probe
out=artifacts/v3-3/exploration/exp7p_unified_xray_probe

~/envs/lclm/bin/python -u -m "$pkg.run" \
  --method lclm --checkpoint ~/models/reproductions/lclm/0.6b-4b-LCLM-8x \
  --source s --chunk-size 8192 --output-root "$out"

uv run --frozen python -m "$pkg.summarize" --input-root "$out"
src/latent_working_memory/v3_3/exploration/exp7p_unified_xray_probe/scripts/dashboard.sh --input-root "$out"
```

`--source s` 或 `--source oracle` 指定核心会话与提问日期的来源，干扰会话均取自 S。默认使用当前 checkpoint 的独立题池（`independent`）。跨模型对照可用 `--pool common-a120-g30` 选择与模型判分无关的共同题池（`common`）。原生 `--method full_context` 必须指定 `--pool`。`--max-questions` 和 `--max-guards` 分别限制可答题与不可答题数量。模型默认使用 BF16，前缀预填使用 FlashAttention 2，关闭全局 autocast。`--chunk-size` 控制预填、分区统计和注意力打分的块长。

每题先计算无干扰基准 `D=0`，仅在内存中保留问题区各层的基准隐态。正式采集使用全部干扰会话（`D=all`），每个条件各做一次前缀预填和问题区前向。

| 条件 | 看板标记 | 输入 |
|---|---|---|
| `full` | `di=orig` | 保留方法的原始输入。原生 `--method full_context` 和 LCLM 的 `--lclm-mode full_context` 只运行此条件 |
| `text` | `di=text` | 压缩运行按会话将干扰槽等长替换为对应正文的词嵌入。保留证据与问题，共用边界槽归证据区 |

## 指标口径

逐题指标在题内归约，再对有效题等权平均。四区向量几何与平均模长按题群合并所有位置后计算。注意力打分以问题区末位为查询，仅计可见位置。向量几何保留遮蔽位置。未定义的指标记为 `null`。

### L0 词表基准与纯向量分解

残差流隐态 H 在首层入口分为原始输入 `raw` 和经过输入 RMSNorm 的 `normed`。仅 `raw` 与等权词表嵌入比较。`norm_ratio_vs_vocab` 为区域平均 L2 模长与词表平均模长之比。`subspace_cos_vs_vocab` 为各自中心化后前 16 个主成分子空间的主夹角余弦均值，维数上限为隐层宽度。任一侧不足两个向量或中心化能量不超过总能量的 `1e-12` 时留空。

两种表示均记录位置数、平均模长和以下分解。令 μ 为区域向量 x 的均值，中心化能量为 E‖x − μ‖²。

| 字段 | 定义 |
|---|---|
| `p_global` | 均值能量占比 ‖μ‖² / E‖x‖² |
| `erank_centered` | 中心化协方差特征值归一化后，取其信息熵的指数 |
| `mean_cos_vs_text` | 原条件与同运行文本对照的区域均值向量余弦 |
| `r_perp` | 原条件均值中与文本均值正交的分量模长，除以原条件中心化能量的平方根 |

全层另记各区层输入的平均模长 `h_norm`，以及同题同位置层输入与 L0 原始输入的平均余弦 `<区域>_h_cos_vs_l0`。

### L0 有效打分与逐头注意力占比

- `l0_di_eff` 为干扰区可见位置打分的逐头 log-sum-exp（LSE）均值减去干扰区**总位置数**的自然对数。
- `l0_di_eff_bias_only` 仅在 `full` 的 L0 做双折样本外估计（OOS）。原题和对应的 `_abs` 题进入同一折。用对侧折的干扰区 K 均值替换本题各可见干扰位置的 K，按原位置施加旋转位置编码（RoPE），再计算有效打分。拟合均值时排除跨折共享会话，回填时保留本题全部可见干扰位置。对侧折无可用位置时留空。
- `l0_di_head_c10` 仅在 L0 逐题、逐查询头计算。对可见干扰位置的打分做区内 softmax，取打分最高的 10 个位置的概率之和。可见位置有 1–10 个时各头均为 1，无可见位置时记为 `null`。
- `l0_head_mass` 的两项均按全序列归一化。每题逐头取干扰区的 `lse_di`，合并四区 LSE 得到 `lse_all`，计算干扰区总占比 `di_mass = exp(lse_di − lse_all)` 和干扰区 Top-10 占比 `top10_full = di_mass × l0_di_head_c10`，再逐头对有效题等权平均。干扰区不可见或 `l0_di_head_c10` 为 `null` 的题不参与这两项统计，无有效题时 `l0_head_mass` 为 `null`。

看板「L0 干扰区注意力占比」蜂群图用圆点显示各头的两项占比，粗横线表示头间中位数。展开「各设置 32 头注意力占比堆叠明细」可按 Top-10 占比、干扰区总占比或原始头号排序。深色底段表示 Top-10 干扰 token，浅色带框顶段表示其余干扰 token。

### 干扰区周期槽位 ANOVA 与注意力分布

对有固定编码周期的 `full` 运行，按周期内的槽位分组，对 L0 两种 H 及逐层 K、V 做方差分析（ANOVA）。每槽的方差贡献为该槽位置占比乘以槽均值与全局均值的平方距离，再除以全区中心化能量。各槽贡献 `per_slot_variance_share` 之和为槽间方差占比 `between_share`。扣除各槽均值后计算 `erank_within_slot`。明细另列槽均值模长、槽内均方根模长及槽均值与原始、文本干扰区均值的余弦。

`phase_attn_share` 按层记录干扰区内部的槽位注意力占比。先按各头分给干扰区的注意力质量加权合并槽位分布，再对有效题等权平均。无可见曝光的槽位留空。

### V/O 注入与问题区写入

`di_v_r_bias_raw` 在每题干扰区的全部位置上逐 KV 头计算 ‖E[V]‖ / E‖V‖，再对头求平均。`di_post_o_norm` 使用末位对全序列归一化的注意力权重汇总干扰区 V，拼接各头并经无偏置输出投影得到 O，取其 L2 模长。

记层输入、注意力后和层输出隐态为 `H_in`、`H_mid`、`H_out`。问题区注意力（Attn）写入为 `H_mid − H_in`，前馈网络（MLP）写入为 `H_out − H_mid`。两者均与同题同层 `D=0` 的对应写入比较，方向取逐位置余弦的均值，模长比取两条件各自的逐位置平均模长之比。

### 问题区 MLP 写入分解

令 m 为 MLP 写入向量。逐位置计算写入能量 ‖m‖²（`m_energy`）和交叉项 2⟨H_mid, m⟩（`cross_term`），两者之和为隐态能量增量 `delta_energy`。

- 跨题按每题平均写入能量降序排列。题内按 token 写入模长降序排列，记录各位次的跨题均值和覆盖题数。看板只画所有题均覆盖的位次。
- 题内记录均值能量占比、最大与平均模长之比。跨题分别对每题平均写入和末位写入计算均值能量占比，并统计末位写入能量最高的 10 个通道的合计占比。
- 与 `di=text` 比较时，`m_energy_ratio_vs_text` 为两条件平均写入能量之比。方向余弦按同题同位置计算，分别报告全部位置均值和末位值的跨题平均。

### 全层 K/V 几何与对齐

四区按层统计 RoPE 前的 K（Qwen3 已做 K 归一化）和 V。`p_global` 的分子与分母各自跨头求和后相除，`erank_centered` 逐头计算后对有效头平均。相对 `di=text` 的均值余弦与正交分量比同时保留逐头平均（`mean_cos_vs_text`、`r_perp_head_mean`）和跨头拼接（`mean_cos_vs_text_concat`、`r_perp_concat`）两种口径。

## 产物与三视图

运行目录为 `<output-root>/longmemeval/<分组>/<method>/<checkpoint>/<compression>_<source>/`，已有目录拒绝覆盖。独立题池归入 `independent`，借用其他 checkpoint 的独立题池时运行名追加 `__pool-<pool_name>`。共同题池以题池名分组。条件目录为 `<source>_dall_full` 和可选的 `<source>_dall_text`。

| 运行目录内路径 | 内容 |
|---|---|
| `plan.json`、`done.json` | 运行配置、题群、折分配、重合会话及完成统计 |
| `<条件>/condition.json`、`<条件>/records.jsonl` | 条件配置及逐题的区域、跨折排除会话、L0 逐头 LSE 和 `l0_di_head_c10`、逐层 H 余弦与注入和写入指标 |
| `geometry.json` | 词表基线以及各条件、题群的 L0 向量分解、周期槽位、逐层 H 模长、K/V 和问题区 MLP 统计 |

汇总在 `<output-root>/report/` 生成 `summary.json` 与 `report.md`。报告标明题池类型和名称。`summary.json` 的 `conditions` 按条件和题群聚合逐题指标，其中 `l0_head_mass: {di_mass, top10_full}` 按原始头号保存两组均值。`geometry` 按运行保留几何统计，`incomplete_runs` 列出未完成运行。

看板直接读取 `summary.json`，`--input-root` 可传实验根目录或该文件。只有一个题池分组时，侧栏摘要显示分组名。多个分组时，默认选中按名称排序的第一个共同题池，可切换到独立题池或「全部题池」。重名运行的标签会附加题池名。题群默认选择可答题，也可查看不可答题或全部题，按方法多选运行。对照曲线默认用实线表示 `di=orig`、虚线表示 `di=text`。仅选 `full_context` 时显示原条件曲线。

1. **入口表示 · L0 输入 H**　比较四区与词表的模长和子空间，切换原始与归一化输入查看均值、方差及干扰区文本对齐。
2. **浅层触发 · Attn 注入与 MLP 写入**　联看四区 H 演化、L0 干扰区打分与逐头注意力占比、逐槽位方差与注意力热力图、V/O 注入及问题区写入。单击全层 MLP 能量图可联动查看该层的跨题和题内排序。
3. **全层演化 · K / V 几何与对齐**　选择向量、区域和层号范围，比较分布几何和文本对齐，可切换逐头平均与跨头拼接。
