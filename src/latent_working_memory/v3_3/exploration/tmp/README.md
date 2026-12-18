# 20261216_按主题组织的临时看板

创建时间：20261216 17:29:59 Asia/Shanghai

最后修订时间：20261218 17:16:24 Asia/Shanghai

每个主题使用独立的 `tmp/<主题>/` 目录。`spec.py` 定义设置和统计口径，`prepare.py`
离线准备数据，`dashboard.py` 仅读取预计算结果，`scripts/dashboard.sh` 从仓库根目录启动。
产物写入 `artifacts/v3-3/exploration/tmp/<主题>/`。

## downstream_dynamics · 下游动力学演化

以下命令均在仓库根目录执行。

1. 在保存 exp7 记录的机器上运行提取。每个设置按自身的 `plan.json` 划分题群，
   从 `s_dall_full` 提取逐题指标。有 `s_d0_full` 时一并提取同题的问题区注意力质量。

   ```bash
   .venv/bin/python -m latent_working_memory.v3_3.exploration.tmp.downstream_dynamics.prepare extract
   ```

2. 将 `artifacts/v3-3/exploration/tmp/downstream_dynamics/probe_extract.json` 复制到
   本地仓库同一相对路径。按 `spec.py` 中的路径准备 LCLM、固定比例 SDCC 的复现结果和
   ICAE、动态 SDCC 的 exp1 结果。合并时按 `question_id` 匹配作答，离线计算问题区漂移、
   检索分布和结局统计，写入 `dashboard_data.json`。原生基线及未匹配作答的题目无标签，
   不计入 AUC。

   ```bash
   .venv/bin/python -m latent_working_memory.v3_3.exploration.tmp.downstream_dynamics.prepare merge
   ```

两类输入在同一台机器时，可用 `all` 一次完成两步。使用以下命令启动看板，
可在末尾追加 `--input-path <文件路径>` 指定其他合并结果。

```bash
src/latent_working_memory/v3_3/exploration/tmp/downstream_dynamics/scripts/dashboard.sh
```

第 4 个视图「静态展示图预览（论文 / 报告用图）」沿用侧边栏选择的题群和设置，
在内存中渲染三阶段退化谱系、深层检索分布与覆盖率两张主图，默认附带代表设置的
跨层检索窗补充图 S1。可切换 180 DPI 快速预览和 300 DPI 高清校验。
点击「导出 PNG + SVG 到 artifacts」后，才会按当前选择将图写入
`artifacts/v3-3/exploration/tmp/downstream_dynamics/figures/`，同名文件会被覆盖。

主图 1 将复读占比过半的设置归入复读退化区。其余设置按 L22–L29 证据区注意力
占比的逐题中位数分区，低于 1% 为证据漏检区，达到 1% 为正常作答区。缺少检索窗
记录时单独标明。L7 标注取自当前可答题设置的中位数，仅作组间对照。

也可从 `dashboard_data.json` 直接导出。以下命令默认选择可答题的全部设置，
以 300 DPI 输出两张主图和 S1 的 PNG 及对应 SVG。

```bash
.venv/bin/python -m latent_working_memory.v3_3.exploration.tmp.downstream_dynamics.figures
```

可用 `--input-path` 和 `--output-dir` 指定输入文件和输出目录，`--cohort` 选择
`answerable`、`guard` 或 `all`，`--dpi` 调整清晰度，`--no-supplement` 仅导出主图。

## upstream_mechanisms · 上游表示机理与成因分析

在仓库根目录执行以下命令，直接读取本地
`artifacts/v3-3/exploration/exp7_unified_xray_probe/report/summary.json`，
从各设置已有的 `s_dall_full/records.jsonl` 提取 L0 干扰区 Top-10 命中位置与距离分布。
在 `artifacts/v3-3/exploration/tmp/upstream_mechanisms/l0_hist/<run_relpath>/` 下，
`prepare.py` 分别读取已有的 `l0_attn_hist.jsonl`（全量注意力分布）、
`l0_attn_attr.jsonl`（全量与分桶归因）和 `l0_dist_profile.jsonl`（相对距离剖面），
将各设置实际有记录的题群写入
`artifacts/v3-3/exploration/tmp/upstream_mechanisms/dashboard_data.json`。
可用 `--summary-path`、`--output-path`、`--exp7-root` 和 `--l0-hist-root` 指定输入与输出。

`prepare.py` 默认从 `artifacts/v3-3/exploration/exp7p_unified_xray_probe/report/summary.json`
读取 `s_dall_full` 下各题群的四区 `l0_hidden`，可用 `--exp7p-summary-path` 指定其他汇总文件。
「L0 输入残差流（H）」按系统区、证据区、干扰区、问题区（`sys / ev / di / ques`）展示 exp7p 的模长比和
子空间主夹角余弦。缺失的设置或区域留空，不用 exp7 指标补齐。

```bash
.venv/bin/python -m latent_working_memory.v3_3.exploration.tmp.upstream_mechanisms.prepare
```

看板仅读取预计算文件，默认展示可答题。启动命令末尾可追加 `--input-path <文件路径>`。

```bash
src/latent_working_memory/v3_3/exploration/tmp/upstream_mechanisms/scripts/dashboard.sh
```

五个视图依次为「L0 输入残差流（H）」「浅层触发与双路径分叉（K · V · O）」「全层 RoPE 前 Key 分布几何」
「同题反事实闭环（D=all full → D=all text）」和「静态展示图预览（论文 / 报告用图）」。
第 2 个视图的「L0 干扰区归因与命中位置」展示 Top-10 偏置与残差拆解及命中位置分布
（相对位置或距问题末位的距离），还可从以下三个角度查看全部可见干扰 token。

- **全量偏置与残差贡献拆解（注意力加权）** 与 Top-10 并排展示，均可切换柱状拆解或二维象限。
  对每个头，以可见干扰区的平均 logit 为基准，按区内注意力占比 `p` 加权各位置增量。
  头间按干扰注意力质量加权，跨有效题取均值。偏置来自对侧折的公共 Key，残差为总增量减去偏置。
  全量象限图的气泡面积表示干扰区注意力质量 `di_mass`。
- **L0 干扰区全量 token 分桶分布与归因** 共用粗细桶和横轴（可选绝对占比 `p` 或相对均匀倍率 `N_di · p`，
  其中 `N_di` 为可见干扰 token 数），下设同级的两张卡片：**注意力分布**展示 token 数量、
  注意力贡献占比或 token 占比的题均值和 `p10–p90` 区间（悬停可查看中位数、`min–max` 和非零题数）；
  **偏置与残差增量拆解**为单张分组双向堆叠柱状图，各桶内按设置并排分组。每个设置用同一颜色，
  深色实心段表示偏置，浅色带框段表示残差。同号时两段沿同侧堆叠，异号时从 0 向两侧展开，深色圆点标出净增量。
  可切换 `堆叠（偏置+残差）`、`仅偏置` 或 `仅残差`，单独显示的分量均从 0 起算。
  计算时先在题内合并细桶，再用各桶跨题累加的增量分子除以该桶的注意力质量之和。
  将各桶增量乘以该桶的题均注意力质量再求和，即得到全量拆解的题均值。
- **L0 干扰区全量 token 相对距离剖面** 按干扰位置 `j` 到问题末位 `T` 的距离 `T − j` 分桶。
  两张卡片共用距离范围（默认 0–60k，可选 0–30k 或全范围）和桶宽（默认合并为 1k，可切换至 0.5k）。
  仅展示覆盖至少半数有效题的桶，合并时取子桶覆盖题数的最大值。勾选「显示截断线」可查看各设置最远距离的中位数。
  **注意力占比剖面**可切换桶内注意力占比的题均值与相对均匀倍率。
  **打分波形剖面**按桶内 token 均匀取均值或按注意力加权，用原始未中心化 logit 对齐不同长度下的
  RoPE 波形。总打分使用全部有效题，偏置和残差仅在能估计对侧折均值的题上计算。

第 2 至 4 个视图采用 `<区域>_<指标>` 命名，`di` 为干扰区、`ev` 为证据区、`q` 为问题区。
层区间保留两侧 `L`（如 `L0–L6`、`L1–L6`、`L22–L29`）。层窗口仅对窗口内有效层取均值，缺失值留空。
有效秩（`di_k_erank` / `ev_k_erank`）与均值能量比（`di_k_p_global` / `ev_k_p_global`）可切换干扰区和证据区，
Key 均值与 text 的余弦（`di_k_cos`）只在干扰区定义。反事实保留证据区，将干扰区替换为等长纯文本，
图中差值按 `text − full` 计算，无配对的设置仅在表中保留已有数值。

第 5 个视图按当前题群和设置在内存中预览 5 张复合图，可选 180 或 300 DPI。
图组对应[机理分析第三章](../../../../../notes/v3-3/exploration/20261215_exp7_mechanism_analysis.md)的 4 个小节，
依次展示 H 端入口几何、浅层触发机制、全层 Key 分布几何和同题反事实对照。
其中第 2 小节分为 K 端打分与微观来源、V 端静态偏置与 O 端残差注入两张图。
点击「导出 PNG + SVG 到 artifacts」后写入
`artifacts/v3-3/exploration/tmp/upstream_mechanisms/figures/`，同名文件会被覆盖。
也可直接运行以下命令导出可答题的全部设置。

```bash
.venv/bin/python -m latent_working_memory.v3_3.exploration.tmp.upstream_mechanisms.figures \
  --cohort answerable --dpi 300
```

可用 `--input-path` 和 `--output-dir` 指定输入文件和输出目录，
`--cohort` 可选 `answerable`、`guard` 或 `all`。

### 补采 L0 干扰区全量 token 注意力分布、归因与距离剖面（可选）

`collect_l0_hist.py` 在 GPU 服务器上复用各 exp7 设置的 `plan.json`，仅采集 `D=all full`
第 0 层的末位查询与 Key，跳过后续层和 V/O/MLP。每份计划须包含 `folds` 与 `overlap_hashes`。
`folds` 的两折互不重叠且恰好覆盖 `question_ids`。`overlap_hashes` 列出跨折重叠的会话哈希，
没有重叠时填 `[]`。服务器路径与计划不同时，可用 `--model-path`、`--checkpoint`、
`--benchmark-data`、`--alignment` 覆盖。

双折样本外计算按设置汇总整个前缀的干扰区 RoPE 前 Key，拟合时排除跨折重叠会话。
打分仍覆盖窗口内所有可见干扰位置。采集时同步累计每桶的线性系数，合并分片后用对侧折的
Key 均值精确回填偏置，无需重跑编码器。每个设置写出 `l0_attn_hist.jsonl` 和 `l0_attn_attr.jsonl`，
并在同目录写出伴随文件 `l0_dist_profile.jsonl`，按 500 token 的距离桶记录逐题计数、注意力质量和打分之和。
无可见干扰或干扰注意力质量为零时，该题各项分桶统计为空。对侧折无拟合 token 时，保留直方图以及
距离剖面中的计数、注意力质量与总打分，归因指标和距离剖面中的偏置项为空。

下例使用双卡，单卡运行时改用 `CUDA_VISIBLE_DEVICES=0`。运行 SDCC 示例前，将
`sdcc_dynamic_dir` 和 `sdcc_fixed_dir` 分别设为动态和固定比例的 exp7 设置目录，均需包含 `plan.json`。

```bash
export CUDA_VISIBLE_DEVICES=0,1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mod=latent_working_memory.v3_3.exploration.tmp.upstream_mechanisms.collect_l0_hist
exp7=artifacts/v3-3/exploration/exp7_unified_xray_probe/longmemeval

# 1. 原生纯文本基线
.venv/bin/python -u -m "$mod" --run-dir "$exp7/full_context/Qwen3-4B-Instruct-2507/full_context_s"

# 2. LCLM 4× / 8× / 16×
for cr in 4 8 16; do
  ~/envs/lclm/bin/python -u -m "$mod" --run-dir "$exp7/lclm/0.6b-4b-LCLM-${cr}x/cr${cr}_s"
done

# 3. ICAE 4×
~/envs/icae-v2/bin/python -u -m "$mod" --run-dir "$exp7/icae/qwen3-4b-instruct-2507_finetune-e2_mem128-cr4/cr4_s"

# 4. SDCC 共享编码，可在同一个 --run-dir 后继续追加目录
~/envs/sdcc/bin/python -u -m "$mod" --run-dir "$sdcc_dynamic_dir" "$sdcc_fixed_dir"
```

也可重复传入 `--run-dir`。多个目录仅支持 SDCC，比例取自各计划的 `ratio`，可混用动态比例
（`null`）与任意固定比例（`0 < ratio <= 1`），也可只传固定比例。各计划的 benchmark、
checkpoint 名称、来源、模型与权重路径、对齐文件、评测数据、`chunk_size`、`lclm_mode` 和
`enc_window` 须一致。若多个 `plan.json` 中的模型路径不同，可用 `--model-path` 统一指定
本机路径，权重路径可用 `--checkpoint` 覆盖。

采集按题集并集分卡。每道题的历史只分词一次，共用一次编码器前向，再按各目标的比例分别池化、投影和统计。
题集可部分重叠，同一题的题群须一致。每个目录的结果按其 `question_ids` 原顺序单独写出。
启动前检查每个目标的三个输出文件。任一文件已存在时，需在命令末尾加 `--overwrite`，
运行后会重新写入全部三个文件。

将服务器生成的 `artifacts/v3-3/exploration/tmp/upstream_mechanisms/l0_hist/` 同步回本地同一相对路径后，在本地重新运行 `prepare` 即可合入看板：

```bash
.venv/bin/python -m latent_working_memory.v3_3.exploration.tmp.upstream_mechanisms.prepare
```

## 主题转为正式实验

主题转为正式实验时，将目录移至 `exploration/exp<编号>_<主题>/`，同步调整包导入、
启动路径、产物根目录和测试，在正式实验目录补齐说明并登记到探索实验索引。
