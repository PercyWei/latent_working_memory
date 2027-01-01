# 20261228_生成式软槽中的证据寻址与重放

创建时间：20261228 00:40:48 Asia/Shanghai

最后修订时间：20270101 18:59:38 Asia/Shanghai

## 研究对象

检验已有生成式上下文压缩器的输出能否同时用于检索和生成。读写模型与压缩率固定。主方法只对问题做额外编码，无需训练检索器。对同一段历史，主实验中的选块方法共享同一份软槽和同一个解码器。

- [主实验方案](20261228_slot_retrieval_plan.md) 定义探索池、独立样本、主要假设与统计检验。
- [扩展方案](20261228_transfer_plan.md) 定义 MuSiQue、无标签校准、等证据背景干预和首 token 计时。
- [位置干预与候选校正](20261228_position_plan.md) 记录 LoCoMo 观察后确定的交换实验和校正方法。
- [对齐写入与交叉读出](20261228_aligned_write_plan.md) 控制 SDCC 的池化边界、EOS 与总槽数，分别改变检索和读出的槽。
- [等长读出](20261228_read_unit_plan.md) 比较静态与上下文问题、单槽与整块选择，以及相同槽集合的顺序敏感性。
- 产物根目录为 `artifacts/v3-3/exploration/exp10_slot_retrieval/`。本次探索中的 ModelScope 仓库仅用作已有资源的只读来源。新增数据、权重与结果仅在本地和 zcy-memory4 保存。

## 检索与重放

候选块约为原始输入的 256 个 token。原生 SDCC 使用固定倍率、整篇双向编码和左补齐。独立写块的 SDCC 在每块末尾追加 EOS，标准整块在 8× 下有 33 个槽。原生 LCLM 以 1,024 个 token 为窗进行因果编码，每窗对应四个候选块。LatentPress 4× 保留 512-token 编码窗。

问题进入写端时仅含自然语言问题。解码时另用完整的基准模板。给定问题向量序列 $q$ 与块 $b$ 的槽 $x_i$，按以下得分从高到低选块。重放时恢复原始顺序，不增加块间分隔符。

$$
s(b,q) = |q|^{-1} \sum_j \max_{i\in b} \cos(x_i,q_j).
$$

| 条件 | 含义 |
|---|---|
| `fine` | 问题沿用生成式写端和投影，跳过末端池化。主方法使用逐 token 的 MaxSim |
| `pooled` / `mean` | 问题保留与文档相同的压缩率，依次使用 MaxSim 或问题与候选块均值的余弦 |
| `fine_mean` | 对逐 token 问题向量和候选块各取均值再计算余弦，与 `fine` 使用相同输入 |
| `center` / `white` | 在归一化后减去本文档的平均槽，后者再按正则化协方差白化。两者均重新归一化 |
| `fine_null` / `white_null` | 扩展实验在原始或白化 MaxSim 中，减去每块对 64 个固定参考问题的平均分 |
| `*_tail` | 对每个问题向量的全槽相似度做标准化，每块取最大值，再把超过 2 个标准差的正差求和 |
| `bm25` / `dense` | 访问原文块的 BM25 和 Qwen3-Embedding-0.6B 排序。解码器也只读对应软槽 |
| `full` / `random` | 读取全部槽或等块数随机抽样 |
| `mismatch` | 同一对话内循环错配问题的选块结果，保持每组块出现的频数 |
| `oracle` / `omit` | 标注中心块优先并以随机块补足，或排除所有与标注相交的块再按主排序补足。只用于诊断 |

`fine` 对软槽做线性扫描。没有额外文档索引仍需保存高维 BF16 槽。读入解码器的槽比例、总存储量、首 token 延迟是三个不同量。原生写端的跨块上下文使排除直接命中块后仍可能保留相关信息。

## 执行

在服务器项目仓库根目录运行。GPU 使用复现方法自己的环境，遵循 [环境准备说明](../../../../../reproductions/README.md)。以下命令与产物中的 `plan/main.json` 对应。写入途中退出时，只在相同提交、配置和环境下复用同一运行名，已完成的历史会跳过。

```bash
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=6
export PYTHONPATH="$PWD:$PWD/src" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mod=latent_working_memory.v3_3.exploration.exp10_slot_retrieval
sdcc="$HOME/envs/sdcc/bin/python"
lclm="$HOME/envs/lclm/bin/python"
lp="$HOME/autodl-tmp/envs/latentpress/bin/python"
locomo=(--split locomo --decode full random mismatch mean pooled fine bm25 dense oracle omit)
heldout=(--split heldout --decode full random pooled fine bm25 dense oracle omit)
guards=(--split guards --decode full random pooled fine bm25 dense)

"$sdcc" -u -m "$mod.run" --run locomo-sdcc8-native --method sdcc --native "${locomo[@]}"
"$lclm" -u -m "$mod.run" --run locomo-lclm8-native --method lclm --native "${locomo[@]}"
"$lclm" -u -m "$mod.run" --run lme-lclm8-native --method lclm --native "${heldout[@]}"
"$sdcc" -u -m "$mod.run" --run lme-sdcc8-block --method sdcc "${heldout[@]}"
"$lclm" -u -m "$mod.run" --run guard-lclm8-native --method lclm --native "${guards[@]}"
"$sdcc" -u -m "$mod.run" --run guard-sdcc8-block --method sdcc "${guards[@]}"
"$sdcc" -u -m "$mod.run" --run locomo-sdcc8-block --method sdcc "${locomo[@]}"
"$lp" -u -m "$mod.run" --run locomo-lp4-native --method latentpress --factor 4 --native "${locomo[@]}"
```

LoCoMo 使用官方 F1 和 50 个生成 token。LongMemEval S 用共同池外 350 题的标注发言中心召回率 R@4，另外 30 道拒答题只做风险诊断。问答预算为 128 个 token。词级 F1 沿用项目诊断的词干匹配，模板拒答仅识别规范化后的 `No information available`。两者均不能替代 LongMemEval 官方裁判。

### 扩展实验

QASPER 使用 `data/benchmarks/qasper/qasper-test-v0.3.json`。按[论文问答的复验计划](20261228_qasper_plan.md)生成 GG、GL、LG、LL 和固定原文 BM25 选块的 BG、BL 六组回答，结果在 `eval/qasper-sdcc8/` 和 `eval/qasper-lclm8/`。首字母表示选块，次字母表示实际读入的槽，G 为整篇，L 为局部。问答使用官方多参考答案评分，中心召回是诊断项。`qasper compare` 按论文配对，写入 `report/qasper_paired.json`。其中 `short` 和 `long` 按正文是否超过 4,096 个 token 分组。与 LoCoMo 交叉读出共用的 `recall_by_half` 按证据中心块位于文档前半或后半分别统计。

MuSiQue 入口使用 `data/benchmarks/musique/musique_ans_v1.0_dev.jsonl` 与 `data/raw/squad/train-v1.1.json`。无标签校准的线性映射在内存中求解，仅保留配置与检索结果。位置干预和预算实验也从 SQuAD 1.1 train 使用固定参考问题。位置交换结果保存在 `position/<主实验名>/`。重放预算实验读取同名主实验，记录在 `budget/<主实验名>/`。计时使用两次试跑的逐题记录进行选块核对，取共同池的第 25 题预热，前 24 题计时。每次都按单题同步，排除共同的问题模板准备和首 token 后续写。

```bash
"$sdcc" -u -m "$mod.qasper" sdcc
"$lclm" -u -m "$mod.qasper" lclm
"$sdcc" -u -m "$mod.musique" sdcc
"$lclm" -u -m "$mod.musique" lclm
"$sdcc" -u -m "$mod.position" locomo-sdcc8-native
"$lclm" -u -m "$mod.position" locomo-lclm8-native
"$sdcc" -u -m "$mod.target_position" sdcc
"$lclm" -u -m "$mod.target_position" lclm
"$sdcc" -u -m "$mod.aligned" sdcc
"$lclm" -u -m "$mod.aligned" lclm
"$lclm" -u -m "$mod.read_unit" locomo-lclm8-native
"$sdcc" -u -m "$mod.read_unit" locomo-sdcc8-native
"$lclm" -u -m "$mod.text_control"
"$sdcc" -u -m "$mod.budget" locomo-sdcc8-native
"$lclm" -u -m "$mod.budget" locomo-lclm8-native
"$lclm" -u -m "$mod.budget" lme-lclm8-native
"$sdcc" -u -m "$mod.budget" lme-sdcc8-block

"$sdcc" -u -m "$mod.run" --run pilot-sdcc8 --method sdcc --split common --limit 24
"$lclm" -u -m "$mod.run" --run pilot-lclm8 --method lclm --split common --limit 24 --native \
    --primary pooled --decode full random pooled fine bm25 dense oracle omit
"$sdcc" -u -m "$mod.timing" sdcc
"$lclm" -u -m "$mod.timing" lclm
```

`position/target-sdcc/` 和 `position/target-lclm/` 对共同池内其余 96 题构造受控的早、晚证据位置，只测检索。窗口来自实际历史，在内存中重排。记录窗口源 token 的起点，晚位置输入交换编号为 1 和 14 的两窗。`target_position compare` 核对配对的窗口起点和证据块位置，对两种写端的移动效应及其差值一起校正。另从两次排名中提取标注窗和交换背景窗在同一绝对块号上的命中数，保存事后对照到 `report/position_background.json`，随后运行 `write_figure` 生成 `report/position_effects.png`。LoCoMo 的 `position` 对照使用原始整篇对话，首选的事后配对检查由 `position compare` 写入 `report/position_top.json`。

`aligned/locomo-sdcc8-native/` 保留各个窗口的原始与白化排名、四种交叉读出及局部槽读满的回答。G 是整篇上下文，L 是每个原生块独立编码，顺序是检索、取值。`w1` 对应 L，其他 `w` 后数字为同窗可见候选块数。独立窗口内没有额外 EOS。

`aligned/locomo-lclm8-native/` 在相同的候选边界进行因果编码。G 是整篇因果写入，N 对应原生 1,024 个 token 的 `w4`，L 是 256 个 token 的 `w1`。三个窗口两两交叉，加上各自自选自读，共九种读出。G 和 L 均改变了发布时的原生窗口设置。

`read_unit/<运行名>/` 中 `blocks` 记录 128 个实际槽编号，顺序即解码器的读入顺序。目录沿用主实验名，SDCC 的写入取对齐实验的局部编码 `w1`，LCLM 沿用原生写入。末尾不足 32 槽的候选全部排除，但所有题仍参与计分。`read_unit compare` 核对同一组选中槽的两种重排，输出预定比较 `report/read_unit.json`。位移幅度、逆序对比例、跨写端的扰动代价差与完整覆盖标注的题目子集属于事后诊断，写入 `report/read_order.json`。

LoCoMo 的原文对照使用 Qwen3-4B-Instruct-2507 原始权重，读取 `locomo-lclm8-native` 的选块。原文输入同样按原始 token 顺序拼接，不插入分隔符。`bm25_1x128` 与 `bm25_4x32` 对齐 4 块软槽的读入长度，`bm25_4x128` 对齐 16 块。三个 `4x256` 条件直接重放同一排序选中的原文，比较读取方式时同时存在模型差异。记录中的 `blocks` 是每 32 个原文 token 为单位的编号，`slots` 表示实际文本 token 数。

### Route B 第二批实验

以下入口沿用上文的 `$mod` 和各方法的单卡复现环境。GPU 运行用 `--limit` 缩小输入，`--sparse-batch-size` 默认 SDCC、ICAE 为 32，其余为 64。断点按相同运行计划复用，缩小样本的计划与全量计划应分开存放。汇总与配对命令使用项目主环境。

| 模块 | 用法与协议 |
|---|---|
| `aligned` | `sdcc` 或 `lclm` 加 `--factor 4\|8\|16`。每个 256-token 完整块分别含 64、32、16 槽。默认 8× 核对同名主实验，其他倍率按实际边界重算证据中心。 |
| `mech_repair` | 两个方法分别运行 `--split locomo` 或 `--split lme32k`，再对同一 split 运行 `compare`。后者复用 `controlled_length/manifest.json` 的 32K 嵌套窗口，同时固定 L 选块和证据窗两组编号。参考均值和中心化 RMS 在 LoCoMo 留一对话估计，在 32K 用对侧奇偶折估计。岭回归在两套数据上都用对侧折。默认探测前 100 题，可加 `--skip-probe`。 |
| `cross_family` | `pisco`、`cocom` 或 `icae` 默认运行 LoCoMo，可用 `--run` 命名。PISCO、COCOM 的 `--window-cross` 交换 128 和 4,096 token 写窗，去掉 PISCO 整除窗的额外尾槽和 COCOM 的分隔位置。PISCO、ICAE 可用 `--split lme --n-questions 150`。ICAE 读出时关闭 LoRA。换用 Mistral 时同时指定 `--base ~/models/Mistral-7B-Instruct-v0.2` 和 `--checkpoint ~/models/reproductions/icae/mistral_7b_ft_icae.safetensors`。完整读入含生成预算超过 32,000 时仅跳过 `full`。对比用 `compare --runs <运行名> ...`。 |
| `longbench_cross` | `sdcc` 和 `lclm` 读取 `data/benchmarks/longbench_qa/`，默认 `--subsets hotpotqa musique narrativeqa --k 4`，也可选 `--k 8`。整篇超过写端上限时跳过依赖 G 的条件。`full` 固定读满 L，`compare` 按各对比实际可用的题目配对。 |
| `write_predictor` | `sdcc`、`lclm`、`pisco` 或 `cocom` 配合 `--factor`，写入批量受 `--sparse-batch-size` 限制。用 SQuAD 训练段落构成八篇 16,384-token 文档。按跨篇平均块漂移选窗，`summarize` 再匹配 LoCoMo 四块预算的召回降幅。最大合成窗与整篇 G 的 F1 差异关联单独报告。 |

长记忆判分用 `official_judge judge-file` 处理各运行的 `details.jsonl`。对 `mech_repair compare --split lme32k`，`--judge-labels` 目录下放 `sdcc.json`、`lclm.json`。对 `cross_family compare`，同一选项按 `<运行名>.json` 读取。未指定时报告诊断用 token F1。

自适应预算需要每题每块的 MaxSim 分数。已有排名和回答用以下命令补算分数，逐题核对前 8 和前 16 名，保留原解码结果。分数存入各运行的 `budget/<运行名>/maxsim/`。

```bash
"$sdcc" -u -m "$mod.budget" locomo-sdcc8-native --scores-only
"$sdcc" -u -m "$mod.budget" lme-sdcc8-block --scores-only
"$lclm" -u -m "$mod.budget" locomo-lclm8-native --scores-only
"$lclm" -u -m "$mod.budget" lme-lclm8-native --scores-only
uv run -m "$mod.adaptive_budget" --calibrate-on locomo
```

`adaptive_budget` 只用 CPU。四个阈值按 LoCoMo 目标扩容率校准，默认 50%，熵温度为 0.05。LongMemEval-S 按从 4 块增加到 16 块的实际槽增量分层，层内随机分配相同扩容题数。官方判分需要 `report/official_judge_existing.json` 与 `official_judge/cache.jsonl` 同时存在，汇总率与逐题判分严格核对。缺少其中任一文件时使用 `budget/review/labels.json`。显式指定 `--judge-labels` 报告时必须有官方缓存。

### 本地查看

`eval/<运行名>/plan.json` 记录参数、软件环境、提交和题目顺序，`details.jsonl` 与 `summary.json` 只在整组完成后发布。`analyze` 核对八组主实验、复算 LoCoMo F1 和配对比较。`diagnostics` 输出边界、词项重叠和逐题行为统计。诊断中的同查询分辨率 MaxSim 对均值比较按 6 个运行 × 2 项一起做 Holm 校正。MuSiQue 保留每题全部段落的排序。主支撑检索比较与控制问题词频、长度的 `lexical` 配对比较分别做六项校正。每一步均在项目根目录运行。

```bash
mod=latent_working_memory.v3_3.exploration.exp10_slot_retrieval
uv run -m "$mod.analyze"
uv run -m "$mod.diagnostics"
uv run -m "$mod.figure"
uv run -m "$mod.read_unit" compare
uv run -m "$mod.musique" compare
uv run -m "$mod.qasper" compare
uv run -m "$mod.coverage_shift"
uv run -m "$mod.lexical"
uv run -m "$mod.position" compare
uv run -m "$mod.target_position" compare
uv run -m "$mod.write_figure"
uv run -m "$mod.budget_analysis"
uv run streamlit run src/latent_working_memory/v3_3/exploration/exp10_slot_retrieval/dashboard.py
```

仅有主实验时可运行 `analyze`、`diagnostics` 和 `figure`。对齐写入完成后重跑 `diagnostics`，核对全部选块和 F1，写入 `report/aligned_readout.json` 和 `report/aligned_lclm.json`。`diagnostics` 还会在原文与计时对照完成后生成 `report/text_same_blocks.json` 和 `report/read_cost.json`，分别核对原文区间及单题的延迟、缓存开销。两套写端和 `qasper compare` 均完成后，`write_figure` 会同时生成 SDCC 的窗口曲线与两任务的配对效应图 `report/replication.png`。`coverage_shift` 用相同的四种交叉读出，在两项任务上分别按证据中心命中的增减和是否输出固定模板分组，同时检查答案长度、完全匹配与完整参考串。三组题重加权和回答行为的事后统计保存在 `report/coverage_shift.json`。等长重放和两种 MuSiQue 写入均分别完成后，运行各自的 `compare`。`lexical` 另报按共享支撑段落聚类、在互不复用段落的题集上重算的敏感性检查，并写入该子集的 `report/calibration_distinct.json`。`position compare` 需要两种位置交换、两组长历史预算和两组 MuSiQue 的完整结果。

看板读取本地汇总与逐题结果。生成跨任务图后可在“跨实验比较”里切换证据命中数变化的分组。位置图生成后还可查两种写端对同一证据的早晚排名。已完成的 MuSiQue 运行按跳数拆分，LoCoMo 与 LongMemEval 的各运行在相应扩展完成后显示重放预算比较。主实验的 `fine` 和扩展的 `fine4` 分属不同批次，保留各自的原始输出。逐题区可展开已完成的预算、对齐写入、等长重排及原文回答。预算表中的长历史语义复核来自本地 `budget_analysis`，空回答记为错误。

### LongMemEval 语义复核

在八组主实验中，两个 LongMemEval 可答运行和两个拒答运行都完成后执行。历史目录应含 SDCC、LCLM、LatentPress 各三种倍率在 LongMemEval S 上的逐题判分。下列三条命令分属准备、服务器推理与本地汇总三个环节。

```bash
uv run -m "$mod.review" prepare ../latent_working_memory/artifacts/reproductions
"$lclm" -u -m "$mod.review" judge
uv run -m "$mod.review" summarize
```

准备步骤生成 `review/`。只将 `inputs.jsonl` 传给服务器上的本地判分程序，取回 `local.jsonl` 和 `judge_plan.json`。会话复核只看 `cards.jsonl`，逐卡将 `{"card": 0, "labels": "01"}` 形式的独立判定按原顺序写到 `labels.jsonl`，每个候选对应一位，1 表示满足评判规则。汇总时才连接 `mapping.jsonl` 和 `links.jsonl`。对相同问题与相同回答复用判分。模型和条件隐藏不等于独立双盲，详见[复核规则与限制](20261228_transfer_plan.md)。

主实验的本地判分与两套长历史预算实验均完成后，在服务器执行 `"$lclm" -u -m "$mod.review" judge-budget`，对新出现的题型、题目、参考答案和回答组合补判，汇总写入 `budget/review/`。在本地取回 `budget/` 后运行 `budget_analysis`，逐题核对全部重放、LoCoMo F1 和预定的 16 项配对比较，空回答在本地复核中一律按错计。原始判定单独保留。另将两种问题表示的一致性用于分配 4 或 16 块，结果在 `report/budget_paired.json` 的 `agreement`，按相同总槽数和扩充题数做比较。其中 `near16` 从前 4 块向相邻位置扩张，`oracle16` 优先纳入所有与标注相交的块。

汇总中的 `calibration` 分列历史空回答、非空回答及排除拒答模板的一致性。`blind_groups` 按题型和四档证据覆盖分层，另列剔除与任何其他可答题共用标注会话 ID 的结果。`disagreement_range` 将两个裁判有分歧的回答分别按最不利和最有利于稀疏读取的方向处理。同一题两种读出逐字相同，则差值恒为零。这个范围只涉及观察到的分歧，未包含共同误判及统计误差。
