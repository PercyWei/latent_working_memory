# 20260914_配置组织规则

创建时间：20260914 11:48:20 UTC+08:00
最后修订时间：20261225 16:10:46 Asia/Shanghai

本规则用于本项目创建和整理配置。配置区分基础数据准备、具体实验与实验组；正式实验按下述目录组织。

FineWeb FactQA 每种设置维护一份主配置，例如 [fineweb-factqa-k512-seg1to3x_train1000.json](data_preparation/fineweb-factqa/fineweb-factqa-k512-seg1to3x_train1000.json)。配置集中保存来源目录、读取批量、两个随机种子、`split_counts`、`window`、`batch_split_counts`、`qa`、`annotation` 和 `prompts_dir`；相对路径以项目根目录为基准。示例精确构造 train/dev/test 各 1000/100/100 条，按各划分剩余缺额分配新来源，候选不足继续扩池，不设置总扫描上限或固定旧池排除。

运行标识、输出位置和本次排除依据通过 `--run-id`、`--output-root`、`--artifacts-root`、`--previous-datasets` 指定，便于复用配置。campaign 自动派生运行及批次配置快照、来源分配和请求缓存；这些属于运行产物，不在 `configs/` 手工维护。FactQA 与 multisegment 使用共同的 `used-sources.jsonl` 来源账本，`preparation.json.used_sources_file` 引用该文件；两者可互相排除实际用过的来源，不递归继承历史排除。详细参数与执行命令见[数据构造流程](../src/latent_working_memory/data_preparation/fineweb_factqa/README.md)。

## 目录与职责

```text
configs/
  data_preparation/                 # 构造基础数据
    fineweb-factqa/                # FactQA 构造配置，每种设置一份
    fineweb-multisegment/          # K64、K512 多段文本构造配置
    prompts/                      # 数据构造提示词
  v1/
    pretrain/
      <具体实验名>/
        model.json                 # 基座、记忆模块与训练参数
        selection.json             # 本实验的数据选取规则
        experiment.json            # 单项实验的执行入口配置
    dynamic/
      <具体实验名>/
        ...                        # 按实际职责保存需要的文件
    capacity/
      <具体实验名>/
        ...
  archive/                         # 旧试跑、冒烟验证及已退役配置
```

- `data_preparation/` 只保存原始来源、文本构造、去重、基础划分及参考 tokenizer 等基础数据准备参数。当前基础数据包括 FineWeb-4096、FineWeb-128、FineWeb 多段文本、FineWeb FactQA、SQuAD 和 PersonaMem-v2 FactQA。
- 每个具体实验占一个目录，目录名能区分模型、任务或实验条件。名称遵守 [命名规范](../docs/naming.md)，日期只在需要区分实际实验时添加。
- `model.json` 保存本实验使用的模型、训练目标、优化器与课程参数；不加入其他阶段不使用的字段。
- `selection.json` 保存已有数据路径、epoch 来源／任务／长度分布、固定评估选样规则和选择 seed。它属于训练／评估协议，不放入 `data_preparation/`；只描述本实验的选择，不枚举整个实验组的训练条件。
- `experiment.json` 引用本实验需要的配置，并明确训练预算（预训练为 epoch 数）、保存安排、设备、最终评估和运行记录参数。动态阶段从预训练 checkpoint 取得的模型结构无需在本地再复制一份；文件按实际职责设置，不为凑齐固定文件数创建空配置。

## 复现方法训练配置

[reproductions/train/](reproductions/train/README.md) 按方法和阶段列出 8 种复现方法的 22 份自训与续训配置，包含训练状态、上游依赖、产物与备份路径。用[统一启动器](../reproductions/run_train_config.py) 执行单个阶段，命令示例见[启动说明](reproductions/train/README.md#启动一个阶段)。

## 实验与实验组

### v4.1 在线 TTT 配置

[v4-1/default.json](v4-1/default.json) 以 `seed`、`model`、`teacher`、`training` 统一描述当前实验，默认逐层 256 slots、pending/recent 1024/256、inner 3 步、每卡 microbatch 2、梯度累积 8 次，单卡全局 batch 16。Teacher 缓存独立准备，训练与评估命令见 [v4.1 运行指南](../src/latent_working_memory/v4_1/scripts/README.md)。训练恢复仅用 `--checkpoint` 定位原计划，其他已知 CLI 实验设置忽略并集中提示。

独立评估须通过 `--eval-run` 提供运行根目录（`train/`、`plan/` 与 `eval/` 所在层），使用 `--eval-task test|locomo|ruler` 与 `--eval-data`。新建或覆盖时，`--checkpoint` 可选且只填 `global_step_<N>` 名称，支持多个，从 `<eval-run>/train/checkpoints/<名称>/state.pt` 读取；省略时选择当时全部。计划以必需的 `checkpoints` 字段保存累计 checkpoint 绝对路径列表，按 step 排序去重，并固定数据、预算与长度。

续跑通过 `--evaluate-only --resume` 及显式的原 `--eval-run`、`--eval-id`、`--eval-task` 定位计划；省略 checkpoint 名称列表时调度累计范围全部，传入时仅调度指定项，并把新项并入累计计划，不缩减旧列表。仅有新增才原子更新计划，无新增不重写；状态 `selected_checkpoints` 记录本次范围。数据、预算与长度始终沿用计划，对应 CLI 实验选项忽略并集中提示；GPU 数量与评估批量可调整，结果曾重定向时仍须传原 `--output-root`。调整长度另开 eval-id，或使用 `--overwrite` 重建当前任务。

Inner 稳定性对照沿用主配置，其余模型、数据、teacher 与优化器设置保持一致；两份配置均训练 1 epoch，每 25 个 optimizer steps 保存并验证，最多保留 5 个 checkpoint，epoch 末和最终步沿用现有保存／验证规则。

| 配置 | 独立调整 |
|---|---|
| [inner-s1.json](v4-1/inner-s1.json) | `model.inner_steps=1`，`inner_lr_init=1.0` |
| [inner-lr0p1.json](v4-1/inner-lr0p1.json) | `model.inner_lr_init=0.1`，`inner_steps=3` |

[inner-lr0p1_outer-distill.json](v4-1/inner-lr0p1_outer-distill.json) 与 inner-lr0p1 构成写入监督对照，仅设置 `training.outer_write_obj=distill`。保留答案 CE，使用完整历史 teacher 的下一 token 分布监督每次写入，outer AM 作为诊断。

### v2 固定容量重构配置

`v2/pretrain/qwen3-4b_pooling_*` 提供 AE／AE＋LM × warm-up／直接多次压缩四个主实验，以及 `ae-static`、`ae-lm-static` 两个全程单次压缩 baseline。每个目录包含 `model.json`（codec）、`selection.json`（已构造数据目录）和 `experiment.json`（配置引用与执行参数）。入口为 `latent_working_memory.v2.pretrain.train --experiment <配置> --output-dir <产物目录>`，支持单设备与 verl replicated/DDP。

`training.lm_ratio` 为轨迹级 LM 任务概率，范围 `[0,1]`，默认 0；`objective: "ae"` 要求其为 0，六份配置中 `objective: "ae_lm"` 显式设为 0.5。同一轨迹每次参与训练仅选 AE 或 LM，并用于所有压缩步骤；各 epoch 可以重新分配，数据及切点不变。训练按选中任务的样本损失平均，不再接受 `lm_weight`。评估始终计算两个任务。任务分配由 seed 和全局 step 重现，配置变化需新建 run，不用旧双损失 checkpoint 直接续训。

评估策略二选一：`eval_every` 为正整数时按全局间隔及 epoch 结束评估；使用 `evals_per_epoch=4` 时将 `eval_every` 设为 `null`，按每个 epoch 的 25%／50%／75%／100% 位置向上取整并去重。实际全局评估点写入 `epoch-plan.json`。当前 warm-up 两组保留原间隔，其余四组采用每 epoch 4 次；`save_every` 独立控制 checkpoint 保存，最终 test 仍只执行一次。

`CodecConfig.padding_free` 默认关闭。启用后，Encoder 和 Decoder 通过 Transformers 的 `AttentionInterface` 调用 FlashAttention 2 的 `flash_attn_varlen_func`，按有效位置总数计算预算。配置中保留 `attention_implementation: "sdpa"`，用于对齐模块和带 KV cache 的生成。详见 [v2 开发记录](../src/latent_working_memory/v2/README.md)。

先通过 `data_preparation.fineweb_multisegment` 和 `data_preparation/fineweb-multisegment/fineweb-multisegment-k512-seg1to3x_train32k.json` 构造自包含多段文本。默认 K=512、每段名义长度 1–3 倍 K、3–5 段，`content_reserve_ratio=1.5` 分别作用于每段和续文。每段保存 `ceil(4 × 名义长度 × 1.5)` 个字符，正文为 9216–46080 字符；续文独立保存 3072 字符至 `continuation`。整体长度按各窗口分别取整后求和，`estimated_tokens` 记录含余量正文的字符数÷4。按 `source_batch_size` 无放回分批读取、累计过滤去重，直到填满 32000/128/128 条配额，每篇选中文档只生成一条轨迹。与 FactQA 共用分段采样及字段结构；根层 JSONL 保存正文、来源、字符区间及续文候选，训练不再依赖原始 Parquet。

同目录另提供 `fineweb-multisegment-k64-seg1to3x_train32k.json`：每段 64–192 tokens，正文自然范围 192–960 tokens，续文仍为 512 tokens。两份配置共用构造入口，通过 `--config` 选择；构建基准 K 与下游模型的记忆容量分别配置。

多段文本的采样配置不包含 `previous_datasets`；每次运行通过 `--previous-datasets DIR [DIR ...]` 显式列出全部历史排除依据，读取各目录实际使用来源的账本，不递归继承；已发布数据的 `preparation.json.used_sources` 仍可作为排除依据。`--run-id` 默认使用执行时的上海日期，也可设为 `01-20261008`；它只控制产物后缀，不改变 seed 或样本。`preparation.json` 顶层记录本次标识、排除列表、真实创建时间及 `used_sources_file`，`config` 只保存采样参数，同名目录拒绝覆盖。

训练时按当前 tokenizer 分词，v2 保留完整多段计划并从最后切点派生单次 warm-up，v3 按所选全文／首段视图右裁剪并从实际终点取紧邻续文。构建参数、数据格式和命名见 [多段文本构造](../src/latent_working_memory/data_preparation/fineweb_multisegment/README.md)。

六份 `selection.json` 只包含 `dataset_dir`。训练启动时读取各划分 JSONL，按固定字符区间切段，逐段及对续文候选分别分词，再按真实长度筛选一次，各 epoch 完整复用；AE／AE＋LM 的过滤一致，记录候选数、保留数和原因。预算由 `warmup_epochs`、`multiround_epochs`、`independent_prefix_epochs` 与各阶段筛选后的样本数计算，尾批保留；`global_batch_size` 不随 world size 改变。 六组的 `micro_batch_size=8`，六组全局 batch 均为 32；双卡满批累积 2 次，A／B 全程不切换 batch。该字段表示每卡最大并行样本数；按预计读取长度排序后，在相同容量下合批，允许 AE／LM 和压缩次数不同。encoder／decoder 预算 A／B=32768／36928、C／D=16384／36928、E／F=32768／36928 约束每次压缩中实际活跃样本的位置数；padding-free 按有效位置之和计算，矩形路径按补齐后位置数计算；已结束轨迹退出后续计算。超预算时拆批，不强制凑满样本上限。词表损失分块大小由模型配置的 `lm_head_chunk_size` 控制，默认 256。静态 baseline 设置 `independent_prefix_epochs=3`、`warmup_epochs=0`、`multiround_epochs=0`，使用 multi 训练轨迹，在相同切点从空记忆独立压缩累计前缀并平均损失；dev/test 分别以 `single_compression/*` 与 `multi_compression/*` 记录两条路径的指标；六组均训练 3 epochs，使用相同的多次压缩 dev/test 与评估指标。`compression` 可选 `mean`、`weighted`、`spectral`。六份默认配置均使用完整 causal Encoder（`encoder_layers: null`）与基础 pooling。正式入口默认 SwanLab online，project 为 `latent-working-memory-v2`，要求显式指定同组 runs 共用的 `--swanlab-group`；具体参数进入 config，运行名称取输出目录名。已完成真实模型资源短测，完整训练仍保持停止；运行、恢复与产物说明见 [v2 开发记录](../src/latent_working_memory/v2/README.md)。

### v2 初始静态训练配置

`v2/pretrain/gmsa-qwen3-4b/model.json` 保存跨 AE／QA 阶段的 GMSA 模型结构；
`v2/pretrain/gmsa-qwen3-4b/experiment.json` 和 `v2/finetune/gmsa-qwen3-4b/experiment.json`
分别保存阶段、token 预算和 HF Trainer 参数。当前静态入口通过 `--model-config`、`--training-config`
显式传入两份配置，数据直接通过 `--train-file`／`--eval-file` 引用共享 JSONL，不创建空的 selection 配置。
这些是 4K 输入的开发起点，尚未完成真实模型显存和论文效果验证；不是已执行实验记录。
具体命令及跨阶段初始化、同 run 恢复规则见 [v2 开发记录](../src/latent_working_memory/v2/README.md)。

### 通用关联规则

每个实验能单独选择和执行。实验组是若干实验及运行结果的关联，不在配置目录中增加组目录，不把多个实验的关键参数只保存在组配置中。

运行时选择多个具体实验配置，指定共同的 SwanLab `group` 即可组成实验组。组名属于本次运行记录，不固定成为实验定义的一部分；运行关联与指标记录遵守 [SwanLab 使用规范](../docs/swanlab.md)。

同一配置可参与不同实验组；同一配置重复执行会产生不同的运行实例。启动命令、实际 group、配置快照和结果清单保存在 `artifacts/`，不作为新的源配置放回 `configs/`。产物组织遵守 [实验产物组织](../docs/artifacts.md)；当前 v1 入口的具体布局见下文。

当前包含数据类型对比的 semantic/random/mixed、目标对比的 AE-only/joint/AE-warmup、动态 BPTT 对比的 full/tokens1024/updates4，以及 Qwen mixed-2048 的每轮 32k／64k 两种预算。比较关系不作为配置目录层级。

## 独立性、数据与参数

- 同阶段对照实验从约定初始化各自训练。AE warm-up 自己完成 AE 阶段并切换联合目标，不继承 AE-only 的 checkpoint 或 optimizer；相同初始化 seed 不等于共享一次训练过程。
- 跨阶段初始化是显式依赖：dynamic 可以使用 mixed 预训练 checkpoint。记录具体 checkpoint；同一实验的 `resume` 与新实验的阶段初始化分别处理。
- 共享数据直接引用 `data/<数据集名>/`。已有原文时直接保存来源位置和字符索引，跨实验复用原始数据；各实验、更换 tokenizer 或 epoch 不另存正文或 token 数据副本。重构候选索引采用字符范围，真实长度在训练启动时筛选。
- 更换模型或 tokenizer 时，为新实验确定适用的选择规则和配额，验证长度／窗口约束与选样可行性。不要直接把 Llama 的样本配额作为 Qwen 的要求；需要严格配对比较时显式定义共同面板。
- 每个参数只保留一个权威来源，避免在模型、选择、执行配置及命令行中重复维护。同类配置采用一种规范格式，不添加未经需要的继承、合并、别名、fallback 或版本兼容层。
- 创建后核对配置引用、入口可用性与实际选样；涉及训练行为的修改验证相应行为。配置快照记录实际运行值，原始结果及历史执行配置不按新协议改写。

## 历史配置

旧 pilot、冒烟验证、学习率探索和已被正式实验替代的配置统一放入 [archive/](archive/README.md)，保留原参数和用途说明，修复现行文档及测试引用。新实验不默认引用归档配置；归档不表示历史产物也需要迁移。

## 当前配置与运行入口

`data_preparation/` 保留 FineWeb-4096、FineWeb-128、FineWeb 多段文本、FineWeb FactQA、SQuAD 和 PersonaMem FactQA 的准备配置。FineWeb-128 的 `data` 字段独立定义构造所用参考 tokenizer 与来源协议，不再借用训练配置。

| 阶段 | 具体实验目录 |
|---|---|
| pretrain | `llama-semantic-2048`、`llama-random-2048`、`llama-mixed-2048` |
| pretrain | `llama-ae-only_mixed-128`、`llama-joint_mixed-128`、`llama-ae-warmup_mixed-128` |
| pretrain | `qwen2.5-3b-instruct_mixed-2048`、`qwen2.5-3b-instruct_mixed-2048_epoch64k` |
| dynamic | `bptt-full_squad`、`bptt-tokens1024_squad`、`bptt-updates4_squad` |

每个目录包含 `model.json`、`selection.json`、`experiment.json`。动态实验的 `model.json` 保存动态训练与评估课程，语言模型结构由 `experiment.json` 指定的预训练 checkpoint 提供。外部预训练配置不含动态／容量阶段及基础数据构造字段；内部 checkpoint 配置契约保持原结构。

所有命令从项目根目录运行。`experiment.json` 中 `model`、`selection` 引用相对于该文件；共享数据路径及初始化 checkpoint 路径相对于项目根目录。入口先检查全部配置，再将三份配置快照、运行分组、命令、状态及报告路径写入 `artifacts/v1/<系列>/plan/`。

```bash
.venv/bin/python -m latent_working_memory.v1.pretrain.experiment \
  --experiments configs/v1/pretrain/<具体实验名>/experiment.json \
  --output-dir artifacts/v1/<新系列> \
  --swanlab-group <本次分组> --swanlab-mode online
```

`--experiments` 可接多个配置，按传入顺序独立训练并测试；多实验必须显式给出 `--swanlab-group`。单实验的 group 可省略。`--swanlab-tag study:<研究性质>` 由调用方指定。动态实验改用 `latent_working_memory.v1.dynamic.experiment` 与对应阶段配置，入口依次完成选样和评估记录准备、训练、最终 test；相同选择参数生成相同评估记录。

添加 `--plan-only` 仅加载配置、检查引用和生成命令，不加载真实数据／权重、不启动训练、不连接 SwanLab；状态为 `planned`。正式执行使用新的产物系列目录。GPU 来自具体实验配置并受项目允许范围约束；入口不自行设置 `LWM_ALLOWED_PHYSICAL_GPUS` 扩大权限。

正常入口默认 `--swanlab-mode disabled`；`online` 将最终 test 追加到对应训练 run，`offline` 保留本地记录。入口不自动生成跨实验 compare run。需要比较时，预训练调用 `v1.pretrain.publish_reports --reports <系列>/plan/reports.json --output-dir <系列>/compare/<名称>`，并显式传入 `--swanlab-project`、`--swanlab-group` 与发布模式；动态比较使用 `v1.dynamic.reporting --reports`。`plan-only` 中的报告清单是预期路径，不代表结果已生成。

同一运行中断后，直接使用计划中记录的训练命令和配置快照。预训练增加 `--resume <该运行 checkpoint>`；动态训练将 `--checkpoint` 改为自身动态 checkpoint 并增加 `--resume`。新建单项实验与中断续训不共用初始化语义；最终 test 可独立执行计划中的评估命令。

## 预训练选样格式与配额

`selection.json` 只包含 `sources`、`seed`、`training`、`evaluation`：

| 字段 | 内容 |
|---|---|
| `sources` | 共享数据来源及路径，同时定义可用训练来源与评估来源 |
| `training.input_tokens` | 可选的输入 X 长度闭区间 `{min, max}`；省略时使用 1 到模型的 `max_input_tokens`，显式上限不能超过模型上限 |
| `training.source_schedule` | 来源权重节点，或 `null`（全程不约束来源比例） |
| `training.task_schedule` | 允许任务集合及权重节点，或 `null`（全程允许两种任务且不约束比例） |
| `training.length_schedule` | 长度档权重节点，或 `null`（不约束长度比例，仍按长度范围筛选） |
| `evaluation` | `balance_task_lengths` 与 `samples_per_source: {dev, test}`，固定评估面板 |

非空 schedule 从 `epoch: 1` 开始，节点格式为 `{"epoch": 1, "weights": {...}}`，也可用 `weights: null` 在该节点取消比例约束。任务节点额外接受 `tasks: ["ae"]` 或 `["ae", "continuation"]` 等非空任务集合；省略时允许两种任务，显式权重必须覆盖允许集合。来源和任务按节点分段固定，长度只在两个非空权重节点间对归一化分布作线性插值；与 `null` 之间按节点切换。权重非负且至少一项为正，等概率写全 1。

训练保留完整有效 train 池，epoch 采样器先应用训练长度范围及允许任务，再仅对受比例约束的维度建立组合池、计算最大无放回整数配额。三个 schedule 都为 `null` 时，直接对整个有效池等概率抽样；AE warm-up 可先允许 AE，再允许两种任务，不要求二者等量。完整配置示例见 [预训练与评估 3.1](../notes/v1/20260910_pretraining_and_evaluation.md#31-三种独立分布)。

`experiment.json` 的 `max_samples_per_epoch` 设置每轮样本上限，`null` 表示不限；实际数量向下取满足现有比例约束和全局 batch 整除的最大值。无比例约束时只受有效池规模、样本上限和 batch 整除约束。不要求 batch 内比例；无法组成完整 batch 时明确报错。训练长度范围不截断原文、不改变 LM 目标长度和读写窗口检查，也不改变 dev/test 选样。

评估数量是每个来源各自的配额：整数必须严格满足，`null` 尽量使用有效样本。开启均衡时按 AE/LM × 长度档等量选择；关闭时直接按总数选样。评估不随训练 epoch 改变；Qwen 的 dev/test 为 `null`，Llama 保留已有评估配额。

`model.json` 使用 `compression_mode: "sample"`（默认）或 `"mean"`，容量权重课程由 `ratio_curriculum_epochs` 控制。旧的 batch 均衡、任务损失权重、step 长度课程和预训练 `lr_decay_steps` 不再放入正式模型配置。`experiment.json` 使用 `epochs`，总步数由启动时的各轮计划确定。当前默认训练 3 轮，Qwen 默认每轮上限为 32,000 条，`epoch64k` 配置为 64,000 条并使用物理 GPU 6、7；其他配置暂不设上限；文献依据、损失与精确配额公式见 [预训练与评估](../notes/v1/20260910_pretraining_and_evaluation.md#3-按-epoch-选样与容量分配)。

训练目录保存 `epoch-plan.json` 与 `training-result.json`。最终评估通过 `--training-result` 读取实际最终 checkpoint，仅接受完整训练；显式 `--checkpoint` 仍可用于独立诊断。`--stop-after-steps` 只截短本次执行，不改变计划预算；恢复保持原 epoch 数与样本上限。直接训练入口使用 `--max-samples-per-epoch <每轮上限>`。

历史数据、checkpoint 与执行产物不迁移，也不按新协议改写历史结果。新选样与 epoch 进度契约不能替代旧协议做精确续训；不添加自动格式转换。

## v1 训练执行框架

v1 的预训练与动态训练使用 verl 0.8.0 的自定义 engine。`EngineRegistry` 分别注册 `lwm_pretrain` 与 `lwm_dynamic`，共用 `MemoryEngine` 的复制参数后端；optimizer 由 verl 配置构造，zero-grad → forward/backward → optimizer-step 的外层生命周期使用 `BaseEngine.train_batch`。两阶段直接以 SPMD 方式调用 engine，未接入 Ray TrainingWorker；不叠加 Accelerate 或其他 trainer。

现有命令通过 `torch.distributed.run` 启动，CUDA 进程组使用 verl 的初始化入口；CPU 单卡和 Gloo 多进程用于验证。当前 backend 为 `replicated`，多卡使用 PyTorch DDP，CUDA 运算为 BF16、可训练参数保持 FP32。当前仅提供复制参数后端。

预训练保持全局 epoch 计划、长度排序、rank 分配和 sample/mean 容量权重；非末 microbatch 使用 no_sync，末批同步。动态训练将一个 episode 划分为反传区间：完整 BPTT 为一个区间，TBPTT 按 token 数或写入次数分段。每个区间内部连续传递 memory，边界处 backward 和 detach；最后一个有 loss 的本地区间执行唯一一次同步，尾部无 QA 的写入仍然执行。每个全局 batch 只裁剪和更新一次 optimizer。

损失保留全局样本平均及 episode 内读取平均。backward 保持原损失尺度，DDP 平均后再恢复参数梯度尺度；动态阶段保留逐次写入的 autocast 边界，避免改变 BF16 权重转换缓存和梯度累加。非有限梯度直接中止，不采用跳过更新的默认 SFT 策略。

checkpoint 继续使用项目的单文件契约，保存 Writer、投影、Reader LoRA、optimizer、epoch/order/cursor 与各 rank RNG，冻结基座继续从配置引用加载。独立评估和动态初始化使用同一导出。固定 dev/test、同步评估及 SwanLab global step 的语义保持原样。

主实验共用当前 Git worktree 根目录的 `.venv/`。按[主环境说明](../README.md#主环境与开发)准备 wheel，运行 `uv sync --frozen` 同步 `uv.lock` 锁定的依赖。Linux x86_64 使用 Python 3.12、PyTorch 2.8.0+cu128、Triton 3.4.0 和 FlashAttention 2.8.3。项目使用 Transformers 4.x，选用兼容的 `verl==0.8.0` 和 NumPy 1.26.4。

## 预训练 CPU 分词

`v1.pretrain.experiment` 与 `v1.pretrain.train` 接收以下运行参数，完整实验入口将实际值写入计划命令：

| 参数 | 命令行默认值 | 用途 |
|---|---:|---|
| `--tokenizer-workers` | 4 | 每个训练进程的 CPU worker 数；0 表示同步执行 |
| `--tokenization-batch-size` | 256 | 启动筛选时每次分词的文本样本数 |
| `--prefetch-batches` | 2 | 预取的后续全局 batch 数；0 表示按需读取 |

`v1.pretrain.data_selection` 和 `v1.pretrain.evaluate` 的 `--data-selection` 路径使用前两项参数。worker 采用 `spawn`，进程内关闭 tokenizer 的线程并行；两个训练进程使用 4 workers 时共占用 8 个 CPU workers。参数描述 CPU 执行方式，独立于 GPU microbatch 和实验采样比例。

选样重新分词计算长度，丢弃 token IDs，仅在内存保留文件位置及选样元数据；训练 batch 到达时重新分词，用完释放。并行结果按原始顺序合并，预取不推进选样或容量随机状态。checkpoint 只保存已取用 batch 的游标，恢复时重建未消费的预取任务。运行参数另存训练 `provenance.json`，无需改变 checkpoint 格式。

## 动态训练与评估来源

动态 `selection.json` 将训练来源与 dev/test 来源独立配置，来源名称用于结果目录和图表；名称不从实验名或 tags 推断。例如：

```json
{
  "sources": {
    "squad": {"dataset": "squad", "dataset_dir": "data/squad"},
    "personamem-factqa": {
      "dataset": "personamem",
      "dataset_dir": "data/personamem-v2-factqa-32k-doc100_20260913"
    }
  },
  "training": "squad",
  "evaluation": {
    "dev": ["squad", "personamem-factqa"],
    "test": ["squad", "personamem-factqa"]
  }
}
```

`dataset` 选择适配器；同一适配器可用于多个独立命名的来源。dev/test 列表可以不同，只读取相应划分，不混合计分；空 dev 列表关闭训练中验证。评估来源只检查评估预算，不要求满足训练课程配额。

准备入口接收 `--selection`，生成 `evaluation-sets.json` 和各来源的固定评估计划。训练与独立评估统一接收 `--evaluation-sets`，训练报告位于 `dev/<来源>/`，独立评估位于 `<输出目录>/<来源>/`；dev 按来源分图，test 按指标合并展示。来源定义和固定请求纳入续训一致性校验。
