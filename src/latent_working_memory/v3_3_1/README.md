# 20261202_记忆耦合隐式循环阅读

创建时间：20261202 16:58:32 Asia/Shanghai

最后修订时间：20261223 19:48:27 Asia/Shanghai

写入端通过 Qwen3 基座上的 encoder LoRA 把每个块编码为 `m` 个连续向量。Stage A 起在同一基座挂载 decoder LoRA，Stage B 起可在生成答案前按轮决定是否展开原文。模块编号、训练阶段和损失定义见[架构规范](../../../notes/v3-3/memory_coupled_latent_loop/20261201_02_architecture_and_modules.md)与[训练方案](../../../notes/v3-3/memory_coupled_latent_loop/20261201_03_training_plan.md)。各阶段数据构造逻辑见[数据构造说明](preparation/README.md)，独立入口脚本与命令行用法见[运行指南](scripts/README.md)。

| 文件 | 职责 |
| --- | --- |
| `config.py` | 定义实验配置、阶段校验及 JSON 读写。`model.encoding.mask_type` 选择 `chunk_independent` 或 `chunk_contextualized`。 |
| `chunking.py` | 统一纯文本切分（`chunk_text`，在 `[min_chunk_tokens, max_chunk_tokens]` 即默认 `[448, 512]` 区间内按句子/换行、词边界、硬切三级回退并保留原文字符区间）与实际混合视图压缩率 `honest_ecr`。 |
| `modules.py` | M2 汇聚、M3 投影、M4 token 包裹与 ephemeral sink，以及 M6–M9 的 latent token、轮间状态、路由和停机模块。 |
| `attention.py` | 每层缓存经 `k_norm` 的 Pre-RoPE key 和 value。等长粗块预填后整批移除 ephemeral sink，沿批维一次拆分 KV，训练时保留视图。短后缀按紧凑位置读取所有可见键，使用 FP32 logits 计算门控与路由。 |
| [adapters.py](adapters.py) | PEFT 的编码与解码 LoRA、混合精度计算、切换时的梯度和 dropout 状态，以及梯度检查点重算时的逐层切换。 |
| [model.py](model.py) | 持有模型参数，执行块编码、KV 预填、逐轮决策和答案预测。`forward` 按配置调用各阶段的训练目标。 |
| [memory.py](memory.py) | 保存单个样本的读取视图、激活预算、CPU int32 原文、常驻粗 KV、按需展开的 LRU 缓存及相似度路由所需的粗向量。 |
| [generation.py](generation.py) | 单条和批量贪心解码、隐式展开循环、显式动作解析及停机诊断，复用模型的预填和决策计算。 |
| [training/objectives.py](training/objectives.py) | 组织 Stage 0 到 Stage C 的各项监督、权重和训练指标，包括显式动作训练。模型直接绑定各阶段的损失函数作为 `forward_stage*` 入口。 |
| [losses.py](losses.py) | 监督损失、展开收益、粗向量有效秩与块间相似度。 |
| [engine.py](engine.py) | 继承 verl 的 `BaseEngine`，执行反向传播、梯度归约和优化器更新。多卡每步将 FP32 梯度和参数使用标记一起归约，全局未使用的参数保留 `None` 梯度。 |
| [training/train.py](training/train.py)、[dev.py](training/dev.py)、[tracking.py](training/tracking.py) | 主循环按优化步调度训练、验证和保存。验证按 LM、QA、通用指令分别处理。进度、剩余时间、本地指标和 SwanLab 由 tracking 统一记录。 |
| [training/schedule.py](training/schedule.py) | 管理 Stage 0 预热、Stage A 长度课程、Stage B 自主展开概率和 Stage C 门控温度。训练按更新前已完成的步数计算，验证和恢复按刚完成的更新确定阶段。 |
| [training/checkpoint.py](training/checkpoint.py) | 原子保存与清理 checkpoint。同阶段续训恢复优化器、调度器、采样游标和各卡随机状态，跨阶段初始化只继承通过校验的方法参数。 |
| [training/balancing.py](training/balancing.py) | 估计样本计算量并分配多卡负载。Stage 0 按成本稳定降序调用 verl 的 `greedy_partition`，再恢复卡内原始顺序。连续收益版 Stage B/C 只在同一微批的对应位置换卡。 |
| [training/coverage.py](training/coverage.py)、[training/online_gain.py](training/online_gain.py) | Stage B/C 主 QA 分别按证据覆盖和在线收益监督。在线二值与连续收益共用展开轨迹，连续质量函数和多成本统计见 [continuous_gain.py](training/continuous_gain.py)。 |
| [training/grad_cache.py](training/grad_cache.py)、[training/writer_grad.py](training/writer_grad.py) | Stage C 的选块重算与独立写入端梯度诊断共用选块规则。Dense 训练在首次编码图上直接反传。 |
| `preparation/` | 构造 LM 与 QA 数据，执行无上下文裸答过滤、Pure-LOO 教师归因、展开增益打分与 E-CoT 动作校验。干扰段检索、扩长及证据排段复用 [benchmarks.qa_extension](../../../benchmarks/qa_extension/README.md)。 |
| [training/pools.py](training/pools.py) | 索引训练和验证 JSONL，登记文档标识、离线评分和段落顺序，按字节偏移读取原始行。 |
| [training/data.py](training/data.py) | `MixedSampleCursor` 管理任务配额、全局抽样顺序、各卡样本位置和断点恢复。各卡推进相同的采样随机流。 |
| [training/sampling.py](training/sampling.py) | 按阶段选择采样组，控制 Stage 0 监督 token 比例、Stage A 超窗递延及 Stage B/C 的来源、长度与展开策略。 |
| [training/samples.py](training/samples.py) | 将原始记录和选定的段落顺序转换为分块、输入 token、答案与证据标注。 |
| `evaluation/` | `lm` 评估 Stage 0 的写入几何、交错续写和 AE 重构。`qa` 评估 Stage 0、A、B、C，`judge` 逐题判分，`equal_ecr` 将 B 或 C-1 的平均有效压缩率对齐到 C，`answer_ablation` 在证据齐全时分开测量 latent 和额外原文块对作答的影响，`block_prefill` 比较七种真值阅读条件，`writer_swap` 交叉替换 M1 与 M3，`dashboard` 合并展示各模式的分数、证据覆盖、停机和逐轮展开轨迹。 |
| `scripts/` | 数据准备使用 `prepare_corpus.sh`、`prepare_stage0.sh`、`prepare_qa_pool.sh`、`prepare_singlehop.sh`、`prepare_loo.sh`、`prepare_expand_gain.sh` 和 `prepare_ecot.sh`，训练使用 `train.sh`，独立评估使用 `eval_lm.sh` 与 `eval_qa.sh`，本地评估看板使用 `dashboard.sh`。 |

## 准备数据

独立入口脚本位于 `src/latent_working_memory/v3_3_1/scripts/`。专用数据在 `data/v3-3-1/` 下按数据集和划分组织。各阶段数据逻辑与判定阈值见[数据构造说明](preparation/README.md)，目录布局与执行命令见[运行指南](scripts/README.md)。默认 tokenizer 和基座位于 `~/models/Qwen3-4B-Instruct-2507`，具体步数由各实验配置的 `training.loop.total_steps` 指定。

- **LM** 使用 `lm/{train,dev,test}.jsonl`，构造记录保存在 `lm/preparation-{train,test}.json`。每行含 `id`、`source`、`split`、`paragraphs`、`token_count` 及可选的 `title`。每个会话独占一行，可将会话编号与日期写入 `title`。`prepare_stage0.sh` 默认从原始 Parquet 分片构造 25,000 条文档前缀，FineWeb 占 70%、Wikipedia 占 30%，各来源按 2K–4K、4K–6K、6K–8K 词元分配 25%、35%、40% 的配额。训练和在线验证按文档划分，`split-lm` 成功后删除临时文件 `lm/all.jsonl`。独立测试集另行抽样，排除训练与在线验证的文档，并从预留的 10% Wikipedia 文档中抽取该来源的样本。可用 `--exclude-qa-titles` 从 LM 语料中排除指定 QA 评估集中的 Wikipedia 标题。
- **QA** 使用 `multihop-gold-qa/{train,dev}.jsonl`，构造记录保存在 `multihop-gold-qa/preparation.json`。`split-qa` 成功后删除临时文件 `multihop-gold-qa/all.jsonl`。样本保存原生段落和额外干扰段的 `{title, text}`、问题、答案与别名、原生段落数、从零编号的 `supporting_indices` 和 `hop_order`。构造阶段保留段落级标注，训练时再按长度课程打包、分散多跳证据并映射块号。独立评估数据 `musique-dev-ext/dev.jsonl` 使用按标题预留的 10% Wikipedia 文档扩长，构造记录保存在 `musique-dev-ext/preparation.json`。可重复传入 `--train-pool` 指定 Gold QA 的 `train.jsonl` 和 `dev.jsonl`，从新增干扰段排除两份文件中的段落标题，并核对题目 ID。
- **单跳 QA** 仅供连续收益版使用。`singlehop-gold-qa/{train,dev}.jsonl` 与多跳池采用相同的段落级格式，两池独立存储，在训练时混合。
- **通用指令数据** 使用 `instruct/{train,dev}.jsonl`。每行含 `split`、`question`、`answer`，可附 `id`、`answer_aliases`。有上下文时将正文保存到 `context`。

独立 QA 评估直接读取 `musique-dev-ext/dev.jsonl` 的段落与跳序。公共基线使用 `uv run --frozen -m benchmarks.musique.extend` 将同一段落池固定为 `data/benchmarks/musique/musique_dev_ext.jsonl`。从官方 dev 与 Wikipedia 一步构建的用法见 [MuSiQue 扩长版](../../../benchmarks/musique/README.md#生成扩长版)。

无标注 QA 通过 `prepare_qa_pool.sh --source unlabeled` 准备，原生段落为 `{title, text}`。`prepare_loo.sh` 在 2K–16K 窗口内生成段落级 `loo_scores`、证据与推断的 `hop_order`（具体注意力排名与成对屏蔽规则见[数据构造说明](preparation/README.md#2-基础语料与监督信号构造)）；多卡下自动通过 `torchrun` 分片并合并，中断后用相同命令恢复。

## 训练与恢复

[五个配置模板](../../../configs/v3_3_1/) 采用 BF16 Qwen3-4B、每 512 tokens 对应 16 个粗 token 和注意力路由。每个 optimizer step 在每张卡上累积 8 个微批，每个微批 1 个样本。CUDA 模板使用 FlashAttention 2，基座与 LoRA 前向/反传统一按 `compute.dtype` 计算，可训练参数与累积梯度保持 FP32。CPU 加载使用 SDPA 替代 FlashAttention 2。

| 配置项 | 用途 |
| --- | --- |
| `stage`、`seed`、`model_name_or_path` | 阶段、随机种子与本地基座路径。模板用 `~/` 表示当前用户的主目录，加载时展开。 |
| `model.encoding`、`model.wrapping`、`model.expansion`、`model.lora` | 分块与粗编码、token 包裹与 ephemeral sink、循环展开与停机，以及写入与读取的 LoRA 配置。 |
| `compute` | 权重精度、attention 实现、逐层梯度检查点、编码批大小和展开 KV 缓存容量。`compute.gradient_checkpointing` 设为 `true` 时两端均启用，设为 `false` 时两端均关闭，设为 `"encoder"` 或 `"decoder"` 时只启用对应端。Stage 0 模板使用 `"encoder"`。 |
| `compute.use_liger_rmsnorm` | 默认 `false`。启用 [Liger RMSNorm](training/kernels.py)，覆盖层输入、注意力后、Q/K 和最终归一化，沿用各层 epsilon，反传不覆写上游梯度。 |
| `compute.use_liger_swiglu` | 默认 `false`。启用 [Liger SwiGLU](training/kernels.py)，复用现有 LoRA 投影。Stage C 支持直接反传的配置，GradCache 和分项梯度诊断需关闭此项。 |
| `training.run`、`training.data` | 运行目录、初始 checkpoint、训练及验证数据路径与阶段的上下文预算。启动前填写本地数据路径。 |
| `training.objective`、`training.loop` | 阶段目标、混合比例、训练步数、梯度累积与保存频率。 |
| `training.optimizer`、`training.scheduler` | 当前阶段的模块学习率、AdamW 参数、梯度裁剪及余弦调度。 |
| `training.dev`、`training.swanlab` | Stage A 至 C 的验证生成长度，以及实验跟踪。Stage 0 只验证 LM，省略 `training.dev`。 |

两个 Liger 开关可以独立启用或同时启用，仅作用于当前 Qwen3 实例的 CUDA 训练。验证与独立评估使用原生算子。

Stage 0 按 `model.wrapping.wrap_coarse` 和 `wrap_memory` 启用 M4 的粗块和记忆标记，`wrap_fine`、`num_sink_tokens` 和 `model.lora.decoder` 均为 `null`。Stage A 起配置这三个字段，并按需创建细块标记和 `ephemeral sink`。Block Attention 中，已包裹块的起始标记兼作局部 sink，未包裹块在 `num_sink_tokens > 0` 时前置共享可学习的 `ephemeral sink`，其 KV 在单块预填后立即丢弃。模板默认使用 `wrap_coarse=false` 和 `wrap_memory=true`，Stage A 起默认使用 `wrap_fine=true` 和 `num_sink_tokens=1`。当 `wrap_coarse` 与 `wrap_fine` 同为 `true` 时，`num_sink_tokens` 自动置零。`training.optimizer.wrapping_lr` 设置 M4 的学习率，Stage 0 预热阶段使用 `warmup_module_lr`。

压缩指令输入以基座原生 ChatML 角色标记为外层，在 `user` 消息的 `Context:\n` 后插入经 `M4` 包裹的记忆序列（启用 `wrap_memory` 时外包 `<|mem_*|>`，启用块包裹时内包逐块 `<|coarse_*|>` 或 `<|fine_*|>`），再以 `\n\n` 连接任务指令。训练 QA 和 MuSiQue 评估在记忆后接 `\n\nQuestion: ` 与问题并使用 `QA_SYSTEM_PROMPT`（`Answer the question using the provided context. Give only a short answer.`）；AE 和零展开 LM 续写共用记忆槽与默认系统提示。无压缩通用指令在 `user` 消息内直接以 `\n\n` 拼接非空 `context` 与 `question`。完整序列对照见[架构规范](../../../notes/v3-3/memory_coupled_latent_loop/20261201_02_architecture_and_modules.md#chatml-组合方式与各阶段序列形态)。

Stage 0 和 Stage A 的 `model.expansion` 为 `null`。Stage B-Explicit 的 `model.expansion` 只设置 `max_rounds`、`max_total_expanded` 和 `min_ecr`，其余字段为 `null`。Stage B 和 Stage C 创建 M6–M9，默认用 `inner_attention` 根据基座的注意力分配对块评分。`router_layers: null` 选择上半部分层，即从零编号的 `L // 2` 到 `L - 1`，其中 `L` 为基座层数。也可指定非空的层索引列表。`similarity` 按 latent 状态与粗块表示的相似度评分，要求 `router_layers: null`。

`model.expansion.num_latent_tokens` 默认为 2，范围为 1 至 16。`latent_readout` 默认为 `last_token`，路由和停机均读取最后一个 latent 位置。`all_mean` 和 `all_weighted` 均使用所有 latent 位置打分，`inner_attention` 用 `logsumexp` 聚合位置分数，`similarity` 先对各块内的粗 token 匹配分数做 `logsumexp`，再对 latent 位置取均值。停机分别对这些位置的隐藏状态取均值或学习加权汇聚。`latent_update` 控制多轮 `latent token` 的后缀更新形式，默认为 `overwrite`（第 2 轮起原位覆盖上一轮的 `K` 个 latent 位置，使读取后缀始终保持定长 `[<|mem_end|>, Q, E^(r)]` 或 `[Q, E^(r)]`），设为 `append` 时改为逐轮在末尾累积追加（`[..., Q, E^(1), ..., E^(r)]`）。Stage C 的 `c3_single_step_q` 使用问题末位作单步决策。

| 阶段 | 数据与更新 |
| --- | --- |
| `stage0` | 变长交错 LM 和 ChatML AE 的全局累积监督 token 默认目标占比为 82% 和 18%。LM 把文档分成 `P=1..4` 对变长的压缩段与原文段，约 50%–70% 的块压缩，每对从压缩段起始、以原文段结束，仅监督原文段且不使用 ChatML。AE 将连续 1–2 块压入记忆槽，从八条逐字复述指令中选取一条，监督原文及 tokenizer 提供的 `eos_token_id`。前 `N₀₁` 步训练 M2–M4（4K），随后解冻 M1，并为余下步数新建 AdamW 和余弦调度器（8K）。`training.objective.proj_warmup_steps` 优先，设为 0 直接解冻，设为 `null` 时取 `round(training.loop.total_steps × training.objective.proj_warmup_ratio)`。 |
| `stage_a` | 固定写入端，按 `training.data.length_curriculum` 的 4K → 16K → 32K 适配含证据展开的阅读视图，同时训练零展开与原生阅读。 |
| `stage_b` | 训练 M5–M9，学习证据路由与停机。前 `training.objective.b1_ratio` 比例的步数（默认 40%）按原始支撑段编号升序进行教师展开，自选概率随后线性增至 `max_self_prob`（默认 0.8）。五档长度混合训练，停机目标由配置选择。 |
| `stage_b_explicit` | 从 A 分支训练 M5 输出文本动作。E-Direct 由证据生成动作，E-CoT 读取校验过的教师轨迹。动作中的段号从 1 开始，打包时重映射为块号。 |
| `stage_c` | 联合训练写入与读取。主 QA 按样本选择教师或自主展开，支持覆盖停机和在线收益停机。Dense 的硬展开组按实际选择作答，软门控组在候选池上作答时使用从 1.0 退火至 0.4 的门控温度。 |

`training.objective` 中的 `qa_ratio`、`zero_expand_ratio`、`instruct_ratio` 调节三个阅读任务的微批比例，覆盖停机配置分别为 0.60、0.25、0.15，在线收益配置分别为 0.75、0.10、0.15。覆盖停机 Stage C 的 `training.objective.attribution_control` 可取 `full`、`c1_frozen_comp`、`c2_no_route_grad`、`c3_single_step_q`、`c4_route_only`、`c4_soft_gate_only`、`no_route_kl`、`dense`、`dense_hard`。`model.lora.encoder.dropout` 默认为 0，启用时 GradCache 保存并重放写入端的逐块随机状态。

Stage A 开启梯度检查点时，Baseline 和两组 DAT 每条样本的读取端共享 112,000 token × 层的激活预算。粗块和原文块预填按填充后的长度计费，每次最多使用剩余预算的一半。系统提示和作答后缀也从同一预算扣除。预算内保留上层激活，其余层在反传时重算。

### DAT 干扰增强训练

[DAT](../../../notes/v3-3/memory_coupled_latent_loop/20261222_dat_training_plan.md) 仅改变 Stage A 主 QA 的额外展开块。先按原流程排段、分块和映射真值证据，再从同题非标注块中无放回抽样。保留全部真值块，每题只按文档顺序原位展开一次，仍用含 EOS 的答案 NLL 训练。

| `training.objective.dat_strategy` | 额外块数量 | 额外块来源 |
| --- | --- | --- |
| `baseline`（默认） | 0–2，受可选块数限制 | 均匀随机 |
| `random` | 四档抽取 | 均匀随机 |
| `mixed` | 与 `random` 逐题相同 | 有额外块时，每题以相等概率选均匀随机或 BM25 |

设总块数为 `N`，真值块数为 `G`。额外块上限为 `K = max(0, min(N, 4 × min(3, ceil(0.2N))) − G)`。将 0、1–2、3–5、6–K 四档裁剪到 `[0, K]`，按 2∶2∶1∶1 的相对权重抽取非空档，再在档内均匀抽取整数 `k`。BM25 仅用原问题检索本题非标注块，随机打破同分，从前 `2k` 个正命中中随机取 `k` 块。命中不足时全部保留，从其余候选均匀补齐。

两组从各自的 Stage A 终点进入相同的连续收益 Stage B。[运行指南](scripts/README.md#dat-配对训练)给出两阶段命令。Stage A 和连续收益 Stage B 的 `train/qa_expanded_tokens` 记录每步主 QA 在最终作答时平均展开的原文 token 数，包含真值和额外块，不计包裹标记。

[Stage A 联合对照](scripts/README.md#414-第三版-stage-a-的-dat-对照)让三个最终 checkpoint 读取同一批问题，比较零展开、纯真值、固定干扰和原 Stage B 最终选块下的作答。三组均使用原位展开和 Block Prefill，直接从问题生成答案。回放不运行路由或传入 latent，衡量给定选块下的阅读能力。

### Stage B / C 方案选择

下表链接到 CR8 mean-pool 的三套配对配置。每组从同一个 Stage A 出发，B 训练 1,600 步，C 使用本组 B 的权重训练 1,000 步。选择时同时比较 MuSiQue 原版、扩长版的问答质量与 ECR。在线验证集的组成随方案变化，跨方案比较以相同的独立评估集为准。

| 方案 | Stage B | Stage C Dense Hard | 主 QA | M9 停机监督 |
| --- | --- | --- | --- | --- |
| 证据覆盖 | [B](../../../configs/v3_3_1/stage_b/cr8_mean-pool_r64_bs64_s1600.json) | [C](../../../configs/v3_3_1/stage_c/cr8_mean-pool_r64_bs64_s1000_dense-hard.json) | 多跳，需五档增益旁表 | 离线分组后按剩余证据决定 |
| 在线二值收益 | [B](../../../configs/v3_3_1/stage_b/cr8_mean-pool_r64_bs64_s1600_online-gain.json) | [C](../../../configs/v3_3_1/stage_c/cr8_mean-pool_r64_bs64_s1000_dense-hard_online-gain.json) | 多跳 | `online_gain`，严格命中，成本 0.05 |
| 在线连续收益 | [B](../../../configs/v3_3_1/stage_b/cr8_mean-pool_r64_bs64_s1600_continuous-gain.json) | [C](../../../configs/v3_3_1/stage_c/cr8_mean-pool_r64_bs64_s1000_dense-hard_continuous-gain.json) | 70% 多跳、30% 单跳 | `continuous_gain`，正确性饱和，成本 0.03，收齐后监督停机 |

第三版的[连续收益 C-1 对照](scripts/README.md#连续收益-c-1-冻结压缩器)从 Dense Hard 的训练计划派生。两组从同一 Stage B checkpoint 初始化，C 训练 M1–M9，C-1（`c1_frozen_comp`）冻结 M1–M3，仅优化 M4–M9。两组共用硬展开、连续收益监督和直接反传路径，均关闭软门控和 GradCache。全局梯度裁剪阈值同为 1.0，C-1 的范数只计入读取端，因此实际裁剪系数可能不同。

### Stage B / C 在线展开收益

两套在线方案由 `training.objective.halt_supervision` 区分。两阶段从基础 QA 池构造五档输入，保留全部证据。主 QA 占 75%，零展开 LM 续写占 10%，原文通用指令占 15%。只有主 QA 进入[在线收益训练循环](training/online_gain.py)。

- **训练轨迹**从仅有粗表示与初始 latent 的 R0 开始。Stage B 按上述日程逐轮选块，Stage C 每题以 0.5 的概率选择自主硬路由，其余走教师轨迹。训练忽略 M9 的预测，到证据收齐、无合法选择或用尽预算时作答。默认最多 5 个状态、4 次展开。推理时 M9 仍按阈值决定是否停止。
- **回答质量**在每轮决策前缀后追加移位的真值答案，共用一次因果前向。M8、M9 及传给下一轮的状态只读答案之前的位置。所有目标 token（含 EOS）的 argmax 均命中时，两版均取 `r_t=1`。未全部命中时，二值版取 0，[连续版](training/continuous_gain.py)取 `exp(-NLL_sum / L)`，即 L 个目标 token 条件概率的几何平均。质量信号不回传梯度。
- **M8** 在每次实际展开前，对未覆盖的真值证据计算路由 KL，与 M9 的标签独立。
- **M9** 对每个有真实后继的状态计算 `G_t = max_{j>t}(r_j - r_t - c × (j-t))`，其中 `c = halt_expand_cost`。停机目标为 `G_t <= 0`，BCE 乘以 `abs(G_t)` 后按有效决策数取均值。
- **终止轮 T** 在二值版只提供回答质量。连续版若已收齐证据且还有轮次和合法候选，则假设再展开一次质量不变，取 `G_T = -c`，以相同的加权 BCE 监督停机。直接复用当前状态，无额外展开、路由 KL 或答案前向。预算耗尽或无合法候选时，终轮不监督 M9。
- **主 QA 损失**为 `NLL_final + r0_answer_weight × NLL_R0 + route_weight × KL + halt_weight × BCE`，路由与停机系数分别为 1.0、0.5。B 的答案 NLL 按 token 求和，R0 系数为 0.1。C 按 token 平均，R0 系数为 0.025，Dense Hard 对全部粗块直接反传。R0 即终轮时只计算一次 NLL。LM 与通用指令在 B 中沿用原始序列损失，在 C 中分别乘以 0.25。

训练记录 `train/ans_loss`、`train/r0_answer_loss`、`train/r0_gain` 和 `train/r0_positive_gain` 等分项。验证保留正常推理的 EM/F1、ECR、证据块召回率、完整证据覆盖率、`halt/r0_rate_<长度档>` 与平均展开次数。另用自主选块的完整训练轨迹统计各轮净收益及正收益比例。对所有可比较的决策，`halt/premature_stop_rate` 是预测停止中仍有正收益的比例，`halt/unprofitable_expand_rate` 是预测继续中净收益非正的比例。零展开 EM/F1 沿用独立评估的直接粗读方式，与带 latent 的 R0 区分。

连续版另存 `train/gain_diagnostics.jsonl`。每步对同一批真实轨迹按成本 0.01、0.02、0.03、0.05、0.10 统计决策数、净收益均值、分位数、正收益率、正负权重总量，以及按轮次、题型、长度划分的正收益率。仅配置中的成本参与反传。`covered_count` 与 `covered_stop_rate` 单独统计收齐且仍能展开的终点。验证步的 `dev.by_group` 记录单跳、多跳和各长度档的 EM、F1、ECR、展开次数与停机指标。无有效决策的指标留空。

**连续收益版 Stage B 和 Stage C 的训练加速**

- **选择性梯度检查点**。Stage B 每条样本的读取端预算为 80,000 token × 层。Stage C 的独立分块编码、预填和多轮读取共享 40,000 token × 层。开启检查点时，按填充后的长度计费，每次编码或批量预填粗块、原文块最多用掉剩余预算的一半，给系统提示和后续决策留出空间。后缀每读取 16 个上下文 token 额外计 1 个 token。预算内保留上层激活，其余层在反传时重算。实际显存峰值取决于输入和硬件。
- **教师证据批量预填**。Stage B 在纯教师阶段（默认第 1–640 步）启用，Stage C 对整题走教师轨迹的样本启用。R0 选出首块后，一次预填允许展开的真值证据块，遵守轮次、总展开块数、最低 ECR 和缓存容量限制。每轮只读取该轮已展开的原文，其他块保持粗表示。自主展开仍按实际选择逐轮预填。
- **多卡负载均衡**。每步汇集一次各卡已打包的样本。Stage B 根据冻结编码成本和当前自选概率估计工作量。Stage C 计入全块编码反传及重算成本，按每题已抽定的教师或自主策略估计原文预填和多轮读取量。C-1 沿用相同的成本估计，保持每卡样本顺序一致。只在同一微批内调换样本，且仅当最重卡的预计负载下降时采用。每步全局样本、任务顺序和每卡样本数不变。批量预填和换卡可能改变 dropout 掩码，换卡还可能改变自选结果和梯度求和顺序。

### Stage B / C 证据覆盖停机

**Stage C 的训练目标**适用于 [CR8 联合训练与冻结压缩器对照](scripts/README.md#44-stage-c端到端协同训练)。三类任务的负对数似然（NLL）先在每条样本的目标 token 上取均值，按下表加权后再对全局批次的样本取均值。路由 KL 和停机 BCE 分别在各自有监督的轮次上取均值。

| 任务 | 单样本损失 | `full` 的梯度路径 |
| --- | --- | --- |
| 主 QA | 答案 NLL + `route_weight` × 路由 KL + `halt_weight` × 停机 BCE，默认权重为 1.0 和 0.5 | GradCache 重算全部证据块和最多 4 个粗表示梯度范数最大的非证据块 |
| 零展开阅读 | `zero_expand_weight` × NLL，默认 0.25 | 全部压缩块反传，绕过路由和停机头 |
| 通用指令 | `instruct_weight` × NLL，默认 0.25 | 直接训练 M5 |

Stage C 的 `train/loss` 记录加权目标。各分项在实际参与该项的样本上统计未加权均值，零展开另按 `zero_expand_lm_loss` 和 `zero_expand_qa_loss` 拆分续写与问答。`train/writer_grad_norm`、`train/reader_grad_norm` 分别记录全局归约后、裁剪前的写入端（M1–M3）和读取端（M4–M9）梯度范数。冻结端无梯度时省略对应指标。两端共用一次全局裁剪，阈值为 1.0，实际缩放系数见 `train/grad_clip_coef`。

**Stage B / C 的长度与停机监督**

用 Stage A 的 `global_step_1500` 运行 `prepare_expand_gain.sh --multi-length`，为每道题的各档输入分别打分。`training.data.qa_length_ratios` 按原版、4K、8K、8K–16K、16K–32K 分配主 QA 的 20%、15%、15%、20%、30%。每档用 `qa_no_expand_ratio=0.15` 单独控制首轮停机标签的比例。训练按旁表中的段号复现输入，`train/summary.json` 的 `qa_sample_counts` 汇总各档主 QA 实际采样数。

只有主 QA 监督 M9。两阶段的独立零展开正则都跳过循环，直接凭粗表示完成 LM 续写、含上下文的指令问答或短档 `no_expand` QA。Stage B 沿用答案序列 NLL，Stage C 沿用按目标词元平均、权重 0.25 的 NLL。Stage B-Explicit 使用单预算展开增益与显式动作。阈值和用法见[数据构造说明](preparation/README.md#2-基础语料与监督信号构造)和[运行指南](scripts/README.md#4-分阶段训练与恢复)。

`training.data.max_train_samples` 限制各训练池的基础记录数，`training.data.max_dev_samples` 限制各验证池的输入数。多长度 QA 的一个输入对应一题一档，超限时按来源、长度档和标签的自然占比分层抽样，按 `halt/{need_expand,no_expand}_r0_rate_<长度档>` 记录各档首轮停机率。其余验证池按来源和分组抽样，Stage A 的 QA 验证使用最终课程窗口。QA 与通用指令数据生成共用 `training.dev.max_new_tokens`。验证在 `training.loop.dev_every` 指定的步间隔及最后一步分片执行，按实际样本汇总损失、EM/F1、写入秩与块间余弦、逐跳 Recall@1/4、停机（`halt/no_expand_r0_rate`、`halt/need_expand_r0_rate` 和 `halt/avg_rounds`）、ECR、强制零展开与原生阅读准确率。SwanLab 项目默认为 `latent-working-memory-v3.3`，横轴使用真实 optimizer step。设置 `training.swanlab.tracking=false` 仍会逐步保存本地指标。单进程入口为 `training.train.train(plan_dir, device="cpu")`。

### Stage C 写入端诊断

[两组短程对照](scripts/README.md#路由-kl-与全块反传对照)从同一 Stage B 起点训练。两组均保留完整读端损失、Soft Gate、零展开正则和全局梯度裁剪，只改变协同 QA 回传到写入端的方式。

| 设置 | 参与写入端反传的块 | 写入端接受的 QA 监督 |
| --- | --- | --- |
| Full | 证据块和完整梯度选出的难负例 | 作答、停机、路由 KL |
| B · `no_route_kl` | 用当前权重按 Full 规则选块 | 作答和停机，保留答案经门控、跨轮前缀的梯度 |
| C · `dense` | 所有块 | 软门控作答、停机、路由 KL |
| `dense_hard` | 所有块 | 实际硬展开作答、停机、路由 KL |
| C2 · `c2_no_route_grad` | 证据块和直接阅读梯度选出的难负例 | 仅保留直接阅读梯度 |

B 在同一次前向中计算作答与停机对压缩表示的联合梯度，用完整梯度选块后才切换写入梯度。路由 KL 仍参与难负例筛选。

[Dense 两组对照](scripts/README.md#dense-硬展开与软门控对照)的主 QA 和零展开阅读都保留首次编码的计算图，从损失直接反传到全部块，跳过 GradCache 的无梯度预编码和选块重放。双卡配置每批最多编码 64 块，写入端与读取端均使用逐层梯度检查点。`dense_hard` 不构造候选池，答案损失可经阅读视图和跨轮前缀反传，离散选块索引不传梯度。M8 由路由 KL 监督。

[诊断命令](scripts/README.md#c2-暂停与写入端诊断)在固定的两道 `need_expand` 训练题（教师与自主各一）、一道 `no_expand` 题和一条 LM 续写上测量。按 QA 比例和自主采样概率给两道主任务题分配权重，零展开两项均分零展开采样比例。当前配置下，四条样本的权重依次为 0.30、0.30、0.125 和 0.125，另乘各项原损失权重。普通指令不经过写入端。探针未覆盖主 QA 中的免展开样本和带上下文的指令问答，不能据此推算实际训练批次的梯度占比。探针独立于训练微批，保留训练游标、随机流与参数梯度，只用于比较相同样本上的变化。

`writer_gradients.jsonl` 每行包含步数、实际训练设置 `control`、样本及重算块索引、M1 与 M3 的统计。探针沿用当前配置的作答视图，仅软门控组记录门控温度和 `gate` 分项。各项在所有进程上先合并参数梯度，再计算裁剪前的 L2 范数（`norm`）和两两余弦（`cosine`）。零向量的余弦记为 `null`。

| 记录 | 含义 |
| --- | --- |
| `direct`、`gate`、`latent` | 答案损失分别经未展开块的直接阅读、Soft Gate、作答前缀回传。门控之前的跨轮路径计入 `gate`。 |
| `route`、`halt` | 路由 KL 与停机 BCE。 |
| `zero_qa`、`zero_lm` | 零展开问答与续写，重算全部块。 |
| `full`、`c2` | 当前权重下两种回传规则的总梯度，均包含零展开，分别用各自的 QA 合计梯度选择重算块。`control` 决定训练实际采用哪种规则。 |
| `no_route_kl` | 按 Full 规则筛选块，使用作答与停机的联合梯度，再加零展开梯度。 |
| `full_dense` | 在 Full 的稀疏重算结果上补回未选块的梯度，估计全块梯度。遗漏块每批至多重算 16 块，保留已选块的训练批宽。 |

QA 分项共用同一次前向，固定使用完整梯度选出的证据块和最多四个难负例。`relative_sum_error` 是各分项之和与 `full` 的差范数除以 `full` 的范数。分项和联合反传可能因 BF16 舍入出现差异。探针中的 `full` 表示在当前权重和作答视图下按 Full 规则计算的梯度。

[交叉替换评估](scripts/README.md#m1-与-m3-交叉替换)固定 Stage B 的 M4–M9。QA 记录零展开 EM、F1 与逐题词元平均 NLL。QA 和 LM 共同统计 M3 投影前后的有效秩、块内去均值有效秩、块均值与残差的 RMS，均按块平均。不同块均值间的余弦先在文档内对块对求均值，再对含至少两块的文档平均。

## 推理与计量

常规独立 QA 评估在 Stage 0、A、B、C 均包含零展开与真值展开。Stage 0 将粗表示、展开的证据原文和 ChatML 拼成单一因果前缀，使用冻结的基座解码。Stage A 起使用 Block Attention 预填和 decoder LoRA。

Stage B 和 C 还评估自主展开，三种模式共享粗表示和预填充的 KV。自主循环只接收上下文、系统提示和问题，按需预填新增原文块，并将已停机的样本移出下一轮决策批次。Stage C 的 Dense Soft 和 Dense Hard 均使用各自 checkpoint 的路由器和停机头做硬决策，Soft Gate 仅用于训练。MuSiQue 原版、扩长版、LoCoMo 与 QASPER 的输入、生成预算和运行命令见[独立 QA 评估](scripts/README.md#47-独立-qa-评估)。

LoCoMo 和 QASPER 复用公共 benchmark 的正文、任务提示、官方评分和 Judge 协议。同一段对话或论文只分块、压缩一次，Stage A 起可跨题共享系统前缀与粗块 KV。每道题的展开集合、原文 KV、latent 和解码状态独立。只有真值展开和事后证据诊断读取标注。

独立 QA 的汇总指标由三部分组成。

| 范围 | 统计内容 |
| --- | --- |
| 方法通用 | 最终 ECR、平均展开块数、平均展开轮数、每轮 M9 主动停机率、最终停机轮次分布、证据块召回率、精确率与完整覆盖率。仅统计适用的模式和有标注的样本。 |
| 任务评分 | MuSiQue 两版使用 EM 和 F1，LoCoMo 使用分题型 F1，QASPER 使用多标注 Answer F1。 |
| 补充评分 | 四套评估默认计算各自协议的 Judge Accuracy。官方评分已经采用 LLM Judge 的任务无需重复评分。 |

R0 是尚未展开的自主状态。第 `t` 轮的主动停机率分母为该轮可继续展开且采纳 M9 决策的题数，分子为其中 M9 主动停机的题数。达到硬上限、读完全部块或没有合法候选的题不计入当轮分母。最终停机分布则按结束时已展开的轮数统计全部题目，包含被迫终止。无有效决策时主动停机率为空。

在两种 MuSiQue 输入上，Stage B 和 C 可用 `--compare-halting` 单独[对比停机策略](scripts/README.md#48-停机策略对比)。同一题分别按原阈值停机、只忽略首轮停机信号、全程忽略停机信号。三组沿用相同的 M8 选块规则和展开预算，记录逐轮 M9 概率、实际停机原因及作答结果。

在 MuSiQue 上用 `--halting-grid` [联合诊断停机阈值与展开预算](scripts/README.md#410-停机阈值与展开预算联合诊断)时，每题只运行一条完整的 M8 轨迹。保存各轮的作答、停机概率和压缩率后，可在 CPU 上调整 M9 阈值并比较不同展开轮数上限，复用同轮答案和 Judge 评分。

[等 ECR 对照](scripts/README.md#411-第三版-bc-等-ecr-对照)固定连续收益版 Stage C，只调整配对模型的停机阈值。对照可选初始化所用的 Stage B，或同样从该点训练、冻结 M1–M3 的 C-1。按实际块长匹配平均 ECR，需要延后作答时先补算原停机点之后的决策。仅为停机轮改变的题目重新生成答案。比较同题问答质量、完整证据召回率和每轮停机率，复用各阶段与全文基线的同题同答案 Judge 判定。

[作答 2×2 对照](scripts/README.md#412-作答对照)在第三版 Stage B、Stage C 各自的自主展开轨迹中筛出已收齐真值证据的题。固定选块顺序和停机轮，交叉比较最终作答时是否保留 latent、是否保留额外展开的原文。复用自主展开、真值展开及已有 Judge 判定，仅对有额外块的题补算两种作答。

[Block Prefill 对照](scripts/README.md#413-第三版-stage-b-的-block-prefill-对照)以第三版 Stage B 正式 QA 的真值展开为 P0，固定输入顺序、Decoder LoRA 和作答预算。P1–P4 改变原文和粗块的跨块可见范围，P5、P6 仅保留证据块原文，对比独立与联合因果预填。按证据块数和原自主轨迹的覆盖情况分组。

[首轮停机长度对照](scripts/README.md#49-首轮停机长度对照)将 Stage C Dense Hard 与其初始化所用的 Stage B 配对。固定 MuSiQue 官方候选和分块，只在末尾追加干扰文本，测量原长、4K、8K、16K 和 32K 下的 M9 概率与停机率。每个阶段独立编码最长输入，五档共享粗块 KV，按实际前缀长度计算首轮判断。

```python
import torch

model.eval()
with torch.inference_mode():
    memory = model.prefill_memory(chunks, system_ids)
    result = model.read_loop(memory, question_ids, max_new_tokens=32)
```

同一份 memory 可用于同一模型版本下的多个问题。每个问题从零展开开始，`expansions` 依次记录每轮新增的块。显式分支用 `prefill_memory(..., explicit=True)` 生成带编号的粗块，再调 `explicit_read_loop`，返回答案文本和动作终止状态。答案生成采用贪心解码并增量复用 KV 缓存。

ECR 分子为原历史 token 数。分母按本次视图计算，包含系统前缀、可见的包裹 token 和编号、未展开的粗块以及展开原文。问题、latent token 和生成答案属于读取后缀。ephemeral sink 的 KV 在块预填后丢弃，分母按保留的 KV 和记忆结束 token 计数。`model.expansion` 的展开数和最低 ECR 约束当前问题的选择。`compute.max_cached_expanded` 限制可跨次复用的原文 KV 数，超出容量的块再次读取时会局部重算。
