# 20261202_记忆耦合隐式循环阅读

创建时间：20261202 16:58:32 Asia/Shanghai

最后修订时间：20261203 17:31:00 Asia/Shanghai

同一个 Qwen3 基座挂载两套 PEFT LoRA。写入端把每个块独立编码为 `m` 个连续向量。读取端在生成答案前，按轮决定是否展开原文。模块编号、训练轨道和损失定义见[架构规范](../../../notes/v3-3/memory_coupled_latent_loop/20261201_02_architecture_and_modules.md)与[训练方案](../../../notes/v3-3/memory_coupled_latent_loop/20261201_03_training_plan.md)；各阶段数据构造逻辑见[数据构造说明](preparation/README.md)，独立入口脚本与命令行用法见[运行指南](scripts/README.md)。

| 文件 | 职责 |
| --- | --- |
| `config.py` | 定义实验配置、阶段校验及 JSON 读写。`model.encoding.mask_type` 选择 `chunk_independent` 或 `chunk_contextualized`。 |
| `chunking.py` | 每次切分一个文档或会话。输入段落保留原文分隔符。`continuation_header` 传入由同一 tokenizer 编码的短标题或会话日期头。`pack_multihop` 用连续的多跳样本序号控制分散比例，返回重排后的块和从零编号的证据集合。 |
| `modules.py` | M2 汇聚、M3 投影、M4 token 包裹与 ephemeral sink，以及 M6–M9 的 latent token、轮间状态、路由和停机模块。 |
| `attention.py` | 每层缓存经 `k_norm` 的 Pre-RoPE key 和 value。ephemeral sink 在局部因果预填后移除。短后缀按紧凑位置读取所有可见键，使用 FP32 logits 计算门控与路由。 |
| `model.py` | 阶段前向、隐式循环与显式动作解码。原文以 CPU int32 保留。常驻粗 KV、按需展开的 LRU 缓存及相似度路由所需的粗向量由会话持有。 |
| `losses.py`、`engine.py` | 监督损失、粗向量有效秩与块间相似度、verl 优化器、Stage C GradCache、分布式梯度归约与 checkpoint。 |
| `preparation/` | 构造 LM 与 QA 池、BM25 召回、Pure-LOO 教师归因、零展开分桶与 E-CoT 动作校验。 |
| `training/` | 计划与启动、可恢复混合采样、在线分片验证、SwanLab 和本地逐步指标。 |
| `scripts/` | 按任务拆分的独立入口：`prepare_stage0.sh`、`prepare_qa_pool.sh`、`prepare_loo.sh`、`prepare_bucket.sh` 与 `train.sh`。 |

## 准备数据

独立入口脚本位于 `src/latent_working_memory/v3_3_1/scripts/`（完整示例见[运行指南](scripts/README.md)）。以下命令从仓库根目录运行，默认 tokenizer 和基座位于 `~/models/Qwen3-4B-Instruct-2507`。准备 LM、QA 池后即可训练 Stage 0，再用它的 checkpoint 为后续阶段分桶。模板的示例预算为各阶段 1,000 步。

```bash
scripts=src/latent_working_memory/v3_3_1/scripts
data=data/v3-3-1
bash "$scripts/prepare_stage0.sh" --fineweb raw/fineweb-train.jsonl --wikipedia raw/wiki-train.jsonl \
  --output-dir "$data/train"
bash "$scripts/prepare_qa_pool.sh" --qa raw/musique-train.jsonl --source musique \
  --qa raw/hotpot-train.json --source hotpotqa --qa raw/2wiki-train.json --source 2wiki \
  --wikipedia raw/wiki-train.jsonl --output-dir "$data/gold"
bash "$scripts/prepare_qa_pool.sh" --dev-ext --qa raw/musique-dev.jsonl --source musique \
  --wikipedia raw/wiki-train.jsonl --train-pool "$data/gold/qa.jsonl" --output-dir "$data/dev-ext"
```

- **LM** 每行含 `id`、`source`、`split`、`paragraphs`、`token_count` 及可选的 `title`。使用无标注 FineWeb／Wikipedia train，自然段按目标 tokenizer 计数。每个会话独占一行，可将会话编号与日期写入 `title`，供续块复用。另取文档级隔离的数据供 `training.data.dev_lm_path` 使用。
- **QA** 保存原生段落和维基干扰段的 `{title, text}`、问题、答案与别名、原生段落数、从零编号的 `supporting_indices` 和 `hop_order`。构造阶段保留段落级标注，训练时再按长度课程打包、分散多跳证据并映射块号。MuSiQue-dev-ext 独立构造，维基文章按标题固定预留 10% 供 dev-ext 扩长。可选的 `--train-pool` 还会从新增干扰段中排除训练 QA 的原生标题，并核对题目 ID。在线验证可使用从 train 留出的独立题目，正式 MuSiQue dev／dev-ext 单独保留。
- **原生保底** 使用独立的 `anchor.jsonl`。每行含 `split`、`question`、`answer`，可附 `id`、`answer_aliases`。需要原生上下文的指令将正文放在 `question` 中。

无标注 QA 通过 `prepare_qa_pool.sh --source unlabeled` 准备，原生段落为 `{title, text}`。`prepare_loo.sh` 在 2K–16K 的上下文内对至多 16 段全扫，段落更多时按问题位置和答案预测位置的注意力交替筛出 16 段。默认使用答案正文词元的平均对数概率差，证据阈值为 0.1。未达到单段阈值的候选中，最多取六段做成对屏蔽。输出含段落级 `loo_scores`、证据与按问题及已选证据推断的 `hop_order`。设置 `CUDA_VISIBLE_DEVICES=0,1` 时自动通过 `torchrun` 分片并合并，中断后用相同命令恢复。

```bash
CUDA_VISIBLE_DEVICES=0,1 bash "$scripts/prepare_loo.sh" \
  --input "$data/gold/qa.jsonl" --output "$data/loo.jsonl"
```

## 训练与恢复

[五个配置模板](../../../configs/v3_3_1/) 采用 BF16 Qwen3-4B、每 512 tokens 对应 16 个粗 token 和注意力路由。每个 optimizer step 在每张卡上累积 8 个微批，每个微批 1 个样本。CUDA 模板使用 FlashAttention 2，方法参数和累积梯度为 FP32。CPU 加载使用 SDPA 替代 FlashAttention 2。

| 配置项 | 用途 |
| --- | --- |
| `stage`、`seed`、`model_name_or_path` | 阶段、随机种子与本地基座路径。模板用 `~/` 表示当前用户的主目录，加载时展开。 |
| `model.encoding`、`model.wrapping`、`model.expansion`、`model.lora` | 分块与粗编码、token 包裹与 ephemeral sink、循环展开与停机，以及写入与读取的 LoRA 配置。 |
| `compute` | 权重精度、attention 实现、上下文编码器的逐层梯度检查点、编码批大小和展开 KV 缓存容量。 |
| `training.run`、`training.data` | 运行目录、初始 checkpoint、训练及验证池路径与阶段的上下文预算。启动前填写本地数据路径。 |
| `training.objective`、`training.loop` | 阶段目标、混合比例、训练步数、梯度累积与保存频率。 |
| `training.optimizer`、`training.scheduler` | 当前阶段的模块学习率、AdamW 参数、梯度裁剪及余弦调度。 |
| `training.dev`、`training.swanlab` | Stage A 至 C 的验证生成长度，以及实验跟踪。Stage 0 只验证 LM，省略 `training.dev`。 |

`model.wrapping` 由 `wrap_coarse`、`wrap_fine`、`wrap_memory`（对应 `<|coarse_*|>`、`<|fine_*|>`、`<|mem_*|>`）与 `num_sink_tokens`（派生 `enable_sink = num_sink_tokens > 0`）四项正交配置构成：对粗块与展开细块分别检查，已包裹的块以自身起始标记吸收位置 0 局部 sink 而不附加前缀；未包裹的块在 `num_sink_tokens > 0` 时统一前置共享可学习的 `ephemeral sink`（仅参与单块因果预填，随后立即丢弃 KV 而不占 ECR）。当 `wrap_coarse` 与 `wrap_fine` 同为 `true` 时，`num_sink_tokens` 自动置零。默认模板采用 `wrap_coarse=false`、`wrap_fine=true`、`wrap_memory=true`、`num_sink_tokens=1`，对照组合可设为 `wrap_coarse=true`、`wrap_fine=true`、`wrap_memory=false`。`training.optimizer.wrapping_lr` 设置 M4 的学习率；Stage 0 只启用并训练 `wrap_memory` 与 `wrap_coarse`（预热阶段使用 `warmup_module_lr`），`fine_*` 与 `ephemeral sink` 从 Stage A 起参与训练。

`model.expansion.router_type` 默认使用 `inner_attention`，根据基座的注意力分配对块评分。`router_layers: null` 选择上半部分层，即从零编号的 `L // 2` 到 `L - 1`，其中 `L` 为基座层数。也可指定非空的层索引列表。`similarity` 按 latent 状态与粗块表示的相似度评分，要求 `router_layers: null`。

`model.expansion.num_latent_tokens` 默认为 2，范围为 1 至 16。`latent_readout` 默认为 `last_token`，路由和停机均读取最后一个 latent 位置。`all_mean` 和 `all_weighted` 均使用所有 latent 位置打分，`inner_attention` 用 `logsumexp` 聚合位置分数，`similarity` 先对各块内的粗 token 匹配分数做 `logsumexp`，再对 latent 位置取均值。停机分别对这些位置的隐藏状态取均值或学习加权汇聚。`latent_update` 控制多轮 `latent token` 的后缀更新形式，默认为 `overwrite`（第 2 轮起原位覆盖上一轮的 `K` 个 latent 位置，使读取后缀始终保持定长 `[<|mem_end|>, Q, E^(r)]` 或 `[Q, E^(r)]`），设为 `append` 时改为逐轮在末尾累积追加（`[..., Q, E^(1), ..., E^(r)]`）。Stage C 的 `c3_single_step_q` 使用问题末位作单步决策。

| 阶段 | 数据与更新 |
| --- | --- |
| `stage0` | 全局累积监督 token 的默认目标占比为 NTP 82%、AE 18%。前 `N₀₁` 步训练 M2–M4 的汇聚、投影及已启用的粗块和记忆包裹 token（4K），随后解冻 M1，并为余下步数新建 AdamW 和余弦调度器（8K）。`training.objective.proj_warmup_steps` 优先，设为 0 直接解冻，设为 `null` 时取 `round(training.loop.total_steps × training.objective.proj_warmup_ratio)`。 |
| `stage_a` | 固定写入端，按 `training.data.length_curriculum` 的 4K → 16K → 32K 适配含证据展开的阅读视图，同时训练零展开与原生阅读。 |
| `stage_b` | 按跳序学习路由与覆盖停机。教师展开占前 `training.objective.b1_ratio` 比例的步数（默认 40%），自选概率随后线性增至 `max_self_prob`（默认 0.8），并混入空证据 Easy 样本。 |
| `stage_b_explicit` | 从 A 分支训练 M5 输出文本动作。E-Direct 由证据生成动作，E-CoT 读取校验过的教师轨迹。动作中的段号从 1 开始，打包时重映射为块号。 |
| `stage_c` | 解冻写入端，软门控温度从 1.0 退火至 0.4。QA 用 GradCache 重算证据和难负例，零展开正则重算所有块，原生样本直接训练 M5。 |

`training.objective` 中的 `qa_ratio`、`zero_expand_ratio`、`anchor_ratio` 调节三个阅读任务的微批比例，默认分别为 0.60、0.25、0.15。Stage C 的 `training.objective.attribution_control` 可取 `full`、`c1_frozen_comp`、`c2_no_route_grad`、`c3_single_step_q`、`c4_route_only`、`c4_soft_gate_only`。`model.lora.encoder.dropout` 默认为 0，启用时 GradCache 保存并重放写入端的逐块随机状态。

```bash
export CUDA_VISIBLE_DEVICES=0,1
bash "$scripts/train.sh" --config configs/v3_3_1/stage0.json --run-id writer
ckpt=artifacts/v3-3-1/writer/train/checkpoints/global_step_1000/state.pt
CUDA_VISIBLE_DEVICES=0 bash "$scripts/prepare_bucket.sh" --input "$data/gold/qa.jsonl" \
  --checkpoint "$ckpt" --output "$data/train/qa.jsonl"
CUDA_VISIBLE_DEVICES=0 bash "$scripts/prepare_bucket.sh" --input "$data/gold-heldout/qa.jsonl" \
  --checkpoint "$ckpt" --output "$data/dev/qa.jsonl"
bash "$scripts/train.sh" --config configs/v3_3_1/stage_a.json --run-id reader --init-checkpoint "$ckpt"
# 若 reader 在第 200 步保存后中断
bash "$scripts/train.sh" --resume --checkpoint artifacts/v3-3-1/reader/train/checkpoints/global_step_200
```

`prepare_bucket.sh` 接受 Stage 0 或 Stage A checkpoint，须按不同压缩倍率独立分桶输出（推荐 Stage A 后用 Stage A checkpoint 重跑分桶再训 Stage B/C）。零展开贪心答案非空且精确命中、去重后至多一个支撑段、`coarse_confidence` 至少为 0.5、`coarse_margin` 至少为 0.3 时标为 Easy，其余标为 Hard。去掉末尾 EOS 后，前者取生成词元概率的几何平均值，后者取各位置最高与次高概率差的最小值。加 `--ecot` 时，在 4K–16K 上由冻结教师生成简短轨迹，仅保留展开段与证据一致、最终答案匹配的样本，另存并指定为显式分支的 `training.data.qa_path`。Pure-LOO 轨道可直接对归因后的 JSONL 分桶。

每个运行根据 `training.run` 保存 `<output_root>/<run_id>/plan/config.json`。训练目录 `train/` 下有 `train.log`、`status.json`、`metrics.jsonl` 与 `checkpoints/global_step_<step>/state.pt`。新阶段通过 `--init-checkpoint` 继承前一阶段的方法权重。中断后对本运行最新完整 checkpoint 使用 `--resume --checkpoint`，恢复优化器、调度器、每个 rank 的 RNG、混合游标和原 SwanLab run。保留最近 `training.loop.save_total_limit` 个 checkpoint。

`training.data.max_train_samples` 和 `training.data.max_dev_samples` 分别限制各池的样本数。QA 验证使用 Stage A 课程的最终预算，或 Stage B、B-Explicit、C 的 `training.data.max_context_tokens`。QA 与原生保底生成共用 `training.dev.max_new_tokens`。验证在 `training.loop.dev_every` 指定的步间隔及最后一步分片执行，按实际样本汇总损失、EM/F1、写入秩与块间余弦、逐跳 Recall@1/4、停机、ECR、强制零展开与原生阅读准确率。SwanLab 项目默认为 `latent-working-memory-v3.3`，横轴使用真实 optimizer step。设置 `training.swanlab.tracking=false` 仍会逐步保存本地指标。单进程入口为 `training.train.train(plan_dir, device="cpu")`。

## 推理与计量

```python
import torch

model.eval()
with torch.inference_mode():
    memory = model.prefill_memory(chunks, system_ids)
    result = model.read_loop(memory, question_ids, max_new_tokens=32)
```

同一份 memory 可用于同一模型版本下的多个问题。每个问题从零展开开始，`expansions` 依次记录每轮新增的块。显式分支用 `prefill_memory(..., explicit=True)` 生成带编号的粗块，再调 `explicit_read_loop`，返回答案文本和动作终止状态。解码采用贪心选词，每个生成步重算当前短后缀。

ECR 分子为原历史 token 数。分母按本次视图计算，包含系统前缀、可见的包裹 token 和编号、未展开的粗块、展开原文及其续块头。问题、latent token 和生成答案属于读取后缀。ephemeral sink 的 KV 在块预填后丢弃，分母按保留的 KV 和记忆结束 token 计数。`model.expansion` 的展开数和最低 ECR 约束当前问题的选择。`compute.max_cached_expanded` 限制可跨次复用的原文 KV 数，超出容量的块再次读取时会局部重算。
