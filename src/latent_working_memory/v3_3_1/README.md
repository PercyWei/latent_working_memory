# 20261202_记忆耦合隐式循环阅读

创建时间：20261202 16:58:32 Asia/Shanghai

最后修订时间：20261202 23:35:00 Asia/Shanghai

同一个 Qwen3 基座挂载两套 PEFT LoRA。写入端把每个块独立编码为 `m` 个连续向量。读取端在生成答案前，按轮决定是否展开原文。模块编号、训练轨道和损失定义见[架构规范](../../../notes/v3-3/memory_coupled_latent_loop/20261201_02_architecture_and_modules.md)与[训练方案](../../../notes/v3-3/memory_coupled_latent_loop/20261201_03_training_plan.md)；各阶段数据构造逻辑见[数据构造说明](preparation/README.md)，独立入口脚本与命令行用法见[运行指南](scripts/README.md)。

| 文件 | 职责 |
| --- | --- |
| `config.py` | 实验配置及 JSON 读写。模型配置选择 `encoding_mask_type`（`chunk_independent` / `contextualized`）、M2、M4、M8 和读出范围。`router_layers` 从零编号，默认为最后一层。 |
| `chunking.py` | 每次切分一个文档或会话。输入段落保留原文分隔符。`continuation_header` 传入由同一 tokenizer 编码的短标题或会话日期头。`pack_multihop` 用连续的多跳样本序号控制分散比例，返回重排后的块和从零编号的证据集合。 |
| `modules.py` | M2 汇聚、M3 投影、M4 边界、M6–M9 控制器。`num_latent_tokens=0` 时读取问题末位。 |
| `attention.py` | 每层缓存经 `k_norm` 的 Pre-RoPE key 和 value。私有 sink 在局部因果预填后移除。短后缀按紧凑位置读取所有可见键，使用 FP32 logits 计算门控与路由。 |
| `model.py` | 阶段前向、隐式循环与显式动作解码。原文以 CPU int32 保留。常驻粗 KV、按需展开的 LRU 缓存及双塔路由所需的粗向量由会话持有。 |
| `losses.py`、`engine.py` | 监督损失、粗向量有效秩与块间相似度、verl 优化器、Stage C GradCache、分布式梯度归约与 checkpoint。 |
| `preparation/` | 构造 LM 与 QA 池、BM25 召回、Pure-LOO 教师归因、零展开分桶与 E-CoT 动作校验。 |
| `training/` | 计划与启动、可恢复混合采样、在线分片验证、SwanLab 和本地逐步指标。 |
| `scripts/` | 按任务拆分的独立入口：`prepare_stage0.sh`、`prepare_qa_pool.sh`、`prepare_loo.sh`、`prepare_bucket.sh` 与 `train.sh`。 |

## 准备数据

独立入口脚本位于 `src/latent_working_memory/v3_3_1/scripts/`（完整示例见[运行指南](scripts/README.md)）。以下命令从仓库根目录运行，默认 tokenizer 和基座位于 `~/models/Qwen3-4B-Instruct-2507`。准备 LM、QA 池后即可训练 Stage 0，再用它的 checkpoint 为后续阶段分桶。模板的示例预算为各阶段 1,000 步，注意力路由读取从零编号的第 17、26、32 层。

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

- **LM** 每行含 `id`、`source`、`split`、`paragraphs`、`token_count` 及可选的 `title`。使用无标注 FineWeb／Wikipedia train，自然段按目标 tokenizer 计数。每个会话独占一行，可将会话编号与日期写入 `title`，供续块复用。另取文档级隔离的数据供 `dev_lm_path` 使用。
- **QA** 保存原生段落和维基干扰段的 `{title, text}`、问题、答案与别名、原生段落数、从零编号的 `supporting_indices` 和 `hop_order`。构造阶段保留段落级标注，训练时再按长度课程打包、分散多跳证据并映射块号。MuSiQue-dev-ext 独立构造，维基文章按标题固定预留 10% 供 dev-ext 扩长。可选的 `--train-pool` 还会从新增干扰段中排除训练 QA 的原生标题，并核对题目 ID。在线验证可使用从 train 留出的独立题目，正式 MuSiQue dev／dev-ext 单独保留。
- **原生保底** 使用独立的 `anchor.jsonl`。每行含 `split`、`question`、`answer`，可附 `id`、`answer_aliases`。需要原生上下文的指令将正文放在 `question` 中。

无标注 QA 通过 `prepare_qa_pool.sh --source unlabeled` 准备，原生段落为 `{title, text}`。`prepare_loo.sh` 在 2K–16K 的上下文上缓存教师 KV，依真值答案的留一似然差及冗余双段屏蔽得到段落级 `loo_scores` 和证据；设置多卡 `CUDA_VISIBLE_DEVICES=0,1` 时自动通过 `torchrun` 分片并在末尾合并，中断后用相同命令恢复：

```bash
CUDA_VISIBLE_DEVICES=0,1 bash "$scripts/prepare_loo.sh" \
  --input "$data/gold/qa.jsonl" --output "$data/loo.jsonl"
```

## 训练与恢复

[五个配置模板](../../../configs/v3-3-1/) 采用 BF16 Qwen3-4B、每 512 tokens 对应 16 个粗 token、私有 sink 和注意力路由。先在配置中填写本地训练与验证池路径。每个 optimizer step 在每张卡上累积 8 个微批，每个微批 1 个样本。标准 attention 使用 FlashAttention 2，方法参数和累积梯度为 FP32。

| 阶段 | 数据与更新 |
| --- | --- |
| `stage0` | 全局累积监督 token 的默认目标占比为 NTP 82%、AE 18%。前 `N₀₁` 步训练 M2–M4 的粗边界与投影（4K），随后解冻 M1，并为余下步数新建 AdamW 和余弦调度器（8K）。`stage0_proj_warmup_steps` 优先，设为 0 直接解冻，省略时取 `round(total_steps × stage0_proj_warmup_ratio)`。 |
| `stage_a` | 固定写入端，按 4K → 16K → 32K 适配含证据展开的阅读视图，同时训练零展开与原生阅读。 |
| `stage_b` | 按跳序学习路由与覆盖停机。前 40% 步数教师展开，之后自选概率线性增至 0.8，并混入空证据 Easy 样本。 |
| `stage_b_explicit` | 从 A 分支训练 M5 输出文本动作。E-Direct 由证据生成动作，E-CoT 读取校验过的教师轨迹。动作中的段号从 1 开始，打包时重映射为块号。 |
| `stage_c` | 解冻写入端，软门控温度从 1.0 退火至 0.4。QA 用 GradCache 重算证据和难负例，零展开正则重算所有块，原生样本直接训练 M5。 |

`qa_ratio / zero_expand_ratio / anchor_ratio` 调节三个阅读任务的微批比例，默认分别为 0.60、0.25、0.15。Stage C 的 `attribution_control` 可取 `full`、`c1_frozen_comp`、`c2_no_route_grad`、`c3_single_step_q`、`c4_route_only`、`c4_soft_gate_only`。默认关闭 M1 dropout，启用时 GradCache 保存并重放写入端的逐块随机状态。

```bash
export CUDA_VISIBLE_DEVICES=0,1
bash "$scripts/train.sh" --config configs/v3-3-1/stage0.json --run-id writer
ckpt=artifacts/v3-3-1/writer/train/checkpoints/global_step_1000/state.pt
CUDA_VISIBLE_DEVICES=0 bash "$scripts/prepare_bucket.sh" --input "$data/gold/qa.jsonl" \
  --checkpoint "$ckpt" --output "$data/train/qa.jsonl"
CUDA_VISIBLE_DEVICES=0 bash "$scripts/prepare_bucket.sh" --input "$data/gold-heldout/qa.jsonl" \
  --checkpoint "$ckpt" --output "$data/dev/qa.jsonl"
bash "$scripts/train.sh" --config configs/v3-3-1/stage_a.json --run-id reader --init-checkpoint "$ckpt"
# 若 reader 在第 200 步保存后中断
bash "$scripts/train.sh" --resume --checkpoint artifacts/v3-3-1/reader/train/checkpoints/global_step_200
```

`bucket` 以零展开贪心答案的 EM、置信度与跳数标记 Easy／Hard。默认要求每个生成 token 的概率几何平均值至少为 0.5、命中答案且至多一跳，才标记 Easy。加 `--ecot` 时，在 4K–16K 上由冻结教师生成简短轨迹，仅保留展开段与证据一致、最终答案匹配的样本，另存并指定为显式分支的 `qa_path`。Pure-LOO 轨道可直接对归因后的 JSONL 分桶。

每个运行保存 `<output_root>/<run_id>/plan/config.json`。训练目录 `train/` 下有 `train.log`、`status.json`、`metrics.jsonl` 与 `checkpoints/global_step_<step>/state.pt`。新阶段通过 `--init-checkpoint` 继承前一阶段的方法权重。中断后对本运行最新完整 checkpoint 使用 `--resume --checkpoint`，恢复优化器、调度器、每个 rank 的 RNG、混合游标和原 SwanLab run。最近 `save_total_limit` 个 checkpoint 保留。

`max_train_samples` 和 `max_dev_samples` 分别限制各池的样本数。QA 验证固定使用最终上下文预算。验证在 `dev_every` 及最后一步对配置的 dev 池分片，按实际样本汇总损失、EM/F1、写入秩与块间余弦、逐跳 Recall@1/4、停机、ECR、强制零展开与原生阅读准确率。SwanLab 项目为 `latent-working-memory-v3.3`，横轴使用真实 optimizer step。`tracking="disabled"` 时仍逐步保存本地指标。单进程入口为 `training.train.train(plan_dir, device="cpu")`。

## 推理与计量

```python
import torch

model.eval()
with torch.inference_mode():
    memory = model.prefill_memory(chunks, system_ids)
    result = model.read_loop(memory, question_ids, max_new_tokens=32)
```

同一份 memory 可用于同一模型版本下的多个问题。每个问题从零展开开始，`expansions` 依次记录每轮新增的块。显式分支用 `prefill_memory(..., explicit=True)` 生成带编号的粗块，再调 `explicit_read_loop`，返回答案文本和动作终止状态。解码采用贪心选词，每个生成步重算当前短后缀。

ECR 分子为原历史 token 数。分母按本次视图计算，包含系统前缀、可见的边界和编号、未展开的粗块、展开原文及其续块头。问题、latent token 和生成答案属于读取后缀。被丢弃的私有 sink 或粗块起始 KV 不占分母。展开数和最低 ECR 约束当前问题的选择。`max_cached_expanded` 限制可跨次复用的原文 KV 数，超出容量的块再次读取时会局部重算。
