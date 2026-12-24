# 20260904_ICAE 复现

创建时间：20260904 10:13:57 Asia/Shanghai

最后修订时间：20261224 16:11:06 Asia/Shanghai

[环境准备](#一环境准备) · [原论文复现](#二原论文复现) · [通用功能](#三通用功能)

## 一、环境准备

推理默认以 BF16 加载模型权重，关闭模型级自动混合精度（autocast）。注意力使用 FlashAttention 2。

在 Linux x86-64 GPU 服务器的项目根目录运行以下命令，创建或更新独立的 ICAE v2 环境。Qwen3 自行训练和 Mistral 公开权重评估共用该环境。

- **GPU 依赖**：Python 3.11、PyTorch `2.8.0+cu128`、FlashAttention `2.8.3`。安装脚本使用与 Torch 2.8、CUDA 12 和 C++11 ABI（`TRUE`）匹配的预编译 wheel。
- **训练依赖**：Transformers `4.57.3`、PEFT `0.18.0`、Accelerate `1.10.1`、Datasets `3.6.0` 和 [Cut Cross-Entropy `25.9.3`（固定官方提交 `3de376c`）](https://github.com/apple/ml-cross-entropy/tree/3de376c106a1916bc5e1b619f9c77c87a461ee1c)。CCE 使用 Torch 2.8 配套的 Triton 3.4，不安装其 Transformers 扩展。[完整依赖](requirements-eval.txt)
- **CCE wheel**：安装前将 `cut_cross_entropy-25.9.3-py3-none-any.whl` 放入服务器 `~/wheels/`，安装器直接读取本地文件，无需为 CCE 连接 GitHub。若设置了 `UV_FIND_LINKS`，则放入其指定目录。其余依赖沿用现有镜像与本地 wheel。

首次准备 CCE wheel 时，在可访问 GitHub 的机器上从固定提交构建，再将产物复制到服务器的 `~/wheels/`：

```bash
git clone https://github.com/apple/ml-cross-entropy.git /tmp/icae-cce
git -C /tmp/icae-cce checkout 3de376c106a1916bc5e1b619f9c77c87a461ee1c
uv build --wheel --out-dir ~/wheels /tmp/icae-cce
```

服务器安装或更新环境：

```bash
bash reproductions/setup_eval_env.sh icae
source ~/envs/icae-v2/bin/activate
```

环境位置、uv 镜像配置与激活方式见[评估环境](../README.md#评估环境)。

## 二、原论文复现

本项目采用 [In-context Autoencoder（ICAE）](https://arxiv.org/abs/2307.06945) 的官方 v2 实现。作者基于 Mistral-7B-Instruct-v0.2 发布了预训练与指令微调两个阶段的权重。源码与项目适配见 [UPSTREAM.md](UPSTREAM.md#icae-v2)。

两个阶段均冻结基座模型与 Reader，训练 Writer 的 LoRA 和记忆嵌入。

| 阶段 | 训练目标 |
|---|---|
| `pretrained` | 将正文压缩为记忆，再由 Reader 重建原文；官方代码也支持混入后文续写目标 |
| `finetuned` | 从预训练权重继续训练，使用“正文、指令或问题、答案”，让 Reader 根据记忆完成任务 |

### 2.1 模型下载

下载 [Mistral-7B-Instruct-v0.2](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2) 基座与 tokenizer，以及 [ICAE v2](https://huggingface.co/sggetao/icae) 两个阶段的公开权重。`hf` CLI 安装方式见[复现总说明](../README.md#模型下载约定)。

```bash
# Mistral 基座和 tokenizer
hf download mistralai/Mistral-7B-Instruct-v0.2 \
  --local-dir ~/models/Mistral-7B-Instruct-v0.2

# ICAE v2 预训练与指令微调权重
hf download sggetao/icae mistral_7b_pretrained_icae.safetensors mistral_7b_ft_icae.safetensors \
  --local-dir ~/models/reproductions/icae
```

### 2.2 自行训练 ICAE v2

- **基座与权重**：下例使用 Qwen3-4B-Instruct-2507 的基座与 tokenizer。指令微调加载第一步在同一 Qwen 基座上训练的 ICAE 权重，LoCoMo 评估加载第二步的微调权重。训练与评估共用 LoRA rank 512。
- **并行与批量**：目标硬件为双卡 A100 40 GB。默认每卡训练和验证各处理 1 篇正文，双卡梯度累积 128 次，全局有效 batch 为 256。若每卡训练可以容纳 2 篇，传 `--per-device-train-batch-size 2` 即自动改为累积 64 次。验证微批可独立调整。
- **优化配置**：训练采用 BF16、FlashAttention 2 和 AdamW。学习率、更新步数、全局批量、warmup 和梯度裁剪参考论文附录 A 的 Llama 实验。作者报告 AE 与 LM 联合预训练的效果优于单目标，AE 权重在 0.4–0.6 时最佳。实际预训练推荐显式传 `--lm-ratio 0.5`，代码默认值保持 `0.0`。该参数控制尝试续写的概率，续文过短等条件会回到重建目标。[论文 §3.2.2](https://arxiv.org/html/2307.06945v4#S3.SS2.SSS2) · [附录 A](https://arxiv.org/html/2307.06945v4#A1)

**训练数据准备**

在项目根目录按需选择一条下载命令。`hf` CLI 安装方式见[复现总说明](../README.md#模型下载约定)。

- **The Pile** 从[社区镜像 `xvjiarui/pile`](https://huggingface.co/datasets/xvjiarui/pile/tree/main) 下载到 `data/raw/the-pile`，保留原始 JSONL 压缩分片。默认下载 `train/*.jsonl.zst`，加 `--with-val` 可同时下载 `val.jsonl.zst`。脚本启用 [Xet 高性能并行下载](https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables#hf_xet_high_performance)。
- **PwC** 从[作者仓库 `sggetao/PwC`](https://huggingface.co/datasets/sggetao/PwC/tree/main) 下载 `PwC_train.jsonl` 和 `PwC_test.jsonl` 到 `data/raw/pwc`。

```bash
# 下载 The Pile 全部训练分片及 PwC 训练集和测试集
bash reproductions/icae/scripts/download_data.sh

# 只下载 The Pile 的一个训练分片和验证集
bash reproductions/icae/scripts/download_data.sh --dataset pretrain --pile-include "train/00.jsonl.zst" --with-val

# 只下载 PwC
bash reproductions/icae/scripts/download_data.sh --dataset finetune

# 自定义原始数据根目录
bash reproductions/icae/scripts/download_data.sh --raw-root ~/datasets/raw
```

在项目根目录用 ICAE 环境运行清洗命令。若下载时指定了 `--raw-root`，清洗时用 `--input` 指向对应的 The Pile 目录或 PwC 训练文件。两种模式都保留原始文本，过滤缺失、空或纯空白字段。指定 `--model-path` 时，再使用本地基座 tokenizer 排除正文为零 token 的样本。

```bash
python -m reproductions.icae.prepare_data pretrain --model-path ~/models/Qwen3-4B-Instruct-2507
python -m reproductions.icae.prepare_data finetune --dev-ratio 0.05 --seed 42 \
  --model-path ~/models/Qwen3-4B-Instruct-2507
```

| 模式 | 默认输入 | 默认输出目录 |
|---|---|---|
| `pretrain` | `data/raw/the-pile/train/*.jsonl.zst` 和可选的 `data/raw/the-pile/val.jsonl.zst` | `data/reproductions/icae/pretrain/` |
| `finetune` | `data/raw/pwc/PwC_train.jsonl` | `data/reproductions/icae/finetune/` |

两种模式都在输出目录写入 `train.jsonl`，有验证集时另写 `dev.jsonl`。可用 `--output` 指定其他目录，例如试整理时使用 `pretrain --max-samples 1000 --output /tmp/icae-pretrain-1k`。

- `pretrain` 流式解压分片，每篇输出一行 `{"text": ...}`。`--input` 可指定含 `train/` 的根目录或单个训练分片，`--max-samples` 限制每个划分写出的有效样本数。
- `finetune` 提取 `input`、`prompt`、`answer`。`--dev-ratio` 默认为 0，指定正比例时按正文抽样划分验证集。相同正文的所有指令共用划分，`--seed` 默认为 42。官方 `PwC_test.jsonl` 留作测试。

下表按原始数据逐条统计，包含空字段。长度为 Qwen3-4B-Instruct-2507 tokenizer 对完整字段文本的分词数，不含聊天模板或额外的特殊 token。

| 字段 | 长度范围（token） | 平均长度（token） |
---|---:|---:|
| The Pile 验证集（214,670） |
| 正文 `text` | 0–1,208,908 | 1,585.99 |
| PwC 训练集 / 测试集（241,564 / 18,146） |
| 正文 `input` | 126–802 / 198–917 | 469.98 / 494.40 |
| 指令 `prompt` | 4–63 / 4–49 | 12.72 / 12.91 |
| 答案 `answer` | 1–590 / 0–467 | 46.66 / 47.55 |

**训练参数**

| 训练脚本参数 | 用途与默认值 |
|---|---|
| `--model-path` | 必填，本地基座模型与 tokenizer 目录 |
| `--train-file` | 必填，当前阶段的训练集文件路径，支持 JSON 和 JSONL |
| `--validation-file` | 可选，当前阶段的验证集文件路径，支持 JSON 和 JSONL |
| `--output-dir` | 必填，当前阶段的训练输出目录 |
| `--checkpoint` | 指令微调必填，用于初始化微调的预训练 ICAE 权重文件（`.safetensors`） |
| `--fixed-mem-size` | 每块的记忆槽数，默认 `128`，须为 2 的幂。微调及评估沿用预训练设置 |
| `--mean-compression-rate` | 目标压缩率，默认 `4`，表示每个记忆槽平均对应 4 个正文 token。微调及评估沿用预训练设置 |
| `--model-max-length` | Writer 的正文 token 上限，默认 `5120`。预训练随机截取超长训练文本；预训练验证和指令微调使用正文开头。Reader 输入仍须放入基座窗口 |
| `--lm-ratio` | 仅预训练，采样后文续写目标的概率，默认 `0.0`，推荐训练显式传 `0.5`。预训练验证始终使用重建目标 |
| `--num-train-epochs` | 训练轮数，默认 `1`，仅在 `--max-steps -1` 时生效 |
| `--max-steps` | 优化器更新总步数，预训练默认 `200000`，指令微调默认 `30000`；设为 `-1` 时按训练轮数执行 |
| `--learning-rate` | 学习率，预训练默认 `1e-4`，指令微调默认 `5e-5` |
| `--per-device-train-batch-size`、`--per-device-eval-batch-size` | 每卡训练和验证的正文数，均默认 `1` |
| `--gradient-accumulation-steps` | 默认 `256 // (WORLD_SIZE × per_device_train_batch_size)`，须能整除。显式指定时，全局批量为训练进程数、每卡训练批量与累积步数三者的乘积 |
| `--optim` | CUDA 默认 `adamw_torch_fused`，也支持 `adamw_torch`。A100 允许 FP32 矩阵乘使用 TF32 |
| `--writer-gradient-checkpointing` / `--no-writer-gradient-checkpointing` | 默认开启 Writer 非重入梯度检查点，以反向重算降低激活显存；显存充足时可显式关闭。Reader 训练时始终开启 |
| `--dataloader-num-workers`、`--pin-memory` / `--no-pin-memory` | 每进程数据加载 worker 数默认 `0`，CUDA 默认开启固定内存 |
| `--streaming` | 顺序读取本地训练 JSONL，用 1,000 篇正文的缓冲区打乱数据，循环供给至正数 `--max-steps`。验证集仍用有限长度数据集。单个 JSONL 每个 rank 最多一个读取 worker。续训会从流开头跳过已消费的微批 |
| `--logging-steps`、`--eval-steps` | 每隔多少个 optimizer step 记录训练指标（默认 `10`）或验证（默认 `0`）。提供 `--validation-file` 时总会计算最终验证 loss；指定正数 `--eval-steps` 可追加周期验证 |
| `--warmup-steps` | 学习率预热的优化器更新步数，默认 `300` |
| `--max-grad-norm` | 梯度裁剪范数上限，默认 `2.0` |
| `--save-steps` | 每隔多少个优化器更新步保存一次训练断点，默认 `500` |
| `--seed` | 随机种子，默认 `42` |

**SwanLab 与本地曲线**

训练默认使用 `--swanlab-mode online`、`--swanlab-project icae-reproduction` 和 `--swanlab-group icae_<stage>`。预训练和指令微调分别归入 `icae_pretrained` 和 `icae_finetuned`。在线模式从仓库根目录的 `.env` 读取 `SWANLAB_API_KEY`，仅在该文件不存在时使用同名环境变量。可重复传入 `--swanlab-tag`，也可用 `--swanlab-run-id` 指定身份。

`--swanlab-mode offline` 将记录保存到 `<output-dir>/swanlab/`，`--swanlab-mode disabled` 关闭 SwanLab。主进程在所有模式下都将标量写入 `<output-dir>/metrics.jsonl`。

启用 SwanLab 需要仓库根目录的 `.venv/bin/python` 及已声明的 `swanlab`、`python-dotenv`。主进程通过独立的本地进程写曲线，训练 RNG 与 SDK 隔离。支持 `define_metric` 的仓库版 SDK 在 Linux/Python 3.11 依赖 protobuf 6，ICAE 环境保留 `protobuf==4.25.8`。[SwanLab 0.10.0 发布说明](https://github.com/SwanHubX/SwanLab/releases/tag/v0.10.0) · [SDK 依赖](https://pypi.org/pypi/swanlab/0.10.0/json)

训练与验证共用一个 `job_type=train` 的 run，以输出目录名命名，自动附加 `scope:reproduction`、`method:icae-v2` 和当前阶段标签。配置记录基座、训练目标、LoRA、批量、并行与优化超参。`train` 分区记录 loss、学习率、梯度范数与 epoch，`dev/loss` 在实际验证的 step 写入。关闭梯度裁剪时省略梯度范数。在流式模式下，Trainer 的 epoch 表示当前步数占目标步数的比例。CUDA 的 `resources` 分区记录日志窗口内每次更新的平均耗时、各卡实际 Writer 正文 token 总吞吐和各卡已分配显存峰值的最大值。时间包含窗口内的验证与保存。横轴均为 optimizer step。

**训练效率与取舍**

- **正文编码**：整个微批内的全部正文段左填充后只执行一次 Writer 前向，按文档和段顺序取回记忆槽。Reader 对变长输入带掩码计算注意力。Writer 与 Reader 默认均启用非重入梯度检查点，以反向重算减少激活显存。
- **损失计算**：仅对有效监督位置使用 CCE 融合词表投影与交叉熵，不保存完整 logits，训练与验证只返回 loss。采用 `cce_exact`，关闭梯度过滤并以 FP32 累加输入梯度；冻结 Reader 权重仍保留对记忆的反向传播。
- **训练目标**：损失先对每篇的有效监督 token 求均值，再按文档等权汇总，梯度累积按窗口内的文档数归一化。融合算子、FlashAttention 2 的浮点归约以及不同批量下 LoRA dropout 的随机数顺序可能带来数值差异。
- **基座共享**：每个训练进程加载一份冻结基座，Writer 与 Reader 使用独立模块并共享权重。LoRA 只挂在 Writer 上，Reader 的损失只使用基座原词表。Qwen3-4B 按 BF16 权重估算，每卡少驻留约 7.5 GiB。
- 训练与清洗沿用上游的 `use_fast=False`。本地用同一 Qwen3 tokenizer 对 16 篇合成正文分词，slow/fast 的单线程耗时中位数约为 79/31 ms，得到相同的 49,936 个 token。正式切换仍需核对全语料的特殊标记与分词边界。双卡训练沿用现有 Trainer/Accelerate DDP。项目 v1/v2 的 verl 接入主要承担 DDP 初始化与优化器管理；ICAE 已具备这些能力，根环境的 `verl==0.8.0` 默认组合使用 Torch 2.6 / CUDA 12.4、FlashAttention 2.7.4，与 ICAE 的 Torch 2.8 / CUDA 12.8、FlashAttention 2.8.3 需要不同的二进制 wheel。ICAE 保持独立环境。

**预训练**

```bash
CUDA_VISIBLE_DEVICES=0,1 bash reproductions/icae/scripts/pretrain.sh \
  --model-path ~/models/Qwen3-4B-Instruct-2507 \
  --train-file data/reproductions/icae/pretrain/train.jsonl \
  --lm-ratio 0.5 --streaming \
  --output-dir artifacts/reproductions/icae/train/qwen3-4b-instruct-2507_pretrain_mem128-cr4
```

**指令微调**

```bash
CUDA_VISIBLE_DEVICES=0,1 bash reproductions/icae/scripts/instruction_finetune.sh \
  --model-path ~/models/Qwen3-4B-Instruct-2507 \
  --checkpoint artifacts/reproductions/icae/train/qwen3-4b-instruct-2507_pretrain_mem128-cr4/qwen3-4b-instruct-2507_pretrain_mem128-cr4.safetensors \
  --train-file data/reproductions/icae/finetune/train.jsonl \
  --output-dir artifacts/reproductions/icae/train/qwen3-4b-instruct-2507_finetune_mem128-cr4
```

- **训练产物**按阶段保存到独立的 `<output-dir>`，`<run_name>` 取该目录的末级目录名。最终权重位于 `<output-dir>/<run_name>.safetensors`，包含 Writer 的 LoRA 和记忆及控制标记嵌入。第 `<step>` 步的权重位于 `<output-dir>/checkpoint-<step>/<run_name>_step-<step>.safetensors`，同目录保存 Trainer 的续训状态。
- **恢复训练**时用相同参数和输出目录重新启动，从步数最大的断点恢复权重、优化器和步数。启用 SwanLab 的 run 会核对 `swanlab.json` 中的 project、group、job_type、tags 并沿用原 ID。续训跳过同一指标在相同步数已记录的点，保留中断前已发表的值。离线续训在同一 ID 下生成新的本地日志段。

## 三、通用功能

### 3.1 benchmark 评估

| 完整评估脚本共同参数 | 用途与默认值 |
|---|---|
| `--resume` | 在原评估命令后添加即可从同一结果目录续评 |
| `--stage` | 必填，与 checkpoint 对应的阶段，可选 `pretrained` 或 `finetuned` |
| `--model-path` | 必填，本地基座模型目录 |
| `--checkpoint` | 必填，所选阶段的本地 checkpoint 文件（`.safetensors`） |
| `--benchmark-data` | 输入数据目录，默认路径见各任务小节 |
| `--output-root` | 输出根目录，默认 `artifacts/reproductions/icae` |
| `--output-id` | 默认 `mem<fixed_mem_size>_cr<mean_compression_rate>_<task>` |
| `--batch-size-per-gpu` | 每卡批处理数，默认 `1` |
| `--fixed-mem-size` | 每块的记忆槽数，取正整数，默认 `128`，须与 checkpoint 匹配 |
| `--mean-compression-rate` | 每个记忆槽对应的平均输入 token 数，取正整数，默认 `4` |

- **运行方式**：在项目根目录使用 ICAE 环境运行。每张可见 GPU 加载一个模型副本。[环境准备](#一环境准备) · [数据下载](../../benchmarks/README.md)
- **历史压缩**：Writer 按 `ceil(输入 token 数 / (每块记忆槽数 × 平均压缩率))` 确定块数，再将历史尽量均分到各块。默认每块最多把 512 个输入 token 压成 128 个记忆 token。
- **输入与解码**：Reader 按基座 tokenizer 的聊天模板读入任务指定的系统提示、记忆和问题，从模板的回答起点贪心生成。指令微调阶段在记忆后插入 `[FT]`。
- **超窗处理**：压缩前先计算最长分段与记忆槽的总长度。超出基座窗口时整篇标记为 `writer_window_exceeded`。Reader 的提示长度加回答预算超窗时，仅跳过对应问题，记为 `model_window_exceeded`。整篇跳过时不执行 Writer 压缩或 Reader 预填充。跳过的题计入覆盖率的分母，不参与评分。
- **方法指标**：七个任务的评估入口在评分完成后将方法统计写入 `summary.json` 的 `method_metrics`。对非空正文等权统计计划记忆长度 `mean_memory_tokens` 和记忆与正文 token 数之比 `mean_retention_ratio`，包括整篇跳过的正文。仅对已作答题统计平均生成长度 `mean_generated_tokens`、触及生成上限的题数 `max_new_tokens_samples` 和比例 `max_new_tokens_rate`。
- **产物保存**：评估结果写入 `<output_root>/eval/<checkpoint_name>/<output_id>/`。`<checkpoint_name>` 取 `--checkpoint` 指向的文件名，去掉 `.safetensors` 后缀。`<output_id>` 默认值中的 `<task>` 标识评估任务，具体路径见各任务小节。

<a id="locomo-评估"></a>
<a id="31-locomo-评估"></a>

#### 1. LoCoMo

| 完整评估脚本参数 | 用途与默认值 |
|---|---|
| `--benchmark-data` | 默认 `data/benchmarks/locomo` |
| `--no-llm-as-judge` | 跳过 Judge Accuracy，只计算官方 F1 |

- **评估范围**：覆盖 10 段完整对话中类别 1–4 的 1,540 道题。[LoCoMo 评估协议](../../benchmarks/locomo/README.md)
- **推理方式**：按对话分配 GPU，每段对话历史只压缩一次。同一对话下的各题复用记忆与 Reader 前缀缓存，独立作答。
- **回答长度与评分**：每题最多生成 50 个 token。按官方规则逐题计算 F1，再对所有题目取平均。
- **产物保存**：评估结果默认写入 `<output_root>/eval/<checkpoint_name>/mem<fixed_mem_size>_cr<mean_compression_rate>_locomo/`。

```bash
CUDA_VISIBLE_DEVICES=0,1 bash reproductions/icae/scripts/eval_locomo.sh \
  --stage finetuned \
  --model-path ~/models/Mistral-7B-Instruct-v0.2 \
  --checkpoint ~/models/reproductions/icae/mistral_7b_ft_icae.safetensors \
  --batch-size-per-gpu 2
```

<a id="32-longmemeval-评估"></a>

#### 2. LongMemEval

| 完整评估脚本参数 | 用途与默认值 |
|---|---|
| `--benchmark-data` | 默认 `data/benchmarks/longmemeval` |
| `--split` | 支持 `longmemeval_s_cleaned`（默认）和 `longmemeval_oracle` |
| `--max-new-tokens` | 每题最多生成的 token 数，默认 `128` |

- **评估范围**：S 和 Oracle 使用相同的 500 道题。S 提供证据会话和干扰会话，Oracle 只提供证据会话。
- **推理方式**：相同的完整历史归到同一卡。Writer 并行压缩本批的新历史，Reader 从各题对应的记忆出发，结合提问日期并行作答。
- **输入长度**：按 Mistral tokenizer 统计，S 的历史长 113,994–125,468 个 token。使用默认记忆槽数、压缩率和回答预算时，S 和 Oracle 的全部题目均能放入 Reader 窗口。
- **自动评分**：生成全部回答后，脚本调用 `gpt-6-luna`，按官方分题型提示词逐题判定正误，汇总准确率。裁判密钥 `OPENAI_API_KEY` 可在项目根目录的 `.env` 中配置。[裁判配置与评分口径](../../benchmarks/longmemeval/README.md#问答评分)
- **产物保存**：评估结果默认写入 `<output_root>/eval/<checkpoint_name>/mem<fixed_mem_size>_cr<mean_compression_rate>_<split>/`。

```bash
CUDA_VISIBLE_DEVICES=0,1 bash reproductions/icae/scripts/eval_longmemeval.sh \
  --split longmemeval_s_cleaned \
  --stage finetuned \
  --model-path ~/models/Mistral-7B-Instruct-v0.2 \
  --checkpoint ~/models/reproductions/icae/mistral_7b_ft_icae.safetensors \
  --batch-size-per-gpu 2
```

| 独立评分代码参数 | 用途与默认值 |
|---|---|
| `--run-dir` | 必填，所选设置的结果目录 |
| `--benchmark-data` | 默认沿用生成时记录的数据目录 |
| `--resume` | 用于续评分，默认关闭 |

- **独立评分**：已有完整回答时，可在项目根环境中直接评分，无需重新运行 ICAE 推理。

```bash
uv run -m benchmarks.longmemeval.score \
  --run-dir artifacts/reproductions/icae/eval/mistral_7b_ft_icae/mem128_cr4_longmemeval_s_cleaned
```

#### 3. QASPER

| 完整评估脚本参数 | 用途与默认值 |
|---|---|
| `--benchmark-data` | 默认 `data/benchmarks/qasper` |
| `--split` | 支持 `test`（默认） |
| `--max-new-tokens` | 每题最多生成的 token 数，默认 `128` |
| `--no-llm-as-judge` | 跳过 Judge Accuracy，只计算官方 Answer F1 |

- **评估范围**：test 包含 416 篇论文、1,451 道题。[QASPER 评估协议](../../benchmarks/qasper/README.md)
- **推理方式**：按论文分配 GPU。每篇论文只压缩一次，各题复用记忆和 Reader 前缀缓存，独立作答。
- **评分口径**：在本地逐题计算官方 Answer F1。每题取各参考答案中的最高分，再对所有题目取平均。
- **产物保存**：评估结果默认写入 `<output_root>/eval/<checkpoint_name>/mem<fixed_mem_size>_cr<mean_compression_rate>_qasper_<split>/`。

```bash
CUDA_VISIBLE_DEVICES=0,1 bash reproductions/icae/scripts/eval_qasper.sh \
  --split test \
  --stage finetuned \
  --model-path ~/models/Mistral-7B-Instruct-v0.2 \
  --checkpoint ~/models/reproductions/icae/mistral_7b_ft_icae.safetensors \
  --batch-size-per-gpu 2
```

#### 4. MuSiQue-Ans

| 完整评估脚本参数 | 用途与默认值 |
|---|---|
| `--benchmark-data` | 默认 `data/benchmarks/musique` |
| `--input-variant` | `official`（默认）或 `ext`，后者在默认输出 ID 末尾追加 `_ext` |
| `--split` | 支持 `dev`（默认） |
| `--max-new-tokens` | 每题最多生成的 token 数，默认 `32` |
| `--no-llm-as-judge` | 跳过 Judge Accuracy，只计算官方 Answer F1／EM |

- **评估范围**：使用 MuSiQue-Ans v1.0 dev 的全部 2,417 道题。[数据下载与评估协议](../../benchmarks/musique/README.md#评估约定)
- **推理方式**：按题分配 GPU。Writer 压缩每题全部候选段落，Reader 从各题对应的记忆并行作答。
- **评分口径**：在本地逐题计算官方 Answer F1 和 EM，汇总总体与各推理跳数的分数。
- **产物保存**：评估结果默认写入 `<output_root>/eval/<checkpoint_name>/mem<fixed_mem_size>_cr<mean_compression_rate>_musique_<split>/`。

```bash
CUDA_VISIBLE_DEVICES=0,1 bash reproductions/icae/scripts/eval_musique.sh \
  --split dev \
  --stage finetuned \
  --model-path ~/models/Mistral-7B-Instruct-v0.2 \
  --checkpoint ~/models/reproductions/icae/mistral_7b_ft_icae.safetensors \
  --batch-size-per-gpu 2
```

#### 5. LongBench-QA

运行 `reproductions/icae/scripts/eval_longbench_qa.sh`，沿用上例的模型参数和每卡批量，省略 `--split dev`。默认评估[六个英文 QA 子集](../../benchmarks/longbench_qa/README.md)，也可用 `--subsets` 指定子集。总体 Answer F1 和 Judge Accuracy 均按子集等权平均。

#### 6. BABILong

默认评估 [BABILong](../../benchmarks/babilong/README.md) 的 `qa1 qa2 qa3` 和 `0k 8k 16k`，可用 `--tasks` 和 `--lengths` 选择其他组合。每题默认最多生成 20 个 token。下例只计算官方准确率，按有作答的任务与长度组合等权平均。

```bash
CUDA_VISIBLE_DEVICES=0,1 bash reproductions/icae/scripts/eval_babilong.sh \
  --stage finetuned --model-path ~/models/Mistral-7B-Instruct-v0.2 \
  --checkpoint ~/models/reproductions/icae/mistral_7b_ft_icae.safetensors \
  --no-llm-as-judge
```

#### 7. LongBench Pro

默认评估 [LongBench Pro](../../benchmarks/longbench_pro/README.md) 英文 `8k`、`16k` 子集。Reader 使用 `question_nonthinking`，聊天模板仅传入用户消息（`system_prompt=None`），每题最多生成 1,024 个 token。默认子集的摘要题需要本地评分模型，可用 `--embedding-model-path` 指定其目录。仅生成时加 `--skip-scoring`，准备好评分模型后在原命令中用 `--resume` 替换该选项。

```bash
CUDA_VISIBLE_DEVICES=0,1 bash reproductions/icae/scripts/eval_longbench_pro.sh \
  --stage finetuned --model-path ~/models/Mistral-7B-Instruct-v0.2 \
  --checkpoint ~/models/reproductions/icae/mistral_7b_ft_icae.safetensors
```

<a id="33-结果展示"></a>

### 3.2 结果展示

将一个或多个 `<output_root>/eval/<checkpoint_name>/` 传给 `--output-dir`，多个目录可用空格分隔或重复指定该参数。看板按 `summary.json` 中的 benchmark 及其设置或划分展示已评分的运行。每个任务直接列出两级复选框，默认全部选中。每个 checkpoint 下始终列出各运行的 `output_id` 和已选数量。子项可单独勾选。全选时点击 checkpoint 可清空该组，只选部分或未选时点击可全选。

各任务先按评估配置的训练阶段（`settings.stage`）排序，`pretrained` 排在 `finetuned` 前。同一阶段内按 checkpoint 名自然排序，同一 checkpoint 内先按每块记忆槽数（`fixed_mem_size`）、再按目标压缩率（`mean_compression_rate`）升序排列，同参数的运行按 `output_id` 自然排序。每个 checkpoint 使用一种色系。看板按全部输入目录、全部任务中的不同压缩设置预先分配深浅，参数从小到大对应从深到浅的等距色阶，只有一种设置时使用中等明度。同一 checkpoint 和设置跨任务同色，筛选时颜色保持固定。

柱图按核心指标分组，顶部图例列出所有所选运行，柱顶显示百分比分数。评分详细表、LoCoMo 记忆统计和逐题回答随勾选同步更新。清空某个任务的选择后，该任务显示选择提示。

```bash
# 查看一个 checkpoint
bash reproductions/icae/scripts/dashboard.sh --output-dir artifacts/reproductions/icae/eval/mistral_7b_ft_icae

# 比较两个 checkpoint
bash reproductions/icae/scripts/dashboard.sh --output-dir \
  artifacts/reproductions/icae/eval/mistral_7b_pretrained_icae \
  artifacts/reproductions/icae/eval/mistral_7b_ft_icae
```

LoCoMo 记忆表列出各设置的 ICAE 阶段、基座、每块记忆槽数和目标压缩率，并按对话等权汇总记忆 token 数和保留比例。展开明细可查看每段对话的正文与记忆 token 数及保留比例。

汇总指标保存在各运行的 `summary.json` 中，逐题回答、参考答案及评分保存在 `details.jsonl` 中。页面底部可对照各运行对同一道题的回答和评分。先选择任务，再选择问题。LoCoMo 可按题型和对话筛选，LongMemEval 可按题型筛选，QASPER 可按论文筛选，MuSiQue 可按推理跳数筛选，LongBench-QA 可按数据集筛选。
