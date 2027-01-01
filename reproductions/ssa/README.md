# 20261222_SSA 的 Qwen3 训练与公共问答评估

创建时间：20261222 22:40:33 Asia/Shanghai

最后修订时间：20261229 10:41:44 Asia/Shanghai

Simplified Sparse Attention（SSA）在文档中插入概括局部文本块的 gist token。两级模型还用 meta-gist 概括一组 gist。文档的原文和 gist 键值缓存（KV）都保留，模型根据当前查询选择要读的原文块。[上游来源与实现细节](UPSTREAM.md) · [公共评估协议](../../benchmarks/README.md)

## 环境与权重

从项目根目录运行[公共安装器](../README.md#评估环境)，按[固定依赖](requirements-eval.txt)创建 Python 3.12 独立环境。训练走可微注意力路径，无需编译稀疏解码内核。

```bash
bash reproductions/setup_eval_env.sh ssa
source ~/envs/ssa/bin/activate
```

## Qwen3 两阶段训练

复用 [Activation Beacon 提取的 long-llm 文件](../activation_beacon/README.md#qwen3-两阶段训练)，默认根目录为 `data/raw/long-llm`。已有这六个文件时直接运行下面的命令。示例中每个阶段只保留一个 checkpoint。

```bash
scripts=reproductions/ssa/scripts
model="$HOME/models/Qwen3-4B-Instruct-2507"
data=data/reproductions/ssa/qwen3-chunk8
out=artifacts/reproductions/ssa/train/qwen3-chunk8
chunks=(--chunk-size 8)
for stage in pt ft; do
  "$scripts/prepare_data.sh" --mode "$stage" --model-path "$model" \
    --output-dir "$data/$stage" "${chunks[@]}"
done

export CUDA_VISIBLE_DEVICES=0,1
"$scripts/train_pt.sh" --model-path "$model" --train-file "$data/pt/train.jsonl" \
  --output-dir "$out/pt" --epochs 1 "${chunks[@]}"
"$scripts/train_ft.sh" --checkpoint "$out"/pt/checkpoint-* --train-file "$data/ft/train.jsonl" \
  --output-dir "$out/ft" --epochs 1 "${chunks[@]}"
```

| 阶段 | 默认输入 | 监督范围 | 选择注意力 | 峰值学习率 |
|---|---|---|---|---|
| PT | `redpajama/train.json` | 随机取 50%–80% 作为前缀，监督剩余文本和 EOS | 关闭 | `1e-5` |
| FT | `longalpaca/train.json`、`booksum/train.16K.json`、`gpt/one_detail_{book,paper}.train.16K.json`、`needle/train.16K.json`，另取至多 5,000 条 RedPajama 回放 | 对话只监督各轮助手正文和 EOS，回放沿用 PT | 第 1 层起开启 | `5e-6` |

- 数据准备支持 JSON 数组和 JSONL。用 `--train-file path1 'path2[500]'` 指定来源，`[N]` 取该文件通过筛选的前 N 条，`--max-samples` 限制总数。对话使用 Qwen3 聊天模板，`conversations` 接受 `from/value` 或 `role/content`。压缩前缀到首轮用户正文末尾，后续对话保留原样。原始内容不能含三个 gist 标记。
- 默认按插入 gist 前的分词长度筛选 7,000–20,000 token。可设 `--min-length`、`--max-length`、`--prefix-ratio-min`、`--prefix-ratio-max` 和 `--seed`。每个目录生成 `train.jsonl`（`input_ids`、`labels`、`length`）和 `preparation.json`，其中 `max_augmented_length` 是插入后的实际最大长度。两级分块可用 `chunks=(--chunk-size 4 4 --meta-gist 1)`，准备、两阶段训练和评估保持一致。
- 脚本用 `torchrun` 启动。双卡默认每卡 `--batch-size 1 --grad-accum 4`，全局 batch 为 8。CUDA 下由 FSDP 管理精度，双卡全分片，主权重、梯度归约和 RoPE 频率使用 FP32，前向和反向计算使用 BF16。默认启用非重入梯度检查点，关闭全局 autocast。直接用 Python 单进程运行时以 FP32 训练。CUDA 训练保存 BF16 权重，CPU 训练保存 FP32 权重。
- 单级训练在 CPU 左填充，每批按实际 gist 位置生成紧凑元数据。PT、FT 第 0 层和 FT 其余层的前缀使用 FlexAttention，CUDA 首次调用时编译。FT 后缀每次处理至多 512 个查询，逐头选择后在共享 KV 头的组内取并集，再展开为 token 掩码。单级训练无需构造整张 `L × L` 掩码。两级训练保留四维掩码，FT 参考路径跨层复用位置索引，只读取当前查询块的掩码行。
- 默认 `--optimizer adamw`，全部参数在 CUDA 上时使用 fused AdamW。显存吃紧时可用 `--cpu-offload --grad-accum 1` 将 FSDP 分片参数、梯度及优化器状态卸载至 CPU。卸载模式不支持梯度累积，显式指定或自动推算的 `grad_accum > 1` 都会报错。CPU 或卸载模式使用 `foreach=False`。可选 `--optimizer adafactor`。两者默认 `--weight-decay 0.1`，偏置、归一化层参数及其他低于二维的参数免衰减。
- 默认 `--sink-size 3 --num-previous-chunks 1`，FT 可用 `--top-k K` 或 `--top-p P`。学习率预热 5% 后按余弦衰减。可用 `--steps N` 指定更新次数。`--output-dir` 下记录 `metrics.jsonl`、`training_summary.json`，最后一步及每隔 `--save-steps N` 步保存模型和分词器到 `checkpoint-<step>/`。`--save-total-limit` 默认为 1。

### SwanLab 训练记录

默认 `--swanlab-mode online`，项目为 `ssa-reproduction`。项目根目录有 `.env` 时只从中读取 `SWANLAB_API_KEY`，否则从环境变量读取，不使用已保存的登录凭据。`--swanlab-mode offline` 仅在本地记录，`--swanlab-mode disabled` 关闭追踪，两者均无需密钥。

rank 0 按优化器步数追加 `train/*` 和 `resources/*`，记录单步与累计耗时，CUDA 另记各卡峰值显存的最大值。启用追踪时，`--resume` 和 `--resume-from` 都需要原输出目录的 `swanlab.json`，在线续训沿用原工作区和 run ID。

已完成的训练可从 `metrics.jsonl` 补传，配置取自已有的 `training_summary.json`。补传会新建 run 并更新 `swanlab.json`。FT 时改用 `$out/ft` 和 `--stage ft`，`--tags` 按实际优化器填写。

```bash
PYTHONPATH=src python -m reproductions.tracking --output-dir "$out/pt" \
  --method ssa --stage pt --tags optimizer:adamw
```

### 断点续训

PT 和 FT 均可在首次启动时加 `--save-steps 100`，每 100 步保存一次。中断后沿用原命令，追加 `--resume` 自动选择输出目录中步数最大的完整断点，或追加 `--resume-from "$out/pt/checkpoint-100"` 指定同阶段断点。两者互斥。请保持初始模型、数据及顺序、进程数、分片方式、优化器、训练参数和总步数一致。缺少完整断点或配置不符时会报错。续训会清除 `metrics.jsonl` 的残行和断点之后的记录，从下一步追加。

中间断点的 `trainer_state.json` 记录训练配置、下一微批位置和累计耗时。`training_state.pt` 或各进程的 `training_state_rank<rank>.pt` 保存 FP32 参数、优化器和随机数状态。最终 `checkpoint-<step>/` 只保存模型和分词器。

FSDP 只保留一套续训分片。每次保存（包括最后一步）前先清除旧分片和完成标记，保留上限内的模型和分词器仍可使用。若在清除后、新断点写完前中断，当前目录可能没有可续训的断点。

## 官方 Qwen2 权重

```bash
export CUDA_VISIBLE_DEVICES=0
root="$HOME/models/reproductions/ssa"
name=GSA-FT-Qwen2-7B-Instruct
hf download "gist-sparse-attention/GSA-FT-Qwen2-7B-Instruct-chunk8" --local-dir "$root/$name-chunk8"
hf download "gist-sparse-attention/GSA-FT-Qwen2-7B-Instruct-chunk16" --local-dir "$root/$name-chunk16"
hf download "gist-sparse-attention/GSA-FT-Qwen2-7B-Instruct-chunk4-chunk4" --local-dir "$root/$name-chunk4-chunk4"
hf download "gist-sparse-attention/GSA-FT-Qwen2-7B-Instruct-chunk8-chunk4" --local-dir "$root/$name-chunk8-chunk4"
```

按需下载对应的 [官方 checkpoint](https://huggingface.co/collections/gist-sparse-attention/ssa)。评估只从 `--checkpoint` 指定的本地目录加载模型、分词器和模板。请显式匹配分块参数。

| 目录名后缀 | 参数 | 默认设置名 |
|---|---|---|
| `chunk8` | `--chunk-size 8`（默认） | `chunk8_head` |
| `chunk16` | `--chunk-size 16` | `chunk16_head` |
| `chunk4-chunk4` | `--chunk-size 4 4 --meta-gist 1` | `chunk4-4_head` |
| `chunk8-chunk4` | `--chunk-size 8 4 --meta-gist 1` | `chunk8-4_head` |

## 运行七项评估

评估从本地 `config.json` 自动识别 Qwen2 或 Qwen3。稀疏单步解码首次使用时由 PyTorch 和 Ninja 编译，需要与 PyTorch 匹配的 CUDA 12.8 工具链和 C++ 编译器。`zcy-memory2` 上的 `nvcc 13.0` 与 `torch==2.8.0+cu128` 不匹配，可用以下参考路径评估 Qwen3，或切换到 CUDA 12.8 后使用默认稀疏解码。

```bash
CUDA_VISIBLE_DEVICES=0 "$scripts/eval_qasper.sh" --checkpoint "$out"/ft/checkpoint-* \
  "${chunks[@]}" --attn-impl ref --prefill-kernel dense --split test --no-llm-as-judge
```

通过项目的 `bash benchmarks/scripts/download_benchmarks.sh --benchmark <任务名>` 准备所需数据。任务名与下列脚本的 `eval_` 后缀一致。LoCoMo 等示例用 `--no-llm-as-judge` 仅计算基准指标。LongMemEval 生成后自动评分，需先配置[裁判](../../benchmarks/longmemeval/README.md)。LongBench Pro 示例只生成回答，完整评分按[评分模型说明](../../benchmarks/longbench_pro/README.md)准备并去掉 `--skip-scoring`。

```bash
scripts=reproductions/ssa/scripts
args=(--checkpoint "$root/$name-chunk8" --chunk-size 8 --batch-size-per-gpu 1)
bash "$scripts/eval_locomo.sh" "${args[@]}" --no-llm-as-judge
bash "$scripts/eval_longmemeval.sh" "${args[@]}" --split longmemeval_oracle
bash "$scripts/eval_qasper.sh" "${args[@]}" --split test --no-llm-as-judge
bash "$scripts/eval_musique.sh" "${args[@]}" --split dev --no-llm-as-judge
bash "$scripts/eval_longbench_qa.sh" "${args[@]}" --no-llm-as-judge
bash "$scripts/eval_babilong.sh" "${args[@]}" --no-llm-as-judge
bash "$scripts/eval_longbench_pro.sh" "${args[@]}" --skip-scoring

bash "$scripts/eval_qasper.sh" --checkpoint "$root/$name-chunk4-chunk4" \
  --chunk-size 4 4 --meta-gist 1 --decode-select group --no-llm-as-judge
```

LongMemEval 默认使用 `longmemeval_s_cleaned`。MuSiQue-Ans v1.0 按项目约定评估完整 dev 的 2,417 题。其余基准遵循公共入口的 test 或独立评估集设置。

脚本沿用 `CUDA_VISIBLE_DEVICES`，未设置时用卡 0。每个 worker 独立加载 BF16 权重，全局 autocast 关闭。GPU 上默认启用 `--attn-impl sparse --prefill-kernel flex --decode-select head`。CPU 离线检查使用 `ref` 和 `dense`。评估使用四维 gist mask，基础掩码层在 CUDA 上使用 PyTorch SDPA，在 CPU 上使用 eager。

- `--selective` 默认开启。第 0 层服从基础 gist mask，后续层根据 gist 得分展开原文。`--no-selective` 让所有层都只用基础 mask。
- `--decode-select head` 在每个查询头做 top-k，再对共享同一 KV 头的查询头取并集。`group` 在组内求和后做一次 top-k。该选项控制单步解码，问题后缀预填沿用上游逐头选择。`--top-k K` 可指定每级的选择上限，默认按当前 KV 长度自适应。
- `--prefill-kernel dense` 用稠密 SDPA 替代 FlexAttention。`--attn-impl ref` 使用上游 PyTorch 参考实现。参考实现和关闭选择时使用 dense。长文档预填仍需构造二维掩码，显存开销随前缀长度平方增长。
- `--max-positions` 可缩小模型窗口，官方权重默认 32,768。若加 gist 的共享前缀、题目后缀和生成预算之和超过窗口，该题记录为 `skipped`，原因是 `model_window_exceeded`。全文不截断。整篇无可答问题时不创建 KV 缓存。

默认目录为 `artifacts/reproductions/ssa/eval/<checkpoint 名>/<设置名>_<基准后缀>/`。更改 top-k、窗口或选择开关做对照时用 `--output-id` 指定不同的末级目录，可用相同配置加 `--resume` 续评。

## KV 统计

每篇文档只预填一次，包含系统提示和聊天模板起始部分。LongBench Pro 仅保留用户消息。各题从只读前缀分叉，逐题贪心解码，屏蔽三个 gist 标记。CUDA 内核一次处理一题。`--batch-size-per-gpu` 控制公共调度器每批交给适配器的题数。

- `context_tokens` 单独统计正文分词长度。`raw_kv_tokens` 统计共享前缀的非 gist 位置，包含模板。`gist_tokens` 包含两级所有 gist。`total_stored_kv_tokens` 是两者之和。为使续评与原记录一致，`context` 始终描述该文档前缀需要的 KV 布局。整篇跳过时实际不分配 KV，该布局不计入存储均值。
- 对每个输出 token，取产生它的查询行，包括预测首 token 的后缀末行。只统计文档前缀。每层每个 KV 组的原文访问数为基础可见原文与实际展开原文的并集大小，gist 访问数为被打分或可见的不同 gist 数。按输出步、层、KV 组等权平均，分别得到 `accessed_raw_kv_tokens`、`accessed_gist_kv_tokens`。两者相加得到 `total_accessed_kv_tokens`。这些是逻辑位置数，同一组内重复选择只计一次。
- `summary.json` 的 `method_metrics` 对实际预填的文档等权汇总三个存储均值，对已回答题目等权汇总三个访问均值和 `mean_generated_tokens`。`max_new_tokens_samples` 和 `max_new_tokens_rate` 统计耗尽预算的题数和比例。逐题 `generation_seconds` 包括分叉、后缀预填和生成，公共文档预填独立执行。
- `mean_ecr` 是已答题的平均有效压缩比，逐题计算 `context_tokens / total_accessed_kv_tokens` 后等权平均。LongBench-QA 另用 `ecr_by_dataset` 记录各子集的均值。
