# 20261222_Activation Beacon 训练与公共问答评估

创建时间：20261222 22:22:35 Asia/Shanghai

最后修订时间：20261229 10:41:44 Asia/Shanghai

Activation Beacon 在普通 token 之间插入专用 token。每处理完一个窗口，模型保留这些位置的键和值（KV），下一窗可继续读取它们。同一正文只预填一次，各题从这份状态独立贪心生成。[源码与本地适配](UPSTREAM.md) · [公共评估说明](../../benchmarks/README.md)

## 环境与权重

从项目根目录运行[公共安装器](../README.md#评估环境)，按[固定依赖](requirements-eval.txt)创建 Python 3.12 独立环境。推理使用 BF16 权重，关闭全局 autocast。CUDA 上使用 FlashAttention 2，离线 CPU 测试自动使用 eager attention。

```bash
bash reproductions/setup_eval_env.sh activation_beacon
source ~/envs/activation_beacon/bin/activate
base="$HOME/models/reproductions/activation_beacon"
checkpoint="$base/beacon-qwen-2-7b-instruct"
hf download namespace-Pt/beacon-qwen-2-7b-instruct \
  --local-dir "$checkpoint" --exclude '*.py'
hf download namespace-Pt/beacon-qwen-2-7b-instruct-pretrain \
  --local-dir "$base/beacon-qwen-2-7b-instruct-pretrain" --exclude '*.py'
```

以上两套 Qwen2 权重可任选其一直接评估。Qwen3 从本地 Hugging Face 模型开始训练。所有模型均从本地目录加载，关闭远程代码执行。

## Qwen3 两阶段训练

从项目根目录运行。`extract_long_llm.sh` 默认从 `https://hf-mirror.com/datasets/namespace-Pt/projects/resolve/main/long-llm.tar.gz?download=true` 流式提取六个训练文件（可通过 `HF_ENDPOINT`、`--url` 或本地 `--archive /data/long-llm.tar.gz` 覆盖来源），跳过评估目录和已存在的非空文件，取齐后停止。`--output-dir` 默认为 `data/raw/long-llm`。

```bash
scripts=reproductions/activation_beacon/scripts
data=data/raw/long-llm
"$scripts/extract_long_llm.sh" --output-dir "$data"

export CUDA_VISIBLE_DEVICES=0,1
model="$HOME/models/Qwen3-4B-Instruct-2507"
out=artifacts/reproductions/activation_beacon/train
"$scripts/train_pretrain.sh" --model-path "$model" --train-file "$data/redpajama/train.json" \
  --output-dir "$out/qwen3-pretrain" --epochs 1
"$scripts/train_finetune.sh" --checkpoint "$out/qwen3-pretrain" \
  --train-file "$data/gpt/one_detail_book.train.16K.json" \
    "$data/gpt/one_detail_paper.train.16K.json" "$data/longalpaca/train.json" \
    "$data/booksum/train.16K.json" "$data/needle/train.16K.json" "$data/redpajama/train.json[5000]" \
  --output-dir "$out/qwen3-finetune" --epochs 1
```

| 阶段 | 输入与监督 | 默认长度（token） | 随机压缩倍率 | 初始学习率 |
|---|---|---|---|---|
| 预训练 | `text`，对保留的文本做下一 token 预测 | 2,400–20,000 | 2、4、8、16、32 | `5e-5` |
| 微调 | `conversations` 仅监督助手回复和结束标记，可混入 `text` | 7,200–20,000 | 2、4、8、16 | `1e-5` |

输入支持 JSON 数组和 JSONL。两个阶段均跳过短于下限的样本。`text` 达到或超过上限时仅保留前 `max_length` 个 token，短于上限且末尾缺少 EOS 时补一个 EOS。`conversations` 接受 `from/value`（`human/gpt`）和 `role/content` 两种格式，按 tokenizer 自带模板分词，超过上限时跳过整段对话。文件名后的 `[N]` 表示从通过筛选的样本中随机选取至多 N 条，路径请加引号。

默认窗长和步长均为 2048，微调沿用预训练窗口。仅训练 Beacon 时跳过单窗样本。每个全局微批按窗口数分组，即使每卡只有一条样本，各卡也处理相同的窗口数。

两个脚本通过 `torchrun` 启动本机分布式数据并行（DDP）。仅 rank 0 建立数据索引，再将索引广播给其他 rank。`--num-workers` 指定索引分词进程数，默认为 `min(32, os.cpu_count() or 1)`。进程数大于 1 时，rank 0 对至少 1 MiB 的文件用 `spawn` 启动子进程并行分词，按原顺序合并结果。固定 seed 时，`[N]` 抽样结果与单进程一致。

默认双卡，每卡 `--batch-size 1 --grad-accum 4`，全局 batch 为 8。使用两张 80 GB GPU 时，可设 `--batch-size 4 --grad-accum 1` 或 `--batch-size 2 --grad-accum 2`，在保持全局 batch 为 8 的同时提高吞吐量。

CUDA 使用 BF16、FlashAttention 2，CPU 训练用 FP32、eager。关闭全局 autocast，默认仅更新 `beacon_*` 参数并开启非重入梯度检查点。AdamW 使用 FP32 主权重，学习率线性衰减，默认 `--warmup-ratio 0 --grad-clip 1`。

默认训练一轮，可改用 `--steps` 指定优化器更新次数。`--output-dir` 直接保存最终模型、tokenizer、`metrics.jsonl` 和 `training_summary.json`。`--save-steps N` 每 N 步另存 `checkpoint-<step>/`，`--save-total-limit` 默认 1，最终权重也计入保留上限。

### SwanLab 训练记录

默认 `--swanlab-mode online`，项目为 `activation-beacon-reproduction`。项目根目录有 `.env` 时只从中读取 `SWANLAB_API_KEY`，否则从环境变量读取，不使用已保存的登录凭据。`--swanlab-mode offline` 仅在本地记录，`--swanlab-mode disabled` 关闭追踪，两者均无需密钥。

rank 0 按优化器步数追加 `train/*` 和 `resources/*`，记录单步与累计耗时，CUDA 另记各卡峰值显存的最大值。启用追踪时，`--resume` 和 `--resume-from` 都需要原输出目录的 `swanlab.json`，在线续训沿用原工作区和 run ID。

已完成的训练可从 `metrics.jsonl` 补传，配置取自已有的 `training_summary.json`。补传会新建 run 并更新 `swanlab.json`。微调时改用 `$out/qwen3-finetune` 和 `--stage finetune`。

```bash
PYTHONPATH=src python -m reproductions.tracking --output-dir "$out/qwen3-pretrain" \
  --method activation-beacon --stage pretrain
```

### 断点续训

预训练和微调均可在首次启动时加 `--save-steps 100`，每 100 步保存一次。中断后沿用原命令，追加 `--resume` 自动选择输出目录中步数最大的完整断点，或追加 `--resume-from "$out/qwen3-pretrain/checkpoint-100"` 指定同阶段断点。两者互斥。请保持初始模型、训练数据及顺序、进程数、训练参数和总步数一致。找不到完整断点或配置不符时会报错。

中间目录的 `training_state.pt` 保存 FP32 主权重、AdamW 状态、各进程随机数状态、已用微批数和累计耗时。恢复时清除 `metrics.jsonl` 的残行和断点之后的记录，从下一步追加。最终输出目录根层不写训练状态，默认保留上限下训练结束后仅剩最终模型。

## 公共评估

七个脚本按 `config.json` 的 `model_type` 选择 Qwen2 或 Qwen3。`--checkpoint` 可指向上面的官方 Qwen2 目录或任一阶段保存的 Beacon Qwen3 目录。评估默认使用物理 GPU 0，保留调用者设置的 `CUDA_VISIBLE_DEVICES`。双卡可设为 `0,1`，每卡独立加载模型，按正文分配任务。

```bash
export CUDA_VISIBLE_DEVICES=0
scripts=reproductions/activation_beacon/scripts
# 评估 Qwen3 时使用训练输出。评估官方 Qwen2 时沿用“环境与权重”中的 checkpoint。
checkpoint=artifacts/reproductions/activation_beacon/train/qwen3-finetune
for ratio in 4 8; do
  "$scripts/eval_locomo.sh" --checkpoint "$checkpoint" --beacon-ratio "$ratio" --no-llm-as-judge
done

args=(--checkpoint "$checkpoint" --beacon-ratio 4)
"$scripts/eval_longmemeval.sh" "${args[@]}" --split longmemeval_s_cleaned
"$scripts/eval_qasper.sh" "${args[@]}" --split test --no-llm-as-judge
"$scripts/eval_musique.sh" "${args[@]}" --split dev --no-llm-as-judge
"$scripts/eval_longbench_qa.sh" "${args[@]}" --no-llm-as-judge
"$scripts/eval_babilong.sh" "${args[@]}" --no-llm-as-judge
"$scripts/eval_longbench_pro.sh" "${args[@]}" --skip-scoring
```

MuSiQue-Ans 使用完整 dev（2,417 题），test 无公开标签。LongMemEval 也可选 `longmemeval_oracle`，需配置[问答裁判](../../benchmarks/longmemeval/README.md)。LongBench Pro 只传用户消息，示例仅生成回答。需评分时准备[本地评分模型](../../benchmarks/longbench_pro/README.md)，去掉 `--skip-scoring` 并加 `--resume`。

| 参数 | 口径 |
|---|---|
| `--beacon-ratio` | 默认 4，可选 2、4、8、16、32。每次评估固定一个倍率 |
| `--beacon-window`、`--beacon-stride` | 默认读取 checkpoint 配置。交错模式要求窗长与步长相等，且能被倍率整除 |
| `--prefill-chunk-size` | 每次送入模型的前缀 token 数，默认一个窗口。内部分窗仍由 Beacon 控制 |
| `--max-context-tokens` | 默认不限制原文长度。正文超过指定上限时在模型前向前跳过整篇，原因是 `max_context_tokens_exceeded` |
| `--batch-size-per-gpu` | 默认 1。公共调度器可混合多篇的题目，每张卡对各题串行恢复状态并生成 |
| `--output-id`、`--resume` | 自定义末级目录名，或沿原配置续评。对同一倍率和窗口改变其他设置时请指定不同 ID |

## 窗口与统计

模型按完整聊天模板分词，正文末尾若有跨界 token，留给问题后缀。正文统计中的 `context_tokens` 只计算原文。实际缓存还覆盖系统提示和用户消息开头。每篇记录 `beacon_ratio`、`beacon_window`、`beacon_stride` 以及下列位置数。

- `beacon_tokens` 包含完整窗口的 Beacon KV 和未满窗口内已插入的 Beacon KV。`tail_tokens` 只计未满窗口中的普通 KV。`sink_tokens` 单列保留的注意力汇聚位置，官方默认 0。
- `retained_kv_tokens = beacon_tokens + tail_tokens + sink_tokens`。正文非空时，`retention_ratio = retained_kv_tokens / context_tokens`。短正文的模板和尾窗开销可能使该比值大于 1。
- 每题的 `prompt_tokens = retained_kv_tokens + 问题后缀长度`。若 `prompt_tokens + max_new_tokens > max_position_embeddings`，跳过该题并记录 `model_window_exceeded`。官方 Qwen2 上限为 32,768，Qwen3-4B-Instruct-2507 为 262,144。预填和生成前还会检查[窗口内临时位置峰值](UPSTREAM.md#位置预算)，超限时用同一原因跳过。

结果默认写入 `artifacts/reproductions/activation_beacon/eval/<checkpoint 目录名>/cr<倍率>_w<窗长>_<任务>/`，例如 `cr4_w2048_locomo`。逐题记录包含 `context`、`prompt_tokens`、`generated_tokens`、`stop_reason` 和 `generation_seconds`。生成耗时从问题后缀开始，生成长度包含触发停止的 EOS。跳过题保留原因，未执行的计算不填零。

完成评分后，`summary.json` 的 `method_metrics` 对实际预填的正文等权计算 `mean_beacon_tokens`、`mean_tail_tokens`、`mean_retained_kv_tokens` 和 `mean_retention_ratio`。按已回答问题统计 `mean_generated_tokens`、达到生成上限的题数 `max_new_tokens_samples` 及比例 `max_new_tokens_rate`。没有观测值的指标省略。

`mean_ecr` 是已答题的平均有效压缩比，逐题计算 `context_tokens / retained_kv_tokens` 后等权平均。LongBench-QA 另用 `ecr_by_dataset` 记录各子集的均值。
