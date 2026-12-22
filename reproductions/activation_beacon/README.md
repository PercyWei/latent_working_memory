# 20261222_Activation Beacon 公共问答评估

创建时间：20261222 22:22:35 Asia/Shanghai

最后修订时间：20261222 22:22:35 Asia/Shanghai

Activation Beacon 在普通 token 之间插入专用 token。每处理完一个窗口，模型保留这些位置的键和值（KV），下一窗可继续读取它们。同一正文只预填一次，各题从这份状态独立贪心生成。[源码与本地适配](UPSTREAM.md) · [公共评估说明](../../benchmarks/README.md)

## 环境与权重

在 Linux x86-64 GPU 服务器的项目根目录执行。安装器在 `~/envs/activation_beacon` 创建 Python 3.11 环境，从 `~/wheels/` 复用或下载 [PyTorch 2.8.0+cu128 与 FlashAttention 2.8.3 的预编译 wheel](requirements-eval.txt)。推理用 BF16 权重，关闭全局 autocast。CUDA 上使用 FlashAttention 2，离线 CPU 测试自动使用 eager attention。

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

两套权重可按需任选其一。`--checkpoint` 指向包含配置、tokenizer 和权重的本地目录。模型实现固定在本仓库，加载时使用 `local_files_only=True` 和 `trust_remote_code=False`。

## 公共评估

七个脚本沿用公共数据准备和评分入口。下例用同一份 Instruct 权重分别固定 4×、8×，再以 4× 运行其他任务。脚本默认使用物理 GPU 0，保留调用者设置的 `CUDA_VISIBLE_DEVICES`。双卡可设为 `0,1`，每卡独立加载模型，按正文分配任务。

```bash
export CUDA_VISIBLE_DEVICES=0
scripts=reproductions/activation_beacon/scripts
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
| `--beacon-window`、`--beacon-stride` | 默认分别读取 checkpoint 配置，两套权重均为 2048。交错模式要求窗长与步长相等，且能被倍率整除 |
| `--prefill-chunk-size` | 每次送入模型的前缀 token 数，默认一个窗口。内部分窗仍由 Beacon 控制 |
| `--max-context-tokens` | 默认不限制原文长度。正文超过指定上限时在模型前向前跳过整篇，原因是 `max_context_tokens_exceeded` |
| `--batch-size-per-gpu` | 默认 1。公共调度器可混合多篇的题目，每张卡对各题串行恢复状态并生成 |
| `--output-id`、`--resume` | 自定义末级目录名，或沿原配置续评。对同一倍率和窗口改变其他设置时请指定不同 ID |

## 窗口与统计

模型按完整聊天模板分词，正文末尾若有跨界 token，留给问题后缀。正文统计中的 `context_tokens` 只计算原文。实际缓存还覆盖系统提示和用户消息开头。每篇记录 `beacon_ratio`、`beacon_window`、`beacon_stride` 以及下列位置数。

- `beacon_tokens` 包含完整窗口的 Beacon KV 和未满窗口内已插入的 Beacon KV。`tail_tokens` 只计未满窗口中的普通 KV。`sink_tokens` 单列保留的注意力汇聚位置，官方默认 0。
- `retained_kv_tokens = beacon_tokens + tail_tokens + sink_tokens`。正文非空时，`retention_ratio = retained_kv_tokens / context_tokens`。短正文的模板和尾窗开销可能使该比值大于 1。
- 每题的 `prompt_tokens = retained_kv_tokens + 问题后缀长度`。若 `prompt_tokens + max_new_tokens > max_position_embeddings`，跳过该题并记录 `model_window_exceeded`。两套权重上限均为 32,768。还会在预填和生成前检查[窗口内临时位置峰值](UPSTREAM.md#位置预算)，超限时用同一原因跳过。长正文可流式跨越多个窗口，原文长度可以超过 32,768。

结果默认写入 `artifacts/reproductions/activation_beacon/eval/<checkpoint 目录名>/cr<倍率>_w<窗长>_<任务>/`，例如 `cr4_w2048_locomo`。逐题记录包含 `context`、`prompt_tokens`、`generated_tokens`、`stop_reason` 和 `generation_seconds`。生成耗时从问题后缀开始，生成长度包含触发停止的 EOS。跳过题保留原因，未执行的计算不填零。

完成评分后，`summary.json` 的 `method_metrics` 对实际预填的正文等权计算 `mean_beacon_tokens`、`mean_tail_tokens`、`mean_retained_kv_tokens` 和 `mean_retention_ratio`。按已回答问题统计 `mean_generated_tokens`、达到生成上限的题数 `max_new_tokens_samples` 及比例 `max_new_tokens_rate`。没有观测值的指标省略。
