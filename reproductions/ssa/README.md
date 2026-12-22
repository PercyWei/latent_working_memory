# 20261222_SSA 公共问答评估

创建时间：20261222 22:40:33 Asia/Shanghai

最后修订时间：20261222 22:43:50 Asia/Shanghai

Simplified Sparse Attention（SSA）在文档中插入概括局部文本块的 gist token。两级模型还用 meta-gist 概括一组 gist。文档的原文和 gist 键值缓存（KV）都保留，模型根据当前查询选择要读的原文块。[上游来源与实现细节](UPSTREAM.md) · [公共评估协议](../../benchmarks/README.md)

## 环境与权重

从项目根目录运行。Linux x86-64 安装器在 `~/envs/ssa` 创建 Python 3.11 环境，按[固定依赖](requirements-eval.txt)在 `~/wheels/` 复用或下载 PyTorch 2.8.0+cu128 和 FlashAttention 2.8.3。CUDA 稀疏解码首次使用时由 PyTorch 和 Ninja 编译，需可用的 CUDA 12.8 工具链（含 `nvcc`）和 C++ 编译器。未指定 `TORCH_CUDA_ARCH_LIST` 时，加载器读取当前可见 GPU 的计算能力。

```bash
bash reproductions/setup_eval_env.sh ssa
source ~/envs/ssa/bin/activate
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

脚本沿用 `CUDA_VISIBLE_DEVICES`，未设置时用卡 0。每个 worker 独立加载 BF16 权重，全局 autocast 关闭。GPU 上默认启用 `--attn-impl sparse --prefill-kernel flex --decode-select head`。CPU 离线检查使用 `ref` 和 `dense`。SSA 需要四维 gist mask，掩码层在 CUDA 上使用 PyTorch SDPA，在 CPU 上使用 eager。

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
