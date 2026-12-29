# 20261224_Dense-RAG 问答基线

创建时间：20261224 17:48:19 Asia/Shanghai

最后修订时间：20261229 10:43:05 Asia/Shanghai

Dense-RAG 将同一篇文档的全部原文块编码一次，按问题检索相似块，再由[共用阅读器](../reader.py)按原序阅读并贪心作答。文档索引只保存在 CPU 内存中。同一批问题一起编码，分别与所属文档的块向量做点积，按得分降序排列，同分取原文靠前者。

## 运行

先按[公共评估说明](../../../../benchmarks/README.md)准备数据、裁判配置和本地模型。在项目根目录运行 `src/latent_working_memory/baselines/dense_rag/scripts/eval_<task>.sh`。支持 `locomo`、`longmemeval`、`qasper`、`musique`、`longbench_qa`、`babilong`、`longbench_pro`。MuSiQue 通过 `--input-variant official`（默认）或 `ext` 选择正文。

```bash
scripts=src/latent_working_memory/baselines/dense_rag/scripts
CUDA_VISIBLE_DEVICES=0,1 bash "$scripts/eval_qasper.sh" --top-k 8 --batch-size-per-gpu 2
CUDA_VISIBLE_DEVICES=0,1 bash "$scripts/eval_musique.sh" \
  --input-variant ext --budget-ratio 0.125 --max-chunks 8 --no-llm-as-judge
```

| 参数 | 用途与默认值 |
|---|---|
| `--model-path` | 阅读器基座，默认 `~/models/Qwen3-4B-Instruct-2507` |
| `--lora-path` | 可选的本地 LoRA 目录，加载时合并到阅读器权重 |
| `--prefill-chunk-size` | 阅读器单次预填的 token 数，默认 4,096 |
| `--embedding-model-path` | 检索模型与 tokenizer 的本地目录，默认 `~/models/Qwen3-Embedding-0.6B` |
| `--embedding-batch-size` | 每批编码的原文块或问题数，默认 32 |
| `--embedding-max-length` | 单条检索输入的 token 上限，默认 1,024，与嵌入模型的位置上限取较小值 |
| `--query-instruction` | 默认 `Given a web search query, retrieve relevant passages that answer the query`，传 `""` 可关闭 |

[LongBench Pro](../../../../benchmarks/longbench_pro/README.md) 的 T4 摘要评分单独使用 `--scoring-embedding-model-path` 和 `--scoring-embedding-batch-size`。检索模型与评分模型分别配置，`--skip-scoring` 仅推迟评分。

## 检索与预算

[检索器](retriever.py)直接编码原文块。查询优先取 LoCoMo 的问题元数据，否则取后缀中最后一个 `Question:` 之后的内容，未找到该标记时取完整后缀。启用指令时查询格式为 `Instruct: {instruction}\nQuery: {query}`。模型采用左填充，取最后一个有效 token 的隐状态转为 FP32，做 L2 归一化。CUDA 默认使用 BF16 和 FlashAttention 2，CPU 使用 FP32 和 eager，编码期间关闭 autocast。

分块和选块与 [BM25-RAG](../bm25_rag/README.md#分块与预算) 共用同一实现。按阅读器的 tokenizer 切分正文，`--max-chunk-tokens` 默认 512，`--min-chunk-tokens` 自动推算为 448。相邻块保留原文间隔，非相邻块之间插入两个换行。

- `--top-k K` 默认 8，最多选择前 K 块。
- `--budget-ratio R` 与固定块数互斥，`0 < R ≤ 1`，可叠加 `--max-chunks M`。含模板与问题的实际输入上限为原正文 token 数乘以 R 后取整。按排名逐块加入，首个放不下的块及其后续块均舍弃。首块就超预算时跳过该题并记录 `budget_infeasible`。
- 实际输入加生成上限超出模型窗口时，跳过该题并记录 `model_window_exceeded`。

## 结果

默认目录为 `artifacts/baselines/dense_rag/eval/<模型名>[+<LoRA名>]/<预算标记>_<任务名>/`，上述两例的运行名分别为 `k8_qasper_test` 和 `r12p5_m8_musique-dev-ext`。若分块上限改为 256，预算标记追加 `_c256`。对比不同检索模型或查询指令时，用不同的 `--output-id` 区分运行。续评在原命令后追加 `--resume`。

`details.jsonl` 逐题记录选块下标、保留比例、耗时与跳过原因。`summary.json` 的 `method_metrics` 汇总预算不足题数与比例、检索和阅读等耗时，比较得分时同时查看 `metrics.coverage`。

`mean_ecr` 是已答题的平均有效压缩比，逐题计算 `context_tokens / selected_context_tokens` 后等权平均。LongBench-QA 另用 `ecr_by_dataset` 记录各子集均值。

```bash
bash src/latent_working_memory/baselines/dense_rag/scripts/dashboard.sh \
  --output-dir artifacts/baselines/dense_rag/eval/Qwen3-4B-Instruct-2507
```
