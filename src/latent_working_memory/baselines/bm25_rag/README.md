# 20261224_BM25-RAG 问答基线

创建时间：20261224 17:47:52 Asia/Shanghai

最后修订时间：20261229 10:43:05 Asia/Shanghai

BM25-RAG 在每篇文档内建一次 [Okapi BM25 索引](../../../../benchmarks/qa_extension/bm25.py)（`k1=1.5`、`b=0.75`），按问题检索原文块，再由[共用阅读器](../reader.py)贪心作答。正分块按得分降序排列，同分取原文靠前者。零分块按原序补在末尾，因此没有命中的问题仍可使用文档开头的内容。

## 运行

先按[公共评估说明](../../../../benchmarks/README.md)准备数据和所需的裁判配置。项目根目录下的 `src/latent_working_memory/baselines/bm25_rag/scripts/eval_<task>.sh` 支持 `locomo`、`longmemeval`、`qasper`、`musique`、`longbench_qa`、`babilong`、`longbench_pro`。MuSiQue 通过 `--input-variant official`（默认）或 `ext` 选择正文。任务划分与评分参数见 [Vanilla 评估说明](../vanilla/README.md)。

```bash
scripts=src/latent_working_memory/baselines/bm25_rag/scripts
CUDA_VISIBLE_DEVICES=0,1 bash "$scripts/eval_locomo.sh" --top-k 8 --batch-size-per-gpu 2
CUDA_VISIBLE_DEVICES=0,1 bash "$scripts/eval_musique.sh" \
  --input-variant ext --budget-ratio 0.2 --max-chunks 8 --no-llm-as-judge
```

`--model-path` 默认为 `~/models/Qwen3-4B-Instruct-2507`。可用 `--lora-path` 指定本地 LoRA 目录，阅读器在加载时合并权重。默认使用 BF16、FlashAttention 2，关闭全局 autocast。`--prefill-chunk-size` 控制阅读器每次预填的 token 数，默认为 4,096。

## 分块与预算

[分块器](../../v3_3_1/chunking.py)按阅读器的 tokenizer 切分正文，保留日期、标题和发言人。`--max-chunk-tokens` 默认 512，范围为 1 至 512。`--min-chunk-tokens` 默认取上限的 7/8 向下取整，至少为 1。检索优先使用 LoCoMo 的问题元数据，其余任务取后缀中最后一个 `Question:` 之后的内容，无该标记时使用完整后缀。

| 互斥的预算参数 | 选块规则 | 目录标记示例 |
|---|---|---|
| `--top-k K`（默认 8） | 最多选前 K 块 | `k8` |
| `--budget-ratio R`（`0 < R ≤ 1`） | 完整输入上限为原正文 token 数乘以 R 后取整。可用 `--max-chunks M` 限制块数 | `r12p5`、`r20_m8` |

阅读器按原序读取入选块。相邻块保留原文间隔，跨块跳跃处插入两个换行。比例预算计入聊天模板、问题和拼接开销，每次按排名尝试加入一个完整块，遇到首个放不下的块就停止。首块超预算时记为 `budget_infeasible`，实际输入加生成上限超出模型窗口时记为 `model_window_exceeded`。比较得分时需同时查看覆盖率。

## 结果

默认路径为 `artifacts/baselines/bm25_rag/eval/<模型名>[+<LoRA名>]/<预算标记>_<任务名>/`。分块上限改为 256 时标记追加 `_c256`。上述两例对应 `k8_locomo` 和 `r20_m8_musique-dev-ext`。可用 `--output-root` 和 `--output-id` 指定根目录和运行目录名，续评时在原命令追加 `--resume`。

`details.jsonl` 记录选块下标、保留比例、耗时，以及入选块中正分命中数 `positive_hit_chunks` 和零分补位数 `zero_score_filled_chunks`。`summary.json` 的 `method_metrics` 汇总两者的均值、零命中率 `zero_hit_query_rate`、预算不足题数与比例、检索和阅读耗时。

`mean_ecr` 是已答题的平均有效压缩比，逐题计算 `context_tokens / selected_context_tokens` 后等权平均。LongBench-QA 另用 `ecr_by_dataset` 记录各子集均值。

```bash
bash src/latent_working_memory/baselines/bm25_rag/scripts/dashboard.sh \
  --output-dir artifacts/baselines/bm25_rag/eval/Qwen3-4B-Instruct-2507
```
