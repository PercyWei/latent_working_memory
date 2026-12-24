# 20261222_LongBench Pro 公共评估

创建时间：20261222 16:57:37 Asia/Shanghai

最后修订时间：20261224 17:51:18 Asia/Shanghai

默认评估 [LongBench Pro test](https://huggingface.co/datasets/caskcsg/LongBench-Pro) 的英文 `8k` 和 `16k` 子集，共 250 题，其中 `Full` 140 题、`Partial` 110 题。前者要求整合全文，后者只需局部信息。项目采用**单次贪心生成**，每题默认最多生成 1,024 个 token。与[官方三次运行](https://github.com/caskcsg/longcontext/tree/49ee3192bd2f9176515444370348aa55db5348ce/LongBench-Pro)比较时，需同时注明子集、提示和运行次数。

## 数据与评分模型

从项目根目录执行以下命令。下载脚本将[固定版本](https://huggingface.co/datasets/caskcsg/LongBench-Pro/tree/4996884deae51f5e5d23c88da9d857fc54e5fa15)的完整 JSON 数组保存至 `data/raw/longbench_pro/longbench_pro.json`，在 `data/benchmarks/longbench_pro/` 建立相对软链接。筛选在读取时完成，保留原始题序和 `id`。

```bash
bash benchmarks/scripts/download_benchmarks.sh --benchmark longbench_pro
hf download "$EMBEDDING_MODEL" --local-dir "$HOME/models/${EMBEDDING_MODEL##*/}"
```

第二条命令只需在评估 T4 摘要题的评分机器上执行。将 `EMBEDDING_MODEL` 设为[项目预设](../../src/latent_working_memory/benchmark_defaults.py)中的 `LONGBENCH_PRO_EMBEDDING_MODEL`。默认子集包含 T4。评分只读取本地模型，中文摘要还需要评分环境提供 `jieba`。

## 公共接口

方法入口通过 [add_evaluation_arguments 和 run_evaluation](evaluate.py) 接入，提供 `load_adapter(settings)` 构造 [DocumentAdapter](../documents.py)。使用双卡时设置 `CUDA_VISIBLE_DEVICES=0,1`。调度器将相同 `context` 的题分配给同一张卡。[worker](worker.py) 先写入原始正文，再为每题追加四个换行和 `question_nonthinking`，不加系统提示。各题从共享正文状态独立生成，参考答案只用于评分。适配器可自行处理超窗输入后作答，或回调 `complete(question, skipped_answer(reason, **extra))` 跳过该题。

| 参数 | 含义与默认值 |
|---|---|
| `--languages` | 默认 `English`，可选 `English Chinese` |
| `--token-lengths` | 默认 `8k 16k`，还可选 `32k 64k 128k 256k` |
| `--contextual-requirements` | 默认 `Full Partial` |
| `--primary-tasks` | 默认全部 11 个一级任务。按[任务全名](../vendor/longbench_pro.py)传参，如 `--primary-tasks "T3. Evidence-Grounded QA"` |
| `--benchmark-data` | 包含 `longbench_pro.json` 的目录，默认 `data/benchmarks/longbench_pro` |
| `--batch-size-per-gpu`、`--max-new-tokens` | 每卡并行题数和每题生成上限，默认 `1`、`1024` |
| `--output-root`、`--output-id` | 输出根目录与运行 ID，遵循[公共目录布局](../output.py) |
| `--embedding-model-path`、`--embedding-batch-size` | 评分模型目录和编码批量，默认 `~/models/<评分模型名>`、`8` |
| `--skip-scoring` | 仅生成，可在缺少评分模型的机器上运行 |
| `--resume` | 核对原配置和数据，补齐缺失预测。已有完整预测时直接进入后续步骤 |

[Dense-RAG](../../src/latent_working_memory/baselines/dense_rag/README.md) 的评估入口用 `--embedding-model-path` 和 `--embedding-batch-size` 配置检索，用 `--scoring-embedding-model-path` 和 `--scoring-embedding-batch-size` 配置 T4 评分。加 `--skip-scoring` 仍需本地检索模型。独立评分命令沿用上表的评分参数名。

四个筛选参数均可用空格分隔多个值。配置中的 `subset_scope` 用 `project_subset` 表示项目默认子集，`full` 表示全选，其余组合为 `custom_subset`。

## 独立评分

默认流程在生成前检查 T4 所需的模型目录，待所有生成 worker 退出后，再用项目根环境启动[评分进程](score.py)。加 `--skip-scoring` 后，可将 `evaluation_config.json`、`predictions.jsonl` 和 `generation_stats.jsonl` 一起复制到评分机器，执行下列命令。跨机器时用 `--benchmark-data` 指定同一份数据的本地目录。

```bash
CUDA_VISIBLE_DEVICES=0 uv run --frozen python -m benchmarks.longbench_pro.score \
  --run-dir path/to/run --benchmark-data data/benchmarks/longbench_pro \
  --embedding-batch-size 8
```

可通过 `--device` 指定嵌入设备，默认使用首张可见 GPU（BF16、FlashAttention 2），无 CUDA 时使用 CPU（FP32、eager）。评分中断后在原命令追加 `--resume`，核对数据指纹、预测内容、生成统计和评分设置。已有完整汇总时直接返回，否则从头计算逐题分数。

[官方规则](https://github.com/caskcsg/longcontext/blob/49ee3192bd2f9176515444370348aa55db5348ce/LongBench-Pro/modules/utils.py)按二级任务分配 NDCG、成对排序准确率、准确率、集合 F1、SubEM（参考项命中率）或摘要分数。摘要分数由最大语义余弦相似度与最大 ROUGE-L F1 各占一半，保留预测中的答案标记。其他指标优先取最后一个 `[Answer]` 后的内容，没有英文标记时取最后一个 `[答案]` 后的内容，分行匹配。空预测计 0 并计入 `failed_samples`。

## 产物与指标

| 文件 | 内容 |
|---|---|
| `evaluation_config.json` | 方法、适配器、生成参数、筛选范围、数据指纹与评分器提交 |
| `progress/` | 每卡日志和逐题进度，合并预测后清理逐题文件 |
| `predictions.jsonl` | 按原始题序保存 `question_id` 和 `prediction`，跳过时用空串占位 |
| `generation_stats.jsonl` | 按相同题序保存题号、方法返回的附加字段、正文统计 `context` 和显式跳过标记及原因 |
| `scoring_config.json` | 评分器提交、数据指纹、预测摘要、嵌入模型信息及摘要指标权重 |
| `details.jsonl` | 按题合并生成统计、正文 ID、分组字段、问题、参考答案、预测、指标名、评分状态、得分和通过判定 |
| `summary.json` | 运行配置、评分配置与 `metrics` 汇总 |

`metrics.samples` 记录总题数，`answered_samples`、`skipped_samples` 和 `coverage` 分别记录已回答题数、跳过题数和已回答题占比。显式跳过时，`details.jsonl` 中的预测与评分均为 `null`，该题计入 `missing_predictions`，不计入 `failed_samples`。

`metrics.score` 为已回答题的算术平均分。`pass_at_1` 为单次通过率，T4 得分须严格大于 0.65，其他任务须等于 1。`groups` 按上下文需求汇总，`dimensions` 另列长度、一级任务、二级任务、难度和语言。`by_requirement_and_length`、`by_task_and_length` 分别按上下文需求与长度、一级任务与长度交叉汇总。

总体与各分组的分数、通过率只统计已回答题，零回答时为 `null`。仅已回答的摘要题需要执行嵌入评分。

`run_evaluation` 和 `score_run` 可传入 `summarize_method(rows, contexts)`，收到原题序的全部评分记录及按正文 `document_id` 去重的统计。非空返回值写入 `summary.json` 的 `method_metrics`。
