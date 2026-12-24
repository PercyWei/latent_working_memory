# 20261221_LongBench-QA 公共评估

创建时间：20261221 20:31:27 Asia/Shanghai

最后修订时间：20261224 17:50:51 Asia/Shanghai

本目录评估 [LongBench](https://huggingface.co/datasets/THUDM/LongBench) 的六个英文问答子集，共 1,150 道 test 题。所有子集使用同一套 Answer F1 评分规则。LongBench 中的 QASPER 和 MuSiQue 独立于项目中的 [QASPER v0.3 test](../qasper/README.md) 和 [MuSiQue-Ans v1.0 dev](../musique/README.md)。

## 评估约定

| `--subsets` | 数据集 | 题型 | 题数 | 每题最多生成的新 token 数 |
|---|---|---|---:|---:|
| `narrativeqa` | NarrativeQA | 单文档问答 | 200 | 128 |
| `qasper` | QASPER | 单文档问答 | 200 | 128 |
| `multifieldqa_en` | MultiFieldQA-en | 单文档问答 | 150 | 64 |
| `hotpotqa` | HotpotQA | 多文档问答 | 200 | 32 |
| `2wikimqa` | 2WikiMQA | 多文档问答 | 200 | 32 |
| `musique` | MuSiQue | 多文档问答 | 200 | 32 |

- **输入**沿用原始 `context`，在正文后追加各子集的简答要求和 `input` 问题。QASPER 要求文章无法回答时输出 `unanswerable`，是非题可回答 `yes`、`no` 或 `unanswerable`。人工参考答案只用于评分。[提示模板](data.py) · [上游提示](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/config/dataset2prompt.json)
- **生成**按相同正文分配 GPU，每份正文只预填、编码或建索引一次，各题从共享状态独立贪心作答。各子集使用表中的[官方生成预算](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/config/dataset2maxlen.json)。
- **题序**按表中顺序读取选定子集，保留各文件内的题序。题号 `question_id` 为 `<子集>:<_id>`，其中 `source_id` 保留原始 `_id`。原始 `length` 是数据集给出的长度。`document_id` 由子集名和原始正文的稳定摘要组成，同一子集内完全相同的正文共用编号。`context_chars` 取 `len(context)`，包含首尾空白。两者均从原始数据派生，不影响数据指纹。实际 token 数、窗口策略和成本由适配器决定，见[公共约定](../README.md#问答适配器与覆盖率)。

## 数据准备

在项目根目录执行以下命令，脚本从[固定版本](https://huggingface.co/datasets/THUDM/LongBench/tree/5e628be450b7e67fb7ae6e201bd6d8f7056f7672)的 `data.zip` 中提取六个 `data/<子集>.jsonl` 至 `data/raw/longbench/`，在 `data/benchmarks/longbench_qa/` 下建立相对软链接。

```bash
bash benchmarks/scripts/download_benchmarks.sh --benchmark longbench_qa
```

已有非空 JSONL 会直接复用。也可以先用 Hugging Face CLI 下载原始压缩包，再运行脚本解压和建链。脚本只清理本次自行下载的压缩包，保留预先放置的 `data.zip`。

```bash
hf download THUDM/LongBench data.zip --repo-type dataset \
  --revision 5e628be450b7e67fb7ae6e201bd6d8f7056f7672 \
  --local-dir data/raw/longbench
bash benchmarks/scripts/download_benchmarks.sh --benchmark longbench_qa
```

## 公共接口

[Vanilla](../../src/latent_working_memory/baselines/vanilla/README.md)、[BM25-RAG](../../src/latent_working_memory/baselines/bm25_rag/README.md)、[Dense-RAG](../../src/latent_working_memory/baselines/dense_rag/README.md) 和[八种压缩方法](../../reproductions/README.md#longbench-qa)均提供 `scripts/eval_longbench_qa.sh`。将 `MODEL_PATH` 设为本地模型目录后，可用 Vanilla 评估两个子集，只计算 Answer F1。

```bash
CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/baselines/vanilla/scripts/eval_longbench_qa.sh \
  --model-path "$MODEL_PATH" \
  --subsets qasper hotpotqa --output-id longbench_qa_qasper-hotpotqa \
  --no-llm-as-judge
```

| 参数 | 含义与默认值 |
|---|---|
| `--subsets` | 空格分隔的子集名称，默认全部六项，自动去重并按表中顺序评估 |
| `--benchmark-data` | 包含 JSONL 的目录，默认 `data/benchmarks/longbench_qa` |
| `--batch-size-per-gpu` | 每卡并行回答的题数，默认 `1` |
| `--max-new-tokens` | 正整数，统一覆盖所有已选子集的生成上限 |
| `--output-root`、`--output-id` | 方法提供默认根目录，可用自定义 ID 区分子集组合或生成设置 |
| `--resume` | 在原命令后追加，核对数据、模型与生成设置，复用已评分题目 |
| `--no-llm-as-judge`、`--judge-provider` | 前者关闭默认裁判评分，后者选择[裁判 API 渠道](../README.md#裁判-api-渠道) |

[评估入口](evaluate.py) 通过 `add_evaluation_arguments` 和 `run_evaluation` 接入各方法。[worker](worker.py) 用 `load_adapter(settings)` 构造 [DocumentAdapter](../documents.py)，通过 `prepare_contexts` 准备共享正文状态，通过 `answer_batch` 逐题回调并保存评分。

## 问答评分

- **Answer F1** 将预测和参考答案转小写，去除英文标点和冠词，归一化空白，按重复词匹配次数计算词级 F1。无匹配词时计 0，包括两边均为空的情况。多份参考取最高分。[官方评分函数](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/metrics.py) · [多参考规则](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/eval.py) · [本地实现](../vendor/longbench.py) · [MIT 许可证](../vendor/LONGBENCH-LICENSE.txt)
- **Judge Accuracy** 根据子集、问题、参考答案和预测判断最终答案。等价措辞、实体别名和保留所需精度的格式可以得分。多跳题只答中间实体、漏答要求的事实或对可回答题拒答均判错。参考答案为 `unanswerable` 时，明确说明原文信息不足可得分。[裁判配置与补评](../README.md#judge-accuracy)
- **总体分数**均先在子集内按题平均，再对有作答的子集等权平均（宏平均）。微平均对所有已答题等权计算。整组跳过时分数为 `null`。

## 产物与指标

上述方法使用 [checkpoint 布局](../output.py)，写入 `<output-root>/eval/<模型或 checkpoint 名>/<output-id>/`。Vanilla 的默认 ID 为 `longbench_qa`，两种 RAG 基线为 `<预算标记>_longbench_qa`（默认 `k8_longbench_qa`），压缩方法为 `<评估设置>_longbench_qa`。

| 文件 | 内容 |
|---|---|
| `evaluation_config.json` | 模型、子集、提示、预算、数据指纹与评分器提交 |
| `progress/` | 各卡日志与续评所需的逐题进度，汇总后清理逐题文件 |
| `predictions.jsonl` | 每行包含 `question_id` 和 `predicted_answer` |
| `details.jsonl` | 每题的题号、原始 ID、子集、题型、问题、预测、参考答案、原始长度、`document_id`、`context_chars`、F1 和可选方法统计 |
| `summary.json` | 评估配置及 Answer F1 汇总 |
| `judge_config.json`、`judge_details.jsonl`、`judge_summary.json` | 启用裁判时保存的配置、逐题判定和理由、Judge Accuracy 汇总 |

两份汇总都以 0–1 保存分数。`metrics.score` 为宏平均，`metrics.micro_score` 为微平均，`metrics.aggregation` 为 `macro_by_dataset`，`metrics.groups` 记录各子集的题数与分数。

## 结果展示

### 跨运行比较

```bash
bash benchmarks/longbench_qa/scripts/dashboard.sh --run path/to/run-a path/to/run-b
bash benchmarks/longbench_qa/scripts/dashboard.sh --run-file path/to/runs.txt
```

`--run` 直接指定包含 `summary.json` 和 `details.jsonl` 的结果目录，`--run-file` 读取每行一个目录的 UTF-8 清单。可合用两种入口。相对路径以项目根目录为基准，重复目录会报错。

[看板](dashboard.py) 核对子集、数据指纹、评分器及逐题问题和参考答案。总览展示总体和各子集的 Answer F1 与可用的 Judge Accuracy。逐题对照支持按数据集、题号或问题关键词筛选。全部选中运行都有裁判结果时按判定筛选，否则按 F1 筛选。

各方法的 [checkpoint 看板](../checkpoint_dashboard.py) 也可将 LongBench-QA 与其他任务一起展示。传入模型或 checkpoint 目录即可选择运行和任务。
