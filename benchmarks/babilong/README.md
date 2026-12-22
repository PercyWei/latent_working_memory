# 20261222_BABILong 公共评估

创建时间：20261222 16:54:18 Asia/Shanghai

最后修订时间：20261222 20:06:08 Asia/Shanghai

默认评估 [BABILong](https://huggingface.co/datasets/RMT-team/babilong/tree/ee0d588794c7ac098062ee0d247c733d62e94fe2) 的 `qa1`、`qa2`、`qa3` 三个任务，每个任务各取 `0k`、`8k`、`16k` 三种长度。每个组合有 100 题，共 900 道 test 题。

## 数据准备

在项目根目录执行下列命令，下载默认子集的九个 JSON 数组至 `data/raw/babilong/data/<任务>/<长度>.json`，并在 `data/benchmarks/babilong/<任务>/` 建立相对软链接。

```bash
bash benchmarks/scripts/download_benchmarks.sh --benchmark babilong
```

题号为 `<任务>:<长度>:<文件内从 0 开始的下标>`。比较不同方法时，**只在同一任务、同一长度内按题号配对**。`qa3` 的 `0k` 和 `8k` 按下标对齐时，仅 86/100 题的问题与答案一致。

## 公共接口

方法入口用 [add_evaluation_arguments 和 run_evaluation](evaluate.py) 注册参数并启动评估，用 `load_adapter(settings)` 构造 [DocumentAdapter](../documents.py)。多卡运行时设置 `CUDA_VISIBLE_DEVICES=0,1`，调度器将相同正文的题目分给同一张卡。

| 参数 | 含义与默认值 |
|---|---|
| `--tasks`、`--lengths` | 空格分隔，按[官方顺序](../vendor/babilong.py)去重。默认 `qa1 qa2 qa3` 和 `0k 8k 16k`，其他组合需自行准备对应文件 |
| `--benchmark-data` | 默认 `data/benchmarks/babilong`，也可指定 `data/raw/babilong` |
| `--batch-size-per-gpu` | 每卡批处理数，默认 `1` |
| `--max-new-tokens` | 每题最多生成的新 token 数，默认 `20` |
| `--output-root`、`--output-id` | 方法提供默认输出根目录，可指定运行 ID，目录由[公共输出规则](../output.py)确定 |
| `--resume` | 在原目录核对配置和数据指纹，只补齐未完成的题目 |
| `--no-llm-as-judge` | 默认开启 Judge Accuracy，传入此参数只计算官方准确率 |
| `--judge-provider` | 选择[裁判 API 渠道](../README.md#裁判-api-渠道)，如 `official`，省略时使用默认渠道 |

[单卡 worker](worker.py) 先写入去除首尾空白的 `input`，相同正文只准备一次。随后为每题追加[官方提示](https://github.com/booydar/babilong/blob/7a6efee29f5cac03c3c410e6799c80fd2ffe3610/babilong/prompts.py)中的 `instruction`、`post_prompt` 和 `Question: <问题>`，各段以两个换行分隔。采用零样本贪心生成，提示中不含示例和参考答案。

## 评分与产物

[官方评分器](https://github.com/booydar/babilong/blob/7a6efee29f5cac03c3c410e6799c80fd2ffe3610/babilong/metrics.py) 将预测转为小写，在首个句点、`<context>` 或 `<example>` 处截断，按子串匹配任务标签，排除题面中已出现的标签。剩余标签须恰好匹配目标，多目标题须全部匹配且无多余标签。每题答对计 1，答错计 0。[本地实现](../vendor/babilong.py) · [Apache-2.0](../vendor/BABILONG-LICENSE.txt)

**Judge Accuracy** 根据任务、问题和参考目标核对预测中的最终事实答案，忽略官方回答句式、大小写和标点差异。比如 `Before the kitchen, Mary was in the garden.` 中，`kitchen` 是题设条件，答案是 `garden`。`qa8` 等任务的逗号分隔目标须全部答对，且不能多答错误项。空答、拒答或给出多个猜测却未明确最终答案均判错。[裁判配置与补评](../README.md#judge-accuracy)

| 文件 | 内容 |
|---|---|
| `evaluation_config.json` | 任务、长度、方法、生成设置、适配器、数据指纹和评分器提交 |
| `progress/` | 每卡日志和逐题续评文件，汇总成功后清理逐题文件 |
| `predictions.jsonl` | 按任务、长度和文件内原序保存 `question_id`、`predicted_answer` |
| `details.jsonl` | 另含任务、长度、下标、问题、目标、判定和分数 |
| `summary.json` | 评估配置和 `metrics`，包含各组合的 `groups`、按任务和长度汇总的 `by_task`、`by_length` |
| `judge_config.json` | 裁判模型、生成参数、系统提示、数据指纹和逐题结果摘要值 |
| `judge_details.jsonl` | 逐题判定、理由和裁判 API 渠道 |
| `judge_summary.json` | 裁判配置及 Judge Accuracy 汇总 |

官方准确率与 Judge Accuracy 采用相同的汇总口径。`metrics.score` 为宏平均，对有作答的任务与长度组合的准确率等权平均。`metrics.micro_score` 为微平均，对所有已答题等权平均。按任务、长度汇总时沿用同一规则，没有作答的组分数记为 `null`。各层级均保留总题数、已答题数、跳过题数和覆盖率。超窗处理、逐题附加信息和 `summarize_method` 回调见[公共约定](../README.md#问答适配器与覆盖率)。
