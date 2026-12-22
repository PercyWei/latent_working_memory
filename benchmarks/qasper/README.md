# 20261126_QASPER 公共评估

创建时间：20261126 16:09:15 Asia/Shanghai

最后修订时间：20261222 20:06:08 Asia/Shanghai

QASPER 是针对 NLP 论文的全文问答数据集。本目录维护官方 v0.3 测试集的读取、按论文生成回答、本地 Answer F1 评分及结果展示。[原论文](https://aclanthology.org/2021.naacl-main.365/) · [官方数据（CC BY 4.0）](https://huggingface.co/datasets/allenai/qasper)

## 评估约定

| `--split` | 官方文件 | 论文数 | 问题数 |
|---|---|---:|---:|
| `test` | `qasper-test-v0.3.json` | 416 | 1,451 |

- **数据范围**：评估测试集的全部题目，包括带有图表证据标注的问题。模型只读取论文正文文本和当前问题。人工参考答案及其类型用于评分。[数据下载](../README.md#2-数据准备)
- **论文正文**：沿用作者 LED 的 `full_text` 输入，按原顺序依次读取章节标题和段落，以空行分隔。输入不额外拼接题名、摘要、图注或图像。[官方正文读取实现](https://github.com/allenai/qasper-led-baseline/blob/afd0fb96bf78ce8cd8157639c6f6a6995e4f9089/qasper_baselines/dataset_reader.py#L398-L417)
- **答案生成**：按论文分配问题。同一篇论文的正文只准备一次，优先取同篇的问题，不足一批时加入下一篇。各篇正文可并行准备，各题从对应的正文状态独立贪心作答，每题默认最多生成 128 个新 token。提示要求简洁回答，是非题回答 `Yes` 或 `No`，多个片段以逗号分隔，论文未提供答案时输出 `Unanswerable`。
- **续评方式**：沿用原数据、模型和生成设置。部分完成的论文只为剩余问题重新准备正文状态并作答。
- **运行进度**：终端每 30 秒显示整个划分已完成的题数、本次耗时和平均速度（`q/min`）。速度只计本次新完成并保存评分的题目。各卡的逐题进度、论文 ID 和题号见 `progress/gpu-<设备编号>.log`。

## 公共接口

| 接口 | 约定 |
|---|---|
| `load_qasper(split, data_dir)` | 按官方顺序返回论文、题目和人工标注。论文保留原始 ID 及完整正文，各题通过原始 `question_id` 对齐 |
| `load_adapter(settings)` | 根据方法配置加载模型，返回具有 `prepare_contexts` 和 `answer_batch` 接口的适配器 |
| `prepare_contexts(documents)` | 为本批首次出现的各篇论文并行准备正文状态和待回答问题。适配器接收的题目仅含推理所需信息 |
| `answer_batch(states, questions, complete)` | 从各题对应的状态并行回答，完成一题即回调 `complete`，空回答按官方规则计分 |
| `run_evaluation(...)` | 按论文调度生成，按原始题序保存官方 Answer F1 结果，默认追加 Judge Accuracy |

分词、模型位置窗口检查和具体读写由适配器维护。公共调度参数由 `add_evaluation_arguments(parser, output_root, checkpoint_layout=False)` 定义。按模型或 checkpoint 组织结果的方法传入 `checkpoint_layout=True`，并向 `run_evaluation` 传入 `checkpoint_name` 和评估设置前缀 `output_name`。Full-context 使用模型目录名作为 `checkpoint_name`，`output_name=""` 时默认结果目录名为 `qasper_test`。[数据与输入](data.py) · [评估入口](evaluate.py)

| 参数 | 含义与默认值 |
|---|---|
| `--resume` | 沿用原运行进度，默认关闭 |
| `--benchmark-data` | 输入数据目录，默认 `data/benchmarks/qasper`（通过软链接指向 `data/raw/qasper/qasper-test-v0.3.json`，也可直接传 `data/raw/qasper`） |
| `--split` | `test`（默认） |
| `--output-root` | 输出根目录，默认值由接入方提供 |
| `--output-id` | 结果目录名；Full-context 默认 `qasper_test`，ICAE、AutoCompressors、SDCC 和 LCLM 默认 `<压缩设置>_qasper_test` |
| `--batch-size-per-gpu` | 每卡批处理数，默认 `1` |
| `--max-new-tokens` | 每题最多生成的新 token 数，默认 `128` |
| `--no-llm-as-judge` | 跳过 Judge Accuracy，生成答案并计算官方 Answer F1 |

## 问答评分

- **逐题分数**：预测与参考答案统一转小写，去除英文标点、冠词，按空白切分 token，根据重复词的匹配次数计算 F1。多个抽取片段先以逗号和空格连接成一个答案。若一题有多份人工标注，取最高 F1；并列时以原顺序第一份最高分标注确定答案类型。[官方评分器](https://github.com/allenai/qasper-led-baseline/blob/afd0fb96bf78ce8cd8157639c6f6a6995e4f9089/scripts/evaluator.py) · [本地评分函数](../vendor/qasper.py) · [代码许可证](../vendor/QASPER-LICENSE.txt)
- **汇总口径**：总体 Answer F1 对已答题取算术平均。跳过题的 `answer_type` 取首份标注，仅计题数。`extractive`、`abstractive`、`boolean` 和 `none` 各自统计题数与平均 F1，分别对应抽取、自由文本、是非和不可回答。四组在单次运行中互斥且覆盖全部题目；同一题可能有不同类型的人工标注，最高分标注随预测变化，因此不同运行的分组题数可能不同。不可回答同样计算 Answer F1。证据选择属于独立任务。
- **Judge Accuracy** 默认在官方 Answer F1 写出后计算。逐题核对全部人工标注，预测完整匹配任一参考即可得分。对是非题检查答案极性，对不可回答标注检查是否明确表示论文无法作答。分类型统计沿用官方 F1 所选的答案类型。[裁判配置与补评](../README.md#judge-accuracy)

### 固定可答性分组

`answerability_group(references)` 根据全体人工标注确定 `answerability`。全部可答为 `answerable`，全部不可答为 `unanswerable`，两类并存为 `mixed`。Answer F1 和 Judge Accuracy 均在 `metrics.by_answerability` 按此顺序保存三组，因此可在不同运行间对齐同一批题目。每组记录总题数、已答题数、跳过题数、覆盖率和已答题的平均分。没有作答时分数为 `null`。跳过与方法统计遵循[公共约定](../README.md#问答适配器与覆盖率)。

## 产物与指标

ICAE、AutoCompressors、SDCC 和 LCLM 写入 `<output-root>/eval/<checkpoint_name>/<output-id>/`，默认 ID 为 `<压缩设置>_qasper_test`，例如 `seg2048_qasper_test`。Full-context 写入 `<output-root>/eval/<model_name>/<output-id>/`，`model_name` 取 `--model-path` 指向的目录名，默认 ID 为 `qasper_test`。显式指定 `--output-id` 时以该值作为完整目录名；在相同命令后加 `--resume` 即可续评，自定义 ID 须沿用原值。

| 文件 | 内容 |
|---|---|
| `evaluation_config.json` | 方法与模型配置、生成设置、划分和数据身份 |
| `progress/` | 生成进度与各卡日志，供中断后恢复 |
| `predictions.jsonl` | 按原始题序保存，每行含 `question_id` 和 `predicted_answer`，跳过时预测为 `null` |
| `details.jsonl` | 每题的论文 ID、问题 ID、问题、预测、人工参考答案、答案类型、固定可答性、F1 和可选方法统计 |
| `summary.json` | 评估配置与汇总指标。`metrics.score` 为总体 Answer F1，`metrics.groups` 保存各答案类型的题数及平均分。分数均以 0–1 保存 |

## 结果展示

### 跨运行比较

在项目根目录运行以下任一命令，将 `path/to/...` 替换为实际路径。脚本直接使用根目录的 `.venv/bin/python`，无需激活环境。

```bash
bash benchmarks/qasper/scripts/dashboard.sh --run path/to/run-a path/to/run-b
bash benchmarks/qasper/scripts/dashboard.sh --run-file configs/reproductions/benchmarks/qasper_runs.txt
```

- `--run DIR [DIR ...]` 直接传入一个或多个结果目录，可重复使用。
- `--run-file FILE` 读取 UTF-8 清单，每行一个结果目录，忽略空行与以 `#` 开头的注释行。

两种入口可单独或合用。结果目录须直接包含 `summary.json` 和 `details.jsonl`，相对路径以项目根目录为基准，重复目录会报错。

侧边栏默认全选，按方法分组，多配置方法默认折叠。展开后可单独勾选，悬停可查看完整模型路径和结果目录。切换视图保留选择。文件大小或修改时间变化时，看板会在下次交互时重读结果，也可点击「刷新数据」清空缓存。

方法按首次出现的顺序排列，先读 `--run`，再读 `--run-file`。ICAE 的 `pretrained` 排在 `finetuned` 前。参数可区分 checkpoint 时，同一方法用同色系的深浅表示参数设置。悬停图例可高亮对应序列，单击可切换显隐。

参与比较的运行须使用相同的 test 数据与评分器，题目、所属论文和参考答案须一致。

- **总览与指标对比**展示总体、各答案类型和固定可答性分组的 Answer F1、Judge Accuracy。每题按最高 F1 对应的人工标注归类，各运行的分类题数可能不同。
- **逐题回答对照**支持按论文、答案类型、F1、题号或问题关键词筛选，并展示可用的裁判判定及理由。任一选中运行命中指定答案类型即保留该题。

### 方法看板接入

[公共展示组件](dashboard.py) 的 `show_runs` 和 `load_runs` 均接收非空的 `(展示标签, Path 类型的结果目录)` 序列，标签须唯一。

| 接口 | 用途 |
|---|---|
| `show_runs(runs)` | 读取并校验结果，展示 Answer F1、题数和逐题回答 |
| `load_runs(runs)` | 返回校验后的运行列表，每项含 `label`、`directory`、`summary` 和按 `question_id` 索引的 `records` |
| `show_scores(runs, show_chart=True)` | 展示已加载运行的指标。设 `show_chart=False` 时仅展示统计表 |
| `show_answers(runs)` | 对照已加载运行的同题回答 |

新方法接入跨运行看板时，在[运行配置解析](../comparison_runs.py)中定义模型、checkpoint 和评估参数的读取规则。
