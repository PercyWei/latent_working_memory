# 20261127_MuSiQue 公共评估

创建时间：20261127 15:58:00 Asia/Shanghai

最后修订时间：20261215 18:34:31 Asia/Shanghai

MuSiQue 是需要关联多篇文档完成 2–4 跳推理的问答数据集。本目录维护 MuSiQue-Ans v1.0 的读取、答案生成调度、本地 Answer F1／EM 评分及结果展示。[原论文](https://aclanthology.org/2022.tacl-1.31/) · [官方仓库](https://github.com/StonyBrookNLP/musique)

## 评估约定

| `--split` | 官方文件 | 问题数 |
|---|---|---:|
| `dev` | `musique_ans_v1.0_dev.jsonl` | 2,417 |

- **数据范围**：使用 MuSiQue-Ans 开发集的全部可回答问题。划分选择见[公共 benchmark 指南](../README.md)。通过 `bash benchmarks/scripts/download_benchmarks.sh --benchmark musique` 下载原始数据至 `data/raw/musique/`，并自动在 `data/benchmarks/musique/` 下建立相对软链接。
- **上下文**：按原始顺序拼接每题全部候选段落的标题和正文，以空行分隔，保留支持段落和干扰段落。dev 每题含 17–20 个段落。问题分解用于统计跳数，参考答案及别名用于评分。
- **答案生成**：每题独立准备正文状态并贪心作答，提示要求仅输出简洁答案。各题上下文准备和回答可按批并行执行。
- **续评方式**：沿用原数据、模型和生成设置，复用已完成并评分的逐题结果，补齐剩余问题。

[Full Context](../../src/latent_working_memory/full_context/README.md#4-musique-ans) 与 v3.3.1 统一使用 32 个新 token 的默认生成上限和同一套问答提示。原版 `musique_dev` 按官方顺序拼接 `Title: <标题>\n<正文>`，段间用两个换行符分隔，真值证据不参与选段和排列。扩长版 `musique-dev-ext` 复用 v3.3.1 的选段和证据分散策略。看板按评估集分别核对数据指纹、展示汇总，按题号、问题与参考答案对齐逐题结果。

## 公共接口

| 接口 | 约定 |
|---|---|
| `load_musique(split, data_dir, input_variant="official")` | 默认按官方顺序读取完整候选正文，扩长版保留分卡前的行号和原始段落 |
| `load_adapter(settings)` | 根据方法配置加载模型，返回实现 `DocumentAdapter` 的适配器 |
| `prepare_contexts(documents)` | 为本批每题的候选上下文准备独立状态。输入为 `(正文, 问题列表)`，每份正文对应当前一题，题目仅含推理所需信息 |
| `answer_batch(states, questions, complete)` | 从各题对应的状态并行回答，完成一题即回调 `complete`，空回答按官方规则计分 |
| `run_evaluation(...)` | 调度逐题生成，按原始题序保存官方 Answer F1／EM 结果，默认追加 Judge Accuracy |

分词、模型位置窗口检查和具体读写由适配器维护，公共调度复用 [DocumentAdapter](../documents.py)。公共参数由 `add_evaluation_arguments(parser, output_root, checkpoint_layout=False)` 定义。按 checkpoint 组织结果时传入 `checkpoint_layout=True`，并向 `run_evaluation` 传入 `checkpoint_name` 和表示当前设置的 `output_name`。[数据与输入](data.py) · [评估入口](evaluate.py)

| 参数 | 含义与默认值 |
|---|---|
| `--resume` | 沿用原运行进度，默认关闭 |
| `--benchmark-data` | 输入数据目录，默认 `data/benchmarks/musique`（通过软链接指向 `data/raw/musique/musique_ans_v1.0_dev.jsonl`，也可直接传 `data/raw/musique`） |
| `--split` | 仅支持 `dev`（默认） |
| `--output-root` | 输出根目录，默认值由接入方提供 |
| `--output-id` | 结果目录名，默认值见[产物与指标](#产物与指标) |
| `--batch-size-per-gpu` | 每卡批处理数，默认 `1` |
| `--max-new-tokens` | 每题最多生成的新 token 数，Full Context 默认 `32`，其他接入方法默认 `128` |
| `--no-llm-as-judge` | 跳过 Judge Accuracy，生成答案并计算官方 Answer F1／EM |

## 问答评分

- **逐题分数**：采用官方答案评分规则，预测与参考答案统一转小写，去除英文标点、冠词并归一化空白。EM 判断归一化后的字符串是否完全相同；F1 按空白切分 token，根据重复词的匹配次数计算。参考答案包含主答案和别名，EM 和 F1 分别取各参考答案中的最高分。[官方评分实现](https://github.com/StonyBrookNLP/musique/blob/922ac98f19a201998dbdae6d7f2887a5258dbdeb/metrics/answer.py) · [本地评分函数](../vendor/musique.py) · [许可证](../vendor/MUSIQUE-LICENSE.txt)
- **汇总口径**：总体 Answer F1 和 EM 对全部问题取算术平均，另按 2、3、4 跳分别统计题数及平均分。当前任务评估最终答案，不生成或评分支持段落预测。
- **Judge Accuracy** 默认在官方 Answer F1／EM 写出后计算。裁判核对完整多跳问题的最终答案，完整匹配官方主答案或任一别名即可得分。总体及分跳数均按题统计。[裁判配置与补评](../README.md#judge-accuracy)

## 产物与指标

结果目录由公共 `evaluation_directory` 统一构造。普通布局为 `<output-root>/eval/<output-id>/musique/dev/`，默认 ID 为 `<output_name>_<YYYYMMDD-HHMM>`，续评时指定原 ID。checkpoint 布局为 `<output-root>/eval/<checkpoint_name>/<output-id>/`，默认 ID 为 `<output_name>_musique_dev`，无前缀时为 `musique_dev`。显式指定的 ID 用作完整目录名。[目录规则](../output.py)

| 文件 | 内容 |
|---|---|
| `evaluation_config.json` | 方法与模型配置、生成设置、划分和数据身份 |
| `progress/` | 逐题进度与各卡日志，供中断后恢复 |
| `predictions.jsonl` | 按原始题序保存，每行含 `question_id` 和字符串 `predicted_answer` |
| `details.jsonl` | 每题的 `question_id`、`question`、`hops`、`predicted_answer`、`references`、`score`（F1）和 `exact_match`（EM） |
| `summary.json` | 评估配置及汇总；`metrics.score` 为总体 F1，`metrics.exact_match` 为总体 EM，`metrics.groups` 按 `hops` 保存题数及两项分数。分数均以 0–1 保存 |

## 结果展示

### 跨运行比较

在项目根目录运行以下任一命令，将 `path/to/...` 替换为实际路径。脚本直接使用根目录的 `.venv/bin/python`，无需激活环境。

```bash
bash benchmarks/musique/scripts/dashboard.sh --run path/to/run-a path/to/run-b
bash benchmarks/musique/scripts/dashboard.sh --run-file path/to/runs.txt
```

- `--run DIR [DIR ...]` 接收一个或多个结果目录，可重复指定。
- `--run-file FILE` 读取 UTF-8 清单，每行一个结果目录，忽略空行及以 `#` 开头的整行注释。

两种入口可单独或合用。结果目录须直接包含 `summary.json` 和 `details.jsonl`，相对路径以项目根目录为基准，重复目录会报错。

侧边栏默认全选，按方法分组，多配置方法默认折叠。展开后可单独勾选，悬停可查看完整模型路径和结果目录。切换视图保留选择。文件大小或修改时间变化时，看板会在下次交互时重读结果，也可点击「刷新数据」清空缓存。

方法按首次出现的顺序排列，先读 `--run`，再读 `--run-file`。ICAE 的 `pretrained` 排在 `finetuned` 前。参数可区分 checkpoint 时，同一方法用同色系的深浅表示参数设置。悬停图例可高亮对应序列，单击可切换显隐。

同一输入协议内的运行须使用相同数据和评分器。看板跨协议按题号核对问题、跳数和参考答案。原版 dev 和扩长版 dev-ext 可分别勾选，同配置共用一个勾选项和一种颜色。

- **总览与指标对比**按设置分别展示总体及各跳数的 Answer F1、Answer EM 和可用的 Judge Accuracy。两种设置同时选中时，配对图表列出同配置的总体 Answer F1 和 Answer EM 差值，按 dev-ext 减 dev 计算。
- **逐题回答对照**支持按推理跳数、判定、题号或问题关键词筛选。所有选中运行都有裁判结果时按裁判判定筛选，其余情况按 Answer EM 筛选。

### 方法看板接入

[展示组件](dashboard.py) 的 `runs` 输入为 `(标签, Path 类型的结果目录)` 序列。

| 接口 | 用途 |
|---|---|
| `show_runs(runs)` | 加载并校验结果，展示交互图、指标表格与逐题回答 |
| `load_runs(runs)` | 返回经校验的运行列表，供 `show_scores(loaded)` 和 `show_answers(loaded)` 分开渲染 |
| `comparison_panels(metrics)` | 返回 F1 与 EM 两组主图指标 |

新方法接入公共比较时，在 [comparison_runs.py](../comparison_runs.py) 定义模型与评估参数的读取规则。

[checkpoint 看板入口](../checkpoint_dashboard.py) 分别展示模型或 checkpoint 目录下已评分的 dev 和 dev-ext 结果。
