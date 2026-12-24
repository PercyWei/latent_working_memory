# 20261014_公共 Benchmark 数据准备

创建时间：20261014 11:04:16 Asia/Shanghai（UTC+08:00）

最后修订时间：20261224 17:51:18 Asia/Shanghai

本文介绍 RULER、LoCoMo、LongMemEval、QASPER、MuSiQue、LongBench-QA、BABILong 和 LongBench Pro 的数据格式、评估属性、规模与长度统计及准备方式。以下命令均从项目根目录执行。

## 1. 数据概览

### 数据格式

| Benchmark | 文件格式与记录单位 | 正文 | 题目 | 答案 |
|---|---|---|---|---|
| RULER v1 | JSONL，每行一条生成任务 | `input` 中的背景文本 | 同一 `input` 中的任务指令和问题，无独立问题字段 | `outputs`，一个或多个目标答案 |
| LoCoMo | JSON 数组，每条是一段含多道题的多日对话 | `conversation` 中各 `session_n` 的 `speaker`、`text`、可选 `blip_caption`，以及 `session_n_date_time` | `qa[].question` | 常规题用 `answer`，对抗题用 `adversarial_answer` |
| LongMemEval | JSON 数组，每条是一道题及其会话历史 | `haystack_sessions` 中的 `role`、`content`，结合 `haystack_dates` 按日期排列 | `question` 与提问日期 `question_date` | `answer` |
| QASPER v0.3 | JSON 对象，以论文 ID 为键，每篇论文含多道题 | `full_text` 中的 `section_name` 与 `paragraphs`，按章节原顺序拼接 | `qas[].question` | `qas[].answers`，每题可有多份人工标注 |
| MuSiQue-Ans v1.0 | JSONL，每行一道题及其候选段落 | `paragraphs` 中全部段落的 `title`、`paragraph_text`；dev 每题 17–20 段，保留原始顺序 | `question` | `answer` 及别名 `answer_aliases` |
| LongBench-QA | 每个英文问答子集一个 JSONL，每行一道题 | 原始 `context`，相同正文共享预填或编码状态 | `input` | `answers` 中的全部参考答案 |
| BABILong | 每个任务和长度组合一个 JSON 数组，每条一道题 | `input`，含用于推理的事实 | `question` | `target`，单个标签或逗号分隔的标签 |
| LongBench Pro | test 共用一个 JSON 数组，每条一道题 | 原始 `context` | 项目使用 `question_nonthinking`，另有 `question_thinking` | `answer` 字符串列表 |

### 评估属性

| Benchmark | 任务类别 | 官方评估指标 |
|---|---|---|
| RULER v1 | 4 大类、13 项任务：检索（NIAH，8 项）、多跳追踪（VT，1 项）、聚合（CWE/FWE，2 项）、问答（QA，2 项） | **[子串匹配分数](https://github.com/NVIDIA/RULER/blob/c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a/scripts/eval/synthetic/constants.py)**：忽略大小写；QA 命中任一参考答案计 1，否则计 0；其余任务计算命中的目标答案数占目标答案总数的比例。 |
| LoCoMo | 5 类题型：多跳、时间推理、开放域知识、单跳、对抗 | **[答案 F1](https://github.com/snap-research/locomo/blob/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/task_eval/evaluation.py)**：归一化及词干化后计算词级 F1；多跳题对每个参考子答案取最佳匹配 F1，再求平均。<br>**对抗题判分**：回答包含 `no information available` 或 `not mentioned` 计 1，否则计 0（忽略大小写）。 |
| LongMemEval | 6 类题型：单会话用户信息、单会话用户偏好、单会话助手信息、多会话、时间推理、知识更新；另以 `_abs` 标记拒答题 | **[正确性判定](https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/evaluation/evaluate_qa.py)**：[项目指定的裁判](../src/latent_working_memory/benchmark_defaults.py)按官方题型规则，根据问题与参考答案判断回答；正确计 1，否则计 0。 |
| QASPER v0.3 | 4 种答案类型：抽取片段、自由文本、是非、不可回答 | **[Answer F1](https://github.com/allenai/qasper-led-baseline/blob/afd0fb96bf78ce8cd8157639c6f6a6995e4f9089/scripts/evaluator.py)**：预测与数据集参考答案归一化后计算词级 F1，多份参考答案取最高分。<br>**Evidence F1**：预测与数据集参考证据按条目精确匹配计算 F1，多组参考证据取最高分。 |
| MuSiQue-Ans v1.0 | 按推理跳数分 3 组：2 跳、3 跳、4 跳 | **[Answer F1／EM](https://github.com/StonyBrookNLP/musique/blob/922ac98f19a201998dbdae6d7f2887a5258dbdeb/evaluate_v1.0.py)**：答案归一化后，F1 按词级匹配计算，EM 在字符串完全相同时计 1，否则计 0；两项分别取主答案及别名中的最高分。<br>**[Support F1](https://github.com/StonyBrookNLP/musique/blob/922ac98f19a201998dbdae6d7f2887a5258dbdeb/metrics/support.py)**：按预测与参考支持段落索引集合的交集计算 F1。 |
| LongBench-QA | 3 个单文档、3 个多文档英文问答子集 | **[Answer F1](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/metrics.py)** 按词计算 F1，多参考取最高分。本项目对非空子集等权平均，另存按题平均值。 |
| BABILong | 默认评估人物位置、物品位置与先前位置追踪 | **[准确率](https://github.com/booydar/babilong/blob/7a6efee29f5cac03c3c410e6799c80fd2ffe3610/babilong/metrics.py)** 排除题面已有的标签，剩余预测标签须恰好匹配目标。项目对非空任务与长度组合等权平均，另存按题平均值。 |
| LongBench Pro | 11 个一级任务、25 个二级任务，区分全文整合与局部检索 | **[逐题评分与 pass@1](https://github.com/caskcsg/longcontext/blob/49ee3192bd2f9176515444370348aa55db5348ce/LongBench-Pro/modules/utils.py)** 按二级任务采用 NDCG、成对排序准确率、准确率、集合 F1、SubEM 或摘要分数，按题平均。摘要题得分大于 0.65 通过，其余题须满分。 |

### 规模与长度

[LongBench-QA](longbench_qa/README.md#评估约定) 使用 LongBench test 的 1,150 道英文问答题，MultiFieldQA-en 有 150 题，其余五个子集各 200 题。其 `length` 沿用上游定义，未纳入下表的 token 统计。

[BABILong](babilong/README.md) 默认使用 `qa1/qa2/qa3` 的 `0k/8k/16k` 共 900 题。[LongBench Pro](longbench_pro/README.md) 默认使用英文 `8k/16k` 共 250 题，其中 `Full` 140 题、`Partial` 110 题。两者的长度档均沿用上游标记，未纳入下表统计。

长度使用 [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) tokenizer 统计，单位为 tokens，不加特殊 token、不截断。RULER 统计完整题面，其余统计正文（不含问题和聊天模板），正文按表中单位计数，同一对话或论文只计一次；P50、P95 采用线性插值。

RULER 使用默认设置（`chat`、seed 42、每档每任务 100 条）；`length` 包含生成预算，表中为实际题面长度。LongMemEval S 与 Oracle 对应同一批题目。

| Benchmark | 统计单位 | 样本数 | 题目数 | 每样本题数 | 最短–最长 | P50 | P95 |
|---|---|---:|---:|---|---:|---:|---:|
| **RULER v1** | | | | | | | |
| length 8,192 | 题面 | 1,300 | 1,300 | 1 | 5,544–8,100 | 7,910.5 | 8,066 |
| length 16,384 | 题面 | 1,300 | 1,300 | 1 | 12,646–16,286 | 16,120 | 16,250 |
| length 32,768 | 题面 | 1,300 | 1,300 | 1 | 28,345–32,676 | 32,450.5 | 32,642 |
| **LoCoMo** | | | | | | | |
|  | 对话 | 10 | 1,986 | 105–260（均值 198.6） | 13,479–25,580 | 23,548 | 25,557.05 |
| **LongMemEval** | | | | | | | |
| S | 会话历史 | 500 | 500 | 1 | 99,394–110,731 | 106,311 | 107,960.35 |
| Oracle | 会话历史 | 500 | 500 | 1 | 146–22,448 | 5,805.5 | 12,047.9 |
| **QASPER** | | | | | | | |
| test | 论文 | 416 | 1,451 | 1–10（均值 3.49） | 819–29,828 | 4,441.5 | 8,439 |
| **MuSiQue-Ans** | | | | | | | |
| dev | 候选段落集 | 2,417 | 2,417 | 1 | 1,079–5,315 | 2,480 | 3,615.4 |

### 长度分布

每个区间包含 4,096 个整数长度，统计值为数量（占比）。

<details>
<summary>RULER v1</summary>

| 长度区间（tokens） | length 8,192 | length 16,384 | length 32,768 |
|---|---:|---:|---:|
| 4,097–8,192 | 1,300（100.00%） | 0（0.00%） | 0（0.00%） |
| 12,289–16,384 | 0（0.00%） | 1,300（100.00%） | 0（0.00%） |
| 24,577–28,672 | 0（0.00%） | 0（0.00%） | 1（0.08%） |
| 28,673–32,768 | 0（0.00%） | 0（0.00%） | 1,299（99.92%） |

</details>

<details>
<summary>LoCoMo</summary>

| 长度区间（tokens） | LoCoMo |
|---|---:|
| 12,289–16,384 | 1（10.00%） |
| 16,385–20,480 | 2（20.00%） |
| 20,481–24,576 | 4（40.00%） |
| 24,577–28,672 | 3（30.00%） |

</details>

<details>
<summary>LongMemEval</summary>

| 长度区间（tokens） | S | Oracle |
|---|---:|---:|
| 1–4,096 | 0（0.00%） | 170（34.00%） |
| 4,097–8,192 | 0（0.00%） | 255（51.00%） |
| 8,193–12,288 | 0（0.00%） | 50（10.00%） |
| 12,289–16,384 | 0（0.00%） | 16（3.20%） |
| 16,385–20,480 | 0（0.00%） | 8（1.60%） |
| 20,481–24,576 | 0（0.00%） | 1（0.20%） |
| 98,305–102,400 | 7（1.40%） | 0（0.00%） |
| 102,401–106,496 | 273（54.60%） | 0（0.00%） |
| 106,497–110,592 | 219（43.80%） | 0（0.00%） |
| 110,593–114,688 | 1（0.20%） | 0（0.00%） |

</details>

<details>
<summary>QASPER</summary>

| 长度区间（tokens） | test |
|---|---:|
| 1–4,096 | 185（44.47%） |
| 4,097–8,192 | 207（49.76%） |
| 8,193–12,288 | 17（4.09%） |
| 12,289–16,384 | 5（1.20%） |
| 24,577–28,672 | 1（0.24%） |
| 28,673–32,768 | 1（0.24%） |

</details>

<details>
<summary>MuSiQue-Ans</summary>

| 长度区间（tokens） | dev |
|---|---:|
| 1–4,096 | 2,387（98.76%） |
| 4,097–8,192 | 30（1.24%） |

</details>

## 2. 数据准备

数据下载和 RULER 样本生成由用户手动运行，无需 GPU。下载依赖系统 `curl`、`tar` 及项目环境：

```bash
uv sync --frozen
bash benchmarks/scripts/download_benchmarks.sh --benchmark all
```

**原始数据下载：[download_benchmarks.sh](scripts/download_benchmarks.sh)**

下载入口将上游原始文件保存到 `--raw-root`（默认 `data/raw/`）。RULER 还需生成评估样本，其他任务在 `--data-root/<benchmark>/`（默认 `data/benchmarks/<benchmark>/`）下建立相对软链接，供公共评估入口直接读取。

- **RULER v1**：采用固定提交的 [NVIDIA/RULER v1 源码](https://github.com/NVIDIA/RULER/tree/c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a)。
  - 下载源码及 essay、SQuAD、HotpotQA、CWE 词表，保存到 `data/raw/ruler-v1-source/`。
  - 下载 NLTK 的 `punkt`、`punkt_tab`，保存到 `data/raw/nltk_data/tokenizers/`。
- **LoCoMo**：下载[官方 `locomo10.json`](https://github.com/snap-research/locomo/tree/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376) 至 `data/raw/locomo/`，并链接至 `data/benchmarks/locomo/`。
- **LongMemEval-S / Oracle**：下载作者[清洗版](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned)的 S 与 Oracle JSON 至 `data/raw/longmemeval/`，并链接至 `data/benchmarks/longmemeval/`。
- **QASPER v0.3**：从[测试集压缩包](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz)提取 `qasper-test-v0.3.json` 至 `data/raw/qasper/`，并链接至 `data/benchmarks/qasper/`。
- **MuSiQue-Ans v1.0**：由于 test 未公开答案标签，因此使用完整 dev 的 2,417 道题作为当前评估划分。从固定提交的 [`voidful/MuSiQue` 第三方镜像](https://huggingface.co/datasets/voidful/MuSiQue/tree/a7d9f9adf6191604fc67cde318ee1a86fcf7babc)下载原始 `musique_ans_v1.0_dev.jsonl` 至 `data/raw/musique/`，并链接至 `data/benchmarks/musique/`。[官方来源](https://github.com/StonyBrookNLP/musique#data)
- **LongBench-QA** 从 [THUDM/LongBench](https://huggingface.co/datasets/THUDM/LongBench/tree/5e628be450b7e67fb7ae6e201bd6d8f7056f7672) 的 `data.zip` 按需提取六个英文问答子集至 `data/raw/longbench/`，链接至 `data/benchmarks/longbench_qa/`。[单独下载与本地压缩包用法](longbench_qa/README.md#数据准备)
- **BABILong** 从 [RMT-team/babilong](https://huggingface.co/datasets/RMT-team/babilong/tree/ee0d588794c7ac098062ee0d247c733d62e94fe2) 下载默认组合的九个 JSON 到 `data/raw/babilong/data/<任务>/`，链接至 `data/benchmarks/babilong/<任务>/`。[单独下载](babilong/README.md#数据准备)
- **LongBench Pro** 从 [caskcsg/LongBench-Pro](https://huggingface.co/datasets/caskcsg/LongBench-Pro/tree/4996884deae51f5e5d23c88da9d857fc54e5fa15) 下载完整 `longbench_pro.json` 到 `data/raw/longbench_pro/`，链接至 `data/benchmarks/longbench_pro/`。T4 评分另需[准备嵌入模型](longbench_pro/README.md#数据与评分模型)。

| 参数 | 填法与默认值 |
|---|---|
| `--benchmark` | 支持 `all`（默认）、`ruler`、`locomo`、`longmemeval`、`qasper`、`musique`、`longbench_qa`、`babilong` 或 `longbench_pro` |
| `--raw-root` | 所有上游原始下载与素材的存放根目录，默认 `data/raw` |
| `--data-root` | 各公共评估入口的软链接父目录，默认 `data/benchmarks` |

RULER 的 HotpotQA 素材、LongMemEval、MuSiQue、LongBench-QA、BABILong 和 LongBench Pro 默认从 `https://hf-mirror.com` 下载，可通过 `HF_ENDPOINT` 统一覆盖。

通过 ModelScope 分发或还原数据时，保留下列完整目录：

```text
data/
├── raw/
│   ├── locomo/
│   │   └── locomo10.json
│   ├── longmemeval/
│   │   ├── longmemeval_s_cleaned.json
│   │   └── longmemeval_oracle.json
│   ├── qasper/
│   │   └── qasper-test-v0.3.json
│   ├── musique/
│   │   └── musique_ans_v1.0_dev.jsonl
│   ├── longbench/
│   │   └── <子集>.jsonl          # 六个英文问答子集
│   ├── babilong/data/<任务>/
│   │   └── <长度>.json
│   ├── longbench_pro/
│   │   └── longbench_pro.json
│   ├── ruler-v1-source/          # RULER 源码与已下载素材
│   └── nltk_data/                # punkt、punkt_tab 及其目录结构
└── benchmarks/
    ├── locomo/
    │   └── locomo10.json -> ../../raw/locomo/locomo10.json
    ├── longmemeval/
    │   ├── longmemeval_s_cleaned.json -> ../../raw/longmemeval/longmemeval_s_cleaned.json
    │   └── longmemeval_oracle.json -> ../../raw/longmemeval/longmemeval_oracle.json
    ├── qasper/
    │   └── qasper-test-v0.3.json -> ../../raw/qasper/qasper-test-v0.3.json
    ├── musique/
    │   ├── musique_ans_v1.0_dev.jsonl -> ../../raw/musique/musique_ans_v1.0_dev.jsonl
    │   └── musique_dev_ext.jsonl    # 按需生成的固定扩长正文和支撑段区间
    ├── longbench_qa/
    │   └── <子集>.jsonl -> ../../raw/longbench/<子集>.jsonl
    ├── babilong/<任务>/
    │   └── <长度>.json -> ../../../raw/babilong/data/<任务>/<长度>.json
    └── longbench_pro/
        └── longbench_pro.json -> ../../raw/longbench_pro/longbench_pro.json
```

**RULER 样本生成：[generate_ruler.sh](scripts/generate_ruler.sh)**

使用上述固定版本的源码与素材，仅加载 tokenizer 构造样本。示例中的 `MODEL_PATH` 为模型路径，省略 `--model-path` 时采用[项目的 RULER 预设](../src/latent_working_memory/benchmark_defaults.py)。源码目录不在默认位置时，传入对应的 `--ruler-source-dir`。样本保存为 `<output-dir>/<length>/<task>/test.jsonl`。

```bash
bash benchmarks/scripts/generate_ruler.sh \
  --model-path "$MODEL_PATH" \
  --lengths 8192 16384 32768 \
  --num-samples 100 \
  --seed 42
```

| 参数 | 填法与默认值 |
|---|---|
| `--ruler-source-dir` | 已下载的 RULER 源码及素材目录，默认 `data/raw/ruler-v1-source` |
| `--output-dir` | 默认 `data/benchmarks/ruler-v1/<model-name>`；显式指定时直接使用该目录，不附加模型名 |
| `--model-path` | 与训练一致的 tokenizer 来源，可指定本地路径或 HF repo ID，默认使用项目预设 |
| `--prompt-format` | `chat`（默认）或 `base`，输入协议见下文 |
| `--tasks` | 空格分隔的 RULER 任务名称；默认全部 13 项 |
| `--lengths` | 空格分隔的长度列表，默认 `8192 16384 32768` |
| `--tokens-to-generate` | 可选，统一覆盖各任务的生成预算；默认沿用官方任务预算 |
| `--num-samples` | 每个长度、每项任务的样本数，默认 `100` |
| `--seed` | 样本生成的随机种子，默认 `42` |

- **输出目录**：`<model-name>` 取模型路径末级目录名或 HF 仓库名。已有长度目录拒绝覆盖；修改设置或失败重试时，移走对应目录或指定新的 `--output-dir`。
- **长度预算**：`<length>` 包括完整输入与生成预算。`chat` 为聊天模板预留空间，`base` 为 BOS 等特殊 token 预留空间。默认生成预算为 NIAH 128、VT 30、CWE 120、FWE 50、QA 32 tokens。
- **输入格式**：保留官方 `input`、`outputs`、`answer_prefix` 等字段。聊天评估只使用 `input`；`base` 评估使用 `input + answer_prefix`。多值／多 query 任务保持一条输入、一次回答。
- **生成器**：`base` 的 NIAH 使用[本地 NVIDIA 生成器副本](vendor/ruler_niah.py)，其余任务使用下载的官方生成器。

## 3. 评估入口

各方法的运行说明列出模型配置、评估命令与看板入口。

| 方法 | 运行说明 |
|---|---|
| v4 | [Benchmark 评估与看板](../src/latent_working_memory/v4/benchmarks/README.md) |
| v4.1 | [独立评估与结果看板](../src/latent_working_memory/v4_1/scripts/README.md#4-独立评估) |
| Vanilla | [完整上下文评估，支持七项问答任务和 RULER](../src/latent_working_memory/baselines/vanilla/README.md) |
| BM25-RAG | [按 BM25 得分检索，支持七项问答任务](../src/latent_working_memory/baselines/bm25_rag/README.md) |
| Dense-RAG | [按向量相似度检索，支持七项问答任务](../src/latent_working_memory/baselines/dense_rag/README.md) |

三种基线的入口为 `src/latent_working_memory/baselines/<method>/scripts/eval_<task>.sh`，其中 `<method>` 取 `vanilla`、`bm25_rag` 或 `dense_rag`。默认使用 `--model-path` 指定的基座，可用 `--lora-path` 在加载时合并本地 LoRA。结果写入 `artifacts/baselines/<method>/eval/<基座名>[+<LoRA名>]/<output-id>/`。

两种 RAG 基线按篇建立索引，按题检索并按原文顺序拼接入选块。默认取前 8 块（`--top-k 8`），也可用 `--budget-ratio` 按原文 token 数的比例限制包含模板和问题的完整输入。首块放不下时记录 `budget_infeasible`。默认结果目录名以预算标记开头，例如 `k8_locomo`、`r20_m8_qasper_test`。

### 问答适配器与覆盖率

下列七个问答评估共用 [DocumentAdapter](documents.py)。各方法决定如何分词、检查窗口和处理超窗输入，也负责计算自己的长度、保留量与耗时。生成预算由任务给出，方法可在分配窗口时预留这部分空间。

- 正常作答时回调 `complete(question, {"prediction": text, ...})`，可先截断、压缩或检索。空字符串也算作答。
- 跳过时回调 `complete(question, skipped_answer(reason, **extra))`。其中 `reason` 为非空字符串，结果包含 `prediction=null`、`status="skipped"` 和 `skip_reason`。整篇无法处理时，`prepare_contexts` 可返回 `state=None`，保留原题序，由 `answer_batch` 对每题回调一次。续评将跳过记录视为已完成。
- `details.jsonl` 保留与评分字段不冲突的附加信息，例如 `stop_reason`、`prompt_tokens`、`generated_tokens`、`input_truncated` 和 `retained_tokens`。非空 `PreparedConversation.statistics` 写入每题的 `context`。输出达到生成预算和输入被截断分别由方法记录。
- 每个 `run_evaluation` 均可传入 `summarize_method(rows, contexts)`。回调接收按题序排列的全部记录和按正文去重的统计字典，同一正文的统计须一致。续评重建索引时允许 `index_seconds` 不同，按文档汇总采用原题序中的首份实测值，逐题记录保留各自的实测值。LoCoMo 使用对话 ID，QASPER 使用论文 ID，MuSiQue 使用题号，LongBench-QA 使用含子集名的正文 ID，其他任务使用正文文本的稳定标识。回调返回的非空字典保存到 `summary.json` 的 `method_metrics`。

`metrics.samples` 为总题数，`answered_samples`、`skipped_samples` 分别为已答和跳过的题数，`coverage` 为已答比例。含 `missing_predictions` 的任务将其记为跳过题数。跳过题的预测和得分为 `null`，不请求裁判。各项分数只统计已答题，整组跳过时分数为 `null`。比较方法时需同时查看覆盖率和得分。

LongMemEval 和 LongBench Pro 分开生成与评分。提交独立评分时请连同官方格式的 `predictions.jsonl` 一起复制 `evaluation_config.json` 和 `generation_stats.jsonl`。跳过题用空字符串占位，评分器根据伴随文件区分跳过和实际空答。续评会核对预测、生成统计和已完成的评分明细。

### 公共 LoCoMo 评估

各方法共用 [LoCoMo 评估接口](locomo/README.md)。[LCLM](../reproductions/lclm/README.md) 支持压缩和纯文本两种模式。[LatentPress](../reproductions/latentpress/README.md#公共评估) 将完整历史均匀压缩为软槽，按压缩倍率和编码窗长区分运行。[GMSA](../reproductions/gmsa/README.md#公共评估) 对连续 token 分组取均值，默认运行名为 `cr16_w0_locomo`。[COCOM](../reproductions/cocom/README.md#公共评估) 分窗编码正文，4× 权重在默认窗长下的运行名为 `cr4_w128_locomo`。[PISCO](../reproductions/pisco/README.md#公共评估) 通过独立压缩器写入软槽，16× 权重在默认窗长下的运行名为 `cr16_w128_locomo`。

### 公共 LongMemEval 评估

Vanilla、BM25-RAG、Dense-RAG、ICAE v2、AutoCompressors、SDCC、LCLM、LatentPress、GMSA、COCOM、PISCO、LaCT、E²-TTT 和 In-Place TTT 均提供 `scripts/eval_longmemeval.sh`。[使用说明](longmemeval/README.md) · [裁判配置](longmemeval/README.md#问答评分)

### 公共 QASPER 评估

Vanilla、BM25-RAG、Dense-RAG、ICAE v2、AutoCompressors、SDCC、LCLM、LatentPress、GMSA、COCOM 和 PISCO 均通过 `scripts/eval_qasper.sh` 评估 test。[公共协议与续评参数](qasper/README.md) · [ICAE](../reproductions/icae/README.md) · [AutoCompressors](../reproductions/autocompressors/README.md) · [SDCC](../reproductions/sdcc/README.md) · [LCLM](../reproductions/lclm/README.md) · [LatentPress](../reproductions/latentpress/README.md#公共评估) · [GMSA](../reproductions/gmsa/README.md#公共评估) · [COCOM](../reproductions/cocom/README.md#公共评估) · [PISCO](../reproductions/pisco/README.md#公共评估)

### 公共 MuSiQue 评估

已有扩长段落池时，在项目根目录运行 `uv run --frozen -m benchmarks.musique.extend` 生成 `data/benchmarks/musique/musique_dev_ext.jsonl`。也可用 `--qa` 和 `--wikipedia` 从官方 dev 与 Wikipedia 一步构建。两种方式共用[段落集 QA 扩长逻辑](qa_extension/README.md)。[命令与证据读取](musique/README.md#生成扩长版)

Vanilla、BM25-RAG、Dense-RAG、ICAE v2、AutoCompressors、SDCC、LCLM、LatentPress、GMSA、COCOM 和 PISCO 均通过 `scripts/eval_musique.sh` 评估 MuSiQue-Ans dev。默认输入为 `official`，可指定 `--input-variant ext` 读取固定扩长正文。默认生成预算为 32 个 token。[公共协议与续评参数](musique/README.md) · [ICAE](../reproductions/icae/README.md) · [AutoCompressors](../reproductions/autocompressors/README.md) · [SDCC](../reproductions/sdcc/README.md) · [LCLM](../reproductions/lclm/README.md) · [LatentPress](../reproductions/latentpress/README.md#公共评估) · [GMSA](../reproductions/gmsa/README.md#公共评估) · [COCOM](../reproductions/cocom/README.md#公共评估) · [PISCO](../reproductions/pisco/README.md#公共评估)

### 公共 LongBench-QA 评估

Vanilla、BM25-RAG、Dense-RAG、ICAE v2、AutoCompressors、SDCC、LCLM、LatentPress、GMSA、COCOM 和 PISCO 均提供 `scripts/eval_longbench_qa.sh`。默认评估六个英文问答子集，也可通过 `--subsets` 选择部分子集。用 `benchmarks/longbench_qa/scripts/dashboard.sh` 比较同一组子集的运行。[生成预算、评分与看板](longbench_qa/README.md)

### 公共 BABILong 评估

[BABILong 公共接口](babilong/README.md) 通过 `--tasks` 和 `--lengths` 选择组合。相同正文共享预填状态或检索索引，各题追加零样本任务指令、输出要求和问题。各卡逐题计算准确率，汇总按任务和长度分组。不同方法的逐题结果只在同任务、同长度内配对。

### 公共 LongBench Pro 评估

[LongBench Pro 公共接口](longbench_pro/README.md) 按语言、长度、上下文需求和一级任务筛选。每题使用 `question_nonthinking` 贪心生成一次，全部生成进程退出后启动评分。用 `--skip-scoring` 可先保存预测，稍后在另一台机器[独立评分](longbench_pro/README.md#独立评分)。有已作答的摘要题时，评分进程会加载嵌入模型。Dense-RAG 用 `--scoring-embedding-model-path` 和 `--scoring-embedding-batch-size` 单独指定评分模型与批量。

### Judge Accuracy

LoCoMo、QASPER、MuSiQue-Ans、LongBench-QA 和 BABILong 的公共评估脚本先生成答案并保存官方指标，再默认使用[项目指定的裁判](../src/latent_working_memory/benchmark_defaults.py)计算 Judge Accuracy。加 `--no-llm-as-judge` 可只计算官方指标，`--judge` 可显式启用裁判评分。

裁判评分默认并发 8 个请求。每道已答题通过公共 API 提交问题、参考答案及模型预测。LongBench-QA 另提交子集名称，BABILong 另提交任务名称。总体 Judge Accuracy 在 LongBench-QA 上按有作答的子集、在 BABILong 上按有作答的任务与长度组合做宏平均，两者另存按题计算的微平均。其他任务按题统计总体正确率。[公共 API](chat_api.py) · [各任务判分提示](answer_judge.py)

#### 裁判 API 渠道

完整评估和独立评分均支持 `--judge-provider`，LongMemEval 的官方评分也使用同一配置。项目根目录的 `.env` 和同名环境变量均可配置，环境变量优先。

| 调用方式 | 密钥 | API 基础地址 |
|---|---|---|
| 省略参数 | `OPENAI_API_KEY` | `OPENAI_BASE_URL`，未设置时用 `https://api.openai.com/v1` |
| `--judge-provider official` | `OPENAI_API_KEY_OFFICIAL` | `OPENAI_BASE_URL_OFFICIAL` |

渠道名由英文字母、数字或下划线组成，读取配置时转为大写后缀。指定渠道的密钥和基础地址均须填写，缺项时直接报错。脚本在基础地址后拼接 `/chat/completions`。

渠道只决定请求发往哪里。切换时保持裁判模型、提示词和生成参数一致，配合 `--resume` 只补缺失判定。新判定在逐题结果的 `judge_provider` 中记录渠道名，默认记为 `default`。评分产物不保存密钥或 API 地址。

#### Judge Accuracy 补评

已有结果可直接传入包含 `summary.json` 和 `details.jsonl` 的目录补评。裁判评分中断后加 `--resume`，可用 `--concurrency` 调整并发数。

```bash
uv run --frozen python -m benchmarks.judge_score --run-dir path/to/run
uv run --frozen python -m benchmarks.judge_score --run-dir path/to/run --resume --judge-provider official --concurrency 4
```

裁判配置保存在 `judge_config.json`，判定和简短理由按原题序逐步写入 `judge_details.jsonl`，全部完成后生成 `judge_summary.json`。续评核对裁判配置和原逐题结果，只补缺失题目。看板单独展示裁判准确率，并可查看逐题理由。所选运行的裁判配置不同时，各运行的裁判分数可在详细统计中查看。
