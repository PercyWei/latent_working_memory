# 20261019_Vanilla 基线评估

创建时间：20261019 20:16:32 Asia/Shanghai（UTC+08:00）

最后修订时间：20261229 10:43:05 Asia/Shanghai

Vanilla 基线使用原生基座或合并 LoRA 后的模型读取完整输入，贪心生成答案。支持 LoCoMo、LongMemEval（S 和 Oracle）、QASPER、MuSiQue-Ans、LongBench-QA、BABILong、LongBench Pro 和 RULER。[公共数据准备](../../../../benchmarks/README.md)

## 一、运行环境

从项目根目录运行，脚本使用项目的 `.venv`。推理默认以 BF16 加载权重，关闭模型级自动混合精度（autocast），注意力使用 FlashAttention 2。[主环境准备](../../../../README.md#主环境与开发)

## 二、benchmark 评估

| 完整评估脚本共同参数 | 用途与默认值 |
|---|---|
| `--resume` | 在原评估命令后添加即可续评，沿用原模型、输出根目录和自定义 ID |
| `--judge-provider` | 仅用于调用裁判的任务。默认用无后缀配置。指定 `official` 时读取 `_OFFICIAL` 这组配置，续评可切换[裁判 API 渠道](../../../../benchmarks/README.md#裁判-api-渠道) |
| `--model-path` | 本地基座模型目录，默认 `~/models/Qwen3-4B-Instruct-2507` |
| `--lora-path` | 可选的本地 LoRA 目录。模型加载时合并并卸载适配器，续评沿用相同目录 |
| `--dtype` | 权重精度，支持 `bf16`（默认）和 `fp32` |
| `--attention-implementation` | 注意力实现，支持 `flash_attention_2`（默认）和 `sdpa`。FP32 权重使用 FlashAttention 2 时须开启 `--mixed-precision` |
| `--mixed-precision` | 为 FP32 权重启用 BF16 autocast，默认关闭 |
| `--seed` | 随机种子，默认 `42` |
| `--benchmark-data` | 输入数据目录。RULER 首次运行时必填，其他任务的默认路径见各任务小节 |
| `--output-root` | 输出根目录，默认 `artifacts/baselines/vanilla` |
| `--output-id` | 默认 `<task>` |
| `--batch-size-per-gpu` | 每卡批处理数，默认 `1` |

- **运行方式**：每张可见 GPU 加载一个模型副本。下列七个问答任务中，完整输入加回答预算超出模型位置窗口时逐题跳过，记录 `skip_reason="model_window_exceeded"`、`prompt_tokens`、`max_new_tokens` 和 `model_window`。整篇均超窗时跳过预填。已答题按原任务规则计分，汇总同时报告[覆盖率](../../../../benchmarks/README.md#问答适配器与覆盖率)。
- **方法指标**：评估入口在评分后将已答题的平均输入长度（`mean_prompt_tokens`）、平均生成长度（`mean_generated_tokens`）、平均生成耗时（`mean_generation_seconds`，含分摊的预填时间），以及耗尽回答预算的题数和比例（`max_new_tokens_samples`、`max_new_tokens_rate`）写入 `summary.json` 的 `method_metrics`。全部跳过时省略该字段。
- **有效压缩比**：`mean_ecr` 按已答题等权平均。Vanilla 读取完整正文，每题的有效压缩比均为 1。LongBench-QA 另用 `ecr_by_dataset` 记录各子集均值，全部跳过的子集记为 `null`。
- **输入与解码**：使用基座模型的聊天模板和对应任务的系统提示，将完整会话历史或文档正文与问题放在同一条 user 消息中，从 assistant 起始标记贪心生成回答。Qwen Instruct 关闭 thinking。[输入构造](../../prompts.py)
- **产物保存**：每次评估的配置、进度和结果统一写入 `<output_root>/eval/<model_name>/<output_id>/`。原生模型的 `<model_name>` 取 `--model-path` 指向的目录名。指定 `--lora-path` 时用 `<基座目录名>+<LoRA 目录名>`，并在计划中记录 LoRA 的绝对路径与文件指纹。`<task>` 标识评估任务，默认路径见各任务小节。

<a id="locomo"></a>

### 1. LoCoMo

| 完整评估脚本参数 | 用途与默认值 |
|---|---|
| `--benchmark-data` | 默认 `data/benchmarks/locomo` |
| `--no-llm-as-judge` | 跳过 Judge Accuracy，只计算官方 F1 |

- **评估范围**：覆盖 10 段完整对话中类别 1–4 的 1,540 道题。[LoCoMo 评估协议](../../../../benchmarks/locomo/README.md)
- **推理方式**：按对话分配 GPU，每段对话的公共前缀只预填一次。各题从该前缀的 KV 缓存独立生成回答。
- **回答长度与评分**：每题最多生成 50 个 token。按官方规则逐题计算 F1，再对已答题取平均。
- **产物保存**：评估结果默认写入 `<output_root>/eval/<model_name>/locomo/`。

```bash
CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/baselines/vanilla/scripts/eval_locomo.sh \
  --model-path ~/models/Qwen3-4B-Instruct-2507 \
  --batch-size-per-gpu 2
```

<a id="longmemeval-s-与-oracle"></a>

### 2. LongMemEval

| 完整评估脚本参数 | 用途与默认值 |
|---|---|
| `--benchmark-data` | 默认 `data/benchmarks/longmemeval` |
| `--split` | 支持 `longmemeval_s_cleaned`（默认）和 `longmemeval_oracle` |
| `--max-new-tokens` | 每题最多生成的 token 数，默认 `128` |

- **评估范围**：S 和 Oracle 使用相同的 500 道题。S 提供证据会话和干扰会话，Oracle 只提供证据会话。
- **输入长度**：按示例模型 Qwen3-4B-Instruct-2507 的 tokenizer 统计，计入系统提示和聊天模板后，S 每题为 99,491–110,826 个 token，Oracle 为 259–22,567 个 token。
- **推理方式**：相同的完整历史归到同一卡。模型按日期顺序读入会话历史，以最多 4,096 个 token 为一块并行预填新历史。各题从对应的前缀 KV 出发，读入提问日期和问题后并行作答。
- **自动评分**：生成全部回答后，脚本调用 `gpt-6-luna`，按官方分题型提示词逐题判定正误，汇总准确率。[裁判配置与评分口径](../../../../benchmarks/longmemeval/README.md#问答评分)
- **产物保存**：评估结果默认写入 `<output_root>/eval/<model_name>/<split>/`。

```bash
CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/baselines/vanilla/scripts/eval_longmemeval.sh \
  --split longmemeval_s_cleaned \
  --model-path ~/models/Qwen3-4B-Instruct-2507 \
  --batch-size-per-gpu 2
```

| 独立评分代码参数 | 用途与默认值 |
|---|---|
| `--run-dir` | 必填，所选设置的结果目录 |
| `--benchmark-data` | 默认沿用生成时记录的数据目录 |
| `--resume` | 用于续评分，默认关闭 |

- **独立评分**：已有完整回答时，可在项目根环境中直接评分，无需重新运行 Vanilla 推理。

```bash
uv run -m benchmarks.longmemeval.score \
  --run-dir artifacts/baselines/vanilla/eval/Qwen3-4B-Instruct-2507/longmemeval_s_cleaned
```

### 3. QASPER

| 完整评估脚本参数 | 用途与默认值 |
|---|---|
| `--benchmark-data` | 默认 `data/benchmarks/qasper` |
| `--split` | 支持 `test`（默认） |
| `--max-new-tokens` | 每题最多生成的 token 数，默认 `128` |
| `--no-llm-as-judge` | 跳过 Judge Accuracy，只计算官方 Answer F1 |

- **评估范围**：test 包含 416 篇论文、1,451 道题。[QASPER 评估协议](../../../../benchmarks/qasper/README.md)
- **输入长度**：按示例模型 Qwen3-4B-Instruct-2507 的 tokenizer 统计，计入系统提示和聊天模板后，test 每题为 893–29,902 个 token。加上默认回答预算后均在模型的 262,144 个 token 窗口内。
- **推理方式**：按论文分配 GPU，每篇论文的公共前缀只预填一次。各题从该前缀的 KV 缓存独立生成回答。
- **评分口径**：在本地逐题计算官方 Answer F1。每题取各参考答案中的最高分，再对已答题取平均。
- **产物保存**：评估结果默认写入 `<output_root>/eval/<model_name>/qasper_<split>/`。

```bash
CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/baselines/vanilla/scripts/eval_qasper.sh \
  --split test \
  --model-path ~/models/Qwen3-4B-Instruct-2507 \
  --batch-size-per-gpu 2
```

### 4. MuSiQue-Ans

用 `--input-variant` 选择评估集。两者均覆盖 MuSiQue-Ans v1.0 完整 dev 的 2,417 题，默认贪心生成至多 32 个 token。`--benchmark-data` 指向文件所在目录，`--max-new-tokens` 指定生成上限。

| 输入协议 | 数据文件 | 默认 `output_id` |
|---|---|---|
| `official`（默认） | `data/benchmarks/musique/musique_ans_v1.0_dev.jsonl` | `musique_dev` |
| `ext` | `data/benchmarks/musique/musique_dev_ext.jsonl` | `musique-dev-ext` |

- 原版严格按[官方候选段落顺序](../../../../benchmarks/musique/README.md#评估约定)读取全部标题和正文。真值标注不参与正文构造。
- 扩长版先按 [v3.3.1 评估协议](../../v3_3_1/scripts/README.md#musique-dev-ext-扩长评测集)生成一次固定正文。各方法共享同一文件，推理时的 `--seed` 不改变选段和顺序。
- 两种输入均与 v3.3.1 共用系统提示、正文格式和问题模板。基座以全局因果注意力读取原文，每次最多预填 4,096 个 token，前段 KV 持续可见。模型和 tokenizer 的结束 token 均可终止生成。

```bash
for variant in official ext; do
  CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/baselines/vanilla/scripts/eval_musique.sh \
    --input-variant "$variant" --batch-size-per-gpu 2
done
```

按题分卡，按原始题序保存预测并统计总体和 2、3、4 跳的 EM、F1 与 Judge Accuracy。加 `--no-llm-as-judge` 可只计算 EM 和 F1。续评在原命令后加 `--resume`，沿用同一输入协议、数据、模型和生成设置。公共看板按评估集分组展示。

### 5. LongBench-QA

默认从 `data/benchmarks/longbench_qa` 读取[六个英文 QA 子集](../../../../benchmarks/longbench_qa/README.md)的 test 数据。相同正文分配到同一卡，按每块最多 4,096 个 token 预填一次，各题从共享前缀独立贪心作答。默认按子集使用 128、64 或 32 个新 token 的预算，`--max-new-tokens` 可统一覆盖。

```bash
CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/baselines/vanilla/scripts/eval_longbench_qa.sh \
  --model-path ~/models/Qwen3-4B-Instruct-2507 \
  --batch-size-per-gpu 2
```

总体 Answer F1 和 Judge Accuracy 均对有作答的子集等权平均。加 `--no-llm-as-judge` 可只计算 F1。结果默认写入 `<output_root>/eval/<model_name>/longbench_qa/`。只评部分子集时可追加 `--subsets qasper hotpotqa --output-id longbench_qa_qasper-hotpotqa`，将结果与全量评估分开保存。

### 6. BABILong

默认从 `data/benchmarks/babilong` 读取 `qa1`、`qa2`、`qa3` 在 `0k`、`8k`、`16k` 三档长度上的 900 道 test 题。每块最多预填 4,096 个 token，每题默认最多生成 20 个 token。

```bash
CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/baselines/vanilla/scripts/eval_babilong.sh \
  --tasks qa1 qa2 qa3 --lengths 0k 8k 16k --no-llm-as-judge
```

示例只计算官方准确率，对有作答的任务与长度组合等权平均。去掉 `--no-llm-as-judge` 可同时计算 Judge Accuracy。结果默认写入 `<output_root>/eval/<model_name>/babilong/`。[BABILong 评估协议](../../../../benchmarks/babilong/README.md)

### 7. LongBench Pro

默认从 `data/benchmarks/longbench_pro` 读取英文 `8k` 和 `16k` 的 250 道 test 题。输入仅含 user 消息（`system_prompt=None`），在原始正文后追加四个换行和 `question_nonthinking`。每块最多预填 4,096 个 token，每题单次贪心生成，默认上限为 1,024 个新 token。

```bash
CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/baselines/vanilla/scripts/eval_longbench_pro.sh \
  --languages English --token-lengths 8k 16k
```

生成完成后自动启动独立评分。默认子集含 T4 摘要题，需提前准备[本地嵌入模型](../../../../benchmarks/longbench_pro/README.md#数据与评分模型)。加 `--skip-scoring` 可先生成，再用原命令去掉该参数并加 `--resume` 补评。结果默认写入 `<output_root>/eval/<model_name>/longbench_pro/`。

## 三、RULER 评估

新建 RULER 评估时，基座模型、精度、注意力实现、随机种子和每卡批量的默认值见[共同参数表](#二benchmark-评估)。

首次运行须用 `--benchmark-data` 指定基座模型对应的数据目录。`--lengths` 默认选择 8192、16384、32768 三档，完整输入和回答预算还须满足所选长度档位的上限。调度器按题分卡，将长度档位和生成预算相同的题目组批。`--batch-size-by-length` 按长度覆盖每卡批量，其余档位沿用 `--batch-size-per-gpu`。

- **产物保存**：评估结果默认写入 `<output_root>/eval/<model_name>/ruler/`。

```bash
CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/baselines/vanilla/scripts/eval_ruler.sh \
  --model-path ~/models/Qwen3-4B-Instruct-2507 \
  --benchmark-data data/benchmarks/ruler-v1/Qwen3-4B-Instruct-2507 \
  --lengths 8192 16384 32768 \
  --batch-size-by-length 8192=32 16384=32 32768=16
```

续评时沿用原模型目录和运行 ID。脚本从评估结果目录的 `eval.json` 读取原配置，可按长度调整每卡批量。

```bash
CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/baselines/vanilla/scripts/eval_ruler.sh \
  --model-path ~/models/Qwen3-4B-Instruct-2507 \
  --resume --batch-size-by-length 8192=8 16384=4 32768=2
```

## 四、查看结果

将一个或多个 `<output_root>/eval/<model_name>/` 传给 `--output-dir`，多个目录可用空格分隔或重复指定该参数，模型目录名须各不相同。看板按任务以独立边框展示已评分的运行。同一任务内，某模型只有一份结果时仅显示模型复选框，图例使用模型名；有多份结果时才列出“模型 → `output_id`”两级复选框，图例使用 `model_name/output_id`。默认全选，可勾选整个模型或其下单个运行。

运行按模型目录名、`output_id` 自然排序。每个模型使用一种色系，同一模型在各任务中的单份结果使用相同明度；同一任务有多份结果时，按该模型该任务的全部 `output_id` 自然顺序预先分配从深到浅的色阶。筛选时颜色保持固定。

柱图按核心指标分组，顶部图例列出所选运行，柱顶显示百分比分数。详细统计和逐题回答随勾选同步更新；清空某个任务的选择后，该节显示选择提示。

```bash
# 查看一个模型
bash src/latent_working_memory/baselines/vanilla/scripts/dashboard.sh \
  --output-dir artifacts/baselines/vanilla/eval/Qwen3-4B-Instruct-2507

# 比较两个模型
bash src/latent_working_memory/baselines/vanilla/scripts/dashboard.sh --output-dir \
  artifacts/baselines/vanilla/eval/Qwen3-4B-Instruct-2507 \
  artifacts/baselines/vanilla/eval/Qwen3-8B
```

汇总指标保存在各运行的 `summary.json` 中，逐题回答、参考答案及评分保存在 `details.jsonl` 中。页面底部先选择任务，再选择问题，可对照各运行对同一道题的回答和评分。LoCoMo 可按题型和对话筛选，LongMemEval 可按题型筛选，QASPER 可按论文筛选，MuSiQue 可按推理跳数筛选，LongBench-QA 可按数据集筛选。BABILong 和 LongBench Pro 可按题号或问题关键词筛选，RULER 可按长度和子任务筛选。

RULER 主图展示总体及各长度档准确率，详细统计中可选择长度查看子任务表现；参与比较的运行须使用相同数据及长度范围。LongMemEval-S 与 Oracle 的同题对照见[公共跨运行比较](../../../../benchmarks/longmemeval/README.md#跨运行比较)。
