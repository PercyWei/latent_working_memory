# 20261213_LCLM 基线复现与双层诊断

创建时间：20261213 16:00:21 Asia/Shanghai

最后修订时间：20261229 10:41:45 Asia/Shanghai

Latent Context Language Models（LCLM）将正文压缩为连续向量，供解码器回答问题。本项目提供两层评估。第一层在七个公共 benchmark 上比较回答质量与记忆用量。第二层在 v3.3 exploration 的 exp1–3 和 exp7 中，用相同题池分析生成、注意力和记忆几何。[论文与源码来源](UPSTREAM.md) · [公共评估](#公共评估) · [统一诊断](#统一诊断)

## 环境与权重

从项目根目录运行[公共安装器](../README.md#评估环境)，按[固定依赖](requirements-eval.txt)创建 Python 3.12 独立环境。推理采用 BF16、FlashAttention 2，关闭全局 autocast。

```bash
bash reproductions/setup_eval_env.sh lclm
source ~/envs/lclm/bin/activate

name=0.6b-4b-LCLM-8x
checkpoint="$HOME/models/reproductions/lclm/$name"
hf download "latent-context/$name" --local-dir "$checkpoint"
```

可将 `name` 换成 `0.6b-4b-LCLM-4x` 或 `0.6b-4b-LCLM-16x`。每个倍率对应独立的自包含 checkpoint。三种模式均从本地读取 `model_config.json` 和 `decoder/`（含 tokenizer），`compressed` 和 `agent` 还需要 `encoder/`（含 tokenizer）和 `adapter/adapter.safetensors`。

| 模式 | 正文输入 | 运行名与统计 |
|---|---|---|
| `compressed`（默认） | 编码器只读完整正文，按窗口做因果编码和均值池化。投影槽置于 `<|memory_start|>` 与 `<|memory_end|>` 之间 | `cr4`、`cr8` 或 `cr16`。正文长 `N`，倍率 `C`，记忆占 `ceil(N/C)` 个位置 |
| [`agent`](#lclm-agent) | 每段独立压缩，解码器可调用 `expand` 读取指定段的原文 | 默认 `cr4_agent`、`cr8_agent` 或 `cr16_agent`。记忆位置数为各段槽数之和 |
| `full_context` | 仅加载同一 checkpoint 的解码器，直接读取完整正文，不加记忆标记 | `full_context`。实际倍率为 1，`checkpoint_compression_ratio` 仍记录原倍率 |

三种模式都使用解码器聊天模板和贪心解码。Agent 在任务系统提示后追加分段与工具指令。LongBench Pro 没有任务系统提示，Agent 直接以分段指令开头，其余模式仅传入用户消息。生成时只保留三个记忆控制 token 中最小 ID 之前的词表，官方权重的上界为 `151669`（不含），包含 `<tool_call>` 和 `</tool_call>`（`151657`、`151658`）。

## 公共评估

数据通过[公共入口](../../benchmarks/README.md)准备。下例使用 8× 权重，分别执行三种模式的评估。传入 `--no-llm-as-judge` 的示例只计算官方指标，去掉该参数可启用默认的 Judge Accuracy。LongMemEval 在生成后自动调用项目主环境评分，须按[裁判配置](../../benchmarks/longmemeval/README.md#问答评分)设置凭据。LongBench Pro 默认子集含摘要题，需准备[本地评分模型](../../benchmarks/longbench_pro/README.md#数据与评分模型)，只生成回答时可加 `--skip-scoring`。

```bash
for task in locomo longmemeval qasper musique longbench_qa babilong longbench_pro; do
  bash benchmarks/scripts/download_benchmarks.sh --benchmark "$task"
done

export CUDA_VISIBLE_DEVICES=0
scripts=reproductions/lclm/scripts
for mode in compressed agent full_context; do
  args=(--checkpoint "$checkpoint" --mode "$mode" --batch-size-per-gpu 1)
  bash "$scripts/eval_locomo.sh" "${args[@]}" --no-llm-as-judge
  bash "$scripts/eval_longmemeval.sh" "${args[@]}" --split longmemeval_oracle
  bash "$scripts/eval_longmemeval.sh" "${args[@]}" --split longmemeval_s_cleaned
  bash "$scripts/eval_qasper.sh" "${args[@]}" --split test --no-llm-as-judge
  bash "$scripts/eval_musique.sh" "${args[@]}" --split dev --no-llm-as-judge
  bash "$scripts/eval_longbench_qa.sh" "${args[@]}" --no-llm-as-judge
  bash "$scripts/eval_babilong.sh" "${args[@]}" --tasks qa1 qa2 qa3 --lengths 0k 8k 16k --no-llm-as-judge
  bash "$scripts/eval_longbench_pro.sh" "${args[@]}" --languages English --token-lengths 8k 16k
done
```

| 任务 | 评估口径 | 默认输出 ID 后缀 |
|---|---|---|
| [LoCoMo](../../benchmarks/locomo/README.md) | 类别 1–4，任务预算 50 tokens，按题平均官方 F1 | `locomo` |
| [LongMemEval](../../benchmarks/longmemeval/README.md) | S（默认）或 Oracle，按题计算裁判准确率 | `longmemeval_s_cleaned` 或 `longmemeval_oracle` |
| [QASPER](../../benchmarks/qasper/README.md) | test，官方 Answer F1 | `qasper_test` |
| [MuSiQue-Ans v1.0](../../benchmarks/musique/README.md) | test 无公开标签，使用完整 dev 的 2,417 题，报告 Answer F1 和 EM | `musique_dev`，指定 `--input-variant ext` 时为 `musique_dev_ext` |
| [LongBench-QA](../../benchmarks/longbench_qa/README.md) | 英文六子集 test，按子集等权平均 Answer F1 | `longbench_qa` |
| [BABILong](../../benchmarks/babilong/README.md) | 默认评估 qa1–qa3 的 0k、8k、16k，按任务与长度组合等权平均准确率 | `babilong` |
| [LongBench Pro](../../benchmarks/longbench_pro/README.md) | 默认评估英文 8k、16k 的 Full 和 Partial，按题平均官方得分并报告单次通过率 | `longbench_pro` |

同一正文的各题复用只读前缀 KV 缓存。纯文本评估对完整聊天输入分词，把跨过正文末尾的 BPE token 留给逐题后缀。压缩模式按记忆槽数和控制标记计算前缀长度。若首轮前缀、问题后缀与生成预算合计超出解码器窗口，该题记为 `skipped`，原因为 `model_window_exceeded`。整篇跳过时保留正文统计，省去编码和预填。评分只统计已答题，另报覆盖率。

七项评估均在 `summary.json` 的 `method_metrics` 中按正文等权汇总平均记忆位置数 `mean_memory_tokens` 和保留比例 `mean_retention_ratio`（记忆位置数除以正文 token 数）。按已答题统计平均生成长度 `mean_generated_tokens`、因达到生成上限而停止的题数 `max_new_tokens_samples` 及其占比 `max_new_tokens_rate`。

`mean_ecr` 是已答题的逐题有效压缩比均值。每题用正文 token 数除以记忆位置数，`agent` 的分母还包括去重后的展开 token 数，`full_context` 的压缩比为 1。LongBench-QA 另用 `ecr_by_dataset` 记录各子集均值。

| 公共参数 | 用途 |
|---|---|
| `--max-encode-batch-size` | 默认每次最多前向 32 个编码窗口，0 表示一次处理全部窗口。适用于 `compressed` 和 `agent` |
| `--prefill-chunk-size` | 解码器按块预填共享前缀，默认每块 4,096 个位置 |
| `--batch-size-per-gpu` | 默认每卡 1 题。指定 `CUDA_VISIBLE_DEVICES=0,1` 时两张卡各加载一套模型 |
| `--benchmark-data` | 默认读取 `data/benchmarks/<任务>/` |
| `--max-new-tokens` | LongMemEval、QASPER 默认 128，MuSiQue-Ans 默认 32，LongBench-QA 默认为各子集官方预算，BABILong 默认 20，LongBench Pro 默认 1,024 |
| `--output-root`、`--output-id` | 默认写入 `artifacts/reproductions/lclm/eval/<checkpoint 目录名>/<模式或倍率>_<任务后缀>/`，显式 ID 替换末级目录名 |
| `--resume` | 在原命令后追加，沿用同一配置和输出目录续评 |

评估配置、逐题记录和汇总分别见 `evaluation_config.json`、`details.jsonl` 和 `summary.json`。看板的 `--output-dir` 可接收多个 checkpoint 目录。同一 checkpoint 下按压缩倍率升序展示，同倍率的 Agent 紧跟压缩模式，纯文本对照排在最后。

```bash
eval_dir="artifacts/reproductions/lclm/eval/$name"
bash reproductions/lclm/scripts/dashboard.sh --output-dir "$eval_dir"
```

### LCLM-Agent

七个 `eval_*.sh` 入口均支持 `--mode agent`（`expand=on`）。[上游协议](source/lclm/docs/agent.md) 的工具定义、解析及执行代码见 [agent/](source/lclm/agent/)。[本地适配器](evaluation/agent_adapter.py) 采用 HF Transformers 的批量贪心解码，复用同一正文的前缀 KV，运行时无需上游 vLLM 服务。[源码与实现差异](UPSTREAM.md#lclm-agent)

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `--agent-max-calls` | 16 | 每题最多执行的工具调用数，至少 1 |
| `--agent-segment-tokens` | 1024 | 每段的编码器 token 数上限，至少 2 |
| `--agent-turn-max-tokens` | 512 | 每轮生成上限，至少 1。实际取该值与任务生成预算中的较大值 |

运行名只为非默认参数依次追加 `_c{调用数}`、`_s{段长}`、`_t{每轮预算}`。例如以下 8× 评估的输出 ID 为 `cr8_agent_c8_s512_locomo`。

```bash
CUDA_VISIBLE_DEVICES=0 bash reproductions/lclm/scripts/eval_locomo.sh \
  --checkpoint "$checkpoint" --mode agent --agent-max-calls 8 --agent-segment-tokens 512 --no-llm-as-judge
```

模型可直接回答，或按 `seg_1`、`seg_2` 等编号展开原文。每次执行都消耗预算，包括重复调用、参数无效或段号不存在的调用。单轮请求超过剩余预算时整批拒绝。此时或预算恰好耗尽时，移除工具声明，用缓存的分段投影重新预填，要求模型给出最终答案。

首轮窗口不足时跳过该题。后续轮超窗（`context_window_exceeded`）、达到生成上限（`output_cap`）、协议错误（`protocol_error:…`）或禁用后仍调用工具（`tool_unavailable`）均以空字符串参加评分。只有 `final` 计为完成。`details.jsonl` 记录 `agent_stop_reason`、轮数、首轮和累计提示位置、成功与重复调用数、去重后的展开段及强制作答原因。`tool_events` 仅含工具名、参数、格式校验结果、是否成功和错误码。

除通用指标外，`method_metrics` 按未跳过的题目汇总以下指标。LoCoMo 看板同时展示平均调用次数、平均展开段数、有效保留比例和未完成率。

| 指标 | 口径 |
|---|---|
| `mean_agent_turns`、`mean_total_prompt_positions` | 平均生成轮数和每题各轮完整提示位置数之和的均值，包含复用的前缀 |
| `mean_tool_calls`、`mean_successful_tool_calls`、`mean_invalid_tool_calls` | 平均执行、成功、失败次数。未知段号通过格式校验，执行计为失败 |
| `invalid_tool_call_rate` | 失败调用总数除以执行总数，无调用时为 `null` |
| `mean_expanded_segments`、`mean_expanded_tokens` | 每题成功展开的不同段数及这些段的编码器 token 数的均值 |
| `mean_effective_memory_tokens`、`mean_effective_retention_ratio` | 每题用记忆槽数加去重后的展开 token 数，再除以正文 token 数得到比例，分别求均值。仅统计正文计数为正的记录，比例可超过 100% |
| `completion_rate`、`incomplete_rate`、`forced_final_rate`、`agent_stop_reasons` | 完成率、未完成率、触发强制作答的比例及各停止原因的题数 |

## 统一诊断

[诊断后端](../../src/latent_working_memory/v3_3/exploration/backends.py) 复用上述模型与模板。`longmemeval_alignment.json` 只记录 Oracle 与 S 的对齐信息，`pools/<题池名>.json` 同时提供可答题和护栏题。下例让压缩和纯文本两种模式共用 8× 权重的[独立题池](../../src/latent_working_memory/v3_3/exploration/README.md)（`independent`），默认从该 checkpoint 的 Oracle 判对题中抽 80 道可答题，另抽 20 道护栏题。

跨模型比较可将构造参数 `--oracle-details PATH` 换成 `--common-pool common-a120-g30`，将诊断参数 `--pool "$name"` 改为 `--pool common-a120-g30`。共同题池（`common`）从全部可答题中分层抽取 120 道，另含 30 道护栏题，无需模型评分。已有题池时跳过构造命令。

运行目录为 `longmemeval/<分组>/lclm/<checkpoint>/<运行名>/`。独立题池归入 `independent`，借用其他 checkpoint 的独立题池时运行名追加 `__pool-<题池名>`。共同题池按题池名分组，例如 `common-a120-g30`。

```bash
pkg=latent_working_memory.v3_3.exploration
out=artifacts/v3-3/exploration
lme=(--alignment "$out/longmemeval_alignment.json" --pools-dir "$out/pools")
uv run --frozen python -m "$pkg.build_subset" "${lme[@]}" \
  --oracle-details "$eval_dir/cr8_longmemeval_oracle/details.jsonl"
```

诊断采用 `--method lclm --lclm-mode compressed|full_context`，默认 `compressed`。省略 `--model-path` 时模型名记作 `Qwen3-4B-Instruct-2507`，权重始终来自 `--checkpoint`。ICAE 和 SDCC 仍需传入 `--model-path`，`--ratio` 仅供 SDCC 指定保留比例。

```bash
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
for mode in compressed full_context; do
  args=(--method lclm --checkpoint "$checkpoint" --lclm-mode "$mode"
        "${lme[@]}" --pool "$name" --levels 0 all)
  python -u -m "$pkg.exp1_collapse_mechanism.step1" "${args[@]}"
  python -u -m "$pkg.exp1_collapse_mechanism.step2" "${args[@]}"
  python -u -m "$pkg.exp1_collapse_mechanism.step3" "${args[@]}" --gamma 0 1
  python -u -m "$pkg.exp2_shallow_norm_decomp.run" "${args[@]}"
  python -u -m "$pkg.exp3_soft_token_geometry.run" "${args[@]}"
  python -u -m "$pkg.exp7_unified_xray_probe.run" "${args[@]}" --chunk-size 8192
done
```

| 实验 | 对照与统计 |
|---|---|
| [exp1 生成退化](../../src/latent_working_memory/v3_3/exploration/exp1_collapse_mechanism/README.md) | Step 1 扫描干扰量，Step 2 逐层读出，Step 3 校准。LCLM 的 `m0` 默认取同题、同来源、零干扰的记忆长度。Step 3 另可传 `--benchmark locomo --levels all`，此时默认 `m0=256` |
| [exp2 浅层模长分解](../../src/latent_working_memory/v3_3/exploration/exp2_shallow_norm_decomp/README.md) | 测量问题末位的逐层注意力输出、残差与相对零干扰基线的漂移 |
| [exp3 软槽几何](../../src/latent_working_memory/v3_3/exploration/exp3_soft_token_geometry/README.md) | 按题分折，统计各区域的隐藏状态、归一化表示和 K/V 几何，额外生成 `geometry.json` |
| [exp7 统一探针](../../src/latent_working_memory/v3_3/exploration/exp7_unified_xray_probe/README.md) | 每题每条件一次预填和问题前向，按可答题、护栏题分别汇总问题漂移、干扰注意力与跨折 K/V 偏置。压缩模式另统计编码窗内的相位提升 |

诊断按顺序用双换行连接会话，关闭额外特殊标记，按整篇分词的 offset 记录每场正文的左闭右开区间。压缩时 `sink_or_system` 以 `<|memory_start|>` 结尾，`question_suffix` 从 `<|memory_end|>` 开始。`evidence_soft` 与 `distractor_soft` 互斥覆盖中间区域，跨会话共槽优先归证据。纯文本的 `session_token_spans` 和 `session_slot_spans` 保留原始正文区间，四区统计把单独的分隔符归给前一会话。

非零干扰时，压缩模式的 exp1 Step 2、exp2、exp3 和 exp7 在 `full` 外增加等长普通文本替换对照 `text`。纯文本只保留 `full`，与 `text` 配对的统计留空。逐次运行的 `plan.json` 记录题号及设置，逐条件的 `condition.json`、`records.jsonl` 保存条件和原始读出。exp1 的 `predictions.jsonl` 可按[子集裁判说明](../../src/latent_working_memory/v3_3/exploration/exp1_collapse_mechanism/README.md)评分。下列命令在各实验的 `report/` 下生成 `summary.json` 和 `report.md`。

```bash
uv run --frozen python -m "$pkg.exp1_collapse_mechanism.summarize_results" \
  --input-root "$out/exp1_collapse_mechanism"
uv run --frozen python -m "$pkg.exp2_shallow_norm_decomp.summarize" \
  --input-root "$out/exp2_shallow_norm_decomp"
uv run --frozen python -m "$pkg.exp3_soft_token_geometry.summarize" \
  --input-root "$out/exp3_soft_token_geometry"
uv run --frozen python -m "$pkg.exp7_unified_xray_probe.summarize" \
  --input-root "$out/exp7_unified_xray_probe"
```

exp7 独立汇总探针指标，默认取所选题池中的全部可答题和护栏题，分别用 `--max-questions`、`--max-guards` 限制数量。相同题干的可答题和 `_abs` 护栏题始终同折。`text` 逐会话替换干扰槽，保持槽的绝对位置。编码窗长 1,024 时，4×、8×、16× 的相位周期依次为 256、128、64 个槽，从历史起点计数。`full_context` 无槽位相位。

## CPU 验证

微型 Qwen3、上游 LCLM 编码器和本地 tokenizer 可验证评估输入、词表截断、跨窗口槽映射、诊断产物和汇总。该检查无需下载模型或调用裁判。

```bash
uv run --frozen pytest tests/test_lclm_reproduction.py tests/test_longbench_qa_benchmark.py tests/test_benchmark_dashboards.py tests/v3_3/test_lclm_exploration.py -q
```
