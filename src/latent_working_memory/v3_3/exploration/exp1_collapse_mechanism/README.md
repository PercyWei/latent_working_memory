# 20261128_exp1_超长软压缩崩溃机理三步验证

创建时间：20261128 21:36:05 Asia/Shanghai

最后修订时间：20261209 11:30:59 Asia/Shanghai

Step 1 测量随干扰增加的生成退化，并单独读出 SDCC 的证据切片。Step 2 在原位置以普通文本替换干扰槽，观测首步注意力和生成的变化。Step 3 校准中深层读出注意力，在 LongMemEval 核对可答题和拒答护栏，再用 LoCoMo 官方 F1 复核。全部评估使用本地产物。[三步验证方案](../../../../../notes/v3-3/20261128_route1_collapse_mechanism_verification.md)

## 子集、数据来源与端点

每个 checkpoint 从自己的 Oracle 官方裁判答对池中抽 80 道可答题。六种题型按答对池的比例使用最大余额法分配名额，余数相同按公共 benchmark 的题型顺序处理。所有 checkpoint 共用 20 道随机抽取的 `_abs` 护栏题。清单的 `details`、`strata`、`answerable` 以 checkpoint 名为键，分别记录裁判文件、分层名额和实际抽取的题号。`intersection` 取所有 checkpoint **完整答对池**的交集。同一道题在各 checkpoint 共用会话索引、日期和干扰排列，干扰会话数记为 `D`，每个条件取排列的前 `D` 场。

项目本地的官方数据共有 500 对问题，**500 对提问日期与 948 对核心会话日期全部发生变化**，119 道题的核心会话相对顺序也随之变化。问题文本和参考答案相同。构造器用 `answer_session_ids` 限定可答题候选，逐轮核对角色与正文，再用日期和会话 ID 消歧。诱饵按该题 Oracle 的实际会话匹配。日期变化时要求相同会话 ID 与完整轮次，无法唯一匹配会报错。首次构造时将全数据审计计数写入 `date_audit`，追加时沿用该审计结果。

| 运行条件 | 核心日期和提问日期 | 端点与用途 |
|---|---|---|
| 默认 `--source s` | 核心会话与提问日期均来自 S | 全程保持各场会话时间戳单调递增，`D=all` 精确还原完整 S，`D=0..all` 核心文本与 ICAE 软块逐比特一致；默认时间序扫描含 `D=0` 时额外产出 `oracle_d0_*` 锚点 |
| 显式 `--source oracle` | 核心与提问固定为 Oracle，干扰保留 S | `D=0` 精确还原 Oracle；混入干扰时仍按 S 的槽位穿插放置，避免跨划分日期差异把核心会话挤到首尾 |

`front/middle/back` 仅使用有一个核心会话的单会话可答题，保持干扰的时间序，分别在干扰前、第 `D//2` 场之后或末尾插入核心。原 Oracle 判对是**入选条件**。所有图表的 `D=0` 指标均来自本次实际生成和评分，尤其 ICAE 的多核心题在本实验逐场分段。

## A100 完整运行命令

以下 Bash 命令在已同步的 `a100` 项目仓库中执行。遵循项目约定，仅使用物理 GPU 0 和 1（下例单卡串行使用 `CUDA_VISIBLE_DEVICES=0`；也可将 ICAE 与 SDCC 分别放到 `CUDA_VISIBLE_DEVICES=0` 与 `CUDA_VISIBLE_DEVICES=1` 双卡并行），模型权重以 BF16 加载，关闭全局 autocast，长前缀使用原生 FlashAttention 2 预填。模型推理复用服务器已建好的复现环境 `~/envs/icae-v2` 与 `~/envs/sdcc`，数据抽样、子集裁判与报告汇总使用项目根 `.venv`。

```bash
set -euo pipefail
cd /data/percyw/projects/latent_working_memory
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

pkg=latent_working_memory.v3_3.exploration.exp1_collapse_mechanism
out=artifacts/v3-3/exploration/exp1_collapse_mechanism
sdcc_name=ctxcomp-semi-dynamic-mean_pooling-doclen=1200to64-ratios=0.5_0.03125-enc=Qwen3-4B-Instruct-2507-lora-dec=Qwen3-4B-Instruct-2507-lora
icae_run=(~/envs/icae-v2/bin/python -u -m)
sdcc_run=(~/envs/sdcc/bin/python -u -m)
icae=(--method icae --model-path ~/models/Mistral-7B-Instruct-v0.2
      --checkpoint ~/models/reproductions/icae/mistral_7b_ft_icae.safetensors)
sdcc=(--method sdcc --model-path ~/models/Qwen3-4B-Instruct-2507
      --checkpoint ~/models/reproductions/sdcc/semi-dynamic/"$sdcc_name")

uv run --frozen python -m latent_working_memory.v3_3.exploration.build_subset \
  --benchmark-data data/benchmarks/longmemeval --seed 42 \
  --oracle-details artifacts/reproductions/icae/eval/mistral_7b_ft_icae/mem128_cr4_longmemeval_oracle/details.jsonl \
  --oracle-details "artifacts/reproductions/sdcc/eval/$sdcc_name/scale0_longmemeval_oracle/details.jsonl" \
  --output artifacts/v3-3/exploration/subset.json
```

`--oracle-details` 可重复传入，至少一项。标准评估路径 `eval/<checkpoint>/<output_id>/details.jsonl` 自动取 checkpoint 目录名。其他布局用 `<checkpoint>=<path>` 显式命名。清单中的键须与实验入口从 `--checkpoint` 派生的名称一致。ICAE 取权重文件的 stem，SDCC 取目录名，各 checkpoint 在同一清单内使用不同名称。

普通构造会重写指定的清单。向已有清单增加 checkpoint 时使用 `--append`，数据目录、seed 和护栏题池大小均须与清单一致。追加时只为新 checkpoint 抽题，保留先前的 80 题、共享护栏与会话配对。例如，已有 Mistral-ICAE 和 SDCC 时，可追加 Qwen3-ICAE。下例按标准评估路径设置裁判文件，显式传入键名以示范第二种写法，权重与裁判路径按实际位置填写。

```bash
qwen_name=qwen3-4b-instruct-2507_finetune-e2_mem128-cr4
qwen_details="artifacts/reproductions/icae/eval/$qwen_name/mem128_cr4_longmemeval_oracle/details.jsonl"
qwen_icae=(--method icae --model-path ~/models/Qwen3-4B-Instruct-2507
           --checkpoint ~/models/reproductions/icae/"$qwen_name.safetensors")
uv run --frozen python -m latent_working_memory.v3_3.exploration.build_subset \
  --benchmark-data data/benchmarks/longmemeval --seed 42 --append \
  --oracle-details "$qwen_name=$qwen_details" --output artifacts/v3-3/exploration/subset.json
"${icae_run[@]}" "$pkg.step1" --manifest artifacts/v3-3/exploration/subset.json "${qwen_icae[@]}"
"${icae_run[@]}" "$pkg.step2" --manifest artifacts/v3-3/exploration/subset.json "${qwen_icae[@]}" --levels 0 8 32 all
"${icae_run[@]}" "$pkg.step3" --manifest artifacts/v3-3/exploration/subset.json "${qwen_icae[@]}" --levels all --start-layer 8
```

**Step 1** 默认运行七种干扰会话数。SDCC 固定倍率的每个非零干扰条件另行生成证据切片答案。

```bash
"${icae_run[@]}" "$pkg.step1" --manifest artifacts/v3-3/exploration/subset.json "${icae[@]}"
"${sdcc_run[@]}" "$pkg.step1" --manifest artifacts/v3-3/exploration/subset.json "${sdcc[@]}"
for ratio in 0.125 0.0625; do
  "${sdcc_run[@]}" "$pkg.step1" --manifest artifacts/v3-3/exploration/subset.json "${sdcc[@]}" --ratio "$ratio"
done

for pos in front middle back; do
  "${icae_run[@]}" "$pkg.step1" --manifest artifacts/v3-3/exploration/subset.json "${icae[@]}" --position "$pos"
  "${sdcc_run[@]}" "$pkg.step1" --manifest artifacts/v3-3/exploration/subset.json "${sdcc[@]}" --position "$pos"
done
```

**Step 2** 在可答子集上比较原软前缀与等长普通文本。零干扰条件只有基线。

```bash
"${icae_run[@]}" "$pkg.step2" --manifest artifacts/v3-3/exploration/subset.json "${icae[@]}" --levels 0 8 32 all
"${sdcc_run[@]}" "$pkg.step2" --manifest artifacts/v3-3/exploration/subset.json "${sdcc[@]}" --levels 0 8 32 all
```

**Step 3** 默认使用 80 道可答题和 20 道护栏题，扫描四个 γ。可选的第二组在相同层同时对软槽 Value 去均值，其中 γ=0 测量单独去均值的效果。

```bash
for method in icae sdcc; do
  if [[ "$method" == icae ]]; then
    cmd=("${icae_run[@]}"); args=("${icae[@]}")
  else
    cmd=("${sdcc_run[@]}"); args=("${sdcc[@]}")
  fi
  "${cmd[@]}" "$pkg.step3" --manifest artifacts/v3-3/exploration/subset.json "${args[@]}" --levels all --start-layer 8
  "${cmd[@]}" "$pkg.step3" --manifest artifacts/v3-3/exploration/subset.json "${args[@]}" --levels all --start-layer 8 \
    --demean-soft-values
done
```

**LongMemEval 裁判**按条件读取 `predictions.jsonl`。下例评完三个步骤的全部 LongMemEval 条件。也可将任意一个条件文件直接传给 `--predictions`。官方提示使用 `gpt-6-luna`。凭据读取项目根 `.env` 或环境变量 `OPENAI_API_KEY`、`OPENAI_BASE_URL`。每个条件有独立的判分进度，`--resume` 从相同输入继续。

```bash
while IFS= read -r -d '' predictions; do
  uv run --frozen python -m latent_working_memory.v3_3.exploration.score_subset --predictions "$predictions" \
    --benchmark-data data/benchmarks/longmemeval --concurrency 8 --resume
done < <(find "$out" -type f -path '*/longmemeval/*/predictions.jsonl' -print0)
uv run --frozen python -m "$pkg.summarize_results" --input-root "$out"
```

**LoCoMo 复核**用 LongMemEval 可答题表现和护栏选出的 γ 与零干预基线配对。下例以 1.0 演示，两个模型可分别指定。从原始 10 段对话读取类别 1–4，复用每段对话的压缩结果与解码器前缀 KV，按题独立贪心生成。类别 1 的多答案与类别 3 的参考格式均交给公共 LoCoMo 评分器。

```bash
icae_gamma=1.0
sdcc_gamma=1.0
"${icae_run[@]}" "$pkg.step3" --manifest artifacts/v3-3/exploration/subset.json "${icae[@]}" --benchmark locomo \
  --benchmark-data data/benchmarks/locomo --gamma 0 "$icae_gamma" --m0 128
"${sdcc_run[@]}" "$pkg.step3" --manifest artifacts/v3-3/exploration/subset.json "${sdcc[@]}" --benchmark locomo \
  --benchmark-data data/benchmarks/locomo --gamma 0 "$sdcc_gamma" --m0 256
uv run --frozen python -m "$pkg.summarize_results" --input-root "$out" --output-dir "$out/report"
```

**交互式看板（Dashboard）**可直接读取 `artifacts/v3-3/exploration/exp1_collapse_mechanism` 下的已完成运行及正在运行中的实时记录，按 Step 1 / Step 2 / Step 3 可视化相变曲线、逐层四区注意力、校准效果与同题多条件生成结果对照（无需等待全部跑完或看原始 JSONL）：

```bash
bash src/latent_working_memory/v3_3/exploration/exp1_collapse_mechanism/scripts/dashboard.sh \
  --input-root artifacts/v3-3/exploration/exp1_collapse_mechanism
```

仅有汇总产物时，也可将 `report/summary.json` 传给 `--input-root` 查看曲线和统计。逐题对照依赖 `records.jsonl`。

## 参数与读出协议

| 参数 | 含义 |
|---|---|
| `--manifest`、`--benchmark-data` | 默认清单 `artifacts/v3-3/exploration/subset.json`。数据目录默认 `data/benchmarks/longmemeval` 或 `data/benchmarks/locomo` |
| `--output-root` | 默认 `artifacts/v3-3/exploration/exp1_collapse_mechanism/`。同一方法的不同 checkpoint 共用此根目录。同一 checkpoint 的运行名已存在时，改变预算、层或 γ 重跑需指定另一个根目录 |
| `--ratio` | SDCC 不传时使用原生动态倍率、scale=0。0.125 和 0.0625 分别使用 8×、16× 池化 |
| `--levels`、`--position`、`--source` | 分别选择干扰会话数、证据位置和数据来源。LoCoMo 使用完整对话 |
| `--max-new-tokens` | LongMemEval 默认 128。LoCoMo 默认 50。生成 token 数包含实际生成的 EOS |
| `--gamma`、`--start-layer`、`--m0` | Step 3 默认 γ 为 0、0.5、1、1.5，层号从 0 计，默认自第 8 层起。ICAE 基准为 128。SDCC 在 LongMemEval 用同题、同数据来源与同倍率的零干扰软槽数，在 LoCoMo 默认 256 |
| `--unclamped-ratio`、`--demean-soft-values` | 默认平移量为 γ ln(max(M/M₀,1))。前一开关使用 γ ln(M/M₀)，后一开关在相同层对软槽 KV 缓存中的 V 逐 KV 头去均值 |

ICAE 每场独立加原生特殊词元，按上游规则分成 `ceil(L/512)` 个近等长段，每段追加 128 个记忆槽，缓存 Writer 输出。同题同数据来源只拼接缓存块。Reader 使用官方系统模板、`[FT]`、问题和回答前导，整个预填和读出期间禁用 adapter，候选词表限制在原基座词表。完整 S 逐场分段可能引入额外槽。记录 Reader 额定窗口与输入加预算是否超过窗口，保留真实位置进行 RoPE 运算。

SDCC 一次分词 `format_history` 拼接的整篇正文，保留字符 offset，并在末尾确保有 Writer EOS。整篇只经一次双向编码，直接将 projector 输出展开至 ChatML 模板的唯一占位符，解码器 LoRA 保持启用。固定倍率池化时，正文 token `t` 属于槽 `(pad_len+t)//pool_size`，其中 `pad_len=(-L)%pool_size`。上游动态池化从首个有效 token 分桶，最后一池可以较短。正文、特殊词元和共槽边界的归属见 `soft_inputs.py`。混合槽只计入一个注意力区域，触及核心正文的槽优先归证据。切片保真度按会话对齐公共槽数，保存逐槽余弦、L2 比以及每场完整切片均值的余弦。整段 L2 比分子与分母均使用各自去重后的全部证据槽，保留长短切片的长度差异。

长前缀统一原生预填，短问题和每步续写显式计算注意力。校准仅作用于这些读出查询，中深层在 softmax 前平移软槽分数，输入嵌入及共享原始 KV 保持固定。文本对照仍按原四区统计注意力，其干扰区实际注入真实干扰会话的普通词嵌入，Value 偏置只统计剩余证据软槽。LoCoMo 的整段历史都参与校准，未向模型提供问题对应的证据标注。

## 产物与指标

运行目录为 `<output-root>/step<N>/<benchmark>/<method>/<checkpoint>/<run>/`。例如，两组 ICAE 的 Step 1 默认扫描分别写入 `step1/longmemeval/icae/mistral_7b_ft_icae/cr4_chronological_s/` 和 `step1/longmemeval/icae/qwen3-4b-instruct-2507_finetune-e2_mem128-cr4/cr4_chronological_s/`。

条件目录为 `{source}_d{distractors}_{variant}_g{gamma}`，例如 `s_d8_full_g0`、`oracle_d0_full_g0` 或 `locomo_dall_full_g0`。`condition.json` 中 `source` 为 `s`、`oracle` 或 `locomo`，`distractors` 为非负整数或 `"all"`。

运行级 `plan.json` 和各条件的 `condition.json` 均记录 `method`、`checkpoint` 与 `model`，其中 `model` 取 `--model-path` 的末级目录名。每个条件保存逐题 `records.jsonl` 和完成后的 `predictions.jsonl`。区间均为零起点、左闭右开。Step 2 保留末层归一化后的首步查询向量。裁判保存 `details.jsonl` 与 `judge_summary.json`。汇总入口写出 `report/summary.json` 和 `report/report.md`。报告按 checkpoint 排序，配对差值限于同一运行。看板可叠加多个 checkpoint 的曲线，也可在微观探针和逐题对照中按方法与 checkpoint 选择。

- **子断言 1**　按干扰会话数读取可答题准确率、首步 EOS 率、预算耗尽复读率和 Δ_eos。首步 EOS 以生成 token 判断，Δ_eos 在允许的词表计算。复读要求耗尽预算且不同 token 三元组数占比小于 0.2。SDCC 同倍率比较整篇与剥离切片的生成表现，以及切片的向量保真度。
- **子断言 2**　四区质量之和为 1。逐层记录各查询头在 `o_proj` 前的加权和平均 L2、投影后输出 L2、各 KV 头的 Value 均值偏置比，并按条件计算不同题目的末层隐状态两两余弦均值。对照同一干扰会话数下的 `full` 和 `text`。
- **子断言 3**　比较各 γ 与 0 的可答准确率、空串、复读、注意力恢复及 LoCoMo 官方 Token F1。护栏单列官方拒答成功率，可答题上的固定拒答模板命中率用于识别一律拒答的情形。LongMemEval 本地 Token F1 为辅助参考指标，准确率来自已完成的官方裁判判定。

| 模块 | 职责 |
|---|---|
| `step1.py`、`step2.py`、`step3.py` | 三步实验命令与各自默认扫描范围 |
| `experiment.py` | 调度会话编码、对照分支和 LoCoMo 会话共享 |
| `summarize_results.py` | 汇总宏观表现、逐层测量与配对对照 |
| `dashboard.py` | 展示跨条件曲线、逐层探针和同题生成对照 |

共用模块见[实验总索引](../README.md)。

```bash
uv run --frozen ruff check src/latent_working_memory/v3_3 tests/v3_3
uv run --frozen pytest -q tests/v3_3
```
