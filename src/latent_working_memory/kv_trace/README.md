# 20270101_KV 缓存选位与组合读出

创建时间：20270101 02:12:26 Asia/Shanghai

最后修订时间：20270101 02:12:26 Asia/Shanghai

本目录在冻结的因果语言模型上检验两个问题。固定每个原文位置留下的 KV 副本数后，改变读取它的层或头会怎样？给定子问题都能回答，直接组合能否保持？实验把**位置多重集**、**保留的注意力概率**和**答案表现**分开统计。

## 运行约定

从独立工作树根目录执行。下例使用 a100 的物理卡 1，工作树的 `.venv` 与同级项目共享。设置 `PYTHONPATH` 使源码从当前工作树加载。数据只读访问，输出目录须为空，或已有同提交且配置相同的未完成记录。已完成的结果禁止覆盖。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=src:.
module=latent_working_memory.kv_trace
out=artifacts/kv-trace
model=Qwen3-4B-Instruct-2507
data=../latent_working_memory/data
train=$data/raw/musique/musique_ans_v1.0_train.jsonl
dev=$data/benchmarks/musique/musique_ans_v1.0_dev.jsonl
profile=$out/compare/profile64/$model.json
```

| 物理卡 | `~/models/` 下的目录 | 定位 batch | MuSiQue 完整评估 batch |
| --- | --- | ---: | ---: |
| 1 | Qwen3-4B-Instruct-2507 | 8 | 14 |
| 3 | Qwen2.5-7B-Instruct | 6 | 14 |
| 5 | Meta-Llama-3-8B-Instruct | 6 | 12 |
| 7 | Mistral-7B-Instruct-v0.2 | 6 | 12 |

单进程只绑定一张卡。其他模型替换设备、模型名与表中的 batch。模型权重为 BF16，关闭 autocast，标准前向使用 FlashAttention 2。所有压缩条件都在层内按原始顺序收紧缓存，问题从原始位置开始，保留原来的旋转位置编码。完整历史、诊断和多个条件在评估时共存，记录的显存峰值不能解释为压缩后单独部署的显存。

## 真实问答

### 用训练题定位

```bash
.venv/bin/python -m "$module.localize" --model "$model" --source "$train" \
  --split train --count 256 --seed 91301 --batch 8 --prompt short \
  --limit 1 --budget 64 --output "$out/eval/localize64/$model"
.venv/bin/python -m "$module.profile" --input "$out/eval/localize64/$model" \
  --output "$profile"
```

`localize` 对逐头选位单独干预一层，以首词分布的 Jensen–Shannon 散度衡量变化。模型端只读取上下文和问题。按散度、原始注意力损失、平滑分数损失和改动比例冻结两个不重叠的三层集合。校准时不使用参考答案或支撑段。样本里保存这些字段供核对。

### 完整留出与跨任务迁移

```bash
.venv/bin/python -m "$module.alignment" --model "$model" --source "$dev" \
  --split dev --batch 14 --prompt short --limit 32 --budget 64 \
  --profile "$profile" --output "$out/eval/alignment-dev64/$model"

for subset in hotpotqa 2wikimqa; do
  .venv/bin/python -m "$module.longbench" --model "$model" \
    --source "$data/benchmarks/longbench_qa" --subset "$subset" \
    --batch 2 --budget 256 --profile "$profile" \
    --output "$out/eval/longbench-${subset}256/$model"
done
```

MuSiQue-Ans v1.0 使用有标签的完整 dev（2,417 题）。LongBench 分别评估完整 HotpotQA 和 2WikiMQA test，原生窗口不足的 Llama-3-8B 不运行这两项。两者均使用项目现有的提示构造和多参考评分。MuSiQue 在问题后附加短语作答要求。LongBench F1 使用项目内的官方实现，EM 为补充指标。

问题可见协议先在完整前缀上前向一次，只取问题对每个正文位置的注意力，按有效问题位置及同一 KV 头的查询头求平均，再做宽度为 5 的均值池化。原问题缓存、回答和 logits 不会传给正式读出。问题不可见协议用 `--selection replay`，只向选择器提供完整前缀及分段复述指令，问题前向只在索引生成后用于诊断。两种协议都单独保留指令开头，预算 K 仅统计正文位置。它们分别借鉴 [SnapKV](https://arxiv.org/abs/2404.14469) 的窗口评分和 [KVzip](https://arxiv.org/abs/2505.23416) 的分段复述，使用本研究固定的预填、预算和重读协议。

| 输出条件 | 操作 |
| --- | --- |
| `full` | 保留完整前缀 |
| `head` | 各层各 KV 头取本头前 K 个位置 |
| `head_reverse`、`head_shift` | 对各层的选择索引逆序或循环移动一层 |
| `head_swap` | 每层将选择索引沿 KV 头循环移动一位 |
| `head_swap_sensitive`、`head_swap_control` | 仅在校准选出的对应三层轮换 |
| `head_restore_sensitive`、`head_restore_control` | 从全轮换状态出发，仅恢复对应三层 |
| `layer` | 层内按平均分选相同的位置 |
| `share_js`、`share_mass`、`share_middle` | 在层内共享的基础上，分别按散度、注意力损失、居中位置保留三层逐头选位 |

各条件只重新分配**索引**，K 与 V 始终取本层、本头的原始缓存。同层置换还逐题检查每层的位置多重集。共享选位改变独立索引集合的数量，KV 向量总数不变。

### 同一组头的两个方向

```bash
.venv/bin/python -m "$module.cycles" --model "$model" --profile "$profile" \
  --source "$train" --split train --count 128 --seed 91301 --batch 14 \
  --prompt short --limit 1 --output "$out/eval/cycle-fit/$model"
.venv/bin/python -m "$module.cycles" --model "$model" --profile "$profile" \
  --calibration "$out/eval/cycle-fit/$model" --source "$train" --split train \
  --count 256 --seed 100315 --batch 14 --prompt short --limit 32 \
  --output "$out/eval/cycle-train/$model"
```

取校准中对轮换最敏感的八层。对每层所有三头组合，分别估计两个循环方向的首词分布扰动。在另一批题上，要求敏感方向保留的原始注意力和平滑分数均较多，再取校准扰动差最大的一组。没有合格三元组的层不干预。正逆循环在每个位置留下和改变的副本数都相同。该检查不要求单个头的改动数相同。

## 两表实验

每个四元组包含四种反事实世界。A 表交换两个人名，B 表交换两个颜色；未交换、只换 B、只换 A、同时交换时，正确答案依次为第一色、第二色、第二色、第一色。不同层序中，每层只看一张表，每张表恰好分得半数层。问题在预填后出现。两道子问题分别询问办公室、给出真实办公室后询问颜色。

```bash
.venv/bin/python -m "$module.scan" --model "$model" --order ab --anchor joint \
  --records 24 --seed 97601 --quartets 48 --batch 12 --pairs 96 --mask-seed 96601 \
  --output "$out/eval/scan/$model/ab_joint"
.venv/bin/python -m "$module.match" --input "$out/eval/scan" \
  --model "$model" --output "$out/compare/match"

read -r -a masks <<< "$(.venv/bin/python - "$out/compare/match/$model.json" <<'PY'
import json, sys
x = json.load(open(sys.argv[1]))
print(*dict.fromkeys(x[k][side] for k in ("matched", "dominated") for side in ("high", "low")))
PY
)"
for order in ab ba; do
  .venv/bin/python -m "$module.scan" --model "$model" --order "$order" --anchor joint \
    --readout label --records 24 --seed 108001 --quartets 256 --batch 12 \
    --masks "${masks[@]}" --output "$out/eval/readout/$model/${order}_joint_label"
done
.venv/bin/python -m "$module.contrast" --input "$out/eval/readout" \
  --match "$out/compare/match" --output "$out/compare/readout.json"
```

上例在 Bash 执行。发现集只用 AB 表序，筛选单跳两候选判断相近、组合判断差异明显的层序。留出复用固定层序，用 `label` 的全词表贪心首词衡量自由读出。句式提示 `sentence` 的两候选判断按四个世界均通过计。固定前表对后表的预填影响用 `--anchor 0` 或 `--anchor 1`，每种用 128 个四元组，分别写入 `eval/anchor/<模型>/<表序>_<锚点>_label`。切换前表后，后表状态仍来自同一前表版本，原文 token 逐一相同。估计条件效应时两方案都必须答对子问题，分母随方案而变，需同时查看未筛选结果。

## 统计与看板

```bash
.venv/bin/python -m "$module.inference" --benchmark musique \
  --input "$out/eval/alignment-dev64" --output "$out/compare/alignment-dev64-inference.json"
.venv/bin/python -m "$module.statistics" --study alignment \
  --input "$out/eval/alignment-dev64" --output "$out/compare/alignment-dev64.json"
.venv/bin/python -m streamlit run src/latent_working_memory/kv_trace/dashboard.py \
  --server.address 127.0.0.1 --server.headless true
```

每个运行的 `plan.json` 保存提交、模型、数据、设备和设置，`details.jsonl` 保存每个单位的全部条件，`summary.json` 仅在全部结果到齐且无重复后写入。`pairs` 表示实验单位数，在真实问答中为题数，在两表实验中为四元组数。看板仅列出有完整汇总的运行。

`statistics` 给出按题或配对样本抽样的百分位区间。`inference` 对 MuSiQue 使用题号中共享子问题的连通分量，对 LongBench 使用文档，做 10,000 次整簇抽样。两项主比较分别为逐头减同层轮换、轮换对照层减轮换敏感层。双侧随机符号检验对整簇差值同时反号，重复 100,000 次，再在同一比较下按模型做 Holm 校正。该检验依赖零假设下各簇的差值具有符号对称性。LongBench 统计使用 `--benchmark longbench`，输入和输出名相应替换为各子集目录。
