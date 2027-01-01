# 20270101_KV 缓存选位与组合读出

创建时间：20270101 02:12:26 Asia/Shanghai

最后修订时间：20270101 16:45:28 Asia/Shanghai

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

表中模型单进程绑定一张卡。运行时替换设备、模型名与表中的 batch。32B 的双卡设置见下文。模型权重为 BF16，关闭 autocast，标准前向使用 FlashAttention 2。所有压缩条件都在层内按原始顺序收紧缓存，问题从原始位置开始，保留原来的旋转位置编码。完整历史、诊断和多个条件在评估时共存，记录的显存峰值不能解释为压缩后单独部署的显存。

## 真实问答

### 多种短前缀的读出计时

在相同批量、真实坐标、K=64 和 32 词元协议下，比较原生逐步解码与短前缀 CUDA 图。问题读出与第一个预测使用标准接口，后续各步仍用 FA2 的变长读出，将有效历史和当前词元按原顺序压紧。图保留工作缓冲区，容量 256 包含指令前缀、问题和回答历史。按 128 维注意力头的实际键长分块切换解码图，使 FA2 看到的键块数与原生解码一致。此处测量的是收到已选好文档 KV 后的生成时间。首批和末批可能捕获新图，逐批记录首次捕获、两条路径时间和步数，全部返回词元 ID 及停止标志必须一致。

```bash
.venv/bin/python -m "$module.short_read" --model "$model" --source "$train" \
  --split train --count 192 --seed 82201 --batch 14 --prompt short --limit 32 \
  --output "$out/eval/short-read/$model"
```

完整 MuSiQue dev 的单层轮换、三头逆循环、局部读出方向、段内置换和分阶段选位使用短前缀 CUDA 图。分阶段选位中使用完整前缀的 FFF、LongBench 以及其他长前缀保留原生解码。固定进出位置的实验中，两个 Qwen 在 MuSiQue 上使用短前缀 CUDA 图，另外两个模型的已有结果来自原生解码。首次读题和首个答案词元使用同一原生实现，图只负责后续生成。各条件在同一次运行内逐题配对。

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

### 多领域单文档复核

MultiFieldQA-en 使用 LongBench 完整 test，150 道题按 112 篇原文分簇，正式上限 64 个生成词元。与两个多跳任务使用相同的三个模型，沿用每头 256 个正文位置和训练集确定的层集合。每个模型都执行以下两次读出。完成三个模型后再执行两条推断命令。

```bash
sub=multifieldqa_en
args=(--model "$model" --source "$data/benchmarks/longbench_qa" --subset "$sub" --batch 3 --budget 256)
.venv/bin/python -m "$module.longbench" "${args[@]}" --profile "$out/compare/profile64/$model.json" \
  --output "$out/eval/longbench-${sub}256/$model"
.venv/bin/python -m "$module.longbench" "${args[@]}" --margin --output "$out/eval/margin-$sub/$model"
.venv/bin/python -m "$module.inference" --study alignment --benchmark longbench \
  --input "$out/eval/longbench-${sub}256" --output "$out/compare/longbench-${sub}256-inference.json"
.venv/bin/python -m "$module.inference" --study margin --benchmark longbench \
  --input "$out/eval/margin-$sub" --output "$out/compare/margin-$sub-inference.json"
```

### 改变可见问题的时间

```bash
for method in question replay; do
  .venv/bin/python -m "$module.alignment" --model "$model" --source "$train" \
    --split train --seed 82201 --count 192 --batch 4 --prompt short --limit 32 \
    --budget 256 --selection "$method" --profile "$profile" \
    --output "$out/eval/access-${method}256/$model"
done
```

同一批题、相同预算和固定的层分组，先后用问题和复述指令选位。复述每段最多 2,048 个 token，下一段带上上一段末 8 个 token，沿组内查询头和有效位置取最大概率。两种策略的完整对照应当生成相同文本。

### 真实问题的邻域评分与单位置删除

全量预填只观察一次真实问题。从同一注意力出发，A 使用原始均值，P 做宽 5 的对称平滑，F 在 P 基础上使用 [AFTERGLOW](https://www.alphaxiv.org/abs/2610.afterglow-query-aware-kv-cache-eviction) 的前向最大值传播。衰减系数为 0.95，忽略固定指令及前四个位置作为传播源。按 A 与 P、P 与 F 分别交叉位置集合、位置份数和头分配，重复的 PPP 只读一次。令牌分数与标注的支撑段覆盖分开统计。沿用三因素交叉实验的求解器、训练样本和完整 dev 批次。推断时需要对应的 `factors-train` 和 `factors-dev` 结果核对 PPP。

`removal` 比较 P 与按 [CAOTE](https://arxiv.org/abs/2504.14051) 的单位置删除误差评分的 V。对每条有效的查询行分别求单个位置删除后该头输出变化向量的二范数，跨该 KV 头的查询头和有效行取均值，再做相同的五点平滑。八组答案各自重新读题。另用完整前向的查询及历史投影，按每组实际掩码成批删除正文并重新归一化。所有层、头和有效行的平方误差总和除以原输出平方范数总和，得到相对平方误差。该值只用于诊断。训练题同时用双精度直接重算，核对逐位置删除和批量删除。

两个实验都用相同 batch 复现三因素实验的原配。两个 Qwen 用 14，Llama 3 和 Mistral 用 12。各模型完成同一划分后再执行统计。

```bash
args=(--model "$model" --batch 14 --prompt short --limit 32 --solver "$out/bin/transport.so")
for study in smoothing removal; do
  .venv/bin/python -m "$module.$study" "${args[@]}" --source "$train" \
    --split train --count 192 --seed 82201 --output "$out/eval/$study-train/$model"
  .venv/bin/python -m "$module.$study" "${args[@]}" --source "$dev" \
    --split dev --seed 127613 --output "$out/eval/$study-dev/$model"
done
for study in smoothing removal; do
  for split in train dev; do
    .venv/bin/python -m "$module.inference" --benchmark musique --study "$study" \
      --input "$out/eval/$study-$split" --output "$out/compare/$study-$split-inference.json"
  done
done
```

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

### 同一批位置在不同头之间的交换

三头循环校准同时提供八层的全部三元组均值。对每层拟合参与头的加性效应，按题簇交叉验证。用共同供体与一对候选头构造两种双头交换，换入和换出位置、每个位置的变化次数均相同。严格对照逐层要求低敏感头一侧在原始注意力和平滑分数上损失更多，分别约束受试头和带供体的合计损失。两种设置都按全部题报告。

```bash
recipient=$out/compare/recipient/$model.json
.venv/bin/python -m "$module.recipient_profile" --input "$out/eval/cycle-fit/$model" \
  --output "$recipient"
for subset in train dev hotpotqa 2wikimqa; do
  case $subset in
    train) source=$train; batch=14; bench=musique ;;
    dev) source=$dev; batch=14; bench=musique ;;
    *) source=$data/benchmarks/longbench_qa; batch=2; bench=longbench ;;
  esac
  .venv/bin/python -m "$module.recipient" --model "$model" --profile "$recipient" \
    --source "$source" --subset "$subset" --batch "$batch" \
    --output "$out/eval/recipient-$subset/$model"
done
```

统计时使用 `--study recipient --benchmark "$bench"`，输入为对应的 `"$out/eval/recipient-$subset"`，输出为 `"$out/compare/recipient-$subset-inference.json"`。训练题使用固定的 256 题，正式统计用完整的 MuSiQue 与两套 LongBench，Llama 仅使用 MuSiQue。MuSiQue 的每头预算为 64，LongBench 为 256。

### 三元组的方向差能否由头对代价预测

四个模型都完成三循环校准后，使用相同的 128 道题，按问题簇分半，并留出受试三元组的两个方向。投影使用所有三元组构成的三角边界矩阵。零方向差是预测基准，每个方向反转后计分等价。前两列为全体问题的投影和留出三元组的 R²，后面两组各为完整查表、头对投影、额外留出三元组，在另一半问题上的 R²。

```bash
.venv/bin/python -m "$module.triangles" --input "$out/eval/cycle-fit" \
  --output "$out/compare/triangle-projection.json"
```

### 枚举同层逆置换

冻结逐头重读时的查询与后缀 KV。用 H 个循环偏移得到 H×H 种接收头与选位来源的局部代价，H 为 KV 头数。局部误差以输出投影前的均方误差度量。每个问题在固定的 8 层分别枚举所有置换和逆置换。每层、每个位置的保留数和换出数都相同。

- `strict` 要求低误差侧的注意力损失和平滑损失均至少高 2%，是主比较。
- `tight` 要求两项成本均为正，差都不超过较小值的 2%。
- `free` 只最大化局部误差差值。

每批把置换空间上的协方差与双中心反对称矩阵给出的数值核对。逐题保留的编号按头编号的字典序枚举，未改动层为 `null`。统计时与 `cycle-train` 或 `alignment-dev64` 核对原配读出。

```bash
.venv/bin/python -m "$module.orientation" --model "$model" --source "$train" \
  --split train --count 256 --seed 100315 --batch 14 --prompt short --limit 32 \
  --profile "$profile" --output "$out/eval/orientation-train/$model"
.venv/bin/python -m "$module.orientation" --model "$model" --source "$dev" \
  --split dev --batch 14 --prompt short --limit 32 --profile "$profile" \
  --output "$out/eval/orientation-dev/$model"
for split in train dev; do
  .venv/bin/python -m "$module.inference" --benchmark musique --study orientation \
    --input "$out/eval/orientation-$split" --output "$out/compare/orientation-$split-inference.json"
done
```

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

### 单次互换的留出

```bash
base=$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["matched"]["high"])' "$out/compare/match/$model.json")
fit="$out/eval/exchange-fit/$model"
pair="$out/compare/exchange/$model.json"
.venv/bin/python -m "$module.scan" --model "$model" --output "$fit" --order ab \
  --anchor joint --readout label --records 24 --seed 120501 --quartets 64 \
  --batch 16 --pairs 0 --neighbor-of "$base"
.venv/bin/python -m "$module.exchange" --input "$fit" --output "$pair"
```

在基准层序及其所有互换一对 A/B 层的邻居中，选择只相差两个位置、两组单跳表现相近的层序对。没有匹配时保持缺失。有匹配时用下列命令复验。主比较为两组在单跳交集中的直接正确数之差除以全部世界数。

```bash
read -r high low <<< "$(.venv/bin/python - "$pair" <<'PY'
import json, sys
pair = json.load(open(sys.argv[1]))["matched"]
print(pair["high"], pair["low"])
PY
)"
for target in color mascot; do
  if [[ $target == color ]]; then seed=130501; records=24; else seed=131501; records=40; fi
  for order in ab ba; do
    if [[ $order == ab ]]; then n=512; else n=256; fi
    .venv/bin/python -m "$module.scan" --model "$model" --order "$order" --anchor joint \
      --readout label --target "$target" --records "$records" --seed "$seed" \
      --quartets "$n" --batch 20 --pairs 0 --masks "$high" "$low" \
      --output "$out/eval/exchange-$target/$model/${order}_joint_label"
  done
  .venv/bin/python -m "$module.contrast" --input "$out/eval/exchange-$target" \
    --match "$out/compare/exchange" --target "$target" --output "$out/compare/exchange-$target.json"
done
```

## 软记忆与原文

使用 v3.3.1 的 #23 读者和已保存的逐题路由。下面的 `$profile` 使用 Qwen3-4B-Instruct-2507 的训练题定位结果。两种预填端点都在首批与原生读者核对生成。按层混合时，问题在各层使用与该前缀长度相匹配的位置编码和可见掩码。无标签校准按从原文退回软记忆的首词分布变化降序选择敏感层。

```bash
reader=../latent_working_memory/artifacts/v3-3-1/mean-pool_cr8-r64-bs64-s1600_stage-b_continuous-gain_s-chain_20261228
routes=$reader/eval/global_step_1600
.venv/bin/python -m "$module.soft" --source "$train" --subset train --batch-size 8 \
  --checkpoint "$reader/train/checkpoints/global_step_1600/state.pt" \
  --output "$out/eval/soft-train"
for subset in musique_dev hotpotqa 2wikimqa; do
  if [[ $subset == musique_dev ]]; then
    input=$routes/musique_dev; batch=8; bench=musique
  else
    input=$routes/longbench_qa; batch=2; bench=longbench
  fi
  .venv/bin/python -m "$module.soft" --source "$input" --subset "$subset" --batch-size "$batch" \
    --calibration "$out/eval/soft-train" --profile "$profile" --output "$out/eval/soft-$subset"
  .venv/bin/python -m "$module.inference" --benchmark "$bench" --study soft \
    --input "$out/eval/soft-$subset" --output "$out/compare/soft-$subset-inference.json"
done
```

展开层沿用已选原文块，未展开层只看软记忆。按块对照按激活顺序取相邻两个前缀，在每题用槽位数计算等期望存储的权重，比较随机策略的解析期望。`prefix_mib` 只统计去掉 padding 后答案前缀的 BF16 KV，不计问题、生成、双视图预填和路由开销。此运行会同时构造多种读法，不能据此估算单个策略的峰值显存。

### 相同总预算的原文对照

逐层展开与按词选择在每题的实际 KV 槽数相同。按词策略保留指令、原本未展开的软块与展开块的包装，只在展开的原文中选择位置。先对所有原文块展开的训练题运行，再在每个完整评估集上复用相同路由与批次。正式对照将原生全软、全部层展开的文本与逐层实现逐题核对。

```bash
for subset in train musique_dev hotpotqa 2wikimqa; do
  .venv/bin/python -m "$module.soft_tokens" --reference "$out/eval/soft-$subset" \
    --output "$out/eval/tokens-$subset"
  case $subset in train|musique_dev) bench=musique ;; *) bench=longbench ;; esac
  .venv/bin/python -m "$module.inference" --benchmark "$bench" --study tokens \
    --input "$out/eval/tokens-$subset" --output "$out/compare/tokens-$subset-inference.json"
done
```

### 在同层按头展开

逐头把路由原文换成软记忆，除受试头外仍读路由原文。按 256 题的平均首词分布变化给全部 288 个 KV 头排序。推理时每个 KV 头及共用它的一组查询头按同一视图的坐标和长度计算注意力，然后合并输出投影。主要比较取 144 头，分别对比按层选择、相同层配额的反序选择；另在每层固定取 4 头时比较高低两组。统计同时读取上面的等预算按词对照。

```bash
.venv/bin/python -m "$module.soft_heads" --reference "$out/eval/soft-train" \
  --output "$out/eval/heads-train"
for subset in musique_dev hotpotqa 2wikimqa; do
  if [[ $subset == musique_dev ]]; then bench=musique; else bench=longbench; fi
  .venv/bin/python -m "$module.soft_heads" --reference "$out/eval/soft-$subset" \
    --calibration "$out/eval/heads-train" --output "$out/eval/heads-$subset"
  .venv/bin/python -m "$module.inference" --study heads --benchmark "$bench" \
    --input "$out/eval/heads-$subset" --output "$out/compare/heads-$subset-inference.json"
done
```

### 不使用路由的全文预填

只复用同一题目的样本、分块、读者和批次，原文视图统一展开全部块。原文层使用完整文档，其他层分别读取软记忆、系统前缀或等长的稀疏原文。仅系统保留软视图的提问起始坐标，`quarter_empty_raw_pos` 改用完整文档的起始坐标。对照和实验的预填均在读问题前完成。训练题仅检查实现。

```bash
for subset in train musique_dev hotpotqa 2wikimqa; do
  .venv/bin/python -m "$module.static" --reference "$out/eval/soft-$subset" \
    --profile "$profile" --calibration "$out/eval/soft-train" \
    --output "$out/eval/static-$subset"
  case $subset in train|musique_dev) bench=musique ;; *) bench=longbench ;; esac
  .venv/bin/python -m "$module.inference" --study static --benchmark "$bench" \
    --input "$out/eval/static-$subset" --output "$out/compare/static-$subset-inference.json"
done
```

统计使用同批次的端点检查。训练题复用 `tokens-train`，正式题核对 `soft-<子集>` 的全软端点和原路由展开全部块的样本。

### 保持软记忆长度并替换内容

从独立的 32 个 MuSiQue 训练文档构造固定参照块。按层、头、位置和维度，用 FP32 对未旋转的 K 和 V 分别求块均值。保留原有原文层，软记忆层分别换用训练块均值、随机参照块或原文档内循环移位的块。只替换 K 或 V 的辅助条件用于拆分二者贡献。每题两种原始设置的字符串、停止状态和缓存长度均与 `static` 核对。

```bash
for subset in train musique_dev hotpotqa 2wikimqa; do
  case "$subset" in
    train|musique_dev) bench=musique ;;
    *) bench=longbench ;;
  esac
  .venv/bin/python -m "$module.content" --reference "$out/eval/static-$subset" \
    --output "$out/eval/content-$subset"
  .venv/bin/python -m "$module.inference" --study content --benchmark "$bench" \
    --input "$out/eval/content-$subset" --output "$out/compare/content-$subset-inference.json"
done
```

### 不用路由的逐头展开

把原文视图固定为展开全部块，软视图仍覆盖全部块。沿用原逐头训练校准和同一读者。仅 `head_pool` 使用目标问题在原文上的额外评分。其他配置的内容与头分配在提问前确定。仅系统对照使用原来软槽长度上的提问坐标，等间距原文对照沿用原文坐标。

```bash
for subset in musique_dev hotpotqa 2wikimqa; do
  if [[ $subset == musique_dev ]]; then bench=musique; else bench=longbench; fi
  .venv/bin/python -m "$module.unrouted" --reference "$out/eval/static-$subset" \
    --selection "$out/eval/heads-$subset" --output "$out/eval/unrouted-$subset"
  .venv/bin/python -m "$module.inference" --study unrouted --benchmark "$bench" \
    --input "$out/eval/unrouted-$subset" --output "$out/compare/unrouted-$subset-inference.json"
done
```

### 比较基座选层信号

先完成下文的 `controls` 和前面的 `localize`。两组结果使用同一基座和相同的训练样本。在 #23 上复用已保存的路由，半数层读取带有展开原文的视图，逐题核对基座轮换散度选层后的答案。跨头轮换散度与同头 V 平移、相对 RMS、首词翻转三个对照组成一家族，在每个读者和数据集内校正。另测注意力消融、V 加噪、直接残差 KL 和自生成答案的损失。

```bash
for subset in musique_dev hotpotqa 2wikimqa; do
  if [[ $subset == musique_dev ]]; then bench=musique; else bench=longbench; fi
  .venv/bin/python -m "$module.alternatives" --reference "$out/eval/soft-$subset" \
    --calibration "$out/eval/localize64/$model" --controls "$out/eval/controls64/$model" \
    --output "$out/eval/alternatives-$subset"
  .venv/bin/python -m "$module.inference" --study alternatives --benchmark "$bench" \
    --input "$out/eval/alternatives-$subset" --output "$out/compare/alternatives-$subset-inference.json"
done
```

### 在独立压缩器上使用基座排序

两种压缩器分别使用同基座的 K=64 定位结果。LatentPress 使用项目已有的 SourceQA CR8 复现权重，ICAE 使用公开的 v2 微调权重。各自的模板、编码器和输入分词保持固定。高分层读原文，其余层读软槽。两者都需要原文预填，比较的是后续问题可复用的 KV 容量。ICAE 使用原生慢分词器，在根环境上通过 uv 仅为该进程提供与复现环境相同的 SentencePiece。

```bash
for split in train dev; do
  if [[ $split == train ]]; then source=$train; else source=$dev; fi
  for method in latentpress icae; do
    if [[ $method == latentpress ]]; then
      base=Qwen3-4B-Instruct-2507
      reader_python=(.venv/bin/python)
      weights=../latent_working_memory/artifacts/reproductions/latentpress/train/qwen3-4b-instruct-2507_sourceqa-2048_cr8
      batch=12
    else
      base=Mistral-7B-Instruct-v0.2
      reader_python=(uv run --no-project --python "$PWD/.venv/bin/python" --with sentencepiece==0.2.0 python)
      weights=$HOME/models/reproductions/icae/mistral_7b_ft_icae.safetensors
      batch=10
    fi
    "${reader_python[@]}" -m "$module.bridge" --reader "$method" --checkpoint "$weights" \
      --split "$split" --source "$source" --batch "$batch" --calibration "$out/eval/localize64/$base" \
      --controls "$out/eval/controls64/$base" --output "$out/eval/bridge-$split/$base"
    if [[ $split == train ]]; then
      "${reader_python[@]}" -m "$module.bridge" --study fit --reader "$method" --checkpoint "$weights" \
        --split train --source "$train" --batch "$batch" --output "$out/eval/bridge-fit/$base"
    else
      extra=()
      if [[ $method == latentpress ]]; then extra=(--transfer "$out/eval/heads-train"); fi
      "${reader_python[@]}" -m "$module.bridge" --study heads --reader "$method" --checkpoint "$weights" \
        --split dev --source "$dev" --batch "$batch" --calibration "$out/eval/bridge-fit/$base" \
        "${extra[@]}" --output "$out/eval/bridge-heads/$base"
    fi
  done
  .venv/bin/python -m "$module.inference" --study bridge --benchmark musique \
    --input "$out/eval/bridge-$split" --output "$out/compare/bridge-$split-inference.json"
done
.venv/bin/python -m "$module.inference" --study bridge-heads --benchmark musique \
  --input "$out/eval/bridge-heads" --output "$out/compare/bridge-heads-inference.json"
```

默认运行测量基座定位的层排序。`fit` 用 256 个训练问题在各自的压缩器上估计换掉整层和单头的分布变化，`heads` 将同一预算交给这些排序。在一半头读原文的配置上比较敏感整层、相同层配额的低分头等策略。LatentPress 另用 #23 在相同基座上校准的 144 个头。两种路径都重新读取全原文、全软槽并逐题核对。

### 单份缓存的显存与时间

每个设置按原批次顺序抽取 32 个完整批次。各策略分别组装一份缓存，核对先前的贪心答案。固定解码 16 步，每批重复计时三次取中位数。统计中一批只算一个观测。准备耗时包含路由选中原文的预填，不包含前期路由和软槽编码。逻辑存储、含填充的实际存储、准备与解码的峰值增量分别报告。

```bash
for subset in musique_dev hotpotqa; do
  if [[ $subset == musique_dev ]]; then bench=musique; else bench=longbench; fi
  .venv/bin/python -m "$module.packed" --reference "$out/eval/soft-$subset" \
    --output "$out/eval/packed-$subset"
  .venv/bin/python -m "$module.inference" --benchmark "$bench" --study packed \
    --input "$out/eval/packed-$subset" --output "$out/compare/packed-$subset-inference.json"
  .venv/bin/python -m "$module.paged" --input "$out/eval" --subset "$subset" \
    --output "$out/eval/paged-$subset"
  .venv/bin/python -m "$module.inference" --study paged --benchmark "$bench" \
    --input "$out/eval/paged-$subset" --output "$out/compare/paged-$subset-inference.json"
  .venv/bin/python -m "$module.graph" --paged "$out/eval/paged-$subset" \
    --output "$out/eval/graph-$subset"
  .venv/bin/python -m "$module.inference" --study graph --benchmark "$bench" \
    --input "$out/eval/graph-$subset" --output "$out/compare/graph-$subset-inference.json"
  .venv/bin/python -m "$module.capacity" --graph "$out/eval/graph-$subset" \
    --output "$out/eval/capacity-$subset"
  .venv/bin/python -m "$module.inference" --study capacity --benchmark "$bench" \
    --input "$out/eval/capacity-$subset" --output "$out/compare/capacity-$subset-inference.json"
done
```

`paged` 需要先完成同一子集的 `soft`、`soft_heads` 和 `packed`。它把同一层的每个样本、每个 KV 头作为一个变长序列，每个序列的页数由自己的前缀、问题长度和生成预留决定。每层每步一次 `flash_attn_with_kvcache`，页大小 256，剩余缓存原地追加。用相同的 32 个完整批次核对有效容量、回答及结束状态，另记真实分配页、峰值与时间。正式任务得分使用上面的逐层及逐头路径。

`graph` 在同样的批次上按题旋转 KV 并直接写入各头的目标页。先核对分页答案和停止状态，再核对固定 16 个生成词元的录图与逐步输出。录图时只捕获单个解码步，重放时设备上的计数器决定对应的旋转坐标和缓存追加位置。首词来自读题，后续重放 15 次。分别报告准备、3 次暖机与录图、第一次解码、随后 5 次解码中位数及各自的显存分配增量。重放要求数据地址和形状固定。

`capacity` 按原批次读取问题得到首词，把实际的 KV 页暂存主机。依次在 4、8、12 GiB KV 页预算下按原题序装入能容纳的最长请求序列，每题继续解码 15 步。另用固定并发量对照，MuSiQue 32 题，HotpotQA 8 题。每批只把要读出的页装入 GPU，逐步解码与录图重放必须一致。统计重组批次后与原批次的 16 词元一致率。吞吐量用总词元数除以各批耗时之和，稳态取各批五次重放的中位数，单次调用另计暖机和录图时间。两者都不计主机搬运、路由和预填，装入耗时单列。

## 逐层定位与补充对照

下例仍以 Qwen3 为例。复现其他模型时用表中对应的 batch。`controls` 与 `localize` 的题目顺序相同。`sweep` 的未改动逐头答案应与 `alignment-dev64` 逐题相同。

```bash
.venv/bin/python -m "$module.controls" --model "$model" --source "$train" \
  --split train --count 256 --seed 91301 --batch 8 --prompt short --limit 1 \
  --budget 64 --output "$out/eval/controls64/$model"
.venv/bin/python -m "$module.sweep" --model "$model" --source "$dev" \
  --split dev --batch 14 --prompt short --limit 32 --budget 64 \
  --output "$out/eval/sweep-dev64/$model"
```

逐层干预按训练题估计各类信号，用完整 dev 上每个单层轮换造成的降分和回答变化检验排名。相关性用所有层计算，抽样单位仍是问题簇。软记忆迁移将相同基座和 #23 的训练题按子问题连通分量分成两半，双向检验跨读者的层排序。前者需要四模型完成，后者需要 Qwen3 和软记忆校准。

`controls` 同时测量注意力输出误差、移除子层、打乱 K 与 V 配对、完整正文 V 加噪和模型自生成答案的损失。后者在完整前缀上独立生成至首个停止符或 32 个词元，再比较同一答案在原配和单层轮换下的平均负对数似然。首词的单独损失也保留。直接残差近似将末位置的局部扰动通过末层 RMSNorm 的一阶导数和词表投影，测量预测分布相对原配的 KL。校准不读取人工答案。

```bash
for study in sweep transfer; do
  .venv/bin/python -m "$module.layer_stats" --study "$study" --input "$out/eval" \
    --output "$out/compare/layer-$study.json"
done
```

### 段内置换、问题可见性与阅读阶段

```bash
.venv/bin/python -m "$module.paragraph" --model "$model" --source "$dev" \
  --split dev --batch 14 --prompt short --limit 32 --budget 64 --pair-seed 154003 \
  --output "$out/eval/paragraph-dev/$model"
mkdir -p "$out/bin"
g++ -std=c++17 -O3 -fopenmp -shared -fPIC src/latent_working_memory/kv_trace/transport.cpp \
  -o "$out/bin/transport.so"
.venv/bin/python -m "$module.budgets" --model "$model" --source "$dev" \
  --split dev --batch 14 --prompt short --limit 32 --seed 127613 --probe-batch 4 \
  --solver "$out/bin/transport.so" --profile "$profile" --output "$out/eval/budgets-dev/$model"
.venv/bin/python -m "$module.phases" --model "$model" --source "$dev" \
  --split dev --batch 14 --prompt short --limit 32 --output "$out/eval/phases-dev/$model"
for study in paragraph budgets phases; do
  .venv/bin/python -m "$module.inference" --study "$study" --benchmark musique \
    --input "$out/eval/$study-dev" --output "$out/compare/$study-dev-inference.json"
done
```

- `paragraph` 在同一段内交换两个头各自独有的位置。保护条件固定所有支撑段、出现参考答案或分解答案的段落。后者仅为带标注诊断。
- `budgets` 对 K 为 64、256 和 512 的逐头选择比较问题与复述评分，复述分块时单独使用 `--probe-batch`。每题每层对照保持位置副本数。随机无固定点置换在不同预算和评分间共用。
- `phases` 将后缀拆成问题、固定指令与模板、最后一个词元及生成。三字母分别表示各段读取的文档，N 表示逐头选位，R 表示同层轮换，F 表示全部正文，Z 表示没有正文。每段继续读取较早的后缀状态。首次预测只在最后一段发生。三阶段的边际贡献取全部六种加入顺序的平均。

`paragraph` 和 `phases` 的探索运行改用 `--source "$train" --split train --seed 100315 --count 256`，输出目录后缀为 `-train`。`budgets` 的训练题使用 `--source "$train" --split train --seed 82201 --count 192`，预算 64、256。统计命令在所有相应模型完成后执行。

### 交叉选择器

预算为 64 和 256 时，`budgets` 还测量两个实际选择器在相同副本数下对头分配的偏好。用 Q 表示问题评分、R 表示分段复述评分。第一位决定每个位置的副本数，第二位决定要最大化的保留分数。原来的 `question_K_head` 和 `replay_K_head` 分别对应 QQ、RR。`question_K_cross` 是 QR，`replay_K_cross` 是 RQ。两种交叉读出都使用完整预填和问题，不能从复述压缩后的 KV 单独重建。

用 C++17 和 OpenMP 在 CPU 上精确求解整数费用下的容量分配。权重按 2⁻⁴⁰ 四舍五入。每个实际解均检查每个头配额、每个位置的副本数和对偶可行性。统计中的头分配贡献为 [(RQ−RR)+(QQ−QR)]/2，副本贡献为 [(QR−RR)+(QQ−RQ)]/2，交互项为 (QQ−QR)−(RQ−RR)。每题各头保留层内原始的词元坐标。

### 在同一评分规则下拆分位置集合、副本与头分配

使用上面从当前源码编译的 `transport.so`。Llama 和 Mistral 的批量改为 12。正式运行前用 `--source "$train" --split train --seed 82201 --count 192` 做初筛，结果写入 `factors-train/$model`。

```bash
.venv/bin/python -m "$module.factors" --model "$model" --source "$dev" \
  --split dev --batch 14 --prompt short --limit 32 --donors "$train" \
  --solver "$out/bin/transport.so" --output "$out/eval/factors-dev/$model"
.venv/bin/python -m "$module.inference" --study factors --benchmark musique \
  --input "$out/eval/factors-dev" --output "$out/compare/factors-dev-inference.json"

for subset in hotpotqa 2wikimqa; do
  .venv/bin/python -m "$module.longbench" --model "$model" \
    --source "$data/benchmarks/longbench_qa" --subset "$subset" --batch 2 --budget 256 \
    --solver "$out/bin/transport.so" --output "$out/eval/factors-${subset}/$model"
done
# 两个 Qwen 与 Mistral 完成后逐项统计。
for subset in hotpotqa 2wikimqa; do
  .venv/bin/python -m "$module.inference" --study factors --benchmark longbench \
    --input "$out/eval/factors-${subset}" --output "$out/compare/factors-${subset}-inference.json"
done
```

Q 为真实问题，D 为从训练库按词元数配对的其他问题。各自按相同模板和平滑规则评分。三个字母依次决定每一层的位置集合、每个位置的副本数和各个头应保留哪些副本。MuSiQue 每头 64 个正文位置。LongBench 每头 256 个位置，各自的替代题取自 `data/processed/hotpotqa/train.jsonl` 或 `data/processed/2wikimultihopqa/train.jsonl`，只使用题面及标识。先用第一项原配得到位置集合，再以第二项最大化该集合内的保留分数，最后按第三项在各位置副本数固定时重新分配。三步各自保留同一份文档预填，所有回答均重新读取真实问题。对比八格 F1，按六种切换顺序平均边际贡献。

只固定位置集合时允许每个入选位置有 1 到 H 份副本，初始选择最高分头。在残量图中加一个虚拟节点，允许转出一个新增副本，或在某位置已有至少两个副本时回收一个。算法结束后校验行配额、位置集合以及加入对偶势后每列的最优性。只要一列有多份，最低入选调整分必须不低于虚拟节点的势。未入选的调整分都不得高于此势。

固定每位置副本数 c 后，随机打乱每层各头的位置列表，允许固定点。每个位置进入某一头的概率为 c/H，H 为该层 KV 头数。由此直接计算随机重排下的期望问题分数和改动槽数。推断结果 `margins` 记录 Q、D 两种头分配相对这一期望的分数优势，二者实际不同的条目比例，以及 D、Q 先分别对所有题取平均再计算的优势比。随机分数只用于比较选位目标，不推测随机分配的回答表现。

### 分配结果对头内分数尺度的敏感性

在 MuSiQue dev 的 `factors-dev` 上复核。两个端点仍用原始平滑分数的 top-K 位置。中间求解只使用头内顺序，正文每个位置的得分为正文长度减去严格高于它的位置数，并列同分。这等价于最小化入选位置的名次之和。头内严格递增变换保留名次和并列关系。统计时逐题比较供题、两个端点的答案与注意力，并按同一批簇估计 `assignment.change`，即按排名重算的头分配贡献减去原始贡献。两个 Qwen 使用批量 14，Llama 和 Mistral 使用 12。

```bash
.venv/bin/python -m "$module.factors" --model "$model" --source "$dev" \
  --split dev --batch 14 --prompt short --limit 32 --donors "$train" --rank-only \
  --solver "$out/bin/transport.so" --output "$out/eval/factors-rank/$model"
.venv/bin/python -m "$module.inference" --study rank-factors --benchmark musique \
  --input "$out/eval/factors-rank" --output "$out/compare/factors-rank-inference.json"
```

`margins.DD.regret` 和 `margins.QQ.regret` 逐层记录固定两端之一的副本数后，各头可变位置配额、另一题排名下原分配的最坏损失和重新分配后的最坏损失。允许每个头分别严格保序变换分数，所有头的分数极差合计至多 1。去掉固定列后，损失等于所有头和排名前缀中的最大亏空。前缀不能拆开并列组。亏空是前缀长度和配额的较小值减去前缀实际入选数。排名最优解的损失为正时，没有一份分配能在所有上述变换下都最优。该量只衡量选择器目标，不能换算成 F1。

### 每一层完整覆盖正文一次

若正文长 n、KV 头数 H，前 n mod H 个头读 ⌊n/H⌋ + 1 个位置，其余读 ⌊n/H⌋ 个。每层每个正文词元恰好分到一个头。固定指令由各头保留。每层连续分段、等步长交错、按题随机打散以及最大化本题 Q、训练供题 D 或复述 R 三种评分的分配都使用相同的行列配额。三个 `free_` 对照在行配额不变时允许遗漏或多次选择一个位置。

求解时增加只用于补齐的虚拟列，其中至多一列为部分头使用，给短头持有该列的奖励为 2。真实分数属于 [0,1]，若长头持有该列，交换一个真实位置总能改进解。推理时将 KV 头并入批次，每项独立使用真实长度和 FA2，补齐列归零并屏蔽。校准时逐层对照实际问题的分头读出，也将等长分组与原生路径的生成结果对照。槽数按头取均值。有效前缀字节与批次内补齐后的前缀字节分别报告。

先完成相同划分的 `factors` 以匹配供题，`budgets` 以匹配全文参照。两个 Qwen 的批量为 14，Llama 3 和 Mistral 为 12。

```bash
args=(--model "$model" --batch 14 --prompt short --limit 32 --donors "$train"
      --probe-batch 4 --solver "$out/bin/transport.so")
.venv/bin/python -m "$module.partition" "${args[@]}" --source "$train" --split train \
  --count 192 --seed 82201 --output "$out/eval/partition-train/$model"
.venv/bin/python -m "$module.partition" "${args[@]}" --source "$dev" --split dev \
  --seed 127613 --output "$out/eval/partition-dev/$model"
for split in train dev; do
  .venv/bin/python -m "$module.inference" --study partition --benchmark musique \
    --input "$out/eval/partition-$split" --output "$out/compare/partition-$split-inference.json"
done
```

### 替代题不变时的预算比较

沿用 `factors-dev` 的题目配对、评分规则和批次，增加每头额度到 256 个正文位置。须先完成 `budgets-dev` 以核对 256 槽原配，以及 `factors-dev` 以核对供题和 64 槽结果。两个 Qwen 的批量为 14，Llama 3 和 Mistral 为 12。

```bash
.venv/bin/python -m "$module.factors" --model "$model" --source "$dev" \
  --split dev --batch 14 --prompt short --limit 32 --donors "$train" --budget 256 \
  --solver "$out/bin/transport.so" --output "$out/eval/factors-wide/$model"
.venv/bin/python -m "$module.inference" --study wide-factors --benchmark musique \
  --input "$out/eval/factors-wide" --output "$out/compare/factors-wide-inference.json"
```

固定 DD 副本的重分配收益是 DDQ 减 DDD，固定 QQ 的是 QQQ 减 QQD。每题计算第一项的跨预算变化，以及两项之差的跨预算变化，均为大预算减小预算。每项跨四模型调整，另合并八项调整。

### 最小化各头最大的排名亏空

在 `factors-rank` 对应的 DDQ 和 QQD 上先最小化各头的最大排名亏空，再在最小亏空相同的分配中最小化名次之和。记删除固定列后每个头的余量为 k，严格高于第 k 名的位置数为 a。亏空上界 r 要求前一组至少保留 max(0, a−r) 个、加上并列组至少保留 k−r 个。三组之间单向转移余量，二分可行的最小 r。不可行时核对割容量，可行时检查组需求、行列和、对偶约束。若原排名解已达最优亏空，直接沿用。

先在与 `factors-train` 相同的 192 道训练题上计算，正式推断要求 `factors-dev` 与 `factors-rank` 已完成。模型、输入和批量同上。将两份 C++ 源码编译在同一库中。

```bash
src=src/latent_working_memory/kv_trace
g++ -std=c++17 -O3 -fopenmp -shared -fPIC "$src/transport.cpp" "$src/minimax.cpp" \
  -o "$out/bin/minimax.so"
.venv/bin/python -m "$module.minimax" --model "$model" --source "$dev" \
  --split dev --batch 14 --prompt short --limit 32 --donors "$train" \
  --solver "$out/bin/minimax.so" --output "$out/eval/minimax-dev/$model"
.venv/bin/python -m "$module.inference" --study minimax --benchmark musique \
  --input "$out/eval/minimax-dev" --output "$out/compare/minimax-dev-inference.json"
```

### 32B 分卡复核

`scale` 固定使用物理卡 1、3。Qwen3-32B 的词嵌入及第 0 至 31 层放在第一张卡，其余层和语言模型头在第二张。模型按自己的对话模板关闭思考，使用与 4B 同一批 MuSiQue 题和同一份供题。K=64。完整预填只算一次，每个头按原顺序读取自己在指定位置的投影。八份分解、两份循环置换及重复端点在同一批量的独立行中解码。每批核对 QQQ 及重复端点的所有生成词元，首批校准额外反转顺序核对。统计时还需同划分 Qwen3-4B 的 `factors` 结果核对供题编号。

```bash
CUDA_VISIBLE_DEVICES=1,3 .venv/bin/python -m "$module.scale" --model Qwen3-32B \
  --source "$dev" --split dev --batch 3 --seed 127613 --prompt short --limit 32 \
  --donors "$train" --solver "$out/bin/transport-support.so" --output "$out/eval/scale-dev/Qwen3-32B"
.venv/bin/python -m "$module.inference" --study scale --benchmark musique \
  --input "$out/eval/scale-dev" --output "$out/compare/scale-dev-inference.json"
```

校准运行使用 `--source "$train" --split train --seed 82201 --count 192`，输出到 `scale-train`。

### 在问题到来前用作答模板分配复述副本

按前节同时编译两份源码。使用与 `budgets` 相同的 MuSiQue 样本、分批、种子和分段复述。T 只含 `Question:`、简答指令和模型聊天模板的后缀，不提供实际问题或问题长度。R 为复述分数，RT 用 R 决定每层每位置的副本数，再按 T 的平滑分数最大化分配，所有条件每头均留 256 个正文位置。RR 和 TT 是单独使用两种分数的逐头 top-K。Mix 对 R 的头内排名分数和 T 分别归一化后等权混合再选位。额外对照只改变分配，分别用未平滑的模板注意力、平滑后的复述分数、模板排名和模板排名最小亏空。前缀生成和实际选位不使用答案或题面，读者接着按正常提示回答真实问题。

先完成 `budgets-dev`。固定模板下的 RR 必须逐题复现其 256 槽复述原配。正式比较 RT 分别减 RR、TT、Mix，对每组的四模型和全部十二项分别作 Holm 校正。KV 字节数只统计实际收集的答题前缀。复述、模板和 RT 求解的墙钟时间分别统计，未含原始预填和解码，求解时间包括传输。两个 Qwen 批量为 14，其他为 12。

```bash
.venv/bin/python -m "$module.template" --model "$model" --source "$dev" \
  --split dev --seed 127613 --batch 14 --prompt short --limit 32 \
  --solver "$out/bin/minimax.so" --output "$out/eval/template-dev/$model"
.venv/bin/python -m "$module.inference" --study template --benchmark musique \
  --input "$out/eval/template-dev" --output "$out/compare/template-dev-inference.json"
```

### 允许加入新位置的覆盖下界

`coverage` 用与 `spare` 相同的预存方式与问题分数。对每层，S 为每头前 256 项复述位置的并集。每头预存 512、实际读 256。允许丢失 S 的 20%、10%、5%、0%，各层分别向下取整。保留一个位置需要在该层至少有一个头选它，原副本数可以改变，额外位置可以进入。比较逐头自由取前 256，及对每个旧位置在原拥有者中取本题最高分的一份、再逐头补齐的轻量策略。指令都保留。

求解器从逐头自由选取出发，逐步要求覆盖更多旧位置。图上每个头是一个节点。一个未被覆盖的旧位置可在存有其投影的头中加入。再沿有候选的头间转移，最后从某个头移出一份无需保护的投影。边代价为问题分数损失，选择损失最小的增广路。每次多保留一个旧位置，至多使一个并集外位置消失。沿同一条最优路径，旧位置的覆盖集合只增加，并集外的覆盖集合只缩小。多保留 d 个旧位置最多需要替换 H × d 个投影，H 为该层的 KV 头数。按 2 的负 40 次方量化。逐层验证每步损失非递减、报告点的完整残量图没有负环、所选头配额和真实覆盖满足下界。上述最优性只指给定评分。汇总比较与 `spare` 的原复述结果并核对自由选择预测。两档非劣界用 1 分作事先选择的容差，单侧 95% 簇自助下界同时给出八项 Bonferroni 校正。

```bash
g++ -std=c++17 -O3 -fopenmp -fPIC -shared src/latent_working_memory/kv_trace/coverage.cpp -o "$out/bin/coverage.so"
args=(--model "$model" --batch 14 --prompt short --limit 32 --solver "$out/bin/coverage.so")
.venv/bin/python -m "$module.coverage" "${args[@]}" --source "$train" --split train \
  --seed 82201 --count 192 --output "$out/eval/coverage-train/$model"
.venv/bin/python -m "$module.coverage" "${args[@]}" --source "$dev" --split dev \
  --seed 127613 --output "$out/eval/coverage-dev/$model"
for split in train dev; do
  .venv/bin/python -m "$module.inference" --study coverage --benchmark musique \
    --input "$out/eval/coverage-$split" --output "$out/compare/coverage-$split-inference.json"
done
```

两个 Qwen 使用批量 14，Llama 3 与 Mistral 换成 12。

### 先保存候选再读题

`candidate` 需要同批次的 `budgets` 结果核对答案。两种存法均保存每头 512 个正文 KV 和系统前缀。逐头存法用复述分数独立选位。成对存法让相邻两个 KV 头各存相同的原文位置，先保证两头复述前 256 项完整保留，再按两头分数和补齐。只有坐标共用，各头保留自己的原始投影。两种存法都在释放完整 KV 后独立读题。所有问题继续使用原始 RoPE 坐标，局部平滑只含原文距离不超过 2 的同头候选，缺额记零。作答时从头重读问题。

```bash
.venv/bin/python -m "$module.candidate" --model "$model" --source "$train" \
  --split train --seed 82201 --count 192 --batch 14 --prompt short --limit 32 \
  --baseline "$out/eval/budgets-train/$model" --output "$out/eval/candidate-train/$model"
.venv/bin/python -m "$module.candidate" --model "$model" --source "$dev" \
  --split dev --seed 127613 --batch 14 --prompt short --limit 32 \
  --baseline "$out/eval/budgets-dev/$model" --output "$out/eval/candidate-dev/$model"
.venv/bin/python -m "$module.inference" --study candidate --benchmark musique \
  --input "$out/eval/candidate-dev" --output "$out/compare/candidate-dev-inference.json"
```

`RR` 从成对候选还原原选择。`paired` 保持原来每个位置在每对头的副本数，按问题分数差分配单份项，`raw` 使用未平滑分数。`free_union` 允许两头在原选择并集里各自选 256 项，`free` 在全部成对候选里重选，`cover` 每位置固定一份。`solo` 使用独立候选和独立筛选。`joint_all` 与 `solo_all` 直接读 512 项。分数来自不同候选缓存时，注意力分母和问题隐状态均可变化，保留比例仅用于同一候选内对比。

`candidate_bytes` 按每题报告两种候选的实存字节。两种存法需各自计入原文长度、坐标、各自的 KV 及成对存法的归属标记。位置索引用 int32，归属用每个头对每位置一字节。峰值按批量均摊，预填峰值包含两种候选，读题与分配峰值是相对读题前分配量的增量。复原原选择和展开坐标的临时开销另报。解码 KV 按各条件单独统计，`*_all` 可直接使用原候选。时间包括 CUDA 同步，逐题均摊同批时长。`pair_read` 是 `paired` 减 `joint_all` 的 F1，`solo_read` 是 `solo` 减 `solo_all`，各自只改变如何使用同一候选。重选需另计 `*_score`、`*_pick` 和 `gather_seconds`，成对重排还记录了 `joint_unpack`。两种直接读出无需重选。`answer_seconds` 包括问题读入和变长生成。分项时长仅供比较，计时次序固定且不覆盖服务全过程。

### 分开测量有限读题和头配对的影响

`visibility_path` 用完整前缀做诊断，依赖同分组的 `budgets` 和 `candidate` 结果。S 仅用联合候选读题。H 改用完整前向逐层产生的查询和问题键，注意力分母仍限于系统前缀、联合候选和可见问题。N 将分母扩至全部可见键，平滑仍只计联合候选。F 在平滑时使用完整正文。A 允许所有头之间重分配，逐层位置副本数不变。各步重新取齐 256 个正文位置再独立读题作答，核对 RR、S、QQ 和 A 的原始答案。训练校准使用 `--source "$train" --split train --seed 82201 --count 192`，输出放在 `visibility-train`。

```bash
.venv/bin/python -m "$module.visibility_path" --model "$model" --source "$dev" \
  --split dev --seed 127613 --batch 14 --prompt short --limit 32 --eval-root "$out/eval" \
  --solver "$out/bin/transport-support.so" --output "$out/eval/visibility-dev/$model"
.venv/bin/python -m "$module.inference" --study visibility-path --benchmark musique \
  --input "$out/eval/visibility-dev" --output "$out/compare/visibility-dev-inference.json"
```

### 独立预存后能改变哪些归属

`spare` 在同一个逐头独立缓存上依次放开限制。先保留每头复述前 256 个正文位置，再从复述前 512 中的其他位置按分数补齐 256 个。这样即使在边界有并列，原分配也必然可行。只保留这 512 个位置的投影和坐标、原归属标记及固定系统前缀。每项按原坐标读题评分，作答时只保留 256 项正文。需要同批的 `candidate` 答案作核对。

```bash
.venv/bin/python -m "$module.spare" --model "$model" --source "$dev" \
  --split dev --seed 127613 --batch 14 --prompt short --limit 32 \
  --baseline "$out/eval/candidate-dev/$model" --solver "$out/bin/transport-support.so" \
  --output "$out/eval/spare-dev/$model"
.venv/bin/python -m "$module.inference" --study spare --benchmark musique \
  --input "$out/eval/spare-dev" --output "$out/compare/spare-dev-inference.json"
```

`RR` 读取复述原配。`fixed` 保持每层每位置副本数，`support` 保持入选位置的集合，`free` 在各头的独立候选中自由选择。`raw` 和 `far` 都与 `fixed` 同约束，分别最大化未平滑注意力、改动条数。`alternative` 是原配中其他头已有备用投影的比例，`reachable` 是存在某个守恒交换能改动的比例。`far` 给出同一次分配可改动的最大比例。训练校准用 `--source "$train" --split train --seed 82201 --count 192`，核对 `candidate-train`，输出到 `spare-train`。

### 同一问题、相同副本下的单调预测误差

对每道题，在给定的分配集合中，允许事后单独为这道题选择任意关于保留分数单调不减的 F1 预测函数。最小可能的最大绝对误差为所有分数不升而 F1 上升的两两比较中，最大 F1 增幅的一半。只用覆盖和副本数时，所有分配的输入相同。每题先在分配之间取最大误差，再对题取平均。统计精确匹配与零 F1 互相逆序的题时，要求两条输出均正常停止。

复述与真实问题交叉的实验使用每头 64 槽的四种和 256 槽的六种分配。模板实验只取严格保持复述副本数的六种分配，所有条件完成作答后才用真实问题测量注意力与平滑分数。另列两个或四个分数构成的偏序下有多少对可比。`fixed_pair` 单独对比原配和交叉分配，列出双方正常结束的题数、其中真实问题注意力至少相差 1 个百分点的题数，以及在这些题中两侧分别精确匹配而另一侧为零分的次数。

```bash
for which in budgets template; do
  .venv/bin/python -m "$module.isotonic" --input "$out/eval/$which-dev" \
    --output "$out/compare/isotonic-$which.json"
done
```

### 三项决定间的交互、供题分组和答案上限

`on_ab` 比较前两项由 a、b 决定时的两种分配，差值记为 δ_ab。`support_assignment` 与 `copies_assignment` 分别表示从 D 换到 Q 的位置集合、每位置副本规则如何改变 δ，对另一因素的两种取值各给一半权重。两项之差 `interaction_gap` 等于 δ_QD−δ_DQ。`on_support` 为仅在第一个决定固定为 Q 时，QDQ 减 QQD 的 F1 差，两组副本数可以不同。

MuSiQue 的开发集读出还按实际使用的训练供题单独连接共享子问题。作为对相关性的补充检查，`donor_reweighting` 将正式题和供题两组连通分量分别有放回重抽，按两个分量重数之积对原始配对加权。主区间仍条件于固定的供题选择。

每个线性对比的 `preserve_one` 和 `preserve_three` 在允许更换最后 1 或 3 个空白分隔片段时给出保守下界。另对 Qwen3 和 Mistral 把答案上限延到 128。先完成 32 词元的主实验，沿用训练集替代题、分词和批次。复核供体、选择指标以及全部回答截至第 32 个词元的解码文本与停止标志，再按原簇报告效应变化。下例使用 Qwen3，Mistral 批量改为 12。

```bash
.venv/bin/python -m "$module.factors" --model "$model" --source "$dev" \
  --split dev --batch 14 --prompt short --limit 128 --donors "$train" \
  --solver "$out/bin/transport.so" --output "$out/eval/extended-dev/$model"
.venv/bin/python -m "$module.inference" --study extended --benchmark musique \
  --input "$out/eval/extended-dev" --output "$out/compare/extended-dev-inference.json"
```

两个 LongBench 子集沿用正式的 32 词元上限。完成 `factors-` 对照后，作为敏感性分析，Qwen3、Qwen2.5、Mistral 再分别延长至 128。首个词元用原读出，后续用容量 512 的 CUDA 图。每个模型和子集首批八种条件另用原生路径逐词元核对，全部题复核前 32 个词元的解码文本、终止和选位统计。两种上限分别保存。

```bash
for sub in hotpotqa 2wikimqa; do
  .venv/bin/python -m "$module.longbench" --model "$model" \
    --source ../latent_working_memory/data/benchmarks/longbench_qa \
    --subset "$sub" --batch 2 --budget 256 --solver "$out/bin/transport.so" \
    --extended --output "$out/eval/extended-$sub/$model"
  .venv/bin/python -m "$module.inference" --study extended --benchmark longbench \
    --input "$out/eval/extended-$sub" --output "$out/compare/extended-$sub-inference.json"
done
```

### 只交换同层两个头各一个位置

选位、批量与原始 `alignment-dev64` 相同，固定每头 K=64。完整问题读出给出首词分布 p，压缩读出给出 q。反传 KL(p‖q) 到压缩读出每层的注意力输出。对同一对头各自独有的两个位置，重算换入、换出时精确归一化的局部注意力，用该层梯度预测最终 KL 的变化。每层最多交换一次，选择预测下降最多的 1、4、16 层。保留各题交换记录，顺序为层、两个 KV 头、原先各自持有的两个位置，编号均从零开始，文档位置含开头指令且不含填充。每次只更换两条 KV。

```bash
.venv/bin/python -m "$module.edits" --model "$model" --source "$dev" \
  --split dev --batch 14 --prompt short --limit 32 --output "$out/eval/edits-dev/$model"
.venv/bin/python -m "$module.inference" --study edits --benchmark musique \
  --input "$out/eval/edits-dev" --output "$out/compare/edits-dev-inference.json"
```

Llama 和 Mistral 批量 12。训练初筛与 `budgets-train` 的批量相同，选用 `--source "$train" --split train --seed 82201 --count 192`。校验原始读出、交换记录、逐层位置副本数及分布差方向。1 层、4 层另在相同的头对上比较同样次数的随机交换和预测增加最大的交换。`selected` 用原配、1 层、4 层、16 层各自实测的首词 KL 选最小者。`first` 强制首词取完整读出的预测，继续用未改动的压缩缓存生成。所有条件均需先有完整缓存，只用于干预分析。

### 交换后两个头都损失注意力

逐题只交换一次。先要求两个 KV 头各自在完整读出的原始概率、平滑分数和实际压缩查询对完整候选集的概率上都损失至少 1e-6。主条件 `heads` 还要求组内每个 query head 在有效后缀上的平均概率都损失至少 1e-7。`rows` 再要求每一行缩放后的原列分数比新列至少高 1e-4。比较 `heads` 减原配，以及 `heads` 减同层同头对的合格随机交换。三种约束分别取预测首词 KL 降得最多的合法交换。无严格下降时沿用原配。批量及训练初筛与两位置交换相同。

```bash
.venv/bin/python -m "$module.dominated" --model "$model" --source "$dev" \
  --split dev --batch 14 --prompt short --limit 32 --output "$out/eval/dominated-dev/$model"
.venv/bin/python -m "$module.inference" --study dominated --benchmark musique \
  --input "$out/eval/dominated-dev" --output "$out/compare/dominated-dev-inference.json"
```

### 同一对头逐项限制注意力损失

评估从选择器得到的原配和五种单次交换。每个头的特征包括完整读出的原始概率、平滑分数和固定该层实际输入时组内每个查询头的平均概率。H 在一个头对内最大化两头所有分量中的最小损失，阈值为 1e-6。B 要求每个分量的损失至多为 H 相应损失的一半，在全部合格交换中尽可能降低原配首个生成词元前两名的 logit 间距。打分使用一次反向，冻结两个候选词元的身份，未使用答案。比较时 H 和随机合格的 R 均跟随 B 的层与头对。没有合格交换的题三者都保留原配。另报全局最小预测间距变化、全局最大最小注意力损失。输出逐头记录交换的位置与每项损失。

MuSiQue 批量与两位置交换相同。LongBench 使用相同的三个长窗口模型，另跑 `2wikimqa`。需先完成对应原配，训练题按 `budgets-train`，正式题按 `alignment-dev64` 和 `longbench-${subset}256` 读取。主比较为 H 减 B 的 F1 与 B 减 H 的首词改变率，均逐任务在模型间校正。

```bash
.venv/bin/python -m "$module.margin" --model "$model" --source "$dev" \
  --split dev --batch 14 --prompt short --limit 32 --output "$out/eval/margin-dev/$model"
.venv/bin/python -m "$module.inference" --study margin --benchmark musique \
  --input "$out/eval/margin-dev" --output "$out/compare/margin-dev-inference.json"
subset=hotpotqa
.venv/bin/python -m "$module.longbench" --model "$model" --source ../latent_working_memory/data/benchmarks/longbench_qa \
  --subset "$subset" --batch 2 --budget 256 --margin --output "$out/eval/margin-$subset/$model"
.venv/bin/python -m "$module.inference" --study margin --benchmark longbench \
  --input "$out/eval/margin-$subset" --output "$out/compare/margin-$subset-inference.json"
```

### 固定第一个生成词元

F 表示全原文、N 为 K=64 原配、R 为同层轮换。第一字母提供首个预测词元的 ID，第二字母负责处理整个问题并从该 ID 继续生成。只改变一个词元，不在两种读者间传递问题状态。九格均从相同的预填开始。需事先完成 `alignment-dev64` 和 `edits-dev`。核对三条对角线和 FN 的文本、停止状态与实际槽数。保持相同批量，Qwen 为 14，Llama 和 Mistral 为 12。

```bash
.venv/bin/python -m "$module.first_token" --model "$model" --source "$dev" \
  --split dev --batch 14 --prompt short --limit 32 --output "$out/eval/first-token-dev/$model"
.venv/bin/python -m "$module.inference" --study first-token --benchmark musique \
  --input "$out/eval/first-token-dev" --output "$out/compare/first-token-dev-inference.json"
```

### 主答案概率与实际查询

```bash
.venv/bin/python -m "$module.likelihood" --model "$model" --source "$dev" \
  --split dev --batch 14 --prompt short --limit 32 --budget 64 \
  --profile "$profile" --output "$out/eval/likelihood-dev64/$model"
.venv/bin/python -m "$module.inference" --benchmark musique --study likelihood \
  --input "$out/eval/likelihood-dev64" --output "$out/compare/likelihood-dev64-inference.json"
```

先固定全前缀下选出的索引，以同一后缀求首词分布，然后在参考主答案的真实前文下累计自然对数概率，每题按词元数归一化。首尾空白和结束符不计入分数。逐层保留完整、原配和干预后相应的查询与后缀键，用完整文档重算注意力损失。对实际可见的原配缓存，统计仅移出、不扣除换入的概率占原文总概率的比例，分别报告全部查询、题干、固定指令和首次预测位置。统计时与 `alignment-dev64` 的注意力和逐题生成交叉核对。

## 从基座的层与头排序迁移给软压缩器

在 Qwen3 和 Mistral 的原始模型上，对每层 8 个 KV 头分别遍历 28 个无序对。交换一次该层两个头保留的位置，测量首词分布的 JS 散度。用最小二乘把每个对的响应分解成两个头的加性贡献与残差。两种基座都用训练题 128 道。基座、压缩器和问题模板都无需训练。

分层排序用同一批 128 道题独立校准。每层整体轮换一次，测首词散度均值 J。该层每头轮流换入另外七头的选位，测拼接和输出投影前的局部输出均方差 E，按有效问题位置和供体平均。以 J 乘以该头 E 占该层八头 E 之和的比例作为全局分数。两个信号都先按题等权平均。分层排序与基座注意力损失、局部均方差全局排序及相同逐层配额下的注意力损失排序做三项主比较，独立校正。

```bash
for base in Qwen3-4B-Instruct-2507 Mistral-7B-Instruct-v0.2; do
  batch=14
  if [[ $base == Mistral* ]]; then batch=12; fi
  .venv/bin/python -m "$module.incidence" --model "$base" --source "$train" --split train \
    --seed 91301 --count 128 --batch "$batch" --prompt short --limit 1 \
    --output "$out/eval/pair-fit/$base"
  .venv/bin/python -m "$module.incidence" --factor --model "$base" --source "$train" --split train \
    --seed 91301 --count 128 --batch "$batch" --prompt short --limit 1 \
    --output "$out/eval/factor-fit/$base"
done
for sub in musique_dev hotpotqa 2wikimqa; do
  bench=longbench
  if [[ $sub == musique_dev ]]; then bench=musique; fi
  for scope in routed full; do
    run=pair-$scope-$sub
    .venv/bin/python -m "$module.soft_heads" --reference "$out/eval/soft-$sub" \
      --pairs "$scope" --calibration "$out/eval/pair-fit/Qwen3-4B-Instruct-2507" --output "$out/eval/$run"
    .venv/bin/python -m "$module.inference" --study soft-pairs --benchmark "$bench" \
      --input "$out/eval/$run" --output "$out/compare/$run-inference.json"
  done
done
```

`routed` 保留原路由，需要对应的 `heads` 评估结果。`full` 预填全文，统计时读取 `static` 和 `unrouted`。上节的 `bridge` 命令中改用 `--study pairs --calibration "$out/eval/pair-fit/$base" --output "$out/eval/bridge-pairs/$base"`，去除 `--transfer`，即可对其他两个压缩器做相同的完整 dev 评估。生成结束后用 `inference --study bridge-pairs --benchmark musique` 汇总同名目录。主比较使用前半原文头减相同层配额的低分组、按原文注意力损失选择的前半组以及按头局部均方误差选择的前半组，在每个读者和数据集内做 Holm 校正。

## 固定每层原文头数后的逐头对照

每层沿用 `heads` 全局前 144 头的原文数量。逐层均匀抽取 24 份独立名单，每份用于三个完整数据集。另测读者局部 RMS、16 题单头替换和三种基座分数。各自与全局前 144 头比较，逐数据集对六项做 Holm 校正。随机平均另报同时重抽题簇和名单的区间。需要先完成读者单头替换、基座成对交换校准及对应的 `heads`。

同配额评估在同一批的不同选头名单间复用 CUDA 图。原文和软槽分别按最大有效词元数每 128 个位置一档选择对应图。读题和第一个词元沿用逐层分组读出，之后按当前名单更新头索引和两组 KV，按各自位置及有效掩码生成。首批 30 个条件分别核对常规路径与图重放的所有生成词元和终止标志，每题还核对 `global` 与 `heads` 的完整记录。原文与软槽的图缓冲区计入进程峰值。逐题 `prefix_mib` 和 `padded_mib` 分别表示有效前缀和原分组打包后的前缀，不含图缓冲区。

```bash
for sub in musique_dev hotpotqa 2wikimqa; do
  bench=longbench
  if [[ $sub == musique_dev ]]; then bench=musique; fi
  .venv/bin/python -m "$module.soft_heads" --reference "$out/eval/soft-$sub" \
    --matched --calibration "$out/eval/pair-fit/Qwen3-4B-Instruct-2507" --output "$out/eval/matched-$sub"
  .venv/bin/python -m "$module.inference" --study matched --benchmark "$bench" \
    --input "$out/eval/matched-$sub" --output "$out/compare/matched-$sub-inference.json"
done
```

## 估计由原文切换到软槽的门梯度

冻结读者，在每个 KV 头的注意力输出和投影之间给软槽替换方向加一个标量门。零门沿用原文，核对首词分布。沿用 256 道训练题，逐题对门求导。监督对照取含 EOS 的答案平均交叉熵，伪标签对照取预测首词的负对数概率，均用绝对梯度。令 p 为首词分布，r 为独立随机正负号。用 `u = sqrt(p) * r` 和 `u - p * sum(u)` 对 logits 做向量雅可比积，梯度平方的期望给出门的 Fisher 信息对角。按一个或四个投影的均值排序，另看首个投影的绝对值。取全局前 144 头，用原路由重做生成。计时中的梯度部分不含前缀预填。所有门仅用于统计。

```bash
.venv/bin/python -m "$module.gates" --reference "$out/eval/soft-train" --output "$out/eval/gates-train"
# 正式读出使用下文训练暴露复核产生的分组。
for sub in musique_dev hotpotqa 2wikimqa; do
  bench=longbench
  if [[ $sub == musique_dev ]]; then bench=musique; fi
  .venv/bin/python -m "$module.gates" --reference "$out/eval/soft-$sub" \
    --calibration "$out/eval/gates-train" --exposure "$out/compare/reader-exposure.json" \
    --output "$out/eval/gates-$sub"
  .venv/bin/python -m "$module.inference" --study gates --benchmark "$bench" \
    --input "$out/eval/gates-$sub" --output "$out/compare/gates-$sub-inference.json"
done
```

按末阶段监督 QA 是否已抽到该校准题分组。两侧以较小一组的题数为准，seed 528913，各用相同数量的题估计逐头替换 JS 和四投影 Fisher，按全局排名选择 144 头。推断中对两种打分的未见减已见两项单独做 Holm 校正。

## 一份文档缓存回答多个问题

QASPER v0.3 test 每篇论文仅预填一次原文和一次软槽。用已固定的 MuSiQue 训练题排序选择原文层或头，不读取保存过的路由。每个头最前面的完整页由当前论文的各道问题共享，最后一页不足 256 个位置的部分复制到各自的私有页，追加题干和最多 128 个回答词元。首篇多问题文档核对独立存储和共享页读出的全部生成。先运行 `soft-musique_dev`、`heads-musique_dev` 和 Qwen3 的 `pair-fit`。

```bash
qa_source=../latent_working_memory/artifacts/v3-3-1/mean-pool_cr8-r64-bs64-s1600_stage-b_continuous-gain_s-chain_20261228/eval/global_step_1600/qasper_test
.venv/bin/python -m "$module.papers" --source "$qa_source" --input "$out/eval" --output "$out/eval/papers"
.venv/bin/python -m "$module.inference" --study papers --benchmark qasper \
  --input "$out/eval/papers" --output "$out/compare/papers-inference.json"
.venv/bin/python -m "$module.papers" --cascade --source "$qa_source" --input "$out/eval" --output "$out/eval/cascade"
.venv/bin/python -m "$module.inference" --study cascade --benchmark qasper \
  --input "$out/eval/cascade" --output "$out/compare/cascade-inference.json"
.venv/bin/python -m "$module.papers" --hard --source "$qa_source" --input "$out/eval" --output "$out/eval/paper-hard"
.venv/bin/python -m "$module.inference" --study paper-hard --benchmark qasper \
  --input "$out/eval/paper-hard" --output "$out/compare/paper-hard-inference.json"
```

用官方 QASPER 多标注 F1，按问题等权、整篇论文重抽。可答、不可答和标注分歧各自报告。弃答率是标准化后整条回答等于 `Unanswerable` 的比例。有效前缀、含问题与生成预留的实存页，以及每题独立存页所需空间按文档统计。

`paper-hard` 在问题到来前用分段复述选择原文词元，保留所有系统提示及块标记，沿用原文的位置编码。按全文与软槽各占一半头的总量分配原文，比较两种预算。第一种逐头匹配混合表示的长短，并增加等距选择对照。第二种均分给全部头，不能整除时原先拿全文的头各多一个。每种复述分配另将同层等长头的位置列表轮换一格，接收头在原文缓存中读取自己的键和值。比较混合表示与两种复述分配，以及两种分配与各自的轮换。每组两项分别校正。统计时核对全原文和混合分配的生成与 `papers` 逐题相同。

分段读出沿用 [Hydragen](https://arxiv.org/abs/2402.05099) 的前缀和后缀注意力分解。压缩分配和全原文各保存一份完整、无填充的文档 KV，私有后缀按同一篇论文内最长问题加 128 个生成词元预留。所有问题的查询在每个 KV 头上合并，按变长文档做一次 FlashAttention 2，再对私有后缀做一次因果注意力，按两段的对数归一化常数合并。首个多问题和单问题文档逐层核对相同输入下与整页读出的一致程度。汇总时使用完整 `papers` 做配对。

共享读出的稳定性按论文等权统计。每篇取全部标注都可答的题，保留至少两道的论文。以 token F1 等于 1 或至少 0.5 为成功条件，比较 144 个原文头和全部原文头。原有成功的保留率只在全部原文至少成功一次的论文中计算。每种实现的结果都在相应推断文件的 `reuse_success` 中。

### 同篇论文中另一道问题的选位

公开 Qwen3-4B-Instruct-2507 和 Qwen2.5-7B-Instruct 使用同一篇论文的全部问题，每篇预填一次。以下命令分别用两个模型执行，完成后做一次联合统计。

```bash
.venv/bin/python -m "$module.paper_questions" --model "$model" \
  --source "$data/benchmarks/qasper" --solver "$out/bin/transport.so" \
  --output "$out/eval/same-paper/$model"
.venv/bin/python -m "$module.inference" --study same-paper --benchmark qasper \
  --input "$out/eval/same-paper" --output "$out/compare/same-paper-inference.json"
```

完整的 416 篇论文和 1,451 个问题都保留全原文和真实问题每头 256 槽的结果。384 篇多问题文档中一对一配对不同题面，使问题后缀长度的绝对差之和最小，同分按原始编号的字典序。当前问题记为 Q，同篇另一道问题记为 D。DD、DQ、QD、QQ 的第一位决定每层的位置与份数，第二位决定在约束下按哪套评分分配头的读取位置。每道题的最终作答都用当前问题，读出上限 128。主比较为 DQ 减 DD 以及两个次序的头分配平均贡献，按文档分簇，各自对两个模型做 Holm 校正。

### 首问重选后，固定文档回答下一题

沿用 `same-paper` 的两模型、全部 1,451 题与 384 篇多题论文的置换。每篇文档预填一次。无问题复述后，每头存下 512 个正文投影并移除完整原文 KV。每道首问独立选取 256 项作答，第二道问题只接收已选文档及其原始长度，不继承上一个问题或答案。所有决策使用首问自身评分。同篇其他行只参与批量计算。保留全部指令，生成上限 128。先运行两个模型的生成，再合并推断，求解器与 `coverage` 相同。

```bash
.venv/bin/python -m "$module.future" --model "$model" \
  --source "$data/benchmarks/qasper" --solver "$out/bin/coverage.so" \
  --output "$out/eval/future/$model"
.venv/bin/python -m "$module.inference" --study future --benchmark qasper \
  --input "$out/eval/future" --output "$out/compare/future-inference.json"
```

`static` 保留文档复述原配，`free` 逐头按首问自由重选，`half` 固定每头复述前 128 再逐头补足，`anchor` 保护原配每个位置的一位原拥有者。`drop0` 和 `drop10` 约束每层旧位置的最大丢失比例。每行的 `next_id` 指用本行所选文档回答的下一题，`later` 已经按被回答的问题还原，取得此前提供文档的首问需在同篇反查 `next_id`。`all` 为全体首问，`first`、`later` 分别为 1,419 道配对题各当首问和后问的结果。推断按论文整簇重抽。

两模型各计算两档约束对自由重选的首问和后问差，以及后问保全对轻量保护的差。共十项联合 Holm，统计字段为 `all_holm`。四个首问差另按单侧 95% 做 Bonferroni 校正，字段为 `family_lower`。后问须高于自由且校正后显著，对应首问联合下界须高于 −1 F1 点，才记为兼顾两问。报告一致可答、不可答与有分歧的标注，弃答率和对触顶答案任意续写时的最不利估计。

另计算有概率 p 追加一次配对请求时的期望总分，即首问分数加上 p 倍后问分数。假设追加概率与问题和论文无关。两档约束分别对比静态、自由、固定一半与轻量，p = 1 的十六项双侧检验独立成组做 Holm。`utility` 中的 `interval` 为在所有四项上均值占优的概率范围边界，等分的交点不算胜出。其余概率只作描述，未扣除延迟。

`relative` 固定被回答的问题。`adapt` 比较自己选缓存与静态复述，`transfer` 比较另一题选缓存与静态复述，`specific` 是前两项之差。对 `free` 做独立六项 Holm，检验跨题使用有无损害须看 `transfer` 的符号和区间。`simultaneous_width` 是十六条两次回答总分差曲线共用的 95% 近似同时区间半宽。两模型按同样的论文索引取 10,000 次有放回重复抽样，每次取全部曲线两端与原均值的最大绝对偏差，再取第 95 百分位。首问、后问和两者之差均不跨文档匹配。

### 首问保留下来的位置和原投影

`projection` 沿用 `future` 的候选、首问、后问、预算与题序。在同篇各行重新计算保全解 Z。Z 为每层旧位置各保留至少一份，可以换头。令 m 为 Z 与静态复述原配逐层逐头实际相同的投影数。

- `matched` 逐头固定 m，在原配中按首问选 m 项，余下按首问在 256 项备选中补足。`earlier` 把前一步的 m 项改用复述挑选。两者都允许旧位置消失。
- `home` 固定 Z 的每层每位置副本数，优先让原有投影仍留在原来的头上。候选权重为原投影指示量加上首问分数的 1/16。单层至多 8 个 KV 头，合计次级分数不到 1。首问次级评分受 float32 合成和整数化精度限制。
- `quarter` 与 `equal` 将复述和问题分数分别按头归一化，用首问加 0.25 或 1 倍复述评分直接选出 256 项。保留复述评分的方案按每项额外 4 字节核算。原配与 Z 的正常选择只需标记，不含评估阶段为比较而暂存的复述评分。

```bash
.venv/bin/python -m "$module.projection" --model "$model" \
  --source "$data/benchmarks/qasper" --solver "$out/bin/coverage.so" \
  --transport "$out/bin/transport.so" --output "$out/eval/projection/$model"
.venv/bin/python -m "$module.inference" --study projection --benchmark qasper \
  --input "$out/eval/projection" --output "$out/compare/projection-inference.json"
```

主对照为 `matched` 和 `home` 各自相对 Z 的首问与后问差，二模型共八项联合 Holm。重复的静态复述和保全输出应与 `future` 逐题一致。

### 两道问题同时到达时的联合选位

保留上一步的 420 对互供问题，两个模型各 840 题。每次用同一篇论文的原批量预填、读题和作答，两道题的选位只使用这两道题的评分。先跑完两个模型的联合选位，再一次性做配对推断。

```bash
.venv/bin/python -m "$module.joint" --model "$model" \
  --source "$data/benchmarks/qasper" --solver "$out/bin/transport.so" \
  --reference "$out/eval/same-paper/$model" --output "$out/eval/joint/$model"
.venv/bin/python -m "$module.inference" --study joint --benchmark qasper \
  --input "$out/eval/joint" --output "$out/compare/joint-inference.json"
```

两题各自对宽 5 的池化分数做总和归一化。在每层每头的 256 个正文位置上，`sum`、`max` 分别按两题份额之和、逐个条目的较大值选位。`ranks` 按较好名次、份额总和、原始位置排序。`fair` 用加权和二分 16 步，使两题相对各自最优的较大亏空尽量低，记录候选上界与加权和下界。`native` 每题单独选 256 个位置，`split` 每题单独选 128 个位置。`individual` 保持 `sum` 的逐层逐位置副本数，允许每道题各自求解头分配。后两份完整掩码的并集可能需要额外存储。所有比较都不含指令、问题和工作缓冲区的开销。此处测量质量和并集条目数，物理页字节见分页读出。

### 逐层逐头按投影并集计费

沿用联合选位的两模型、420 个题对与参考读出。两题均已知且可读完整文档 KV。每题每层每头读取 256 个正文投影。共享一个投影意味着文档、层、头和位置完全相同。额外预算为每头 16 或 64 份，均在不计指令的正文部分核算。

```bash
c++ -std=c++17 -O3 -shared -fPIC src/latent_working_memory/kv_trace/shared_storage.cpp -o "$out/bin/shared_storage.so"
.venv/bin/python -m "$module.joint" --study storage --model "$model" \
  --source "$data/benchmarks/qasper" --solver "$out/bin/shared_storage.so" \
  --reference "$out/eval/joint/$model" --output "$out/eval/storage/$model"
.venv/bin/python -m "$module.inference" --study storage --benchmark qasper \
  --input "$out/eval/storage" --output "$out/compare/storage-inference.json"
```

`pool` 按两题分数之和多选备选，再按各题独立取 256。`core` 按和选出公共核心，各自补齐。`uniform` 对每个头精确求解受并集限制的两份阅读清单，`global` 在所有层和头之间按增量收益分配同一总额。后缀给出额外预算。以 `global64` 分别减去 `sum`、`pool64` 与 `uniform64` 作为三项主比较。程序核对联合选位的 `native` 和 `sum` 两个端点。并集统计按不同投影个数计，不包含内核、寻址、预填及重读的开销。

### 两份阅读清单的实存与解码

沿用同一题对参考。两个模型都跑完后做配对统计。

```bash
.venv/bin/python -m "$module.indexed" --model "$model" \
  --source "$data/benchmarks/qasper" --solver "$out/bin/shared_storage.so" \
  --reference "$out/eval/storage/$model" --output "$out/eval/indexed/$model"
.venv/bin/python -m "$module.inference" --study indexed --benchmark qasper \
  --input "$out/eval/indexed" --output "$out/compare/indexed-inference.json"
```

从 263 篇有互供问题的论文抽取 64 篇，每篇一对。按完整问答批次核对首个词元，再固定每次两条请求。连续格式按两题各自的投影实存，索引格式合并同头同层相同位置，包含固定提示。问题缓存与后续 16 步空间各自独立。实存包含索引和预留空间。每个条件分别录制 CUDA 图，预热后保留五次定长读出的中位数。计时从两个问题都已读入且缓存就绪开始。生成到停止词元后继续执行相同步数，只用来比较两种布局的词元和耗时。问答质量以 `storage` 的正式读出为准。

## 复核读者的训练暴露

使用 #23 的 stage B 训练目录下 `checkpoints/global_step_1600/state.pt` 作为 `$state`。仅在 CPU 读取配置与首轮采样游标。完整读出 `soft-train`、`soft-musique_dev`、`soft-hotpotqa` 和 `soft-2wikimqa` 后执行。

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m "$module.exposure" \
  --root ../latent_working_memory --checkpoint "$state" --input "$out/eval" \
  --output "$out/compare/reader-exposure.json"
# heads-train、heads-musique_dev 与 gates-train 就绪后，复算校准排名和支撑段分组效果。
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m "$module.exposure_effects" \
  --input "$out" --output "$out/compare/reader-exposure-effects.json"
```

按训练的原始长度比例和实际顺序取题，过长或过短的候选沿用原有替换规则。统计校准题和展示次数，查找评估题与训练题词二元组集合的 Dice 相似度至少为 0.8 的题。对 MuSiQue 标注支撑段按全文匹配，分别记录它作为证据或干扰段进入训练输入的情况。文字匹配先做 NFKC、大小写折叠与空白合并。仅覆盖本阶段的问答目标。

## 统计与看板

对两个主比较另算延长回答的敏感性界。已经结束的回答保持原样。允许完全改写未结束的回答时，其 F1 在 0 到 1 之间。再假设只追加文字，既有文本除末尾 1 个或 3 个空白分隔片段以外的归一化词均保留。若保留 p 个词、参考有 n 个词、多重集重合 m 个，则追加正确词的 F1 上界为 `2n / (p + 2n − m)`。参考为空时依基准评分规则处理。取所有参考的最大值。界的假设不适用于重新采样、重写提示或事后抽取短答案。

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

### 参考答案是否出现在生成文本中

`mentions` 读取 MuSiQue 和 LongBench 的完整逐题记录，按各自评价使用的相同英文归一化规则检查回答是否包含一个非空参考的整段词序列。逐题统计单侧命中、双侧均结束和最不利延长的差，另列跨模型方向一致的题数。任意多余文字和自相矛盾仍可计为命中，只适合检查回答长度和措辞的影响。

```bash
.venv/bin/python -m "$module.mentions" --input "$out/eval" --output "$out/compare/mentions.json"
```

### RULER v1 QA 的同题复核

固定 [NVIDIA/RULER 生成器](https://github.com/NVIDIA/RULER/tree/c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a) 和 Llama 3 分词器的 4,096 总预算。用项目聊天模板分别生成两个 test，覆盖 SQuAD 可回答题和 HotpotQA 种子题。四个读者使用同样的文档和问题，加入各自的对话模板。保留文档前的指令，最后一次完整答题指令和题干为观察后缀。问题从原长度开始，最多生成 32 个词元。计分使用官方不区分大小写的子串命中率。额外报告归一化 F1 和 EM。

每个头保留 64 个正文位置。A 为原注意力，P 为五点平滑。PPA 在 PPP 逐层逐位置副本数下用 A 分配，AAP 反向。保持 PPP 副本另做一位循环轮换。主比较为 PPA 分别减 PPP、AAA。对两个任务合并做 Holm 校正，Llama 3 的四项与其他模型的十二项分组，另给全部十六项联合校正。SQuAD 以原文章为簇，HotpotQA 共享支持文章标题则合并为一簇。用相同回答对前 500 个种子以及与 MuSiQue 和 LongBench HotpotQA 题干无精确重合的部分另计估计量。

```bash
for task in qa_1 qa_2; do
  count=5928
  if [[ $task == qa_2 ]]; then count=7405; fi
  bash benchmarks/scripts/generate_ruler.sh --model-path "$HOME/models/Meta-Llama-3-8B-Instruct" \
    --output-dir "data/benchmarks/ruler-v1-allqa/Meta-Llama-3-8B-Instruct-$task" \
    --tasks "$task" --lengths 4096 --num-samples "$count" --seed 42
  dest=data/benchmarks/ruler-v1-allqa/Meta-Llama-3-8B-Instruct/4096
  mkdir -p "$dest"
  test ! -e "$dest/$task" && mv "data/benchmarks/ruler-v1-allqa/Meta-Llama-3-8B-Instruct-$task/4096/$task" "$dest"
done

# 分别在四个读者对应的卡上执行
for task in qa_1 qa_2; do
  .venv/bin/python -m "$module.ruler" --model "$model" --data data --prior-benchmarks "$data/benchmarks" \
    --task "$task" --solver "$out/bin/transport-support.so" --output "$out/eval/ruler-$task/$model"
done
.venv/bin/python -m "$module.ruler_stats" --input "$out/eval" --output "$out/compare"
```

### 支撑段完整覆盖

对 `budgets-dev` 的 K=256 读出，按每个模型和确定副本数的选择器分组。完整覆盖指所有标注支撑段的每个位置至少在一个头的一层内出现一次。先在各选择器自身的分组内固定位置与每层副本数，用真实问题评分分配的结果减复述评分分配的结果。另列原始注意力、精确匹配、两侧正常结束和生成上限的最不利结果。分组来自看到部分主结果后的诊断。

```bash
.venv/bin/python -m "$module.covered" --input "$out/eval/budgets-dev" --output "$out/compare/covered.json"
```

### 外篇问题和空模板

```bash
.venv/bin/python -m "$module.external" --model "$model" --source "$data/benchmarks/qasper" \
  --solver "$out/bin/transport-support.so" --reference "$out/eval/future/$model" \
  --seed 572203 --output "$out/eval/external/$model"
.venv/bin/python -m "$module.inference" --study external --benchmark qasper \
  --input "$out/eval/external" --output "$out/compare/external-inference.json"
```

每模型 384 篇多题论文。目标为 1,419 道既当首问又当后问的题。固定每层每头预存 512、读出 256。正文预填释放后，每份读出都从实际存下的候选中选择。另用原生解码读取 512 项，单独计费。所有方法都重新读入目标问题，回答最多 128 个词元。

| 代号 | 选位依据 |
|---|---|
| R | 复述首选的静态投影 |
| T | 只有 `Question:` 与聊天后缀的空模板 |
| U | 外篇问题，与同文首问匹配长度 |
| D | 同文首问，题对沿用 `future` 的置换 |
| Q | 目标题本身 |

在外篇问题对照中，按首问题号排序，seed 572203 随机置换候选列，以 SciPy `linear_sum_assignment` 最小化首问和外篇问题的后缀长度差之和。禁止同文和相同题面，每题恰好当一次外篇问题。匹配时不访问这次请求下一问的文本。这个对照使用其他测试论文的问题，不能当作线上策略。外篇问题与空模板既有长度差也有内容差。

两字母组合的首字母指定每个位置的份数，末字母指定在这些份数下怎样分到头。只有已预存投影可用。`RR`、`DD`、`QQ` 逐题核对原静态、后问自由和本题自由。比较 `TT−RR`、`UU−TT`、`DD−UU` 和两组交叉实验的分配贡献。分配贡献是保持两端份数时更换分配依据的平均效应，两模型共十项联合 Holm。另按同题配对报告自然结束、弃答、可答性分组与等长样本。

### 改变首个回答词元的选择

五个原配读出的 `blocked` 只禁止首个回答词元为 `Un`，后续贪心规则相同。`margin` 为首步这个词的原始 logit 减去其他所有词元的最大 logit。每个非负惩罚对应两条实际输出之一，平局取编号小者。表中无穷惩罚对应完全禁止首词为 1806。检查官方弃答与这个首词不一致的情形，合法的 Un 开头答案也可能受影响。

对 1,182 道一致可答的题，比较禁止后的后问自由减静态、禁止后的本题自由减后问自由，以及前一差值在禁止前减禁止后的变化，二模型六项联合 Holm。固定惩罚曲线作敏感性分析，用相同预算、相同缓存和相同目标题。另将两份缓存的原始分数差按两边都答、开始作答、转为弃答、两边都弃答拆成四项。各项以全部样本为分母，可加回原均值差。分组以实际回答为准，事后分组仅描述差异。

### 两问是否有共同的证据段

```bash
.venv/bin/python -m "$module.evidence" --input "$out/eval/future" \
  --source "$data/benchmarks/qasper" --output "$out/compare/evidence-inference.json"
```

只在生成完毕后读取证据标注。沿用官方正文的唯一段落映射，取每道题所有标注可定位证据段的并集。首问和后问均须一致可答且各自至少有一个可定位证据段。两端有交集的 212 对归入重叠组，其余 727 对归入未见共同段组。严格子集要求每条标注的证据非空且所有证据唯一可定位。

按实际被回答的后问对齐。分组均值对每题等权。主比较取有两组的 75 篇论文，每篇先做组间差再等权汇总。自由重选减静态取重叠组减未见共同段组。保全减自由的顺序相反。两模型四项双侧检验联合做 Holm 校正，严格子集只看敏感性。缓存选择与生成均不使用人工证据标注。
