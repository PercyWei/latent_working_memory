# 20261202_v3.3.1 运行指南

创建时间：20261202 20:18:00 Asia/Shanghai

最后修订时间：20261225 16:16:01 Asia/Shanghai

计算协议与各阶段模块分工见[包说明](../README.md)，各阶段数据构造逻辑见[数据构造说明](../preparation/README.md)，正式配置模板位于 [`configs/v3_3_1/`](../../../../configs/v3_3_1/)。所有命令从项目根目录执行，环境配置见[主环境与开发](../../../../README.md#主环境与开发)；GPU 任务须显式设置 `CUDA_VISIBLE_DEVICES`（默认限制为物理卡 `0,1`，改用其他卡组时须同步设置 `LWM_ALLOWED_PHYSICAL_GPUS`）。

`train.sh` 依据配置顶层的 `stage` 启动，默认读取 `configs/v3_3_1/stage0.json`。运行前设置 `model_name_or_path` 与 `training.data` 中的样本路径。`--run-id` 和 `--init-checkpoint` 分别覆盖 `training.run.run_id` 与 `training.run.init_checkpoint`。Stage 0 从基座开始训练。

SwanLab 默认按 `<arch>_<stage>` 分组。Stage 0 使用 `shared_stage-0`，Stage B-Explicit 使用 `explicit-loop_stage-b`，Stage A、B、C 分别使用 `inplace-loop_stage-a`、`inplace-loop_stage-b`、`inplace-loop_stage-c`。可用 `training.swanlab.group` 或优先级更高的 `--swanlab-group` 指定分组。标签按默认值、`training.swanlab.tags`、可重复的 `--swanlab-tag <key>:<value>` 依次合并，同键取最后一个值。续训读取已有运行计划，保留云端的名称、分组、任务类型、标签和配置。

---

## 1. 脚本总览

| 脚本 | 对应模块 | 职责 |
| :--- | :--- | :--- |
| `prepare_corpus.sh` | `preparation.corpus` | 以 `prepare-sources` 抽样 FineWeb 与 Wikipedia 源数据，以 `prepare-instruct` 生成并切分通用指令数据（`instruct`），以 `split-lm` 和 `split-qa` 切分长文与问答数据 |
| `prepare_stage0.sh` | `preparation.stage0` | 从原始 Parquet 分片按来源与长度配额构造 Stage 0 语料及独立测试集 |
| `prepare_qa_pool.sh` | `preparation.qa_pool` | 组装多跳 QA 段落级证据与同源高相关/随机干扰段（可选训练集无上下文裸答过滤），支持构造 MuSiQue 扩长评测集 |
| `prepare_singlehop.sh` | `preparation.singlehop` | 过滤 SQuAD 与 NQ 训练题，构造连续收益版共用的单跳训练与内部验证池 |
| `prepare_loo.sh` | `preparation.loo` | 冻结教师短上下文 `Pure-LOO` 离线归因（多卡自动 `torchrun` 分片并合并） |
| `prepare_expand_gain.sh` | `preparation.expand_gain` | 使用 Stage A checkpoint 做教师强制打分，写出展开增益旁表 |
| `prepare_ecot.sh` | `preparation.ecot` | 生成并校验显式动作轨迹，供 Stage B-Explicit 的 E-CoT 分支使用 |
| `train.sh` | `training.run` | 启动或恢复 Stage 0 → A → B / B-Explicit → C 多卡分布式训练 |
| `eval_lm.sh` | `evaluation.lm` | 对 Stage 0 checkpoint 独立评估 LM 指标并保存 AE 重构样例 |
| `eval_qa.sh` | `evaluation.qa` | 独立评估 Stage 0、A、B、C 的 QA，按阶段生成零展开、真值展开和自主展开结果 |
| `eval_equal_ecr.sh` | `evaluation.equal_ecr` | 对齐第三版 B/C 的平均 ECR，重放提前停机的 B 轨迹并匹配已有 Judge 判定 |
| `eval_answer_ablation.sh` | `evaluation.answer_ablation` | 固定已收齐证据的轨迹，补评去掉 latent 或撤回额外原文块后的作答 |
| `eval_dat.sh` | `evaluation.dat` | 联合评估 Baseline、DAT-Random、DAT-Mixed 的 Stage A，按条件做同题配对 |
| `eval_block_prefill.sh` | `evaluation.block_prefill` | 在第三版 Stage B 真值展开上配对比较 P0–P6 的预填方式及输入内容 |
| `eval_halting_length.sh` | `evaluation.halting_length` | 在五档正文长度下对照 Stage B 与 Stage C Dense Hard 的首轮停机表现 |
| `eval_qa_judge.sh` | `evaluation.judge` | 对已保存的 QA 结果补评或恢复 Judge 评分 |
| `dashboard.sh` | `evaluation.dashboard` | 合并比较 LM、AE 和各模式 QA 的汇总及逐题结果 |

---

## 2. 数据目录布局

基座模型默认下载到 `~/models/Qwen3-4B-Instruct-2507`。原始下载保存在 `data/raw/`，公共评估集由 [公共 Benchmark 数据准备](../../../../benchmarks/README.md) 统一下载至 `data/raw/` 并在 `data/benchmarks/` 下建立相对软链接。通用清洗结果写入 `data/processed/`，v3.3.1 专用数据写入 `data/v3-3-1/`。

`data/raw/musique/musique_ans_v1.0_dev.jsonl` 的 2,417 题用于正式评估与构造 `MuSiQue-dev-ext`，严禁入训。单跳数据准备仅读取它来排除重叠题与支撑段。

```text
data/
├── raw/                                      # 原始下载（上游只读文件与素材）
│   ├── fineweb/sample/10BT/                  # FineWeb Parquet 分片
│   ├── wikipedia-en-20231101/20231101.en/    # Wikipedia Parquet 分片
│   ├── musique/
│   │   ├── musique_ans_v1.0_train.jsonl      # MuSiQue-Ans train
│   │   └── musique_ans_v1.0_dev.jsonl        # MuSiQue-Ans dev（正式评估与 dev-ext 唯一源文件）
│   ├── hotpotqa/hotpot_train_v1.json         # HotpotQA train
│   ├── squad/train-v1.1.json                 # SQuAD 1.1 train
│   ├── natural-questions/simplified-nq-train.jsonl.gz
│   ├── 2wikimultihopqa/train.parquet         # 2WikiMultihopQA train
│   ├── pwc/PwC_train.jsonl                   # PwC 短阅读问答
│   ├── longmemeval/
│   │   ├── longmemeval_s_cleaned.json        # LongMemEval-S
│   │   └── longmemeval_oracle.json           # LongMemEval-Oracle
│   ├── locomo/locomo10.json                  # LoCoMo 原始 JSON
│   └── qasper/qasper-test-v0.3.json          # QASPER test
├── benchmarks/                               # 公共 benchmark 评估入口
│   ├── musique/musique_ans_v1.0_dev.jsonl -> ../../raw/musique/musique_ans_v1.0_dev.jsonl
│   ├── longmemeval/
│   │   ├── longmemeval_s_cleaned.json -> ../../raw/longmemeval/longmemeval_s_cleaned.json
│   │   └── longmemeval_oracle.json -> ../../raw/longmemeval/longmemeval_oracle.json
│   ├── locomo/locomo10.json -> ../../raw/locomo/locomo10.json
│   └── qasper/qasper-test-v0.3.json -> ../../raw/qasper/qasper-test-v0.3.json
├── processed/                               # 通用清洗结果
│   ├── hotpotqa/train.jsonl
│   └── 2wikimultihopqa/train.jsonl
└── v3-3-1/                                   # v3.3.1 专用数据
    ├── sources/
    │   ├── fineweb.jsonl                     # 可选 JSONL 源，默认至多 30,000 篇长文
    │   └── wikipedia.jsonl                   # QA 扩长素材，默认至多 15,000 篇文章
    ├── lm/
    │   ├── train.jsonl                       # Stage 0 通用长文训练集
    │   ├── dev.jsonl                         # Stage 0 通用长文验证集
    │   ├── test.jsonl                        # Stage 0 独立 LM 测试集
    │   ├── preparation-train.json
    │   └── preparation-test.json
    ├── instruct/
    │   ├── train.jsonl
    │   └── dev.jsonl
    ├── multihop-gold-qa/
    │   ├── train.jsonl
    │   ├── dev.jsonl
    │   └── preparation.json
    ├── singlehop-gold-qa/                    # 连续收益版 B/C
    │   ├── train.jsonl
    │   ├── dev.jsonl
    │   └── preparation.json
    ├── musique-dev-ext/
    │   ├── dev.jsonl                         # 正式评测用 MuSiQue-dev-ext（16K–32K）
    │   └── preparation.json
    └── <variant>/
        ├── expand-gain-multilength/{train,dev}.jsonl  # Stage B / C 覆盖停机的五档增益旁表
        ├── expand-gain/{train,dev}.jsonl      # 单预算增益旁表
        └── ecot/{train,dev}.jsonl             # 可选，带已校验 E-CoT 轨迹的 QA
```

---

## 3. 完整数据准备流程

下表汇总各阶段所需的数据产物与对应步骤，可按当前要运行的阶段按需准备：

| 阶段与任务 | 所需数据产物 | 对应步骤 |
| :--- | :--- | :--- |
| Stage 0（训练与在线验证） | `data/v3-3-1/lm/{train,dev}.jsonl` | `3.1（基座 + Stage 0 语料）→ 3.3（Stage 0）` |
| Stage 0（独立 LM 评估） | `data/v3-3-1/lm/test.jsonl` | `3.4（独立 LM 测试集）` |
| Stage 0、A、B、C 独立 QA 评估 | `data/benchmarks/{musique,locomo,qasper}/`、`data/v3-3-1/musique-dev-ext/dev.jsonl` | 3.4 公共评估集与 MuSiQue 扩长版 |
| Stage A（训练与在线验证） | 复用 `lm/{train,dev}.jsonl`，新增 `instruct/{train,dev}.jsonl` 与 `multihop-gold-qa/{train,dev}.jsonl` | `3.1（Stage A–C 语料）→ 3.2（源数据 + 通用指令 + QA 清洗）→ 3.3（Stage A–C）` |
| Stage B / C 证据覆盖 | Stage A 数据和五档增益旁表 | 4.3 覆盖停机 |
| Stage B / C 在线二值收益 | Stage A 数据 | 4.3、4.4 二值收益 |
| Stage B / C 在线连续收益 | Stage A 数据和 `singlehop-gold-qa/{train,dev}.jsonl` | 3.3 单跳 QA，4.3、4.4 连续收益 |
| Stage B-Explicit | Stage A 数据和单预算旁表，E-CoT 分支使用 `<variant>/ecot/{train,dev}.jsonl` | 4.3 显式动作轨迹 |
| 无标注 / 去标签消融（可选） | `artifacts/v3-3-1/preparation/loo.jsonl`（替代 `multihop-gold-qa/train.jsonl` 作为展开增益打分输入） | `3.3（可选：Pure-LOO）` |

### 3.1 下载基座模型与训练原始语料

需要提前执行 `uv tool install huggingface_hub` 安装 `hf` CLI。下载使用各仓库默认的 `main` 分支，使用国内镜像时可先设置 `export HF_ENDPOINT=https://hf-mirror.com`。

#### 基座模型（全阶段）

```bash
hf download Qwen/Qwen3-4B-Instruct-2507 --local-dir ~/models/Qwen3-4B-Instruct-2507
```

#### Stage 0 起必需：通用长文与同源维基语料

```bash
hf download --repo-type dataset HuggingFaceFW/fineweb \
  --include "sample/10BT/00[0-1]_00000.parquet" --local-dir data/raw/fineweb
hf download --repo-type dataset wikimedia/wikipedia \
  --include "20231101.en/train-0000[0-2]-of-00041.parquet" --local-dir data/raw/wikipedia-en-20231101
```

#### Stage A–C 起必需：多跳 QA 训练集与通用指令素材

`MuSiQue dev` 由 `3.4` 中的 `download_benchmarks.sh` 统一下载。

```bash
hf download --repo-type dataset voidful/MuSiQue musique_ans_v1.0_train.jsonl --local-dir data/raw/musique
hf download --repo-type dataset namlh2004/hotpotqa hotpot_train_v1.json --local-dir data/raw/hotpotqa
hf download --repo-type dataset xanhho/2WikiMultihopQA train.parquet --local-dir data/raw/2wikimultihopqa
hf download --repo-type dataset sggetao/PwC PwC_train.jsonl --local-dir data/raw/pwc
```

### 3.2 准备 v3.3.1 源数据、通用指令数据与 QA 清洗

#### QA 扩长素材与 JSONL 源数据

从原始分片抽样并写入 `data/v3-3-1/sources/{fineweb,wikipedia}.jsonl`。多跳 QA 扩长使用其中的 `wikipedia.jsonl`，两份文件也可用作 Stage 0 的 JSONL 输入。

```bash
bash src/latent_working_memory/v3_3_1/scripts/prepare_corpus.sh prepare-sources
```

`--fineweb-limit 30000` 和 `--wiki-limit 15000` 设置抽样上限，`--fineweb-min-chars 8000` 设置 FineWeb 文档的最小字符数，`--seed 42` 控制随机抽样。

#### Stage A–C 起必需：生成通用指令数据

PwC 样本分别以 `context` 保存正文、以 `question` 保存指令，按正文、指令和答案去重后写入 `data/v3-3-1/instruct/{train,dev}.jsonl`。

```bash
bash src/latent_working_memory/v3_3_1/scripts/prepare_corpus.sh prepare-instruct
```

`--dev-size 200` 设置通用指令验证集大小，`--max-chars 6000` 限制正文、两个换行符和指令的总字符数，`--seed 42` 控制随机划分。

#### Stage A–C 起必需：清洗多跳 QA 训练集

通用清洗处理 HotpotQA 和 2WikiMultihopQA 的全部训练题，将有效记录写入 `data/processed/{hotpotqa,2wikimultihopqa}/train.jsonl`。用法见[数据清洗模块](../../data_preparation/cleaning/README.md)。

```bash
uv run -m latent_working_memory.data_preparation.cleaning
```

### 3.3 构造训练集与验证集

#### Stage 0（及 Stage A–C 零展开阅读）：通用长文数据

`prepare_stage0.sh` 直接读取 `data/raw/fineweb` 与 `data/raw/wikipedia-en-20231101` 下的 Parquet 分片，默认构造 25,000 条样本，其中 FineWeb 17,500 条（70%）、Wikipedia 7,500 条（30%）。每个来源分别按 2K–4K、4K–6K、6K–8K 词元分配 25%、35%、40% 的配额，每篇文档保留一条前缀样本。`split-lm` 按源文档 ID 留出 5% 用于在线验证，同一文档的所有片段归入同一划分。切分成功后删除临时文件 `lm/all.jsonl`。Stage A–C 复用 `lm/{train,dev}.jsonl`。

```bash
bash src/latent_working_memory/v3_3_1/scripts/prepare_stage0.sh \
  --output-dir data/v3-3-1/lm &&
bash src/latent_working_memory/v3_3_1/scripts/prepare_corpus.sh split-lm \
  --input data/v3-3-1/lm/all.jsonl \
  --train-output data/v3-3-1/lm/train.jsonl \
  --dev-output data/v3-3-1/lm/dev.jsonl &&
rm data/v3-3-1/lm/all.jsonl
```

可用 `--fineweb-dir` 和 `--wikipedia-dir` 指定原始分片目录，用 `--fineweb-samples` 和 `--wikipedia-samples` 指定来源配额。`--min-tokens`、`--max-tokens`、`--bucket-edges` 和 `--bucket-ratios` 控制长度边界与配额，后两项接受逗号分隔的数值。单桶模式使用 `--bucket-edges '' --bucket-ratios 1.0`。字符预筛阈值默认根据 tokenizer 估算，可用 `--min-chars` 覆盖。`--seed` 控制抽样，默认为 `42`。

可重复传入 `--exclude-qa-titles <评估集路径>`，例如 `data/raw/musique/musique_ans_v1.0_dev.jsonl`，从 Wikipedia 样本中排除评估集出现的归一化标题。`--exclude-fineweb` 与 `--exclude-wikipedia` 可分别按文档 ID 和标题排除已有语料。训练语料的构造统计保存在 `lm/preparation-train.json`。

使用 JSONL 源数据时，同时传入 `--fineweb data/v3-3-1/sources/fineweb.jsonl` 和 `--wikipedia data/v3-3-1/sources/wikipedia.jsonl`。该模式按自然段构造多片段样本，也支持 `--exclude-qa-titles`。

#### Stage A–C：扩长多跳 QA 数据

扩长前可通过 `--filter-parametric` 对训练集开启冻结基座无上下文裸答过滤（多卡可见时仅过滤阶段自动启用 `torchrun` 分片，过滤后按来源补足抽样上限，二元 `yes`/`no` 题不丢弃），并通过 `--max-per-source 20000` 限制各来源的保留样本数（省略时使用全量输入）。`split-qa` 按来源与问题 ID 留出 300 题用于在线验证，同一组合的所有记录归入同一划分。切分成功后删除临时文件 `multihop-gold-qa/all.jsonl`，保留 `multihop-gold-qa/{train,dev}.jsonl` 和 `multihop-gold-qa/preparation.json`。

```bash
CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/v3_3_1/scripts/prepare_qa_pool.sh \
  --qa data/raw/musique/musique_ans_v1.0_train.jsonl --source musique \
  --qa data/processed/hotpotqa/train.jsonl --source hotpotqa \
  --qa data/processed/2wikimultihopqa/train.jsonl --source 2wiki \
  --max-per-source 20000 \
  --filter-parametric \
  --wikipedia data/v3-3-1/sources/wikipedia.jsonl \
  --output-dir data/v3-3-1/multihop-gold-qa &&
bash src/latent_working_memory/v3_3_1/scripts/prepare_corpus.sh split-qa \
  --input data/v3-3-1/multihop-gold-qa/all.jsonl \
  --train-output data/v3-3-1/multihop-gold-qa/train.jsonl \
  --dev-output data/v3-3-1/multihop-gold-qa/dev.jsonl &&
rm data/v3-3-1/multihop-gold-qa/all.jsonl
```

#### 连续收益版 B/C 的单跳 QA

准备好上述多跳池、Wikipedia 素材、冻结基座和第 3.4 节的 MuSiQue 官方 dev 入口后，使用 [SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/) 和 [Natural Questions](https://github.com/google-research-datasets/natural-questions) 的官方训练文件。NQ 需要保留文档和区间标注的 simplified train。已有文件可跳过对应下载。

```bash
mkdir -p data/raw/squad data/raw/natural-questions
curl -fL https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json \
  -o data/raw/squad/train-v1.1.json
curl -fL https://storage.googleapis.com/natural_questions/v1.0-simplified/simplified-nq-train.jsonl.gz \
  -o data/raw/natural-questions/simplified-nq-train.jsonl.gz
CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/v3_3_1/scripts/prepare_singlehop.sh \
  --max-per-source 20000 --dev-per-source 150 --filter-batch-size 64 --seed 42
```

脚本按第 2 节目录读取输入，裸答过滤按可见卡分片。输出为 `singlehop-gold-qa/{train,dev}.jsonl` 和 `preparation.json`，保留多跳池与已有增益旁表。每个来源的上限含内部验证，按证据整组留出。筛选与短档构造见[数据构造说明](../preparation/README.md#2-基础语料与监督信号构造)。

#### 可选（无标注 QA / 去标签消融）：Pure-LOO 离线归因

输出 `artifacts/v3-3-1/preparation/loo.jsonl`（多卡下自动 `torchrun` 分片并汇总）。采用无标注或去标签 Pure-LOO 归因时，用该文件作为训练数据及展开增益打分的输入。

```bash
CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/v3_3_1/scripts/prepare_loo.sh \
  --input data/v3-3-1/multihop-gold-qa/train.jsonl \
  --output artifacts/v3-3-1/preparation/loo.jsonl
```

### 3.4 准备评估数据

评估数据包括公共 benchmark 评估集（由仓库根目录 `benchmarks/` 统一管理，详见[公共 Benchmark 数据准备](../../../../benchmarks/README.md)）和 `v3.3.1` 专属独立评估集：

#### Stage 0：独立 LM 测试集

输出 `data/v3-3-1/lm/test.jsonl` 与 `data/v3-3-1/lm/preparation-test.json`。`prepare_stage0.sh --test` 默认从原始 Parquet 分片各抽取 500 篇 FineWeb 与 Wikipedia 文档，沿用 25%、35%、40% 的长度配额，每篇保留一条 `split: "test"` 样本。用 `--samples-per-source` 调整每个来源的样本数。默认按 FineWeb 文档 ID 和 Wikipedia 归一化标题排除 `data/v3-3-1/lm/{train,dev}.jsonl` 中的文档，并从按标题预留的 10% Wikipedia 文档中抽样。训练与验证语料写到其他位置时，可重复传入 `--exclude-fineweb` 与 `--exclude-wikipedia` 指定对应文件。测试模式也支持 `--exclude-qa-titles`。

```bash
bash src/latent_working_memory/v3_3_1/scripts/prepare_stage0.sh --test \
  --output-dir data/v3-3-1/lm
```

#### 独立 QA 公共评估集

下载主评测集 `musique`（2,417 道 dev 题，同时作为 `MuSiQue-dev-ext` 源文件）、`locomo` 和 `qasper`（test）至 `data/raw/`，并在 `data/benchmarks/` 下建立相对软链接。

```bash
for name in musique locomo qasper; do
  bash benchmarks/scripts/download_benchmarks.sh --benchmark "$name"
done
```

#### MuSiQue-dev-ext 扩长评测集

独立 QA 评估读取 `data/v3-3-1/musique-dev-ext/dev.jsonl` 的段落与跳序，公共基线通过 `--input-variant ext` 读取 `data/benchmarks/musique/musique_dev_ext.jsonl` 的固定正文。两者共用[段落扩长与证据排段](../../../../benchmarks/qa_extension/README.md)。

已有段落池时直接生成固定正文。省略 `--pool` 时使用下列默认路径。

```bash
uv run --frozen -m benchmarks.musique.extend \
  --pool data/v3-3-1/musique-dev-ext/dev.jsonl
```

从原始数据同时生成两份输入时，使用预留的约 10% Wikipedia 文章扩长至 16K–32K。指定两份 Gold QA 池以核对题号并排除新增干扰段的标题重叠。`--save-pool-dir` 保留独立评估需要的 `dev.jsonl` 和构造记录 `preparation.json`。

```bash
uv run --frozen -m benchmarks.musique.extend \
  --qa data/raw/musique/musique_ans_v1.0_dev.jsonl \
  --wikipedia data/v3-3-1/sources/wikipedia.jsonl \
  --exclude-pool data/v3-3-1/multihop-gold-qa/train.jsonl \
  --exclude-pool data/v3-3-1/multihop-gold-qa/dev.jsonl \
  --save-pool-dir data/v3-3-1/musique-dev-ext
```

仅构造段落池时可用 `prepare_qa_pool.sh --dev-ext --source musique`，对应参数为 `--train-pool` 和 `--output-dir`。固定正文使用本地 `~/models/Qwen3-4B-Instruct-2507` 的 tokenizer，按 32,768 token 预算、512 token 块上限和 0.9 证据分散参数选段排段，种子为 42 加原始零基行号。正文保留末尾换行，`supporting_spans` 仅供[证据分析](../../../../benchmarks/musique/README.md#公共接口)。

---

## 4. 分阶段训练与恢复

在 Linux x86_64 上，`uv sync --frozen` 会安装 Liger Kernel 0.8.4。新训练可通过 `train.sh` 参数或配置文件分别启用两个算子。

| 算子 | 启动参数 | 配置项 |
| --- | --- | --- |
| RMSNorm | `--use-liger-rmsnorm` | `compute.use_liger_rmsnorm` |
| SwiGLU | `--use-liger-swiglu` | `compute.use_liger_swiglu` |

模板默认关闭两项。仅测试 SwiGLU 时，在默认模板上只追加 `--use-liger-swiglu`。同时传入两个参数会启用两项。启动参数只开启对应算子，保留配置中已开启的其他算子。训练计划和 checkpoint 记录两个开关，`--resume` 沿用计划，不接受这两个参数。

Stage 0、A 和 B（含显式动作）支持两项。Stage C 各模式均可使用 Liger RMSNorm。Liger SwiGLU 反传会复用输入张量存储梯度，因此 Stage C 仅在直接反传的 `dense`、`dense_hard` 和连续收益 C-1 下支持该算子，使用 `--writer-grad-every` 时须关闭它。

- 拷贝 [`configs/v3_3_1/`](../../../../configs/v3_3_1/) 模板后填入 `data/v3-3-1/...` 路径，默认上报至 SwanLab 项目 `latent-working-memory-v3.3`。
- 各 Stage A checkpoint 的展开增益旁表按模型变体与压缩倍率分别保存。
- 需要多组对照并行时，可为各组分配互不重叠的 `CUDA_VISIBLE_DEVICES` 并统一放开 `LWM_ALLOWED_PHYSICAL_GPUS`（例如两组各自 2 卡并行时设为 `4,5` 与 `6,7`，并导出 `LWM_ALLOWED_PHYSICAL_GPUS=4,5,6,7`），并通过 `--swanlab-group`（及可选 `--swanlab-tag`）为同组运行指定共享的 `training.swanlab.group`，无需在配置文件中写死实验组名。

### 4.1 Stage 0：写入端通用热启与独立评估

Stage 0 训练变长交错 LM 和 ChatML AE。LM 在 `P=1..4` 对压缩与原文段间交错，约 50%–70% 的块参与压缩，不使用 ChatML。AE 使用随机逐字复述提示，还原连续 1–2 块并监督 `eos_token_id`（若提供）。两路均按 M4 配置应用粗块与记忆包裹标记。细块标记和 `ephemeral sink` 随 Stage A 的 M5 与 Block Attention 启用。

以下以 `8×` + `gist` 压缩配置 [`cr8_gist.json`](../../../../configs/v3_3_1/stage0/cr8_gist.json) 为例：

```bash
CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/v3_3_1/scripts/train.sh \
  --config configs/v3_3_1/stage0/cr8_gist.json \
  --run-id gist_cr8_stage0_20261204 \
  --swanlab-group pooling_cr8_stage0_20261204 \
  --swanlab-tag study:pooling

CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/v3_3_1/scripts/eval_lm.sh \
  --checkpoint artifacts/v3-3-1/gist_cr8_stage0_20261204 \
  --data data/v3-3-1/lm/test.jsonl

CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/v3_3_1/scripts/eval_qa.sh \
  --checkpoint artifacts/v3-3-1/gist_cr8_stage0_20261204 \
  --data data/v3-3-1/musique-dev-ext/dev.jsonl
```

两个脚本都接受 `state.pt`、`global_step_<N>` 目录或训练运行目录。传入训练运行目录时自动选择步数最大的 checkpoint。标准 checkpoint 布局默认写入该训练 run 的 `eval/global_step_<N>/<output_id>/`，上例的完整布局为 `artifacts/v3-3-1/<run_id>/eval/global_step_<N>/<output_id>/`。独立的 `state.pt` 默认写入 `artifacts/v3-3-1/eval/<checkpoint_所在目录名>/<output_id>/`。每次评估生成 `summary.json`、`details.jsonl` 和 `qualitative.md`。

LM 的默认 `output-id` 为 `lm_<split>`，默认划分为 `test`。AE 复用整篇文档的粗块，采用 `chunk_contextualized` 时，所选块之前的文档内容也参与编码。MuSiQue 将粗记忆按配置包裹后放入 ChatML 用户消息的 `Context:\n` 和 `\n\nQuestion: ` 之间，使用面向简短答案的 `QA_SYSTEM_PROMPT`。MuSiQue 原版 `musique_ans_v1.0_dev.jsonl` 的默认 `output-id` 为 `musique_dev`。LoCoMo 和 QASPER 分别写入 `locomo` 和 `qasper_test`。其余 JSONL 数据默认取去掉扩展名的文件名。若该名称不区分大小写为 `qa`、`train`、`dev` 或 `test`，则使用所在目录名，例如 `musique-dev-ext/dev.jsonl` 对应 `musique-dev-ext`。

已有非空输出目录默认拒绝覆盖。用 `--output-id` 设置末级目录名，用 `--overwrite` 替换目标评估目录。`--output-root` 将标准 checkpoint 的结果重定向到 `<output_root>/<run_id>/eval/global_step_<N>/<output_id>/`，将独立 checkpoint 的结果重定向到 `<output_root>/eval/<checkpoint_所在目录名>/<output_id>/`。

本地评估看板默认扫描 `artifacts/v3-3-1`，也可指定多个 run 对比。图例按 Stage 0、A、B、C 分行，每个阶段内先列 gist，再列 mean-pool，同类运行按名称自然排序。看板跳过名为 `backup` 和 `.locks` 的目录及其子目录，即使通过 `--input` 直接指定也会跳过。

扫描默认根目录时，看板同时读取 `artifacts/baselines/vanilla/eval/Qwen3-4B-Instruct-2507/` 下 seed 42 的[同题 Vanilla 基线](../../baselines/vanilla/README.md)。MuSiQue 原版（`official`）与扩长版（`ext`）各展示 32、128 tokens 两档。LoCoMo 和 QASPER test 分别展示 50、128 tokens。全文 ECR 取 1×，多 checkpoint 趋势图用水平线显示。

LoCoMo 和 QASPER 的全量范围展示零展开、自主展开和全文质量。切换到“有效证据”后，全部模式在同一批题上比较，并加入真值展开。请同步各运行的 `details.jsonl`，以及评分后的 `judge_summary.json` 和 `judge_details.jsonl`。看板按题号、题面和参考答案核对选中的运行，并用基线逐题分数重新汇总。样例区可查看每题可用的全部模式。

看板按问答质量、压缩与展开效率、停机行为、证据检索组织图表，缺少有效数值的图表自动省略。每轮主动停机率用折线图展示，悬停可查看分子与分母。最终停机分布使用堆叠柱状图。汇总表列出跳数或题型分组和有效证据题数。只有包含逐轮决策信息的评估才有主动停机率，单靠展开次数无法还原停机原因。

指定其他路径时，可通过同一 `--input` 同时传入训练 run 和基线结果目录。同一评估集的每档生成上限只选一份结果。

```bash
bash src/latent_working_memory/v3_3_1/scripts/dashboard.sh

bash src/latent_working_memory/v3_3_1/scripts/dashboard.sh --input \
  artifacts/v3-3-1/gist_cr8_stage0_20261204 \
  artifacts/v3-3-1/mean_pool_cr8_stage0_20261204
```

浏览器默认访问 `http://127.0.0.1:8501`。在启动命令前加 `STREAMLIT_SERVER_PORT=8502` 可临时更换端口。在另一台机器查看时，按原目录结构仅同步 `summary.json` 即可查看汇总指标，同步同目录的 `details.jsonl` 即可对照逐样本 AE 重构和 QA 回答。

### 4.2 Stage A：混合视图适配

Stage A 从 Stage 0 checkpoint 初始化，训练和在线验证分别直接读取 `data/v3-3-1/multihop-gold-qa/train.jsonl` 与 `data/v3-3-1/multihop-gold-qa/dev.jsonl`。Stage A 变体配置将 25% 的训练样本分配给零展开，其中 LM 续写和 `instruct/train.jsonl` 的压缩问答各占一半，即零展开问答约占全部训练样本的 12.5%。压缩问答只分块编码 `context`，以 `question` 作为提问。

```bash
CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/v3_3_1/scripts/train.sh \
  --config configs/v3_3_1/stage_a/cr8_gist_r64_s4000.json --run-id <run_stagea> \
  --init-checkpoint artifacts/v3-3-1/<run_stage0>/train/checkpoints/global_step_1000/state.pt
```

#### DAT 配对训练

[DAT-Random 和 DAT-Mixed](../README.md#dat-干扰增强训练) 共用 CR8 mean-pool Stage 0 第 1,250 步。入口读取 [Stage A 模板](../../../../configs/v3_3_1/stage_a/cr8_mean-pool_r64_bs64_s1500.json)和[连续收益 Stage B 模板](../../../../configs/v3_3_1/stage_b/cr8_mean-pool_r64_bs64_s1600_continuous-gain.json)，按 Baseline 实际运行值设置 A 的 `max_cached_expanded=8` 和 B 的 `encode_batch_size=80`。A 用两卡、B 用四卡，入口校验全局 batch 为 64。

先分别训练两组 Stage A。保留 `series` 的值，供后续 Stage B 定位运行目录。

```bash
train=src/latent_working_memory/v3_3_1/scripts/train.sh
series="mean-pool_cr8-r64-bs64_dat_$(TZ=Asia/Shanghai date +%Y%m%d)"
for strategy in random mixed; do
  CUDA_VISIBLE_DEVICES=0,1 bash "$train" --dat-stage-a "$strategy" \
    --run-id "${series}_stage-a_${strategy}" --swanlab-group "$series" --swanlab-tag study:dat
done
```

在固定干扰验证题上比较两组后，用 `--dat-stage-b-from` 指向各自的 Stage A 运行目录。入口从 `plan/config.json` 读取策略，固定加载第 1,500 步的 `state.pt`，沿用原连续收益训练 1,600 步。下例的 `gpus` 填写已分配的四张物理卡。

```bash
gpus=1,3,5,7
for strategy in random mixed; do
  CUDA_VISIBLE_DEVICES="$gpus" LWM_ALLOWED_PHYSICAL_GPUS="$gpus" bash "$train" \
    --dat-stage-b-from "artifacts/v3-3-1/${series}_stage-a_${strategy}" \
    --run-id "${series}_stage-b_${strategy}" --swanlab-group "$series" --swanlab-tag study:dat
done
```

两阶段自动记录 `dat:random` 或 `dat:mixed`。上例用 `--swanlab-group "$series"` 将两阶段归入同一组。续训沿用原计划，只传 `--resume --checkpoint <state.pt>`。

### 4.3 Stage B / Stage B-Explicit：展开增益与循环路由训练

三套配对配置见[方案选择](../README.md#stage-b--c-方案选择)。两种在线收益训练都直接使用段落池，无需执行 `prepare_expand_gain.sh`。下列四卡示例沿用已分配的物理卡。

#### 连续收益 Stage B

使用第 3.3 节的多跳和单跳池，从 Stage A 的第 1,500 步初始化。四卡各累积 16 个单样本微批，全局 batch 为 64。

```bash
continuous_b="mean-pool_cr8-r64-bs64-s1600_stage-b_continuous-gain_$(TZ=Asia/Shanghai date +%Y%m%d)"
CUDA_VISIBLE_DEVICES=1,3,5,7 LWM_ALLOWED_PHYSICAL_GPUS=1,3,5,7 \
  bash src/latent_working_memory/v3_3_1/scripts/train.sh \
  --config configs/v3_3_1/stage_b/cr8_mean-pool_r64_bs64_s1600_continuous-gain.json \
  --run-id "$continuous_b"
```

连续收益版 B/C 在 `train/summary.json` 的 `qa_sample_counts` 按来源和长度记录实际抽样次数。`train/gain_diagnostics.jsonl` 保存逐步五档成本诊断及验证步的分组指标，详见[训练目标与指标](../README.md#stage-b--c-在线展开收益)。

#### 二值收益 Stage B

直接使用第 3 节的 `multihop-gold-qa`、`lm` 和 `instruct`，跳过 `prepare_expand_gain.sh`。配置指定从 Stage A 的 `global_step_1500` 初始化。按四卡、每卡微批 1、累积 16 次设计，全局 batch 为 64。示例沿用已分配的四张卡。

```bash
online_b="mean-pool_cr8-r64-bs64-s1600_stage-b_online-gain_$(TZ=Asia/Shanghai date +%Y%m%d)"
CUDA_VISIBLE_DEVICES=1,3,5,7 LWM_ALLOWED_PHYSICAL_GPUS=1,3,5,7 \
  bash src/latent_working_memory/v3_3_1/scripts/train.sh \
  --config configs/v3_3_1/stage_b/cr8_mean-pool_r64_bs64_s1600_online-gain.json \
  --run-id "$online_b"
```

`train/summary.json` 的 `qa_sample_counts` 按五档记录实际抽样次数。损失及验证指标见[在线展开收益](../README.md#stage-b--c-在线展开收益)。

#### 覆盖停机 Stage B 的多长度打分与训练

CR8 配置复用 `multihop-gold-qa/{train,dev}.jsonl`，无需重新构建原始 QA 池。用同一个 Stage A 的 `global_step_1500` 为训练集和在线验证集分别打分。多卡自动分片，合并后逐档报告各来源的两类样本数和跨档标签发生变化的题数。

```bash
stage_a=mean-pool_cr8-r64-bs64-s1500_stage-a_20261208
stage_a_checkpoint="artifacts/v3-3-1/$stage_a/train/checkpoints/global_step_1500/state.pt"
variant_dir="data/v3-3-1/$stage_a"
for split in train dev; do
  CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/v3_3_1/scripts/prepare_expand_gain.sh \
    --input "data/v3-3-1/multihop-gold-qa/$split.jsonl" \
    --checkpoint "$stage_a_checkpoint" --multi-length \
    --output "$variant_dir/expand-gain-multilength/$split.jsonl" || break
done
```

`training.data.qa_length_ratios` 指定五档主 QA 配额，各档 `qa_no_expand_ratio` 均为 0.15。`qa_gain_path` 与 `dev_qa_gain_path` 分别指向上述文件。若修改 Stage A checkpoint、原始 QA 文件或分块设置，需为相应的输入重新生成旁表。通用模板须先填写对应旁表路径。

以下 CR8 训练示例使用四张已获分配的卡，每卡微批 1、累积 16 次，全局 batch 为 64。正式训练 1,600 步。启动日志列出各分层可用样本数，完成后的 `train/summary.json` 记录实际采样数。

```bash
stage_b="mean-pool_cr8-r64-bs64-s1600_stage-b_multilength_$(TZ=Asia/Shanghai date +%Y%m%d)"
CUDA_VISIBLE_DEVICES=1,3,5,7 LWM_ALLOWED_PHYSICAL_GPUS=1,3,5,7 \
  bash src/latent_working_memory/v3_3_1/scripts/train.sh \
  --config configs/v3_3_1/stage_b/cr8_mean-pool_r64_bs64_s1600.json \
  --run-id "$stage_b" --init-checkpoint "$stage_a_checkpoint"
```

#### Stage B-Explicit

显式分支使用单预算打分。按需在上述打分命令中省略 `--multi-length`，将输出目录改为 `expand-gain`，并把对应路径写入显式配置。

训练 E-CoT 分支时，对每个划分运行 `prepare_ecot.sh`，再将 `qa_path` 和 `dev_qa_path` 指向生成的文件。启用 QA 分组时，以这些文件为输入生成对应旁表。

```bash
for split in train dev; do
  CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/v3_3_1/scripts/prepare_ecot.sh \
    --input "data/v3-3-1/multihop-gold-qa/${split}.jsonl" \
    --checkpoint "$stage_a_checkpoint" \
    --output "$variant_dir/ecot/${split}.jsonl"
done
```

```bash
# 显式文本循环对照分支
CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/v3_3_1/scripts/train.sh \
  --config <stage_b_explicit.json> --run-id <run_stageb_exp> \
  --init-checkpoint artifacts/v3-3-1/<run_stagea>/train/checkpoints/global_step_1000/state.pt
```

### 4.4 Stage C：端到端协同训练

#### 连续收益 Stage C Dense Hard

将 `continuous_b` 设为上节连续收益 B 的实际运行名。下方双卡模板的编码批宽为 64，每卡累积 32 个单样本微批，全局 batch 为 64。连续收益 B、C 必须配对。

```bash
CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/v3_3_1/scripts/train.sh \
  --config configs/v3_3_1/stage_c/cr8_mean-pool_r64_bs64_s1000_dense-hard_continuous-gain.json \
  --init-checkpoint "artifacts/v3-3-1/$continuous_b/train/checkpoints/global_step_1600/state.pt" \
  --run-id "mean-pool_cr8-r64-bs64-s1000_stage-c-dense-hard_continuous-gain_$(TZ=Asia/Shanghai date +%Y%m%d)"
```

#### 连续收益 C-1 冻结压缩器

`--c1-from` 指向连续收益 Dense Hard 的运行目录。入口读取 `plan/config.json`，从其中的 Stage B checkpoint 新建训练，按 `train/status.json` 中的实际启动命令核对卡数。C-1 将 `attribution_control` 设为 `c1_frozen_comp`，冻结 M1–M3，训练 M4–M9。新运行沿用源计划的 SwanLab 分组（默认 `inplace-loop_stage-c`），使用独立的运行名，自动记录 `comp-grad:frozen`。

第三版正式 C 从 `mean-pool_cr8-r64-bs64-s1600_stage-b_continuous-gain_80k-batched_20261219` 的第 1,600 步开始，编码批宽为 80，四卡各累积 16 个单样本微批，全局 batch 为 64，共训练 1,000 步。与这次运行配对时需要同样的四卡配置。以下命令中的 `C1_GPUS` 需预先设为明确分配的四张物理卡编号，以逗号分隔。

```bash
source_c=artifacts/v3-3-1/mean-pool_cr8-r64-bs64-s1000_stage-c-dense-hard_continuous-gain_40k-batched_20261220
CUDA_VISIBLE_DEVICES="${C1_GPUS:?请指定已分配的四张物理卡}" LWM_ALLOWED_PHYSICAL_GPUS="$C1_GPUS" \
  bash src/latent_working_memory/v3_3_1/scripts/train.sh \
  --c1-from "$source_c" \
  --run-id "mean-pool_cr8-r64-bs64-s1000_stage-c-c1-frozen-comp_continuous-gain_40k-batched_$(TZ=Asia/Shanghai date +%Y%m%d)"
```

新建 C-1 时由源计划确定初始化和计算设置，省略 `--config`、`--init-checkpoint` 及 Liger 开关。恢复训练按第 4.5 节使用 C-1 自身的 checkpoint。

#### 二值收益 Stage C Dense Hard

`online_b` 使用第 4.3 节二值收益 Stage B 的实际运行名。C 继承该运行第 1,600 步，使用双卡、每卡微批 1、累积 32 次，全局 batch 为 64。两阶段均可用 `--stop-at-step` 暂停并按第 4.5 节恢复。分项梯度探针 `--writer-grad-every` 仅适用于覆盖停机对照。

```bash
CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/v3_3_1/scripts/train.sh \
  --config configs/v3_3_1/stage_c/cr8_mean-pool_r64_bs64_s1000_dense-hard_online-gain.json \
  --init-checkpoint "artifacts/v3-3-1/$online_b/train/checkpoints/global_step_1600/state.pt" \
  --run-id "mean-pool_cr8-r64-bs64-s1000_stage-c-dense-hard_online-gain_$(TZ=Asia/Shanghai date +%Y%m%d)"
```

#### 覆盖停机 Stage C

各 CR8 组共用第 4.3 节的五档旁表，显式传入本轮 Stage B 的第 1,600 步。下方 `stage_b` 沿用训练 B 时的运行名，在新终端中需填入实际名称。

```bash
stage_b_checkpoint="artifacts/v3-3-1/$stage_b/train/checkpoints/global_step_1600/state.pt"
```

#### Dense 硬展开与软门控对照

[硬展开](../../../../configs/v3_3_1/stage_c/cr8_mean-pool_r64_bs64_s1000_dense-hard.json)（`dense_hard`）与[软门控](../../../../configs/v3_3_1/stage_c/cr8_mean-pool_r64_bs64_s1000_dense.json)（`dense`）都从 Stage B 的 `global_step_1600` 开始，所有块直接反传。两组均使用双卡、每卡微批 1、梯度累积 32 次、全局 batch 64。正式比较从同一代码版本分别新建运行，保持教师证据顺序、采样和调度一致。

以下示例训练 Dense Hard 至 1,000 步。软门控对照将 `control` 设为 `dense`。

```bash
control=dense-hard
CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/v3_3_1/scripts/train.sh \
  --init-checkpoint "$stage_b_checkpoint" \
  --config "configs/v3_3_1/stage_c/cr8_mean-pool_r64_bs64_s1000_${control}.json" \
  --run-id "mean-pool_cr8-r64-bs64-s1000_stage-c-${control}_multilength_$(TZ=Asia/Shanghai date +%Y%m%d)"
```

每 100 步验证，每 200 步保存。先核对零展开 EM、粗表示有效秩和两端梯度，再比较相近 ECR 下的自主问答 EM/F1、桥接召回及停机行为。两组的监督作答视图不同，应以相同推理协议的结果比较问答质量。

#### Full 与冻结压缩器对照

[联合训练](../../../../configs/v3_3_1/stage_c/cr8_mean-pool_r64_bs64_s1000_full.json)（`full`）与[冻结压缩器对照](../../../../configs/v3_3_1/stage_c/cr8_mean-pool_r64_bs64_s1000_c1-frozen-comp.json)（`c1_frozen_comp`）均从本轮 Stage B 的 `global_step_1600` 初始化。两份配置共用训练与验证增益旁表、随机种子和 SwanLab 分组。通用模板 `stage_c.json` 需要另配模型规格和路径。

两组均使用 8× 压缩、LoRA r64 / α128、每卡微批 1、累积 16 次。四卡全局 batch 为 64，训练 1,000 步，每 100 步验证、每 200 步保存。双卡运行时将两份配置的 `gradient_accumulation_steps` 同步设为 32 可保持全局 batch。学习率按 M1、M3/M4、M5、M6–M9 分别设为 `1e-5`、`2e-5`、`5e-6`、`5e-5`。对照组冻结 M1–M3。

以下示例在已指定四张可用卡时依次运行两组。硬展开与停机规则见[训练数据说明](../preparation/README.md#stage-c压缩端与读取端端到端协同)，损失与监控指标见[包说明](../README.md#训练与恢复)。

```bash
export CUDA_VISIBLE_DEVICES=1,3,5,7
export LWM_ALLOWED_PHYSICAL_GPUS="$CUDA_VISIBLE_DEVICES"
for control in full c1-frozen-comp; do
  bash src/latent_working_memory/v3_3_1/scripts/train.sh \
    --init-checkpoint "$stage_b_checkpoint" \
    --config "configs/v3_3_1/stage_c/cr8_mean-pool_r64_bs64_s1000_${control}.json" \
    --run-id "mean-pool_cr8-r64-bs64-s1000_stage-c-${control}_$(TZ=Asia/Shanghai date +%Y%m%d)" || break
done
```

#### C2 暂停与写入端诊断

[双卡 C2 配置](../../../../configs/v3_3_1/stage_c/cr8_mean-pool_r64_bs64_s1000_c2-no-route-grad.json)与双卡 Full 试训共用 Stage B 起点、批次和调度。每卡微批 1，累积 32 次，全局 batch 64，编码批宽 64。C2 截断决策图回到压缩表示的梯度，保留未展开块的直接作答和零展开梯度。

```bash
CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/v3_3_1/scripts/train.sh \
  --init-checkpoint "$stage_b_checkpoint" \
  --config configs/v3_3_1/stage_c/cr8_mean-pool_r64_bs64_s1000_c2-no-route-grad.json \
  --run-id "mean-pool_cr8-r64-bs64-s1000_stage-c-c2-no-route-grad_$(TZ=Asia/Shanghai date +%Y%m%d)" \
  --stop-at-step 50 --writer-grad-every 5
```

`--stop-at-step 50` 指定本次启动的绝对停止步数。学习率和门控温度继续采用 1,000 步计划，前 50 步为学习率预热。第 50 步运行 dev、保存完整的 `train/checkpoints/global_step_50/state.pt`，并把 `train/status.json` 标记为 `paused`。完成全部计划后才写入 `train/summary.json`。续训时省略暂停点会运行至第 1,000 步，若要继续采样梯度，需再次传入 `--writer-grad-every 5`。

`--writer-grad-every 5` 在新运行初始化和每 5 步更新后追加 `train/writer_gradients.jsonl`。适用于 Full、C2、`no_route_kl`、`dense` 和 `dense_hard` 的独立分块、均值池化、编码器 dropout 为 0 的设置。每次使用相同的四条训练样本与随机种子，详见[分项梯度口径](../README.md#stage-c-写入端诊断)。

#### 路由 KL 与全块反传对照

[实验 B](../../../../configs/v3_3_1/stage_c/cr8_mean-pool_r64_bs64_s1000_no-route-kl.json)仅去掉路由 KL 对写入端的直接梯度。[实验 C](../../../../configs/v3_3_1/stage_c/cr8_mean-pool_r64_bs64_s1000_dense.json)保留全部损失，主 QA 和零展开阅读均通过首次编码的计算图向所有块反传。两组沿用双卡 C2 的批次、起点和调度。以下示例每次运行一组，将 `control` 设为 `no-route-kl` 或 `dense`。

```bash
control=no-route-kl
CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/v3_3_1/scripts/train.sh \
  --init-checkpoint "$stage_b_checkpoint" \
  --config "configs/v3_3_1/stage_c/cr8_mean-pool_r64_bs64_s1000_${control}.json" \
  --run-id "mean-pool_cr8-r64-bs64-s1000_stage-c-${control}_$(TZ=Asia/Shanghai date +%Y%m%d)" \
  --stop-at-step 50 --writer-grad-every 5
```

优先比较第 21–50 步与历史 Full、C1 同步数的零展开 QA 和续写损失，再比较第 50 步与 C2 的零展开 EM、闭环 EM 和桥接召回。结合固定样本的投影前后有效秩与残差幅度判断表示变化。有效秩正常时仍需确认零展开阅读是否稳定。

#### M1 与 M3 交叉替换

Full 保存 checkpoint 后，用同源 Stage B 的验证集和读取端评估四种组合。以下命令自动从 Full 的 `training.run.init_checkpoint` 读取 Stage B。

```bash
CUDA_VISIBLE_DEVICES=0,1 uv run -m latent_working_memory.v3_3_1.evaluation.writer_swap \
  --checkpoint artifacts/v3-3-1/mean-pool_cr8-r64-bs64-s1000_stage-c-full_20261213/train/checkpoints/global_step_200
```

输出位于 Full 的 `eval/global_step_200/writer-swap/`。每个样本在 `details.jsonl` 中仅占一行，`summary.json` 的 `overall` 按 `m1_b` / `m1_full` 和 `m3_b` / `m3_full` 组织。比较单个模块时固定另一模块。若要改用其他输出名，传入 `--output-id`。重跑并替换已有结果须显式传入 `--overwrite`。

### 4.5 中断续训

沿用原 run 的配置与设备分配：

```bash
CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/v3_3_1/scripts/train.sh \
  --resume \
  --checkpoint artifacts/v3-3-1/<run_id>/train/checkpoints/global_step_200/state.pt
```

### 4.6 常用参数说明

以下参数可覆盖默认行为。归因与展开增益分组规则见[数据构造说明](../preparation/README.md)。

- `prepare_qa_pool.sh`：`--max-per-source` 在扩长前为每个 `--qa` 训练输入设置抽样上限，省略时使用全量输入；`--filter-parametric` 对训练集开启冻结基座无上下文裸答过滤（`--dev-ext` 禁用，多卡自动 `torchrun` 分片，配合 `--filter-batch-size 64`、`--filter-max-new-tokens 32` 与 `--device cuda`）；`--relevant-ratio 0.5` 控制 BM25 高相关干扰段占比；`--max-paragraph-tokens 2048` 设定干扰段词元上限；`--no-qa-distractors` 关闭同划分其他 QA 段落混入。
- `prepare_loo.sh`：`--top-m 16`（最大扫描段数）、`--pair-top-k 6`（成对屏蔽候选数，设为 `0` 关闭）、`--delta-ev 0.1`（证据阈值）、`--no-normalize-by-length`（由答案长度均值改为求和）。
- `prepare_expand_gain.sh` 接受 Stage A 的 `--checkpoint`（`state.pt` 或所在目录），`--multi-length` 启用五档打分，与单预算 `--max-tokens`（默认 32768）互斥。每进程默认 `--batch-size 8`。
- `prepare_ecot.sh` 的 `--checkpoint` 接受基座模型目录或用于定位基座的 checkpoint。默认 `--min-tokens 4096`、`--max-tokens 16384`、`--max-rounds 5`（含最终作答）。
- `eval_lm.sh` 的 `--data` 默认为 `data/v3-3-1/lm/test.jsonl`，`--split` 选择 `train`、`dev` 或 `test`，`--max-tokens 8192` 限制上下文预算，`--num-ae-gen 40` 设置 AE 样例数（`0` 关闭生成）。切换划分时通过 `--data` 指定相应文件。
- `eval_qa.sh` 通过 `--benchmark` 选择 `musique`（默认）、`locomo` 或 `qasper`。`--data` 可指定输入文件，`--max-tokens` 默认 32,768，`--max-new-tokens` 可覆盖各任务的默认生成上限。
- 两个评估脚本都必填 `--checkpoint`，可用 `--max-samples` 限制样本数。`--batch-size` 设置每个进程的评估批大小，默认为 `8`，最小为 `1`。默认使用 `--device cuda`。输出控制使用 `--output-id`、`--output-root` 和 `--overwrite`。
- `dashboard.sh` 的 `--input` 接受一个或多个目录，也可重复指定。可传产物根目录、训练 run 目录、`eval/global_step_<N>` 目录或直接包含 `summary.json` 的评估结果目录。省略时扫描 `artifacts/v3-3-1`。

### 4.7 独立 QA 评估

`eval_qa.sh` 默认对 Stage 0、A、B、C 均执行零展开和真值展开，同题共享分块、粗表示和问题提示。Stage B 和 C 额外运行自主循环。Stage C 使用自身 checkpoint 的写入端、读取端与控制器，Dense Soft 和 Dense Hard 均按实际硬选择展开，真值展开最后执行。

Stage 0 使用 `causal` 读取，关闭解码时的适配器。真值展开时用原文 token 原位替换证据块，沿用预训练的交错格式，每段连续粗块按 `wrap_memory` 配置添加一对记忆边界。Stage A、B、C 使用 `block_prefill` 与 decoder LoRA。跨阶段的分数差异同时包含读取方式与训练的影响。

| 模式 | 读取方式 |
| --- | --- |
| `zero_expand` | 仅读取粗表示 |
| `gold_expand` | 一次性展开全部标注证据块，作为阅读能力对照 |
| `adaptive_expand` | 从空集起步，基于问题、上下文和 latent 状态自主选块、停机、作答。推理时不提供真值证据索引和参考答案 |

#### 数据与评分

| 结果目录 | 输入与范围 | 默认生成上限 | 任务评分 |
| --- | --- | ---: | --- |
| `musique_dev` | [MuSiQue-Ans v1.0 dev](../../../../benchmarks/musique/README.md)，2,417 题 | 32 | EM、F1 |
| `musique-dev-ext` | 同一批题的 16K–32K 扩长版 | 32 | EM、F1 |
| `locomo` | [LoCoMo](../../../../benchmarks/locomo/README.md) 全部 10 段对话，类别 1–4，共 1,540 题 | 50 | 官方 F1 |
| `qasper_test` | [QASPER v0.3 test](../../../../benchmarks/qasper/README.md)，416 篇论文、1,451 题 | 128 | 官方 Answer F1 |

默认输入来自 `data/benchmarks/` 下的 `musique/musique_ans_v1.0_dev.jsonl`、`locomo/locomo10.json` 和 `qasper/qasper-test-v0.3.json`。扩长版通过 `--data` 指定。以下命令对同一个 checkpoint 分别启动四套独立评估，每卡每批 8 题。

```bash
run=artifacts/v3-3-1/mean-pool_cr8-r64-bs64-s1600_stage-b_continuous-gain_80k-batched_20261219
checkpoint="$run/train/checkpoints/global_step_1600"
scripts=src/latent_working_memory/v3_3_1/scripts
for benchmark in musique locomo qasper; do
  CUDA_VISIBLE_DEVICES=0,1 bash "$scripts/eval_qa.sh" \
    --checkpoint "$checkpoint" --benchmark "$benchmark" --batch-size 8
done
CUDA_VISIBLE_DEVICES=0,1 bash "$scripts/eval_qa.sh" \
  --checkpoint "$checkpoint" --data data/v3-3-1/musique-dev-ext/dev.jsonl --batch-size 8
```

MuSiQue 原版保留官方候选段落及其顺序。扩长版沿用支撑段优先选段和证据分散策略，按配置种子加原始行号确定段落排列。两版均按原题 ID 分 2、3、4 跳统计。

LoCoMo 和 QASPER 复用公共评估的聊天模板、系统提示和题面。按整段对话或整篇论文分卡，同一正文只分块和编码一次，Stage A 起跨题共享粗块 KV。每题从独立状态开始。正文超出预算时报错，不截断或按标注重排。

- LoCoMo 保留日期、说话人、发言和已有图片描述。按多跳、时间、开放域和单跳分组。每条证据发言 ID 都必须唯一匹配，时间题同时定位相关场次的日期。按原始标注可定位 1,527 题。
- QASPER 仅按 `full_text` 原序拼接章节名和非空段落，保留涉及图表与不可回答的题目。每个预测取全部参考答案中的最高 F1，按原序首个最高分标注记录 `<模式>_answer_type`，按此类型汇总的 F1 见 `<模式>_by_answer_type` 和看板的“QASPER 官方答案类型”。跨模式对照按标注是否一致可答分组，`answerable`、`mixed`、`unanswerable` 分别为 1,208、164、79 题。
- QASPER 对每份可回答标注独立匹配，将段落内部换行替换为空格并去除首尾空白。整组证据须非空且每段均能唯一匹配正文段落。按标注顺序选择第一组有效证据作真值展开，保留其余有效组用于检索评分。共 1,221 题符合条件。

#### 统一指标与产物

每批写入 `details.rank<N>.jsonl`。所有进程结束后按原序合并为 `details.jsonl`，同时写出 `summary.json` 和 `qualitative.md`。`evidence_sets` 保存所有有效块集合，`evidence_chunks` 为真值展开采用的集合。块号从 0 开始，取与证据字符区间重叠的全部块。同一块只展开一次。无有效标注时跳过真值展开及对应 Judge，零展开和自主展开仍照常评分。

- **质量与效率**。各模式报告任务分数、Confidence、Margin 和最终 ECR。自主与真值展开报告平均展开块数，自主展开另报平均展开轮数。零轮自主作答仍含 latent 前缀。各模式以实际评分题数为分母，`on_gold` 在仅部分题目有证据时保存同题对照。
- **停机**。逐题记录 `adaptive_expand_expansions`、`adaptive_expand_halt_probs` 和 `adaptive_expand_stop_reason`。汇总 `adaptive_expand_by_round` 的 `halt_rate` 为本轮 `m9_stops / decisions`，分母仅含可继续且 M9 决策生效的题。`stop_fraction` 为本轮结束题数 `stops` 除以全部题数，包含被迫终止。默认 R0–R3 可决策，R0–R4 均可结束。无决策时停机率留空。`adaptive_expand_stop_counts` 按原因计数。
- **证据**。按逐题展开块并集计算召回率、精确率和完整覆盖率，再对有效题求平均。多组标注取召回率最高的一组，并列取第一组。覆盖任一完整集合即算全覆盖。缺证据时三项均为空，未展开时精确率为空。各指标的 `_samples` 记录有效题数。
- **补充 Judge**。四套评估均默认调用对应 benchmark 的裁判规则。同一题预测文本相同只评一次。推理与评分分开调度时加 `--no-llm-as-judge`，之后运行 `bash "$scripts/eval_qa_judge.sh" --run-dir <结果目录>`，中断续评时加 `--resume`。评估结果保存到 `$run/eval/global_step_<step>/<结果目录名>/`。
- **复用判定**。独立评分可以用 `--reuse-judge-from` 指定一个或多个已评分目录。仅复用裁判模型、提示、参数、来源、题号、问题、参考答案和预测文本完全一致的判定，LoCoMo 还需类别一致。来源间正误冲突时重新判分。`judge_summary.json` 的 `judge_cache` 按同题去重的预测统计复用、冲突和待请求数。续评时保留原来源及顺序。
- **裁判渠道**。`eval_qa.sh` 和 `eval_qa_judge.sh` 默认使用无后缀配置。加 `--judge-provider official` 可选用 `OPENAI_API_KEY_OFFICIAL` 和 `OPENAI_BASE_URL_OFFICIAL`。切换渠道补评时运行 `bash "$scripts/eval_qa_judge.sh" --run-dir "$result_dir" --resume --judge-provider official`，只对缺失判定发起请求。`judge_details.jsonl` 中的 `judge_provider` 记录该题新请求使用的渠道。[配置规则](../../../../benchmarks/README.md#裁判-api-渠道)

### 4.8 停机策略对比

Stage B 和 C 的 `--compare-halting` 只运行三组自主展开，用来判断首轮停机是否过早，以及继续展开能否进一步改善作答。每题共享一次粗编码和 KV 预填，三组依次从空展开集合和初始问题前缀开始。真值证据只用于评分。

| 策略 | 何时采纳 M9 的停机信号 |
| --- | --- |
| `adaptive_expand` | 每轮按 checkpoint 的阈值判定，首轮即可作答 |
| `force_first` | 首轮强制尝试展开，从第二轮起按原阈值判定 |
| `ignore_halt` | 全程忽略 M9，由选块约束和轮数上限决定何时作答 |

三组均按 M8 选块，保留每轮上限、累计概率阈值和总预算。读完全部块或没有可选块时提前作答。Dense Hard 的 `max_rounds=5` 包含最终作答，最多实际展开 4 轮。

以下命令在 MuSiQue 原版 2,417 题上诊断 Dense Hard 的第 1,000 步 checkpoint，沿用官方候选顺序和默认 Judge。

```bash
run=artifacts/v3-3-1/mean-pool_cr8-r64-bs64-s1000_stage-c-dense-hard_sft_20261214
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,3,5,7 LWM_ALLOWED_PHYSICAL_GPUS=1,3,5,7 \
  bash src/latent_working_memory/v3_3_1/scripts/eval_qa.sh \
  --checkpoint "$run/train/checkpoints/global_step_1000" \
  --data data/benchmarks/musique/musique_ans_v1.0_dev.jsonl \
  --compare-halting --max-tokens 32768 --max-new-tokens 32 --batch-size 16
```

诊断目录在默认数据集名或 `--output-id` 后追加 `_halting`。上例写入 `$run/eval/global_step_1000/musique_dev_halting/`，与常规看板结果分开。Judge 分开调度和续评方式同上节，`--run-dir` 指向诊断目录。

- `details.jsonl` 和 `qualitative.md` 按题并列答案、展开轨迹和实际决策轮的 M9 停机概率。结束原因包括 M9 主动停机（`m9`）、读完全部块（`all_expanded`）、没有可选块（`no_selection`）和达到轮数上限（`round_limit`）。
- `summary.json` 沿用自主展开指标，另统计各策略的停机原因。在强制忽略 M9 的轮次，`<策略>_by_round` 中的主动停机率为空。
- `judge_summary.json` 按总体、来源和跳数报告 Judge 准确率。两种干预均以本次 `adaptive_expand` 为基准，`judge_gains` 和 `judge_losses` 分别统计同题由错转对和由对转错的题数。

### 4.9 首轮停机长度对照

指定 Stage C Dense Hard 的 checkpoint 后，脚本从其 `training.run.init_checkpoint` 读取对应的 Stage B 权重。以下命令对比 Dense Hard 第 1,000 步与 Stage B 第 1,600 步。两者使用相同的基座、分块、控制器配置和停机阈值。每题每档只计算首轮 M9，跳过路由选块、答案生成和 Judge。

```bash
run=artifacts/v3-3-1/mean-pool_cr8-r64-bs64-s1000_stage-c-dense-hard_sft_20261214
CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/v3_3_1/scripts/eval_halting_length.sh \
  --checkpoint "$run/train/checkpoints/global_step_1000" \
  --samples 400 --seed 42 --batch-size 8
```

默认从 `data/benchmarks/musique/musique_ans_v1.0_dev.jsonl` 中保留正文短于 4,096 token 的题，按 2、3、4 跳所占比例抽取 400 题。两阶段及五档共用题目和输入，抽样与显卡数量无关。原版保留官方全部候选段落及其顺序，沿用常规评估的分块和问题提示。

脚本从 `data/v3-3-1/musique-dev-ext/dev.jsonl` 的新增干扰段中按标题去重建池。每题用种子和题目 ID 无放回抽取，排除与原候选同名的段落，以及标题或正文中匹配规范化答案或别名的段落。追加文本从新块开始，保留原版末块。

各档使用同一条追加序列的前缀，正文总长分别为 4,096、8,192、16,384 和 32,768 token，不计系统提示与问题。追加部分按 512 token 切块，档位边界单独结束一块，末尾可能截断干扰段。

上例结果写入 `$run/eval/global_step_1000/musique_dev_halting_length/`。`details.jsonl` 每题一行，保留官方行号、ID，各档正文长度、块数以及两阶段的 `halt_prob` 和 `halt`。`summary.json` 按总体和跳数汇总概率均值、中位数及首轮停机率。`halt_to_continue` 和 `continue_to_halt` 以各自阶段的原版为基准，统计同题判断发生变化的两个方向。

这个对照测量在官方输入末尾追加干扰文本后的变化。正文长度、干扰内容和原始证据到问题的距离都会随之改变，解释结果时需保留这一区别。

### 4.10 停机阈值与展开预算联合诊断

`eval_qa.sh --halting-grid` 复用第 4.7 节的两种 MuSiQue 输入。每题按 M8 的原始选块规则一直展开到上限、读完全部块或无块可选。M9 只记录停机概率。同一轮决策和作答共享上下文 KV，生成的答案不带入下一轮。R0 在第一次展开前使用自主循环的隐状态作答，与常规 `zero_expand` 的输入不同。

两种在线收益 Stage B 的 `max_rounds=5` 包含最终作答。默认将阈值 0.05、0.1、0.2、0.3、0.4、0.5 与最多展开 1、2、3、4 轮交叉组合。每题在预算内首次满足 `p_stop >= 阈值` 时作答，否则取预算上限或更早的自然终点。另有 0–4 轮忽略 M9 的对照（`off`），共 29 组。改变 M8 选块规则需要重新推理。

以下命令将 GPU 推理与 Judge 分开运行。诊断目录追加 `_halting_grid`，与常规评估和三策略对照分开。

```bash
run=artifacts/v3-3-1/mean-pool_cr8-r64-bs64-s1600_stage-b_online-gain_20261218
out="$run/eval/global_step_1600"
scripts=src/latent_working_memory/v3_3_1/scripts
for data in data/benchmarks/musique/musique_ans_v1.0_dev.jsonl data/v3-3-1/musique-dev-ext/dev.jsonl; do
  CUDA_VISIBLE_DEVICES=0,1 bash "$scripts/eval_qa.sh" \
    --checkpoint "$run/train/checkpoints/global_step_1600" --data "$data" \
    --halting-grid --max-tokens 32768 --max-new-tokens 32 --batch-size 8 --no-llm-as-judge
done

bash "$scripts/eval_qa_judge.sh" --run-dir "$out/musique_dev_halting_grid" \
  --reuse-judge-from "$out/musique_dev" "$out/musique-dev-ext"
bash "$scripts/eval_qa_judge.sh" --run-dir "$out/musique-dev-ext_halting_grid" \
  --reuse-judge-from "$out/musique-dev-ext" "$out/musique_dev" "$out/musique_dev_halting_grid"
```

每题相同预测只评一次。`--reuse-judge-from` 按给定顺序读取已完成的 QA 评分，核对 Judge 模型、提示和参数，仅复用来源、ID、问题、参考答案及预测文本完全相同的判定。续评时保留原参数并加 `--resume`。没有既有评分时可省略 `--reuse-judge-from`。

`details.jsonl` 与 `qualitative.md` 保存逐题轨迹和各可达轮次的答案。`summary.json` 的 `overall.policies` 汇总 EM、F1、ECR、平均展开轮数和块数、证据召回、各轮 M9 主动停机率与最终停机分布（`by_round`）、到达预算上限的比例和结束原因。读完全部块与达到上限可以同时发生，结束原因优先记为 `all_expanded`。`judge_summary.json` 增加 Judge 准确率，以及相对原策略（阈值 0.5、最多 4 轮）同题由错转对、由对转错的题数。两份汇总也按来源和跳数分组。

以下命令直接查看两组结果。可追加 `--thresholds 0.01 0.025 0.05 0.075` 在 CPU 上重新汇总，始终保留 checkpoint 原阈值。不调用模型或 Judge，也不修改原文件。

```bash
uv run -m latent_working_memory.v3_3_1.evaluation.halting_grid \
  --run-dir "$out/musique_dev_halting_grid" "$out/musique-dev-ext_halting_grid"
```

### 4.11 第三版 B/C 等 ECR 对照

固定第三版 Stage C Dense Hard 的自主展开结果，在每个 benchmark 上单独调整配对模型（B 或 C-1）的 M9 阈值。比较全量同题的平均 ECR，保留 M8 选块规则、最多四轮展开、生成预算和评分协议。阈值只用轨迹和实际上下文长度选取，不以正确率或证据标注选参。它用于本次评估集上的诊断。

#### 生成计划

`plan` 在 CPU 上读取配对两组和同预算 Vanilla 基线的正式评估目录，核对 checkpoint 关系、题目、参考答案及 Judge 设置。平均 ECR 的相对差距按 `abs(待匹配组 / C - 1)` 计算。差距已在 0.5% 内时沿用原阈值。其他情况按每个可达停机点的实际 token 长度计算 ECR，扫描停机概率断点，取平均 ECR 最接近 C 的阈值。同一概率同时生效。无法满足容差时直接报错。

- 待匹配组 ECR 偏低时，降低阈值让模型提前停机。按原始行号和种子在 CPU 上重建分块，利用保存的展开前缀完成匹配。
- 待匹配组 ECR 偏高时，提高阈值让模型继续展开。`plan` 将 `threshold`、`matched_ecr`、`changes` 留空。`replay` 先在 GPU 上复原原停机前缀，用同一 checkpoint 继续运行 M8 和 M9，不生成答案。到达下一轮要求阈值严格大于此前所有停机概率的最大值，扫描这些断点后回写计划。

下面的 Bash 命令使用第三版四套结果。`--reuse-judge-from` 可选，示例额外复用第二版 B 和 MuSiQue 全文 128 tokens 的判定。MuSiQue 的对照基线始终采用 `--full-context` 指定的 32 tokens 结果。

```bash
scripts=src/latent_working_memory/v3_3_1/scripts
root=artifacts/v3-3-1
b=$root/mean-pool_cr8-r64-bs64-s1600_stage-b_continuous-gain_80k-batched_20261219/eval/global_step_1600
c=$root/mean-pool_cr8-r64-bs64-s1000_stage-c-dense-hard_continuous-gain_40k-batched_20261220/eval/global_step_1000
old=$root/mean-pool_cr8-r64-bs64-s1600_stage-b_online-gain_20261218/eval/global_step_1600
fc=artifacts/baselines/vanilla/eval/Qwen3-4B-Instruct-2507
out=$root/compare/continuous-gain_equal-ecr_b1600-c1000
for ds in musique_dev musique-dev-ext locomo qasper_test; do
  reuse=("$old/$ds")
  if [[ $ds == musique* ]]; then
    reuse+=("$fc/${ds}_gen128")
  fi
  CUDA_VISIBLE_DEVICES="" bash "$scripts/eval_equal_ecr.sh" plan \
    --stage-b "$b/$ds" --stage-c "$c/$ds" --full-context "$fc/$ds" \
    --run-dir "$out/$ds" --reuse-judge-from "${reuse[@]}"
done
```

每套评估使用独立空目录。`plan.json` 保存目标与匹配 ECR、阈值、来源和停机轮改变的题号、目标轮次及 ECR。`changes` 为空时，下一步只合并结果，无需 GPU。

#### 只重放受影响的题目

```bash
for ds in musique_dev musique-dev-ext locomo qasper_test; do
  CUDA_VISIBLE_DEVICES=0,1 bash "$scripts/eval_equal_ecr.sh" replay --run-dir "$out/$ds"
done
```

`replay` 默认沿用待匹配组的每卡批量，可用 `--batch-size` 调整。发生重放时，`plan.json` 会记录实际使用的 `replay_batch_size`。按计划选定的 M8 轨迹逐轮重建 latent，只在新停机轮生成一次。R0 保留自主循环的 latent 前缀。LoCoMo 和 QASPER 按文档分卡，文档内共享预填结果。`replayed.jsonl` 保存已全部生成的增量答案。合并中断后可重新执行 `replay` 复用该文件。

`details.jsonl` 按待匹配组原顺序保留全量结果和匹配到的 Judge 判定。`summary.json` 的 `judge_cache` 报告复用数、冲突数和待请求数。答案与原自主展开相同时保留待匹配组原判。新答案只复用相同评分协议、来源、题号、问题、参考答案和预测文本的判定，LoCoMo 还核对类别。多个来源的正误判定冲突时标记 `judge_conflict` 并重新判分。

#### 补评并查看对照

```bash
for ds in musique_dev musique-dev-ext locomo qasper_test; do
  bash "$scripts/eval_qa_judge.sh" --run-dir "$out/$ds" --resume --judge-provider official
done
```

异机评分只需同步各诊断目录的 `summary.json` 和 `details.jsonl`。在已有评分的机器上用 `--resume` 续评，将 `judge_config.json`、`judge_details.jsonl`、`judge_summary.json` 回传同一诊断目录。全部命中缓存时也执行评分命令以生成对照表，此时无需 API 凭据，也不会发出请求。

`judge_summary.json` 的 `comparison.scores` 合并全文、原 B、等 ECR 的 B 和原 C。`comparison.vs_matched_b` 以等 ECR 的 B 为参照，分别统计切换到原 B、原 C 时由错转对、由对转错的题数及 Judge 差值。各轮 `halt_rate` 只统计有决策权的样本，R4 展示全量结束占比。诊断结果与正式 QA 目录分开保存。

#### C 与 C-1 配对

`--stage-c1` 与 `--stage-b` 二选一。用 C-1 时额外核对两组的 Stage B 初始化、训练参数和 checkpoint 步数。第三版 C 和 C-1 均评估第 1,000 步，按 §4.7 表格顺序，每卡批量依次为 22、9、12、15，生成上限为 32、32、50、128 tokens。两组共用种子、分块、读入方式和 Judge 协议。

以下命令沿用上面的 `scripts`、`root`、`b`、`c` 和 `fc`。对每套题固定原 C，只按平均 ECR 选择 C-1 的停机阈值。之后用新的 `out` 运行上面的重放与补评命令，重放默认沿用 C-1 的每卡批量。

```bash
c1=$root/mean-pool_cr8-r64-bs64-s1000_stage-c-c1-frozen-comp_continuous-gain_40k-batched_20261221/eval/global_step_1000
out=$root/compare/continuous-gain_equal-ecr_c1000-c1-1000
for ds in musique_dev musique-dev-ext locomo qasper_test; do
  CUDA_VISIBLE_DEVICES="" bash "$scripts/eval_equal_ecr.sh" plan \
    --stage-c1 "$c1/$ds" --stage-c "$c/$ds" --full-context "$fc/$ds" \
    --run-dir "$out/$ds" --reuse-judge-from "$b/$ds"
done
```

`comparison.scores` 同时给出全文、原 C-1、匹配后的 C-1 和原 C。`comparison.vs_matched_c1.stage_c` 的 `delta` 与 `f1_delta` 分别为 C 减去匹配后 C-1 的 Judge 准确率与 F1 差值。`gains`、`losses` 为从匹配后 C-1 切换到 C 时由错转对、由对转错的题数。等 ECR 只约束每套题的平均值，单题展开量可以不同。

### 4.12 作答对照

在第三版 Stage B 和 Stage C Dense Hard 上分别做 2×2 对照。表中 A、B、C、D 是四种作答条件。每个 checkpoint 都有完整的四格，沿用该 checkpoint 的题目、原始分块、选块轨迹、停机轮和生成预算。

| 最终作答时的上下文 | 带自主轨迹的 latent 前缀 | 只接问题，无 latent |
|---|---|---|
| 自主展开选中的全部原文块 | A，复用自主展开 | B，补评 |
| 仅真值块保留原文，其他块使用粗表示 | C，补评 | D，复用真值展开 |

**筛题**　每个 checkpoint 独立筛选。D 使用的 `evidence_chunks` 必须非空且全部出现在自主展开的轨迹中。`selection` 记录总题数 `total` 和以下五个互斥分组。

| 分组 | 处理 |
|---|---|
| `unannotated` | 无可用真值证据，跳过 |
| `uncovered` | 未完整覆盖任何一组真值证据，跳过 |
| `other_reference_only` | 只覆盖了其他参考标注，跳过。QASPER 有多组标注，C 与 D 必须使用同一组原文 |
| `exact` | 恰好展开真值块，直接复用 B = D、C = A 的答案和判定 |
| `with_extra` | 已收齐且另有展开块，仅补算 B、C |

**重放**　原评估保存了选块序列。按序重建原轨迹的 latent，跳过 M8 选块和 M9 停机决策。B、C 共享粗表示和已预填的原文块，C 只在最后作答时将额外块恢复为粗表示。更早轮次读过的内容仍可能影响 latent。MuSiQue 扩长版沿用原题号和种子，LoCoMo、QASPER 按文档共享预填结果。

#### 生成四格对照

以下命令在原评估所在机器运行。`--source` 指向已完成 Judge 的正式 QA 目录。若要诊断等 ECR 下的 Stage B，可单独把来源换成 §4.11 的结果，保留 `match.stage_b` 指向的原目录以复用 D，并指定新的输出目录。

```bash
set -e
scripts=src/latent_working_memory/v3_3_1/scripts
root=artifacts/v3-3-1
b=$root/mean-pool_cr8-r64-bs64-s1600_stage-b_continuous-gain_80k-batched_20261219/eval/global_step_1600
c=$root/mean-pool_cr8-r64-bs64-s1000_stage-c-dense-hard_continuous-gain_40k-batched_20261220/eval/global_step_1000
old=$root/mean-pool_cr8-r64-bs64-s1600_stage-b_online-gain_20261218/eval/global_step_1600
fc=artifacts/baselines/vanilla/eval/Qwen3-4B-Instruct-2507
matched=$root/compare/continuous-gain_equal-ecr_b1600-c1000
out=$root/compare/continuous-gain_answer-ablation_b1600-c1000
for ds in musique_dev musique-dev-ext locomo qasper_test; do
  for stage in stage_b stage_c; do
    src=$b
    other=$c
    if [[ $stage == stage_c ]]; then
      src=$c
      other=$b
    fi
    reuse=("$other/$ds" "$matched/$ds" "$old/$ds" "$fc/$ds")
    if [[ $ds == musique* ]]; then
      reuse+=("$fc/${ds}_gen128")
    fi
    CUDA_VISIBLE_DEVICES=0,1 bash "$scripts/eval_answer_ablation.sh" \
      --source "$src/$ds" --run-dir "$out/$stage/$ds" --reuse-judge-from "${reuse[@]}"
  done
done
```

每个目录首次运行需为空。推理中断后，在对应命令加 `--resume`，按 `plan.json` 核对来源并复用 `batches/` 中已完成的批次。每卡批量默认沿用原评估，可用 `--batch-size` 调整。`details.jsonl` 记录原题号 `source_index`、轨迹、额外块及四格答案。`summary.json` 记录筛选分布、自动评分和 Judge 预计用量。

#### 复用判定并补评

原 A、D 的判定保持不变。可选的 `--reuse-judge-from` 指定其他已评分目录。只匹配 Judge 设置、数据来源、题号、问题、参考答案及预测文本完全一致的结果，LoCoMo 还需类别一致。B、C 与 A 或 D 同答案时优先沿用原判，候选判定正误冲突时交给 Judge。相同题目的 B、C 输出一致时最多请求一次。

异机评分只需按原目录结构复制 `summary.json` 和 `details.jsonl`。下例在 Mac 上用官方 API 先评 Stage B，再让 Stage C 复用 Stage B 刚补齐的结果。全部命中缓存时也执行评分命令生成汇总，此时无需 API 凭据。

```bash
set -e
scripts=src/latent_working_memory/v3_3_1/scripts
out=artifacts/v3-3-1/compare/continuous-gain_answer-ablation_b1600-c1000
for ds in musique_dev musique-dev-ext locomo qasper_test; do
  bash "$scripts/eval_qa_judge.sh" --run-dir "$out/stage_b/$ds" --resume --judge-provider official
  bash "$scripts/eval_qa_judge.sh" --run-dir "$out/stage_c/$ds" --resume --judge-provider official \
    --reuse-judge-from "$out/stage_b/$ds"
done
```

将各目录的 `judge_config.json`、`judge_details.jsonl`、`judge_summary.json` 回传原目录。`judge_cache` 统计复用的作答数、冲突数及去重后待评分的答案数，`judge_requests` 为实际补评的答案数。

#### 结果解读

优先看 `judge_summary.json` 的 `by_expansion.with_extra`。`overall` 包含 `exact`，后者适合单独看 latent 的影响。`scores` 给出四格的 Judge、F1、ECR 和适用的 EM。`paired` 记录各对照中由错转对和由对转错的题数。`effects` 按分数相减，正值表示对应操作后得分提高。

| 对照 | 含义 |
|---|---|
| `B-A`、`D-C` | 在全部选中块、仅真值块两种视图下移除 latent。`remove_latent` 为两项均值 |
| `C-A`、`D-B` | 保留、不保留 latent 时将额外块恢复为粗表示。`remove_extra` 为两项均值 |
| `interaction` | `(D-C) - (B-A)`，衡量额外展开块是否改变了移除 latent 的效果 |

额外块可能含有未标注的有用信息。对照衡量最终读取方式的影响，无法单独确定哪一轮的 latent 更新或训练损失导致了差异。跨阶段比较同题效果时，用 `source` 和 `id` 取交集，并同时报告两阶段各自的覆盖样本量。

### 4.13 第三版 Stage B 的 Block Prefill 对照

读取第 1,600 步已完成 Judge 的正式 QA 目录。按原始题号和 `evidence_chunks` 配对所有有真值展开的题，QASPER 固定原评估实际采用的那一组标注。P0 直接复用 `gold_expand` 的答案、自动指标和判定。P1–P6 共用原分块、问题、系统提示、解码器 LoRA 和贪心解码预算。所有组均无 latent，不运行选块或停机。原自主轨迹仅用于事后分组。

| 条件 | 保留的记忆 | 原文块预填时可见的前文 | 粗块预填时可见的前文 |
|---|---|---|---|
| P0 | 真值原文与其余粗块 | 无 | 无 |
| P1 | 同 P0 | 之前的原文块 | 无 |
| P2 | 同 P0 | 之前的粗块 | 无 |
| P3 | 同 P0 | 之前的全部记忆块 | 无 |
| P4 | 同 P0 | 之前的全部记忆块 | 之前的全部记忆块 |
| P5 | 仅真值块原文 | 无 | 无粗块 |
| P6 | 同 P5 | 之前的全部原文块 | 无粗块 |

块内始终采用因果注意力。P1–P4 不压缩被跳过的块所占的位置间隔。P4 使用原始粗向量，对全部记忆块做因果预填，每个粗块的临时 sink 只在本块生效。P5、P6 按正文顺序紧凑排列原文块，保留每个原文块的起止边界。七组均独立预填系统提示与记忆起始标记，问题后缀读取系统提示和整个保留视图。ECR 的分子为原始全文长度，分母按实际保留长度计入系统提示和记忆边界。程序逐题核对 P0–P4 的 ECR 相同、P5 与 P6 的 ECR 相同。

| 正式 QA 目录 | 有效题数 / 总数 | 每卡批量 | 最大生成 tokens |
|---|---:|---:|---:|
| `musique_dev` | 2,417 / 2,417 | 20 | 32 |
| `musique-dev-ext` | 2,417 / 2,417 | 9 | 32 |
| `locomo` | 1,527 / 1,540 | 10 | 50 |
| `qasper_test` | 1,221 / 1,451 | 12 | 128 |

在原评估所在机器运行。数据路径、样本上限、种子、32,768 tokens 上下文上限、每卡批量及生成上限均读取原记录。GPU 推理使用 BF16、FlashAttention 2，核对原评估的精度和注意力后端。独立目录首次运行须为空。推理中断时给对应命令加 `--resume`，只复用与原计划一致且已完成全部条件的批次。

```bash
set -euo pipefail
scripts=src/latent_working_memory/v3_3_1/scripts
root=artifacts/v3-3-1
b=$root/mean-pool_cr8-r64-bs64-s1600_stage-b_continuous-gain_80k-batched_20261219/eval/global_step_1600
out=$root/compare/continuous-gain_block-prefill_b1600
for ds in musique_dev musique-dev-ext locomo qasper_test; do
  CUDA_VISIBLE_DEVICES=0,1 bash "$scripts/eval_block_prefill.sh" \
    --source "$b/$ds" --run-dir "$out/$ds"
done
for ds in musique_dev musique-dev-ext locomo qasper_test; do
  bash "$scripts/eval_qa_judge.sh" --run-dir "$out/$ds" --resume --judge-provider official
done
```

推理或补评可用 `--reuse-judge-from` 增加同协议评分来源。预测与同题 P0 完全相同时沿用原判。其他预测按 §4.7 核对来源并去重，冲突时重判。异机补评的同步方式见 §4.11。

`plan.json` 记录原评估与输入设置，`details.jsonl` 用 `source_index` 保留原题号。`summary.json` 和 `judge_summary.json` 在 `overall.scores` 逐组汇总，`effects` 中的差值按前者减后者计算，`paired` 报告预测文本变化数及评分后的错转对、对转错题数。优先看 `P1-P0`、`P2-P0`、`P4-P3` 和 `P6-P5`。`by_evidence_blocks.single` 中的 P1 对 P0、P6 对 P5 是单块负对照。`by_coverage.covered` 单列原自主轨迹收齐指定真值块的题。P5 与 P0 同时改变背景内容和位置跨度，解读时需考虑两者的影响。

### 4.14 第三版 Stage A 的 DAT 对照

[联合评估](../evaluation/dat.py)依次加载 Baseline、DAT-Random 和 DAT-Mixed 的 Stage A 最终 checkpoint。每套 benchmark 指定同一个已评分的连续收益 Stage B 正式 QA 目录。沿用原题号、排段与分块、系统提示、问题、原位展开、Block Prefill、每卡批量、生成上限和评分协议。编码批量和原文 KV 缓存上限读取 Stage B checkpoint，当前为 80 和 12。GPU 推理使用 BF16 和 FlashAttention 2。

| 对照 | 展开内容 | 纳入条件 |
| --- | --- | --- |
| 常规阅读 | `zero_expand` 全粗表示、`gold_expand` 只展开指定真值块 | 全题做零展开，有可定位标注才做纯真值 |
| 固定干扰 | `random_k`、`bm25_k` 在指定真值外加 2、4、8 个原文块 | 加 `--fixed-interference`，每档只纳入剩余预算足够的标注题 |
| 真实回放 | `replay` 取 Stage B 默认阈值下各轮新增块的并集，直接作答，无 latent | 全题，包括未收齐和无标注题 |

三组共用同一题的块集合。固定干扰以原评估种子加原题号初始化随机数，沿用 [DAT 的预算和 BM25 采样规则](../README.md#dat-干扰增强训练)。真值沿用正式 QA 的第一组可定位证据。额外块指该组之外的块，其中可能包含其他有效证据。逐题记录展开块号、原文 token 数和 ECR。合并时检查三模型的展开内容及用量一致，并对照 Stage B 核对零展开、纯真值和真实回放的 ECR。

以下示例在四套数据上做常规阅读和真实回放，在 MuSiQue 扩长版和 LoCoMo 增加固定干扰。两套数据分别有 2,001 和 1,486 道题可同时比较全部档位。

```bash
set -euo pipefail
scripts=src/latent_working_memory/v3_3_1/scripts
root=artifacts/v3-3-1
a=$root/mean-pool_cr8-r64-bs64-s1500_stage-a_20261208
dat=$root/mean-pool_cr8-r64-bs64_dat-112k_20261222_stage-a
b=$root/mean-pool_cr8-r64-bs64-s1600_stage-b_continuous-gain_80k-batched_20261219/eval/global_step_1600
out=$root/compare/dat_stage-a_a1500-b1600
for ds in musique_dev musique-dev-ext locomo qasper_test; do
  extra=()
  if [[ $ds == musique-dev-ext || $ds == locomo ]]; then
    extra+=(--fixed-interference)
  fi
  CUDA_VISIBLE_DEVICES=0,1 bash "$scripts/eval_dat.sh" \
    --source "$b/$ds" --baseline "$a" --random "${dat}_random" --mixed "${dat}_mixed" \
    --run-dir "$out/$ds" "${extra[@]}"
done
for ds in musique_dev musique-dev-ext locomo qasper_test; do
  bash "$scripts/eval_qa_judge.sh" --run-dir "$out/$ds" --reuse-judge-from "$b/$ds"
done
```

推理、Judge 分别支持在原命令上加 `--resume`。推理按模型和完整批次恢复。同题同模型的相同输入只生成一次。Judge 跨模型、跨条件合并同题相同预测，可从指定目录复用相同协议的判定，冲突时重新评分。

[配对统计](../evaluation/dat_scoring.py)随推理和 Judge 分别写入 `summary.json` 和 `judge_summary.json`。

- `overall.conditions` 按各条件有效题报告三模型的 F1、ECR、MuSiQue 的 EM 和评分后的 Judge 准确率。`paired` 按前者减后者比较 Random 与 Baseline、Mixed 与 Baseline、Mixed 与 Random。Judge 另报错转对和对转错题数。
- `vs_zero_expand` 报告纯真值相对零展开的变化。`vs_gold_expand` 在同一批标注题上比较当前输入与纯真值。跨档曲线使用 `common_fixed` 的共同题集，同时查看绝对分和相对纯真值的变化。
- `by_replay_coverage` 区分指定证据收齐、仅其他证据组收齐、未收齐和无标注。`covered_with_extra` 单列收齐指定证据且有额外块的题，`by_replay_extra` 在收齐指定证据的题中按 0、1–2、3–5、6+ 个额外块分层。
- F1 和 Judge 差值用 10,000 次配对 bootstrap 估计 95% 区间。MuSiQue 按题重采样，LoCoMo 按对话、QASPER 按论文整组重采样，分数逐题等权。
