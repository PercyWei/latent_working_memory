# 20261202_v3.3.1 运行指南

创建时间：20261202 20:18:00 Asia/Shanghai

最后修订时间：20261205 00:05:00 Asia/Shanghai

计算协议与各阶段模块分工见[包说明](../README.md)，各阶段数据构造逻辑见[数据构造说明](../preparation/README.md)，正式配置模板位于 [`configs/v3_3_1/`](../../../../configs/v3_3_1/)。所有命令从项目根目录执行，环境配置见[主环境与开发](../../../../README.md#主环境与开发)；GPU 任务须显式设置 `CUDA_VISIBLE_DEVICES`（默认限制为物理卡 `0,1`，改用其他卡组时须同步设置 `LWM_ALLOWED_PHYSICAL_GPUS`）。

`train.sh` 依据配置顶层的 `stage` 启动，默认读取 `configs/v3_3_1/stage0.json`。运行前设置 `model_name_or_path` 与 `training.data` 中的样本路径。`--run-id` 和 `--init-checkpoint` 分别覆盖 `training.run.run_id` 与 `training.run.init_checkpoint`，`--swanlab-group` 和 `--swanlab-tag` 分别覆盖 `training.swanlab.group` 与追加 `training.swanlab.tags`，Stage 0 从基座开始训练。续训从已有运行计划读取配置。

---

## 1. 脚本总览

| 脚本 | 对应模块 | 职责 |
| :--- | :--- | :--- |
| `prepare_corpus.sh` | `preparation.corpus` | 以 `prepare-sources` 抽样 FineWeb 与 Wikipedia 源数据，以 `prepare-instruct` 生成并切分通用指令数据（`instruct`），以 `split-lm` 和 `split-qa` 切分长文与问答数据 |
| `prepare_stage0.sh` | `preparation.stage0` | 构造 Stage 0 通用交错续写与重构语料（`lm.jsonl`） |
| `prepare_qa_pool.sh` | `preparation.qa_pool` | 组装多跳 QA 段落级证据与同源维基硬/随机干扰段，支持构造 MuSiQue 扩长评测集 |
| `prepare_loo.sh` | `preparation.loo` | 冻结教师短上下文 `Pure-LOO` 离线归因（多卡自动 `torchrun` 分片并合并） |
| `prepare_bucket.sh` | `preparation.bucketing` | 使用 Stage 0 或 Stage A checkpoint 做零展开 Hard/Easy 分桶（多卡自动 `torchrun` 分片并合并），可选生成 `E-CoT` 轨迹 |
| `train.sh` | `training.run` | 启动或恢复 Stage 0 → A → B / B-Explicit → C 多卡分布式训练 |
| `eval_lm.sh` | `evaluation.lm` | 对 Stage 0 checkpoint 独立评估 LM 指标并保存 AE 重构样例 |
| `eval_qa.sh` | `evaluation.qa` | 对 Stage 0 checkpoint 独立评估因果视图与预填充视图的零展开 QA 并保存生成样例 |

---

## 2. 数据目录布局

基座模型默认下载到 `~/models/Qwen3-4B-Instruct-2507`。原始下载保存在 `data/raw/`，公共评估集由 [公共 Benchmark 数据准备](../../../../benchmarks/README.md) 统一下载至 `data/raw/` 并在 `data/benchmarks/` 下建立相对软链接。通用清洗结果写入 `data/processed/`，v3.3.1 专用数据写入 `data/v3-3-1/`。

`data/raw/musique/musique_ans_v1.0_dev.jsonl` 的 2,417 题专供正式评估与构造 `MuSiQue-dev-ext`，严禁入训。

```text
data/
├── raw/                                      # 原始下载（上游只读文件与素材）
│   ├── fineweb/sample/10BT/                  # FineWeb Parquet 分片
│   ├── wikipedia-en-20231101/20231101.en/    # Wikipedia Parquet 分片
│   ├── musique/
│   │   ├── musique_ans_v1.0_train.jsonl      # MuSiQue-Ans train
│   │   └── musique_ans_v1.0_dev.jsonl        # MuSiQue-Ans dev（正式评估与 dev-ext 唯一源文件）
│   ├── hotpotqa/hotpot_train_v1.json         # HotpotQA train
│   ├── 2wikimultihopqa/train.parquet         # 2WikiMultihopQA train
│   ├── pwc/PwC_train.jsonl                   # PwC 短阅读问答
│   ├── longmemeval/
│   │   ├── longmemeval_s_cleaned.json        # LongMemEval-S
│   │   └── longmemeval_oracle.json           # LongMemEval-Oracle
│   └── locomo/locomo10.json                  # LoCoMo 原始 JSON
├── benchmarks/                               # 公共 benchmark 评估入口
│   ├── musique/musique_ans_v1.0_dev.jsonl -> ../../raw/musique/musique_ans_v1.0_dev.jsonl
│   ├── longmemeval/
│   │   ├── longmemeval_s_cleaned.json -> ../../raw/longmemeval/longmemeval_s_cleaned.json
│   │   └── longmemeval_oracle.json -> ../../raw/longmemeval/longmemeval_oracle.json
│   └── locomo/locomo10.json -> ../../raw/locomo/locomo10.json
├── processed/                               # 通用清洗结果
│   ├── hotpotqa/train.jsonl
│   └── 2wikimultihopqa/train.jsonl
└── v3-3-1/                                   # v3.3.1 专用数据
    ├── sources/
    │   ├── fineweb.jsonl                     # 默认至多 30,000 篇长文
    │   └── wikipedia.jsonl                   # 默认至多 15,000 篇文章
    ├── stage0-all/lm.jsonl                   # 切分前的 Stage 0 通用长文数据
    ├── train/
    │   ├── lm.jsonl                          # Stage 0 通用长文训练集
    │   └── instruct.jsonl                    # 通用指令训练集
    ├── dev/
    │   ├── lm.jsonl                          # Stage 0 通用长文验证集
    │   └── instruct.jsonl                    # 通用指令验证集
    ├── test/lm.jsonl                         # Stage 0 独立 LM 测试集
    ├── gold-all/qa.jsonl                     # 划分前的扩长 Gold QA 数据
    ├── gold/qa.jsonl                         # 扩长 Gold QA 训练集（扣除 held-out）
    ├── multihop-gold-heldout/qa.jsonl         # 扩长 Gold QA 验证集
    ├── musique-dev-ext/qa.jsonl               # 正式评测用 MuSiQue-dev-ext（16K–32K）
    └── <variant>/
        ├── {train,dev}/qa.jsonl              # 按模型变体与压缩倍率独立分桶
        └── ecot/{train,dev}/qa.jsonl         # 可选：含 E-CoT 轨迹的分桶结果
```

---

## 3. 完整数据准备流程

下表汇总各阶段所需的数据产物与对应步骤，可按当前要运行的阶段按需准备：

| 阶段与任务 | 所需数据产物 | 对应步骤 |
| :--- | :--- | :--- |
| Stage 0（训练与在线验证） | `data/v3-3-1/{train,dev}/lm.jsonl` | `3.1（基座 + Stage 0 语料）→ 3.2（源数据）→ 3.3（Stage 0）` |
| Stage 0（独立 LM 评估） | `data/v3-3-1/test/lm.jsonl` | `3.4（独立 LM 测试集）` |
| Stage 0（独立零展开 QA 评估） | `data/v3-3-1/multihop-gold-heldout/qa.jsonl` 或 `data/v3-3-1/musique-dev-ext/qa.jsonl` | `3.3（扩长多跳 QA 数据）` 或 `3.4（MuSiQue-dev-ext 扩长评测集）` |
| Stage A（训练与在线验证） | 复用 `{train,dev}/lm.jsonl`，新增 `{train,dev}/instruct.jsonl` 与 `<variant>/{train,dev}/qa.jsonl` | `3.1（Stage A–C 语料）→ 3.2（通用指令 + QA 清洗）→ 3.3（Stage A–C）→ 4.2（首次分桶）` |
| Stage B / B-Explicit / Stage C | 同 Stage A，建议用 Stage A checkpoint 重跑分桶（E-CoT 分支另存 `ecot/{train,dev}/qa.jsonl`） | `4.3（重跑分桶）` |
| 无标注 / 去标签消融（可选） | `data/v3-3-1/loo.jsonl`（替代 `gold/qa.jsonl` 作为分桶输入） | `3.3（可选：Pure-LOO）` |
| Stage A–C 正式评测 | `data/benchmarks/{musique,longmemeval,locomo}/`、`data/v3-3-1/musique-dev-ext/qa.jsonl` | `3.4（公共 Benchmark 与 MuSiQue-dev-ext）` |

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

#### Stage 0 起必需：抽样 FineWeb 与 Wikipedia 源数据

抽样得到的 FineWeb 与 Wikipedia 文档分别写入 `data/v3-3-1/sources/{fineweb,wikipedia}.jsonl`：

```bash
bash src/latent_working_memory/v3_3_1/scripts/prepare_corpus.sh prepare-sources
```

`--fineweb-limit 30000` 和 `--wiki-limit 15000` 设置抽样上限，`--fineweb-min-chars 8000` 设置 FineWeb 文档的最小字符数，`--seed 42` 控制随机抽样。

#### Stage A–C 起必需：生成通用指令数据

PwC 样本合并正文与指令，按问题与答案去重后写入 `data/v3-3-1/{train,dev}/instruct.jsonl`：

```bash
bash src/latent_working_memory/v3_3_1/scripts/prepare_corpus.sh prepare-instruct
```

`--dev-size 200` 设置通用指令验证集大小，`--max-chars 6000` 限制合并后问题的字符数，`--seed 42` 控制随机划分。

#### Stage A–C 起必需：清洗多跳 QA 训练集

通用清洗处理 HotpotQA 和 2WikiMultihopQA 的全部训练题，将有效记录写入 `data/processed/{hotpotqa,2wikimultihopqa}/train.jsonl`。用法见[数据清洗模块](../../data_preparation/cleaning/README.md)。

```bash
uv run -m latent_working_memory.data_preparation.cleaning
```

### 3.3 构造训练集与验证集

#### Stage 0（及 Stage A–C 零展开阅读）：通用长文数据

输出 `data/v3-3-1/train/lm.jsonl` 与 `data/v3-3-1/dev/lm.jsonl`。`split-lm` 按源文档 ID 留出 5% 用于在线验证，同一文档的所有片段归入同一划分；Stage A–C 的零展开阅读与防塌缩正则继续复用这两份文件。

```bash
bash src/latent_working_memory/v3_3_1/scripts/prepare_stage0.sh \
  --fineweb data/v3-3-1/sources/fineweb.jsonl \
  --wikipedia data/v3-3-1/sources/wikipedia.jsonl \
  --output-dir data/v3-3-1/stage0-all
bash src/latent_working_memory/v3_3_1/scripts/prepare_corpus.sh split-lm \
  --input data/v3-3-1/stage0-all/lm.jsonl \
  --train-output data/v3-3-1/train/lm.jsonl \
  --dev-output data/v3-3-1/dev/lm.jsonl
```

#### Stage A–C：扩长多跳 QA 数据（分桶前基础数据）

输出 `data/v3-3-1/gold/qa.jsonl` 与 `data/v3-3-1/multihop-gold-heldout/qa.jsonl`。扩长前通过 `--max-per-source 20000` 限制各来源的样本数，缩小来源之间的规模差异并控制分桶预算（省略时使用全量输入）；`split-qa` 按来源与问题 ID 留出 300 题用于在线验证，同一组合的所有记录归入同一划分。按模型变体与压缩倍率执行分桶需先有 Stage 0 或 Stage A checkpoint，命令见[第 4 节](#4-分阶段训练与恢复)。

```bash
bash src/latent_working_memory/v3_3_1/scripts/prepare_qa_pool.sh \
  --qa data/raw/musique/musique_ans_v1.0_train.jsonl --source musique \
  --qa data/processed/hotpotqa/train.jsonl --source hotpotqa \
  --qa data/processed/2wikimultihopqa/train.jsonl --source 2wiki \
  --max-per-source 20000 \
  --wikipedia data/v3-3-1/sources/wikipedia.jsonl \
  --output-dir data/v3-3-1/gold-all
bash src/latent_working_memory/v3_3_1/scripts/prepare_corpus.sh split-qa \
  --input data/v3-3-1/gold-all/qa.jsonl \
  --train-output data/v3-3-1/gold/qa.jsonl \
  --dev-output data/v3-3-1/multihop-gold-heldout/qa.jsonl
```

#### 可选（无标注 QA / 去标签消融轨道）：Pure-LOO 离线归因

输出 `data/v3-3-1/loo.jsonl`（多卡下自动 `torchrun` 分片并汇总）；若采用无标注或去标签归因轨道，在分桶时将该文件作为 `--input` 传入。

```bash
CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/v3_3_1/scripts/prepare_loo.sh \
  --input data/v3-3-1/gold/qa.jsonl \
  --output data/v3-3-1/loo.jsonl
```

### 3.4 准备评估数据

评估数据包括公共 benchmark 评估集（由仓库根目录 `benchmarks/` 统一管理，详见[公共 Benchmark 数据准备](../../../../benchmarks/README.md)）和 `v3.3.1` 专属独立评估集：

#### Stage 0：独立 LM 测试集

输出 `data/v3-3-1/test/lm.jsonl`。`prepare_stage0.sh --test` 从原始 Parquet 分片各抽取 500 篇 FineWeb 与 Wikipedia 文档（每篇保留 1 条 `split: "test"` 样本），默认按 FineWeb 文档 ID 与 Wikipedia 归一化标题排除 `sources/` 中的文档，并从按标题预留的 10% Wikipedia 文档中抽样（若使用其他源数据，可重复传入 `--exclude-fineweb` / `--exclude-wikipedia`）。

```bash
bash src/latent_working_memory/v3_3_1/scripts/prepare_stage0.sh --test \
  --output-dir data/v3-3-1/test
```

#### Stage A–C：公共 Benchmark 评估集

下载主评测集 `musique`（2,417 道 dev 题，同时作为 `MuSiQue-dev-ext` 源文件）、`longmemeval`（S / Oracle）与 `locomo` 至 `data/raw/`，并在 `data/benchmarks/` 下建立相对软链接：

```bash
for name in musique longmemeval locomo; do
  bash benchmarks/scripts/download_benchmarks.sh --benchmark "$name"
done
```

#### MuSiQue-dev-ext 扩长评测集

输出 `data/v3-3-1/musique-dev-ext/qa.jsonl`。使用下载的 `musique_ans_v1.0_dev.jsonl` 与预留 10% Wikipedia 语料扩长至 16K–32K。用 `--train-pool` 从新增干扰段排除 `gold-all/qa.jsonl` 中出现过的原生标题。

```bash
bash src/latent_working_memory/v3_3_1/scripts/prepare_qa_pool.sh --dev-ext \
  --qa data/raw/musique/musique_ans_v1.0_dev.jsonl --source musique \
  --wikipedia data/v3-3-1/sources/wikipedia.jsonl \
  --train-pool data/v3-3-1/gold-all/qa.jsonl \
  --output-dir data/v3-3-1/musique-dev-ext
```

---

## 4. 分阶段训练与恢复

- 拷贝 [`configs/v3_3_1/`](../../../../configs/v3_3_1/) 模板后填入 `data/v3-3-1/...` 路径，默认上报至 SwanLab 项目 `latent-working-memory-v3.3`。
- 零展开分桶须按模型变体与压缩倍率分别保存到独立目录；建议在 Stage A 完成后用 Stage A checkpoint 重跑分桶再训练 Stage B / Stage C。
- 需要多组对照并行时，可为各组分配互不重叠的 `CUDA_VISIBLE_DEVICES` 并统一放开 `LWM_ALLOWED_PHYSICAL_GPUS`（例如两组各自 2 卡并行时设为 `4,5` 与 `6,7`，并导出 `LWM_ALLOWED_PHYSICAL_GPUS=4,5,6,7`），并通过 `--swanlab-group`（及可选 `--swanlab-tag`）为同组运行指定共享的 `training.swanlab.group`，无需在配置文件中写死实验组名。

### 4.1 Stage 0：写入端通用热启与独立评估

以下以 `8×` + `gist` 压缩配置 [`cr8_gist.json`](../../../../configs/v3_3_1/stage0/cr8_gist.json) 为例：

```bash
CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/v3_3_1/scripts/train.sh \
  --config configs/v3_3_1/stage0/cr8_gist.json \
  --run-id gist_cr8_stage0_20261204 \
  --swanlab-group pooling_cr8_stage0_20261204 \
  --swanlab-tag study:pooling

CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/v3_3_1/scripts/eval_lm.sh \
  --checkpoint artifacts/v3-3-1/gist_cr8_stage0_20261204 \
  --data data/v3-3-1/test/lm.jsonl

CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/v3_3_1/scripts/eval_qa.sh \
  --checkpoint artifacts/v3-3-1/gist_cr8_stage0_20261204 \
  --data data/v3-3-1/multihop-gold-heldout/qa.jsonl
```

两个脚本都接受 `state.pt`、`global_step_<N>` 目录或训练运行目录。传入训练运行目录时自动选择步数最大的 checkpoint。标准 checkpoint 布局默认写入该训练 run 的 `eval/global_step_<N>/<output_id>/`，上例的完整布局为 `artifacts/v3-3-1/<run_id>/eval/global_step_<N>/<output_id>/`。独立的 `state.pt` 默认写入 `artifacts/v3-3-1/eval/<checkpoint_所在目录名>/<output_id>/`。每次评估生成 `summary.json`、`details.jsonl` 和 `qualitative.md`。

LM 的默认 `output-id` 为 `lm_<split>`，默认划分为 `test`。AE 复用整篇文档的粗块，采用 `chunk_contextualized` 时，所选块之前的文档内容也参与编码。QA 输入为 `qa.jsonl` 时默认使用所在目录名，比如 `multihop-gold-heldout` 或 `musique-dev-ext`，其他文件使用不含扩展名的文件名。将 `--data` 改为 `data/v3-3-1/musique-dev-ext/qa.jsonl` 即可运行 MuSiQue 扩长评测。

已有非空输出目录默认拒绝覆盖。用 `--output-id` 设置末级目录名，用 `--overwrite` 替换目标评估目录。`--output-root` 将标准 checkpoint 的结果重定向到 `<output_root>/<run_id>/eval/global_step_<N>/<output_id>/`，将独立 checkpoint 的结果重定向到 `<output_root>/eval/<checkpoint_所在目录名>/<output_id>/`。

### 4.2 Stage A：首次分桶与混合视图适配

使用 Stage 0 checkpoint 按当前模型变体与压缩倍率分别对训练集与在线验证集执行零展开分桶，再初始化 Stage A 训练：

```bash
CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/v3_3_1/scripts/prepare_bucket.sh \
  --input data/v3-3-1/gold/qa.jsonl \
  --checkpoint artifacts/v3-3-1/<run_stage0>/train/checkpoints/global_step_1000/state.pt \
  --output data/v3-3-1/<variant>/train/qa.jsonl

CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/v3_3_1/scripts/prepare_bucket.sh \
  --input data/v3-3-1/multihop-gold-heldout/qa.jsonl \
  --checkpoint artifacts/v3-3-1/<run_stage0>/train/checkpoints/global_step_1000/state.pt \
  --output data/v3-3-1/<variant>/dev/qa.jsonl

CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/v3_3_1/scripts/train.sh \
  --config <stage_a.json> --run-id <run_stagea> \
  --init-checkpoint artifacts/v3-3-1/<run_stage0>/train/checkpoints/global_step_1000/state.pt
```

### 4.3 Stage B / Stage B-Explicit：重跑分桶与循环路由训练

使用 Stage A checkpoint 重跑分桶，并从 Stage A checkpoint 启动 Stage B 或 Stage B-Explicit（两条分支均从 Stage A 初始化）。训练 E-CoT 显式分支时，在 `prepare_bucket.sh` 中追加 `--ecot` 并另存至 `data/v3-3-1/<variant>/ecot/{train,dev}/qa.jsonl`：

```bash
CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/v3_3_1/scripts/prepare_bucket.sh \
  --input data/v3-3-1/gold/qa.jsonl \
  --checkpoint artifacts/v3-3-1/<run_stagea>/train/checkpoints/global_step_1000/state.pt \
  --output data/v3-3-1/<variant>/train/qa.jsonl

CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/v3_3_1/scripts/prepare_bucket.sh \
  --input data/v3-3-1/multihop-gold-heldout/qa.jsonl \
  --checkpoint artifacts/v3-3-1/<run_stagea>/train/checkpoints/global_step_1000/state.pt \
  --output data/v3-3-1/<variant>/dev/qa.jsonl

# 隐式循环分支
CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/v3_3_1/scripts/train.sh \
  --config <stage_b.json> --run-id <run_stageb> \
  --init-checkpoint artifacts/v3-3-1/<run_stagea>/train/checkpoints/global_step_1000/state.pt

# 显式文本循环对照分支
CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/v3_3_1/scripts/train.sh \
  --config <stage_b_explicit.json> --run-id <run_stageb_exp> \
  --init-checkpoint artifacts/v3-3-1/<run_stagea>/train/checkpoints/global_step_1000/state.pt
```

### 4.4 Stage C：端到端协同训练

复用 `4.3` 分桶后的问答数据，接续 Stage B checkpoint 启动训练：

```bash
CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/v3_3_1/scripts/train.sh \
  --config <stage_c.json> --run-id <run_stagec> \
  --init-checkpoint artifacts/v3-3-1/<run_stageb>/train/checkpoints/global_step_1000/state.pt
```

### 4.5 中断续训

沿用原 run 的配置与设备分配：

```bash
CUDA_VISIBLE_DEVICES=0,1 bash src/latent_working_memory/v3_3_1/scripts/train.sh \
  --resume \
  --checkpoint artifacts/v3-3-1/<run_id>/train/checkpoints/global_step_200/state.pt
```

### 4.6 常用参数说明

以下参数可覆盖默认行为。归因与分桶判定口径见[数据构造说明](../preparation/README.md)。

- `prepare_qa_pool.sh` 的 `--max-per-source` 在扩长前为每个 `--qa` 训练输入设置抽样上限，省略时使用全量输入。
- `prepare_loo.sh`：`--top-m 16`（最大扫描段数）、`--pair-top-k 6`（成对屏蔽候选数，设为 `0` 关闭）、`--delta-ev 0.1`（证据阈值）、`--no-normalize-by-length`（由答案长度均值改为求和）。
- `prepare_bucket.sh`：`--checkpoint`（接受 `state.pt` 或所在目录）、`--confidence 0.5`、`--min-margin 0.3`，加 `--ecot` 时生成显式动作轨迹。
- `eval_lm.sh` 的 `--data` 默认为 `data/v3-3-1/test/lm.jsonl`，`--split` 选择 `train`、`dev` 或 `test`，`--max-tokens 8192` 限制上下文预算，`--num-ae-gen 40` 设置 AE 样例数（`0` 关闭生成）。切换划分时通过 `--data` 指定相应文件。
- `eval_qa.sh` 必须提供 `--data`，`--max-tokens 32768` 限制上下文预算，`--max-new-tokens 32` 限制每个视图生成的答案长度。
- 两个评估脚本都必填 `--checkpoint`，可用 `--max-samples` 限制样本数，默认使用 `--device cuda`。输出控制使用 `--output-id`、`--output-root` 和 `--overwrite`。
