# 20261202_v3.3.1 运行指南

创建时间：20261202 20:18:00 Asia/Shanghai

最后修订时间：20261204 01:18:00 Asia/Shanghai

计算协议与各阶段模块分工见[包说明](../README.md)，各阶段数据构造逻辑见[数据构造说明](../preparation/README.md)，正式配置模板位于 [`configs/v3_3_1/`](../../../../configs/v3_3_1/)。所有命令从项目根目录执行，环境配置见[主环境与开发](../../../../README.md#主环境与开发)；GPU 任务须显式设置 `CUDA_VISIBLE_DEVICES`（默认限制为物理卡 `0,1`，改用其他卡组时须同步设置 `LWM_ALLOWED_PHYSICAL_GPUS`）。

`train.sh` 依据配置顶层的 `stage` 启动，默认读取 `configs/v3_3_1/stage0.json`。运行前设置 `model_name_or_path` 与 `training.data` 中的样本路径。`--run-id` 和 `--init-checkpoint` 分别覆盖 `training.run.run_id` 与 `training.run.init_checkpoint`，Stage 0 从基座开始训练。续训从已有运行计划读取配置。

---

## 1. 脚本总览

| 脚本 | 对应模块 | 职责 |
| :--- | :--- | :--- |
| `prepare_corpus.sh` | `preparation.corpus` | 解包和抽样原始语料、生成原生保底样本、切分训练与在线验证数据 |
| `prepare_stage0.sh` | `preparation.stage0` | 构造 Stage 0 通用交错续写与重构语料（`lm.jsonl`） |
| `prepare_qa_pool.sh` | `preparation.qa_pool` | 组装多跳 QA 段落级证据与同源维基硬/随机干扰池（`qa.jsonl` / `dev-ext`） |
| `prepare_loo.sh` | `preparation.loo` | 冻结教师短上下文 `Pure-LOO` 离线归因（多卡自动 `torchrun` 分片并合并） |
| `prepare_bucket.sh` | `preparation.bucketing` | 使用 Stage 0 或 Stage A checkpoint 做零展开 Hard/Easy 分桶（多卡自动 `torchrun` 分片并合并），可选生成 `E-CoT` 轨迹 |
| `train.sh` | `training.run` | 启动或恢复 Stage 0 → A → B / B-Explicit → C 多卡分布式训练 |

---

## 2. 数据目录布局

基座模型默认下载到 `~/models/Qwen3-4B-Instruct-2507`。训练与原始评测素材及其解包结果统一放在 `data/raw/`（公共评估入口通过 `data/benchmarks/musique/` 下的相对软链接复用同一份 `musique_ans_v1.0_dev.jsonl`），加工后的 `v3.3.1` 共享数据池放在 `data/v3-3-1/`。

`data/raw/musique/musique_ans_v1.0_dev.jsonl` 的 2,417 题专供正式评估与构造 `MuSiQue-dev-ext`，严禁入训。

```text
data/
├── raw/                                      # 原始下载与解包后的源数据
│   ├── fineweb/
│   │   ├── sample/10BT/                     # FineWeb Parquet 分片
│   │   └── fineweb_30k.jsonl                 # 至多 30,000 篇 FineWeb 长文
│   ├── wikipedia-en-20231101/
│   │   ├── 20231101.en/                      # wikimedia/wikipedia Parquet 分片
│   │   └── wiki_15k.jsonl                    # 至多 15,000 篇非空英文维基文章
│   ├── musique/
│   │   ├── musique_ans_v1.0_train.jsonl      # MuSiQue-Ans train
│   │   └── musique_ans_v1.0_dev.jsonl        # MuSiQue-Ans dev（正式评估与 dev-ext 唯一源文件）
│   ├── hotpotqa/
│   │   ├── hotpot_train_v1.json              # HotpotQA train
│   │   └── hotpot_train_30k.jsonl            # 至多 30,000 条有效问答
│   ├── 2wikimultihopqa/
│   │   ├── train.parquet                     # 2WikiMultihopQA 原始 parquet
│   │   └── train.jsonl                       # 解包后的有效问答
│   └── pwc/
│       ├── PwC_train.jsonl                   # PwC 短阅读问答
│       └── anchors.jsonl                     # 切分前的原生保底池
├── benchmarks/musique/
│   └── musique_ans_v1.0_dev.jsonl -> ../../raw/musique/musique_ans_v1.0_dev.jsonl
└── v3-3-1/                                   # v3.3.1 统一加工数据池
    ├── stage0-all/lm.jsonl                   # 切分前的 Stage 0 通用池
    ├── train/
    │   ├── lm.jsonl                          # Stage 0 训练长文池
    │   └── anchor.jsonl                      # 原生保底池（train）
    ├── dev/
    │   ├── lm.jsonl                          # Stage 0 在线验证池（按源文档隔离）
    │   └── anchor.jsonl                      # 原生保底在线验证（dev）
    ├── gold-all/qa.jsonl                     # 扩长后的全量 Gold QA 池
    ├── gold/qa.jsonl                         # 训练用扩长 Gold QA 池（扣除 held-out）
    ├── gold-heldout/qa.jsonl                 # 在线验证用扩长 Gold QA 池
    ├── dev-ext/qa.jsonl                      # 正式评测用 MuSiQue-dev-ext（16K–32K）
    └── <variant>/
        ├── {train,dev}/qa.jsonl              # 按模型变体与压缩倍率独立分桶
        └── ecot/{train,dev}/qa.jsonl         # 可选：含 E-CoT 轨迹的分桶结果
```

---

## 3. 完整数据准备流程

### 3.1 下载基座模型与原始语料

需要提前执行 `uv tool install huggingface_hub` 安装 `hf` CLI。

下载使用各仓库默认的 `main` 分支。

```bash
export HF_ENDPOINT=https://hf-mirror.com

# 基座模型
hf download Qwen/Qwen3-4B-Instruct-2507 --local-dir ~/models/Qwen3-4B-Instruct-2507

# Stage 0 通用长文与同源维基干扰池
hf download --repo-type dataset HuggingFaceFW/fineweb --include "sample/10BT/00[0-1]_00000.parquet" --local-dir data/raw/fineweb
hf download --repo-type dataset wikimedia/wikipedia --include "20231101.en/train-0000[0-2]-of-00041.parquet" --local-dir data/raw/wikipedia-en-20231101

# 多跳 QA 训练与正式评测素材
hf download --repo-type dataset voidful/MuSiQue \
  musique_ans_v1.0_train.jsonl musique_ans_v1.0_dev.jsonl --local-dir data/raw/musique
mkdir -p data/benchmarks/musique
ln -sfn ../../raw/musique/musique_ans_v1.0_dev.jsonl data/benchmarks/musique/musique_ans_v1.0_dev.jsonl
hf download --repo-type dataset namlh2004/hotpotqa hotpot_train_v1.json --local-dir data/raw/hotpotqa
hf download --repo-type dataset xanhho/2WikiMultihopQA train.parquet --local-dir data/raw/2wikimultihopqa

# 原生能力保底素材
hf download --repo-type dataset sggetao/PwC PwC_train.jsonl --local-dir data/raw/pwc
```

### 3.2 解包和抽样原始语料

```bash
bash src/latent_working_memory/v3_3_1/scripts/prepare_corpus.sh unpack
```

默认按上节目录输出五份解包数据，可通过 `--fineweb-limit 30000`、`--fineweb-min-chars 8000`、`--wiki-limit 15000`、`--hotpot-limit 30000` 与 `--seed 42` 调整抽样；`anchors.jsonl` 会将 PwC 正文与指令合并，仅保留不超过 6,000 字符的问题并按问题与答案去重。

### 3.3 构造 Stage 0 通用长文池与 QA 训练、验证和评测池

`split-qa` 的 `--dev-size` 按来源与问题 ID 计数，同一组合的所有记录归入同一划分。

```bash
scripts=src/latent_working_memory/v3_3_1/scripts
data=data/v3-3-1
wiki=data/raw/wikipedia-en-20231101/wiki_15k.jsonl

# 构造 Stage 0 通用长文池，按源文档 ID 留出 5% 用于在线验证。
bash "$scripts/prepare_stage0.sh" \
  --fineweb data/raw/fineweb/fineweb_30k.jsonl \
  --wikipedia "$wiki" --output-dir "$data/stage0-all"
bash "$scripts/prepare_corpus.sh" split-lm --input "$data/stage0-all/lm.jsonl" \
  --train-output "$data/train/lm.jsonl" --dev-output "$data/dev/lm.jsonl"

# 扩长 Gold QA，留出 300 题用于在线验证。
bash "$scripts/prepare_qa_pool.sh" \
  --qa data/raw/musique/musique_ans_v1.0_train.jsonl --source musique \
  --qa data/raw/hotpotqa/hotpot_train_30k.jsonl --source hotpotqa \
  --qa data/raw/2wikimultihopqa/train.jsonl --source 2wiki \
  --wikipedia "$wiki" --output-dir "$data/gold-all"
bash "$scripts/prepare_corpus.sh" split-qa --input "$data/gold-all/qa.jsonl" \
  --train-output "$data/gold/qa.jsonl" --dev-output "$data/gold-heldout/qa.jsonl"

# 留出 200 条原生保底样本用于在线验证。
bash "$scripts/prepare_corpus.sh" split-qa --input data/raw/pwc/anchors.jsonl --dev-size 200 \
  --train-output "$data/train/anchor.jsonl" --dev-output "$data/dev/anchor.jsonl"

# 构造正式评测用的 MuSiQue-dev-ext，使用按维基标题预留的 10% 文章。
bash "$scripts/prepare_qa_pool.sh" --dev-ext \
  --qa data/raw/musique/musique_ans_v1.0_dev.jsonl --source musique \
  --wikipedia "$wiki" --train-pool "$data/gold-all/qa.jsonl" --output-dir "$data/dev-ext"

# 可选：Pure-LOO 离线归因（多卡自动 torchrun 分片并汇总）。
CUDA_VISIBLE_DEVICES=0,1 bash "$scripts/prepare_loo.sh" \
  --input "$data/gold/qa.jsonl" --output "$data/loo.jsonl"
```

---

## 4. 分阶段训练与恢复

- 拷贝 [`configs/v3_3_1/`](../../../../configs/v3_3_1/) 模板后填入 `data/v3-3-1/...` 路径，默认上报至 SwanLab 项目 `latent-working-memory-v3.3`。
- 零展开分桶须按模型变体与压缩倍率分别保存到独立目录；建议在 Stage A 完成后用 Stage A checkpoint 重跑分桶再训练 Stage B / Stage C。
- 需要多组对照并行时，可为各组分配互不重叠的 `CUDA_VISIBLE_DEVICES` 并统一放开 `LWM_ALLOWED_PHYSICAL_GPUS`（例如两组各自 2 卡并行时设为 `4,5` 与 `6,7`，并导出 `LWM_ALLOWED_PHYSICAL_GPUS=4,5,6,7`），同组运行共享 `training.swanlab.group`。

```bash
scripts=src/latent_working_memory/v3_3_1/scripts
data=data/v3-3-1
export CUDA_VISIBLE_DEVICES=0,1

# 1) Stage 0：写入端通用热启
bash "$scripts/train.sh" --config <stage0.json> --run-id <run_stage0>
s0_ckpt=artifacts/v3-3-1/<run_stage0>/train/checkpoints/global_step_1000/state.pt

# 2) 使用 Stage 0 checkpoint 首次分桶，并推进 Stage A
bash "$scripts/prepare_bucket.sh" \
  --input "$data/gold/qa.jsonl" --checkpoint "$s0_ckpt" --output "$data/<variant>/train/qa.jsonl"
bash "$scripts/prepare_bucket.sh" \
  --input "$data/gold-heldout/qa.jsonl" --checkpoint "$s0_ckpt" --output "$data/<variant>/dev/qa.jsonl"
bash "$scripts/train.sh" --config <stage_a.json> --run-id <run_stagea> --init-checkpoint "$s0_ckpt"
sa_ckpt=artifacts/v3-3-1/<run_stagea>/train/checkpoints/global_step_1000/state.pt

# 3) 使用 Stage A checkpoint 重跑分桶（训练 E-CoT 显式分支时追加 --ecot 并另存目录）
bash "$scripts/prepare_bucket.sh" \
  --input "$data/gold/qa.jsonl" --checkpoint "$sa_ckpt" --output "$data/<variant>/train/qa.jsonl"
bash "$scripts/prepare_bucket.sh" \
  --input "$data/gold-heldout/qa.jsonl" --checkpoint "$sa_ckpt" --output "$data/<variant>/dev/qa.jsonl"

# 4) Stage B / Stage B-Explicit（复用 Stage A checkpoint）与 Stage C（接续 Stage B checkpoint）
bash "$scripts/train.sh" --config <stage_b.json> --run-id <run_stageb> --init-checkpoint "$sa_ckpt"
bash "$scripts/train.sh" --config <stage_b_explicit.json> --run-id <run_stageb_exp> --init-checkpoint "$sa_ckpt"
sb_ckpt=artifacts/v3-3-1/<run_stageb>/train/checkpoints/global_step_1000/state.pt
bash "$scripts/train.sh" --config <stage_c.json> --run-id <run_stagec> --init-checkpoint "$sb_ckpt"

# 5) 中断续训示例（沿用原 run 的配置与设备分配）
bash "$scripts/train.sh" --resume --checkpoint artifacts/v3-3-1/<run_id>/train/checkpoints/global_step_200/state.pt
```

### 常用参数说明

以下列出覆盖默认行为的主要开关，归因与分桶判定口径见[数据构造说明](../preparation/README.md)：

- `prepare_loo.sh`：`--top-m 16`（最大扫描段数）、`--pair-top-k 6`（成对屏蔽候选数，设为 `0` 关闭）、`--delta-ev 0.1`（证据阈值）、`--no-normalize-by-length`（由答案长度均值改为求和）。
- `prepare_bucket.sh`：`--checkpoint`（接受 `state.pt` 或所在目录）、`--confidence 0.5`、`--min-margin 0.3`，加 `--ecot` 时生成显式动作轨迹。
