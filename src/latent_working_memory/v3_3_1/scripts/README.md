# 20261202_v3.3.1 运行指南

创建时间：20261202 20:18:00 Asia/Shanghai

最后修订时间：20261203 17:04:56 Asia/Shanghai

计算协议与各阶段模块分工见[包说明](../README.md)，各阶段数据构造逻辑见[数据构造说明](../preparation/README.md)，正式配置模板位于 [`configs/v3_3_1/`](../../../../configs/v3_3_1/)。所有脚本统一从项目根目录 `.venv` 执行（`uv run --frozen`），GPU 任务须显式设置 `CUDA_VISIBLE_DEVICES`（仅限物理卡 `0` 与 `1`）。

`train.sh` 依据配置顶层的 `stage` 启动，默认读取 `configs/v3_3_1/stage0.json`。运行前设置 `model_name_or_path` 与 `training.data` 中的样本路径。`--run-id` 和 `--init-checkpoint` 分别覆盖 `training.run.run_id` 与 `training.run.init_checkpoint`，Stage 0 从基座开始训练。续训从已有运行计划读取配置。

## 1. 脚本总览

| 脚本 | 对应模块 | 职责 |
| :--- | :--- | :--- |
| `prepare_stage0.sh` | `preparation.stage0` | 构造 Stage 0 通用交错续写与重构语料（`lm.jsonl`） |
| `prepare_qa_pool.sh` | `preparation.qa_pool` | 组装多跳 QA 段落级证据与同源维基硬/随机干扰池（`qa.jsonl` / `dev-ext`） |
| `prepare_loo.sh` | `preparation.loo` | 冻结教师短上下文 `Pure-LOO` 离线归因（双卡自动 `torchrun` 分片并合并） |
| `prepare_bucket.sh` | `preparation.bucketing` | 使用 Stage 0 或 Stage A checkpoint 做零展开 Hard/Easy 分桶，可选生成 `E-CoT` 轨迹 |
| `train.sh` | `training.run` | 启动或恢复 Stage 0 → A → B / B-Explicit → C 双卡分布式训练 |

## 2. 标准执行流程

```bash
scripts=src/latent_working_memory/v3_3_1/scripts
data=data/v3-3-1

# 1) 构造 Stage 0 通用长文本与 QA 同源维基池
bash "$scripts/prepare_stage0.sh" \
  --fineweb raw/fineweb-train.jsonl --wikipedia raw/wiki-train.jsonl \
  --output-dir "$data/train"

bash "$scripts/prepare_qa_pool.sh" \
  --qa raw/musique-train.jsonl --source musique \
  --qa raw/hotpot-train.json --source hotpotqa \
  --qa raw/2wiki-train.json --source 2wiki \
  --wikipedia raw/wiki-train.jsonl --output-dir "$data/gold"

bash "$scripts/prepare_qa_pool.sh" --dev-ext \
  --qa raw/musique-dev.jsonl --source musique \
  --wikipedia raw/wiki-train.jsonl --train-pool "$data/gold/qa.jsonl" \
  --output-dir "$data/dev-ext"

# （可选）无证据标注数据 / Pure-LOO 消融（双卡自动分片汇总）
CUDA_VISIBLE_DEVICES=0,1 bash "$scripts/prepare_loo.sh" \
  --input "$data/gold/qa.jsonl" --output "$data/loo.jsonl"

# 2) Stage 0 训练（单配置自动完成 0.1 投影预热 → 0.2 解冻 M1）
CUDA_VISIBLE_DEVICES=0,1 bash "$scripts/train.sh" \
  --config configs/v3_3_1/stage0.json --run-id writer

# 3) 使用 Stage 0 checkpoint 做零展开 Hard/Easy 分桶（加 --ecot 生成 E-CoT 轨迹）
ckpt=artifacts/v3-3-1/writer/train/checkpoints/global_step_1000/state.pt
CUDA_VISIBLE_DEVICES=0 bash "$scripts/prepare_bucket.sh" \
  --input "$data/gold/qa.jsonl" --checkpoint "$ckpt" --output "$data/train/qa.jsonl"
CUDA_VISIBLE_DEVICES=0 bash "$scripts/prepare_bucket.sh" \
  --input "$data/gold-heldout/qa.jsonl" --checkpoint "$ckpt" --output "$data/dev/qa.jsonl"

# 4) 推进 Stage A → B / B-Explicit → C，支持中断续训
CUDA_VISIBLE_DEVICES=0,1 bash "$scripts/train.sh" \
  --config configs/v3_3_1/stage_a.json --run-id reader --init-checkpoint "$ckpt"
CUDA_VISIBLE_DEVICES=0,1 bash "$scripts/train.sh" \
  --resume --checkpoint artifacts/v3-3-1/reader/train/checkpoints/global_step_200/state.pt
```

`prepare_loo.sh` 默认 `--top-m 16`，至多 16 段时全扫，段落更多时按问题与答案预测位置的注意力交替排名筛选。`--pair-top-k 6` 限制成对屏蔽的候选段数，设为 0 可关闭成对屏蔽。`--delta-ev 0.1` 设置证据阈值。答案正文词元的对数概率默认取均值，使用 `--no-normalize-by-length` 改为求和。两种方式都排除 EOS。

`prepare_bucket.sh --checkpoint` 接受 Stage 0 或 Stage A 的 `state.pt` 或所在目录；分桶结果应按压缩倍率独立保存（推荐在 Stage A 完成后用 Stage A checkpoint 重跑分桶供 Stage B/C 使用）。`--confidence 0.5` 和 `--min-margin 0.3` 分别设置去除末尾 EOS 后的生成词元概率几何平均值，以及各位置最高与次高概率差的最小值下限。非空答案精确命中且去重后支撑段至多一个时，两项均达阈值才标为 Easy。
