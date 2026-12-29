# 20261225_复现方法自训与续训配置

创建时间：20261225 15:57:16 Asia/Shanghai
最后修订时间：20261229 23:46:56 Asia/Shanghai

8 种方法共 22 份配置，按单个训练阶段组织。COCOM 从社区权重继续微调，其余方法从头自训。状态以 2026 年 12 月 26 日的记录为准。各阶段使用 Qwen3-4B-Instruct-2507，PISCO 另用 Qwen3-0.6B 作为压缩器。

## 启动一个阶段

在项目根目录使用[统一启动器](../../../reproductions/run_train_config.py)。先准备配置中指定的环境、基座、数据及上游权重。启动器将 `<env>/bin` 加到 `PATH` 首位，按配置设置可见 GPU。默认启用 SwanLab 在线记录。`--dry-run` 只打印计划和可复制的命令，去掉它即执行。

```bash
cfg=configs/reproductions/train

# 查看单卡续训命令。运行中的任务请等中断后再恢复。
uv run python -m reproductions.run_train_config "$cfg/cocom/qwen3-4b-instruct-2507_multi-qa-e2_cr4.json" --dry-run --resume

# 查看 PISCO 双卡微调命令，执行前应已完成同倍率预训练。
uv run python -m reproductions.run_train_config "$cfg/pisco/qwen3-0.6b-4b_finetune-e1_cr4.json" --dry-run --ddp-2gpu

# 用独立目录试跑两步，关闭 SwanLab。
uv run python -m reproductions.run_train_config "$cfg/latentpress/qwen3-4b-instruct-2507_sourceqa-2048_cr4.json" --dry-run \
  -- --steps 2 --swanlab-mode disabled --output-dir artifacts/reproductions/latentpress/train/smoke-cr4
```

- `depends_on` 记录社区权重的 ModelScope（MS）路径或上游配置。按依赖顺序分别启动，启动器不自动执行上游阶段、下载权重或备份。表中的 MS 路径为备份目标，上传状态需另行确认。
- `--resume` 恢复同阶段的断点，保留原训练参数、卡数、输出目录和 SwanLab 记录。表中 `--resume` 表示将该参数传给训练器。ICAE 用原命令重跑，自动查找最新断点。“无”表示不支持同阶段恢复。
- `--ddp-2gpu` 仅用于 COCOM 和 PISCO，改用双进程 `torchrun`，分别将梯度累积降至 4 和 16，保持全局批量 64 和 128。默认双卡的方法直接使用原脚本。
- `--` 后的参数原样追加。单值参数可用后一个值覆盖，列表按训练器规则解析。使用 `--epochs` 的配置不能再追加与它互斥的 `--steps`。Activation Beacon 的 `train-file` 保留 `[5000]` 抽样后缀。

**SSA 微调前必须指定实际 PT 断点。** SSA 只把模型写到 `checkpoint-<step>/`。`checkpoint-FINAL` 是占位名，下面的 `1200` 请换成实际保存步数，恢复 FT 时也沿用同一路径。

```bash
pt=artifacts/reproductions/ssa/train/qwen3-4b-instruct-2507_pt_chunk8
uv run python -m reproductions.run_train_config "$cfg/ssa/qwen3-4b-instruct-2507_ft_chunk8.json" --dry-run \
  -- --checkpoint "$pt/checkpoint-1200"
```

## 已完成

ICAE 4× 和 16× 均以 4× 的 SwanLab 实跑记录为准（预训练 `3nn0viw1`，微调 `ln3t3jjk`）。`pretrain-s10k` 沿用历史名称，实际预训练为 1,000 步。双卡每卡训练批量 4，梯度累积 32 步，全局批量 256。预训练和微调分别预热 30 和 60 步，在各自的 `dev_1k.jsonl` 上每 50 和 100 步验证一次并保存断点。

LatentPress SourceQA 的参数和耗时取自各倍率的本地训练摘要，日志间隔、保存间隔及 SwanLab 模式按训练入口设置。

| 方法 | 阶段 | 配置 | 产物目录 | MS 备份路径 | 默认 GPU | 续训 | 关键说明 |
|---|---|---|---|---|---|---|---|
| ICAE | `pretrained` | [基线 4×](icae/qwen3-4b-instruct-2507_pretrain-s10k_mem128-cr4.json) | `artifacts/reproductions/icae/train/qwen3-4b-instruct-2507_pretrain-s10k_mem128-cr4` | `percyWeeei/latent-working-memory:reproductions/icae/train/qwen3-4b-instruct-2507_pretrain-s10k_mem128-cr4` | `0,1` | 重跑 | The Pile 流式预训练，1,000 步 |
| ICAE | `finetuned` | [基线 4×](icae/qwen3-4b-instruct-2507_finetune-e2_mem128-cr4.json) | `artifacts/reproductions/icae/train/qwen3-4b-instruct-2507_finetune-e2_mem128-cr4` | `percyWeeei/latent-working-memory:reproductions/icae/train/qwen3-4b-instruct-2507_finetune-e2_mem128-cr4` | `0,1` | 重跑 | 加载同倍率预训练权重，在 PwC 上训练 2 轮 |
| LatentPress | `sourceqa` | [已新增 4×](latentpress/qwen3-4b-instruct-2507_sourceqa-2048_cr4.json) | `artifacts/reproductions/latentpress/train/qwen3-4b-instruct-2507_sourceqa-2048_cr4` | `percyWeeei/latent-working-memory:reproductions/latentpress/train/qwen3-4b-instruct-2507_sourceqa-2048_cr4` | `0` | 无 | 1,000 步，实测 1,154.8 秒 |
| LatentPress | `sourceqa` | [已新增 8×](latentpress/qwen3-4b-instruct-2507_sourceqa-2048_cr8.json) | `artifacts/reproductions/latentpress/train/qwen3-4b-instruct-2507_sourceqa-2048_cr8` | `percyWeeei/latent-working-memory:reproductions/latentpress/train/qwen3-4b-instruct-2507_sourceqa-2048_cr8` | `0` | 无 | 1,000 步，实测 1,133.4 秒 |
| LatentPress | `sourceqa` | [已新增 16×](latentpress/qwen3-4b-instruct-2507_sourceqa-2048_cr16.json) | `artifacts/reproductions/latentpress/train/qwen3-4b-instruct-2507_sourceqa-2048_cr16` | `percyWeeei/latent-working-memory:reproductions/latentpress/train/qwen3-4b-instruct-2507_sourceqa-2048_cr16` | `0` | 无 | 1,000 步，实测 1,132.9 秒 |
| COCOM | `finetune` | [P0 4×](cocom/qwen3-4b-instruct-2507_multi-qa-e2_cr4.json) | `artifacts/reproductions/cocom/train/qwen3-4b-instruct-2507_multi-qa-e2_cr4` | `percyWeeei/latent-working-memory:reproductions/cocom/train/qwen3-4b-instruct-2507_multi-qa-e2_cr4` | `0` | `--resume` | 14,152 步，实测 130,574.8 秒（约 36.3 小时），已上传 MS |

## 主线 P0·P1 待训

COCOM 两个倍率均自动沿用社区权重的 `sep=false`；16× 单步耗时和显存来自 `zcy-memory` 实测，预计总时长按 2 轮计算。PISCO 每个倍率先预训练，再用同倍率产物微调。两个阶段各按 50 万条样本估算，每轮约 3,907 步。

| 方法 | 阶段 | 配置 | 产物目录 | MS 备份路径 | 默认 GPU | 续训 | 关键说明 |
|---|---|---|---|---|---|---|---|
| PISCO | `pretrain` | [P0 4×](pisco/qwen3-0.6b-4b_pretrain-e1_cr4.json) | `artifacts/reproductions/pisco/train/qwen3-0.6b-4b_pretrain-e1_cr4` | `percyWeeei/latent-working-memory:reproductions/pisco/train/qwen3-0.6b-4b_pretrain-e1_cr4` | `0` | `--resume` | SmolLM2，自编码采样概率 50% |
| PISCO | `finetune` | [P0 4×](pisco/qwen3-0.6b-4b_finetune-e1_cr4.json) | `artifacts/reproductions/pisco/train/qwen3-0.6b-4b_finetune-e1_cr4` | `percyWeeei/latent-working-memory:reproductions/pisco/train/qwen3-0.6b-4b_finetune-e1_cr4` | `0` | `--resume` | PISCO RAG，取每题前 5 篇文档 |
| COCOM | `finetune` | [P1 16×](cocom/qwen3-4b-instruct-2507_multi-qa-e2_cr16.json) | `artifacts/reproductions/cocom/train/qwen3-4b-instruct-2507_multi-qa-e2_cr16` | `percyWeeei/latent-working-memory:reproductions/cocom/train/qwen3-4b-instruct-2507_multi-qa-e2_cr16` | `0` | `--resume` | 7.73 s/step，51.88 GiB，预计 30.4 小时 |
| PISCO | `pretrain` | [P1 16×](pisco/qwen3-0.6b-4b_pretrain-e1_cr16.json) | `artifacts/reproductions/pisco/train/qwen3-0.6b-4b_pretrain-e1_cr16` | `percyWeeei/latent-working-memory:reproductions/pisco/train/qwen3-0.6b-4b_pretrain-e1_cr16` | `0` | `--resume` | SmolLM2，训练 16× 压缩器 |
| PISCO | `finetune` | [P1 16×](pisco/qwen3-0.6b-4b_finetune-e1_cr16.json) | `artifacts/reproductions/pisco/train/qwen3-0.6b-4b_finetune-e1_cr16` | `percyWeeei/latent-working-memory:reproductions/pisco/train/qwen3-0.6b-4b_finetune-e1_cr16` | `0` | `--resume` | PISCO RAG，取每题前 5 篇文档 |

## P2 待排期

| 方法 | 阶段 | 配置 | 产物目录 | MS 备份路径 | 默认 GPU | 续训 | 关键说明 |
|---|---|---|---|---|---|---|---|
| ICAE | `pretrained` | [16×](icae/qwen3-4b-instruct-2507_pretrain-s10k_mem128-cr16.json) | `artifacts/reproductions/icae/train/qwen3-4b-instruct-2507_pretrain-s10k_mem128-cr16` | `percyWeeei/latent-working-memory:reproductions/icae/train/qwen3-4b-instruct-2507_pretrain-s10k_mem128-cr16` | `0,1` | 重跑 | 128 个记忆槽，流式预训练 1,000 步 |
| ICAE | `finetuned` | [16×](icae/qwen3-4b-instruct-2507_finetune-e2_mem128-cr16.json) | `artifacts/reproductions/icae/train/qwen3-4b-instruct-2507_finetune-e2_mem128-cr16` | `percyWeeei/latent-working-memory:reproductions/icae/train/qwen3-4b-instruct-2507_finetune-e2_mem128-cr16` | `0,1` | 重跑 | 加载 16× 预训练权重，微调 2 轮 |

## 备选暂缓

GMSA 本地入口采用单卡、固定学习率和 `max-len=2048`，与论文 12K/32K 全参微调设置差异显著。

| 方法 | 阶段 | 配置 | 产物目录 | MS 备份路径 | 默认 GPU | 续训 | 关键说明 |
|---|---|---|---|---|---|---|---|
| GMSA | `autoencoding` | [4/8/16×](gmsa/qwen3-4b-instruct-2507_ae_cr4-8-16.json) | `artifacts/reproductions/gmsa/train/qwen3-4b-instruct-2507_ae_cr4-8-16` | `percyWeeei/latent-working-memory:reproductions/gmsa/train/qwen3-4b-instruct-2507_ae_cr4-8-16` | `0` | 无 | 逐样本随机选择倍率，自编码 5,000 步 |
| GMSA | `finetune` | [4/8/16×](gmsa/qwen3-4b-instruct-2507_ft_cr4-8-16.json) | `artifacts/reproductions/gmsa/train/qwen3-4b-instruct-2507_ft_cr4-8-16` | `percyWeeei/latent-working-memory:reproductions/gmsa/train/qwen3-4b-instruct-2507_ft_cr4-8-16` | `0` | 无 | 加载自编码权重，微调解码器 10,000 步 |

## v3.3.1 与可选自训

SeDeM 作为 v3.3.1 基线，按 stage1、stage2、selector 顺序训练。每个阶段每完成 250 次优化器更新保存一次断点，保留最近 2 个。中断后在原命令末尾追加 `--resume` 即可[恢复训练](../../../reproductions/sedem/README.md#断点续训)。Activation Beacon 和 SSA 可按需自训。

| 方法 | 阶段 | 配置 | 产物目录 | MS 备份路径 | 默认 GPU | 续训 | 关键说明 |
|---|---|---|---|---|---|---|---|
| SeDeM | `stage1` | [32 槽 4×](sedem/qwen3-4b-instruct-2507_stage1_m32-c4.json) | `artifacts/reproductions/sedem/train/qwen3-4b-instruct-2507_stage1_m32-c4` | `percyWeeei/latent-working-memory:reproductions/sedem/train/qwen3-4b-instruct-2507_stage1_m32-c4` | `0,1` | `--resume` | SlimPajama，每 128 个 token 压为 32 槽 |
| SeDeM | `stage2` | [32 槽 4×](sedem/qwen3-4b-instruct-2507_stage2_m32-c4.json) | `artifacts/reproductions/sedem/train/qwen3-4b-instruct-2507_stage2_m32-c4` | `percyWeeei/latent-working-memory:reproductions/sedem/train/qwen3-4b-instruct-2507_stage2_m32-c4` | `0,1` | `--resume` | 加载 stage1，读端加入秩 64 的 LoRA |
| SeDeM | `selector` | [32 槽 4×](sedem/qwen3-4b-instruct-2507_selector_m32-c4.json) | `artifacts/reproductions/sedem/train/qwen3-4b-instruct-2507_selector_m32-c4` | `percyWeeei/latent-working-memory:reproductions/sedem/train/qwen3-4b-instruct-2507_selector_m32-c4` | `0,1` | `--resume` | 冻结 stage2，全量读出可跳过 |
| Activation Beacon | `pretrain` | [窗口 2048](activation_beacon/qwen3-4b-instruct-2507_pretrain_w2048.json) | `artifacts/reproductions/activation_beacon/train/qwen3-4b-instruct-2507_pretrain_w2048` | `percyWeeei/latent-working-memory:reproductions/activation_beacon/train/qwen3-4b-instruct-2507_pretrain_w2048` | `0,1` | `--resume` | RedPajama，仅训练 Beacon 参数 |
| Activation Beacon | `finetune` | [窗口 2048](activation_beacon/qwen3-4b-instruct-2507_finetune_w2048.json) | `artifacts/reproductions/activation_beacon/train/qwen3-4b-instruct-2507_finetune_w2048` | `percyWeeei/latent-working-memory:reproductions/activation_beacon/train/qwen3-4b-instruct-2507_finetune_w2048` | `0,1` | `--resume` | 加载预训练目录，混合 5 份指令数据和回放 |
| SSA | `pt` | [分块 8](ssa/qwen3-4b-instruct-2507_pt_chunk8.json) | `artifacts/reproductions/ssa/train/qwen3-4b-instruct-2507_pt_chunk8` | `percyWeeei/latent-working-memory:reproductions/ssa/train/qwen3-4b-instruct-2507_pt_chunk8` | `0,1` | `--resume` | RedPajama，保留 1 个断点 |
| SSA | `ft` | [分块 8](ssa/qwen3-4b-instruct-2507_ft_chunk8.json) | `artifacts/reproductions/ssa/train/qwen3-4b-instruct-2507_ft_chunk8` | `percyWeeei/latent-working-memory:reproductions/ssa/train/qwen3-4b-instruct-2507_ft_chunk8` | `0,1` | `--resume` | 须用实际 PT 断点覆盖 checkpoint-FINAL |
