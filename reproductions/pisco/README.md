# 20261221_PISCO 两阶段训练、公共评估与统一诊断

创建时间：20261221 16:42:37 Asia/Shanghai

最后修订时间：20261226 11:16:26 Asia/Shanghai

PISCO 先用 Qwen3-0.6B 把正文压缩为记忆槽，再由两层 MLP 投影到 Qwen3-4B-Instruct-2507 的嵌入空间。同一段正文的多个问题共用记忆，问题只进入解码器。[上游来源与训练差异](UPSTREAM.md) · [模型](modeling.py) · [训练](training.py) · [评估](evaluation/model.py)

## 环境与模型

从项目根目录运行[公共安装器](../README.md#评估环境)，按[固定依赖](requirements-eval.txt)创建 Python 3.12 独立环境。训练与读出均用 BF16 权重，关闭全局 autocast。CUDA 使用 FlashAttention 2，CPU 使用 eager。

```bash
bash reproductions/setup_eval_env.sh pisco
source ~/envs/pisco/bin/activate
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}" TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
scripts=reproductions/pisco/scripts
data=data/reproductions/pisco
root=artifacts/reproductions/pisco
decoder="$HOME/models/Qwen3-4B-Instruct-2507"
compressor="$HOME/models/Qwen3-0.6B"
pretrain="$root/train/pretrain-cr16"
checkpoint="$root/train/finetune-cr16"
```

模型和 checkpoint 均从本地目录加载。已有基座时可跳过下列下载。

```bash
hf download Qwen/Qwen3-0.6B --local-dir "$compressor"
hf download Qwen/Qwen3-4B-Instruct-2507 --local-dir "$decoder"
```

## 数据与两阶段训练

```bash
"$scripts/download_data.sh" --dataset all --output-dir "$data" \
  --pretrain-samples 500000 --finetune-samples 500000
```

下载器流式读取 Hugging Face 的 `train` 划分，默认各取前 500,000 条，遇到已有非空目标文件时跳过。`--dataset pretrain` 或 `--dataset finetune` 可单独准备一个阶段。自备数据使用 UTF-8 JSONL，每行一个对象。

| 阶段 | 数据集与文件 | 示例 |
|---|---|---|
| 预训练 | `EleutherAI/SmolLM2-135M-10B` → `pretrain_smollm2.jsonl` | `{"text":"Ed moved to Oslo in June."}` |
| 微调 | `maxoul/pisco_finetuning_data` → `finetune_pisco_rag.jsonl` | `{"docs":["Ed moved to Oslo in June."],"query":"Where does Ed live?","mistral_label":"Oslo"}` |

微调的 `docs` 接受单个字符串或字符串列表。示例沿用上游的前五篇文档，省略 `--topk-docs` 时使用全部文档。每篇各取至多 128 个压缩器 token。答案字段可用 `mistral_label` 或 `answer`，答案列表取首个非空字符串。

微调优先读取 `query`，仅在该字段缺失时读取 `question`。构建内存索引时跳过问题缺失、为 `null`、为空串或仅含空白的记录，保留原始 JSONL。日志中的 `skipped_empty_queries` 表示跳过的条数。`--max-samples` 和每轮步数均按有效样本计算。

```bash
train=(--model-path "$decoder" --compressor-max-length 128 --decoder-max-length 512
       --epochs 1 --batch-size 4 --grad-accum 32 --lr 1e-4 --warmup-ratio 0.05
       --weight-decay 0.1 --max-grad-norm 1 --seed 42 --logging-steps 50)
"$scripts/train_pretrain.sh" "${train[@]}" --compressor-path "$compressor" \
  --train-file "$data/pretrain_smollm2.jsonl" --output-dir "$pretrain" \
  --compr-rate 16 --ae-ratio 0.5 --mlp-hidden-dim 4096 --lora-r 64 --save-steps 2400
"$scripts/train_finetune.sh" "${train[@]}" --init-checkpoint "$pretrain" \
  --train-file "$data/finetune_pisco_rag.jsonl" --output-dir "$checkpoint" \
  --topk-docs 5 --save-steps 1000
```

- 预训练按 `--ae-ratio` 混合自编码与续写。微调沿用预训练权重、倍率、连接器宽度和 LoRA 秩，使用公共 QA 聊天模板，只监督答案与 EOS。两阶段都更新压缩器、连接器、解码器 LoRA、输入嵌入和输出头。
- `--batch-size` 是每卡批量，`--grad-accum` 是每次更新累积的批次数。`--epochs` 默认 1，每轮结束时处理剩余批次。小规模运行可将 `--epochs 1` 换成 `--steps 2 --max-samples 8`，同时把 `--batch-size`、`--grad-accum` 和 `--logging-steps` 各设为 1。`--steps` 按优化器更新次数计，数据用完后重新打乱取样。
- 训练默认单卡。双卡可将对应脚本名替换成 `CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 -m reproductions.pisco.training --stage pretrain` 或同命令的 `--stage finetune`，其余参数保持一致。全局批量随卡数成比例增加。
- 每阶段在 `--output-dir` 下保存最终 [checkpoint](UPSTREAM.md#本地-checkpoint)、逐步 `metrics.jsonl` 和 `training_summary.json`。评估只需解码器基座和所选 checkpoint。

### 训练加速与断点续训

训练只对用于预测监督目标的位置计算 `lm_head`。CUDA 下压缩器和解码器均用 FlashAttention 2（FA2）原生 varlen 接口去掉补齐位置并打包，优化器使用融合版 AdamW。显存分配器默认设置 `expandable_segments:True`，Ampere 及更新架构启用 TF32。

CUDA 默认用 `torch.compile` 局部编译 MLP 和 RMSNorm，DataLoader 每卡用 4 个进程异步预取。CPU 默认关闭编译与预取。可用 `--compile`、`--no-compile` 和 `--num-workers` 调整。显存不足时可加 `--gradient-checkpointing`，用反向传播时的重计算节省显存。

- 示例微调命令用 `--save-steps 1000` 每 1000 次更新保存一次中间断点。追加 `--save-total-limit 2`，仅保留最近两个。两个参数默认均为 0，分别表示不保存中间断点、保留数量不限。最后一步只在输出根目录保存最终模型和摘要。
- 在原命令上追加 `--resume`，自动选择输出目录中最新的完整断点，跳过缺少 `trainer_state.pt` 的目录。也可改用 `--resume-from "$checkpoint/checkpoint-1000"` 指定断点。两者互斥。
- 续训沿用原始数据、阶段、卡数和训练计划。微调时保留原命令的 `--init-checkpoint`，实际从微调断点恢复。可调整预取进程数、编译、梯度检查点、日志和保存间隔。校验通过后，`metrics.jsonl` 原子截断到断点步，从下一步追加，耗时累计。启用 SwanLab 时保留原输出目录的 `swanlab.json`，以沿用原 run。

### SwanLab 训练记录

训练默认使用 `--swanlab-mode online`，写入 `pisco-reproduction` 项目，按阶段分到 `pisco_pretrain` 或 `pisco_finetune`。在项目根目录的 `.env` 中配置 `SWANLAB_API_KEY`，仅当该文件不存在时读取同名环境变量。双卡训练仅由 rank 0 上报。

使用 `--swanlab-mode offline` 仅在本地记录，使用 `--swanlab-mode disabled` 关闭 SwanLab。两种模式均保留 `metrics.jsonl` 和 `training_summary.json`。以下命令可补传预训练曲线。

```bash
PYTHONPATH=src python -m reproductions.tracking --output-dir "$pretrain" --method pisco --stage pretrain
```

## 公共评估

准备[公共评测数据](../../benchmarks/README.md)与 [LongMemEval 裁判配置](../../benchmarks/longmemeval/README.md#问答评分)。LoCoMo 汇总类别 1–4 的 F1，LongMemEval 分别评估 Oracle 和 S，QASPER 用 test 评分。MuSiQue-Ans v1.0 的 test 未公开评分标签，按项目约定使用完整 dev 的 2,417 题计算 Answer F1 和 EM。[LongBench-QA](../../benchmarks/longbench_qa/README.md) 默认评估六个英文 QA 子集，按子集等权平均 Answer F1。

```bash
for task in locomo longmemeval qasper musique longbench_qa; do
  bash benchmarks/scripts/download_benchmarks.sh --benchmark "$task"
done
args=(--model-path "$decoder" --checkpoint "$checkpoint" --enc-window 128
      --max-encode-batch-size 32 --prefill-chunk-size 4096 --batch-size-per-gpu 1)
"$scripts/eval_locomo.sh" "${args[@]}" --no-llm-as-judge
"$scripts/eval_longmemeval.sh" "${args[@]}" --split longmemeval_oracle
"$scripts/eval_longmemeval.sh" "${args[@]}" --split longmemeval_s_cleaned
"$scripts/eval_qasper.sh" "${args[@]}" --split test --no-llm-as-judge
"$scripts/eval_musique.sh" "${args[@]}" --split dev --no-llm-as-judge
"$scripts/eval_longbench_qa.sh" "${args[@]}" --no-llm-as-judge

eval_dir="$root/eval/$(basename "$checkpoint")"
"$scripts/dashboard.sh" --output-dir "$eval_dir"
```

`--enc-window` 默认 128，须大于或等于 checkpoint 的 `compr_rate`，允许非整倍数。历史从左到右按压缩器 token 切成不重叠窗口，等长满窗按 `--max-encode-batch-size` 分批，0 表示一批处理全部满窗。尾窗单独计算。每窗槽数为 `L // compr_rate + 1`，例如 16×、窗长 128 时，129 个 token 使用 9 + 1 个槽。系统提示和记忆按 `--prefill-chunk-size` 预填，问题各自从共享前缀独立贪心解码。

结果默认写入 `artifacts/reproductions/pisco/eval/<checkpoint 名>/cr<倍率>_w<窗长>_<任务>/`。`--output-id` 指定末级目录名，原命令追加 `--resume` 可续评。看板使用根目录 `.venv/`，支持传入多个 checkpoint 评估目录对照指标和逐题回答。

## 统一诊断

下例根据当前 checkpoint 的 Oracle 评分[构造独立题池](../../src/latent_working_memory/v3_3/exploration/README.md)（`independent`），默认抽 80 道判对的可答题和 20 道护栏题。

跨模型比较可将构造参数 `--oracle-details PATH` 换成 `--common-pool common-a120-g30`，在 `diag` 中加入 `--pool common-a120-g30`。共同题池（`common`）从全部可答题中分层抽取 120 道，另含 30 道护栏题，无需模型评分。已有题池时跳过构造命令。

运行目录为 `longmemeval/<分组>/pisco/<checkpoint>/<运行名>/`。独立题池归入 `independent`，借用其他 checkpoint 的独立题池时运行名追加 `__pool-<题池名>`。共同题池按题池名分组，例如 `common-a120-g30`。

```bash
pkg=latent_working_memory.v3_3.exploration
out=artifacts/v3-3/exploration
pool=(--alignment "$out/longmemeval_alignment.json" --pools-dir "$out/pools")
uv run --frozen python -m "$pkg.build_subset" "${pool[@]}" \
  --oracle-details "$eval_dir/cr16_w128_longmemeval_oracle/details.jsonl"

diag=(--method pisco --model-path "$decoder" --checkpoint "$checkpoint"
      --enc-window 128 "${pool[@]}")
python -u -m "$pkg.exp1_collapse_mechanism.step1" "${diag[@]}" --levels 0 all
python -u -m "$pkg.exp1_collapse_mechanism.step2" "${diag[@]}" --levels 0 all
python -u -m "$pkg.exp1_collapse_mechanism.step3" "${diag[@]}" --levels 0 all --gamma 0 1
for exp in exp1p_behavior_eval exp2_shallow_norm_decomp exp3_soft_token_geometry exp7_unified_xray_probe; do
  python -u -m "$pkg.$exp.run" "${diag[@]}" --levels 0 all
done
exp=exp7p_unified_xray_probe
python -u -m "$pkg.$exp.run" "${diag[@]}" --source s
uv run --frozen python -m "$pkg.$exp.summarize" --input-root "$out/$exp"
"src/latent_working_memory/v3_3/exploration/$exp/scripts/dashboard.sh" --input-root "$out/$exp"
```

默认诊断目录使用 `cr16`，自定义窗长例如 `cr16_w256`。会话以双换行拼接后用压缩器统一分词。各会话覆盖它触及的全部窗口，纯分隔窗归前一场，与证据共窗的槽归 `evidence_soft`。文本对照和生成只使用扩展前的解码器词表。exp7 和 exp7p 的 `pisco_window` 相位从历史首槽算起，周期为 `enc_window // compr_rate + 1`，默认 9。[各实验汇总与看板入口](../../src/latent_working_memory/v3_3/exploration/README.md)
