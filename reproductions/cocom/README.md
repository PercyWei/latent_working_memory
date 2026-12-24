# 20261221_COCOM 两阶段训练、公共评估与统一诊断

创建时间：20261221 16:27:12 Asia/Shanghai

最后修订时间：20261224 16:15:07 Asia/Shanghai

COCOM 用同一套 Qwen3 解码器和 LoRA 先压缩正文，再从连续记忆槽生成答案。可直接评估 janbakker 的 Qwen3 权重，也可用本地 JSONL 预训练并微调。[上游版本与因果顺序](UPSTREAM.md) · [模型](modeling.py) · [训练](training.py) · [评估](evaluation/model.py)

## 环境与权重

以下 Bash 命令从项目根目录执行。[公共安装器](../README.md#评估环境) 在 Linux x86-64 上使用 Python 3.11 和[固定依赖](requirements-eval.txt)，从 `~/wheels/` 复用 PyTorch 2.8.0+cu128 与 FlashAttention 2.8.3。模型使用 BF16，关闭全局 autocast。CUDA 使用 FlashAttention 2，CPU 使用 eager。

```bash
bash reproductions/setup_eval_env.sh cocom
source ~/envs/cocom/bin/activate
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}" TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
scripts=reproductions/cocom/scripts
root=artifacts/reproductions/cocom
model="$HOME/models/Qwen3-4B-Instruct-2507"
checkpoint="$HOME/models/reproductions/cocom/cocom-wikipedia-4-qwen3-4b"
```

模型加载仅读取本地文件。`--model-path` 指向 Qwen3-4B-Instruct-2507 的基座与 tokenizer 目录。`--checkpoint` 指向含 `config.json` 和单文件或分片 safetensors 的 COCOM 目录。已有本地权重时跳过下列下载命令。

```bash
hf download Qwen/Qwen3-4B-Instruct-2507 --local-dir "$model"
hf download janbakker/cocom-wikipedia-4-qwen3-4b \
  --revision 02986e2cc8f036e720354c8264b5e94300a0ad7e --local-dir "$checkpoint"
```

## 两阶段训练

### Stage 1 预训练

准备 UTF-8 文件 `data/reproductions/cocom/pretrain.jsonl`，每行一个含 `text` 或 `input` 的对象，例如 `{"text":"Ed moved to Oslo in June."}`。默认以相同概率抽取自编码和续写任务。自编码用 `<AE>` 和一窗记忆重构该窗原文，续写用上一窗记忆预测下一窗。正文不超过一窗时按中点切分，启用续写时每篇至少需要两个 token。

两阶段都用 AdamW 更新共享 LoRA，前 5% 的更新步线性预热，随后线性衰减。命令行默认每卡每批 8 条，累积 8 批。为匹配[论文附录表 10](https://arxiv.org/html/2407.09252v3#A1.T10) 的预训练全局批量 256，单卡示例将累积批次设为 32，并用 `--sep` 为后续微调启用窗间分隔。

```bash
data=data/reproductions/cocom
train=(--model-path "$model" --enc-window 128 --lr 1e-4 --warmup-ratio 0.05
       --weight-decay 0.1 --max-grad-norm 1 --lora-dropout 0.1 --seed 42)
CUDA_VISIBLE_DEVICES=0 "$scripts/train.sh" "${train[@]}" --stage pretrain \
  --train-file "$data/pretrain.jsonl" --output-dir "$root/train/pretrain" \
  --compr-rate 4 --lora-r 16 --ae-ratio 0.5 --sep --epochs 1 --batch-size 8 --grad-accum 32
```

### Stage 2 数据准备（方案二，Option 2）

[准备脚本](scripts/prepare_finetune_data.sh) 只读 [maxoul/pisco_finetuning_data](https://huggingface.co/datasets/maxoul/pisco_finetuning_data) 的本地文件 `data/reproductions/pisco/finetune_pisco_rag.jsonl`。若缺少该文件，先执行 `bash reproductions/pisco/scripts/download_data.sh --dataset finetune`。

```bash
"$scripts/prepare_finetune_data.sh" --model-path "$model" \
  --topk-docs 5 --max-query-tokens 128 --max-label-tokens 64
```

脚本取前 5 篇非空文档，跳过缺少文档、问题或答案的样本。用本地 tokenizer 分词时不加特殊标记，保留问题（`query`）不超过 128 个 token、首个非空答案（`labels[0]`）不超过 64 个 token 的样本。

脚本剔除 `mistral_label`，将结果独立写入 `data/reproductions/cocom/finetune_multi_qa.jsonl`，有 `q_id` 时一并保留。同目录的 `preparation.json` 记录来源、过滤参数与计数。`--max-samples` 限制过滤后写入的样本数。已有非空输出时跳过，需重新生成时加 `--overwrite`。

```json
{"q_id":"q1","docs":["Ed moved to Oslo in June.","He works at the museum."],"query":"Where does Ed live?","labels":["Oslo","Oslo, Norway"]}
```

### Stage 2 问答微调

微调沿用 `--init-checkpoint` 中的压缩倍率、LoRA 秩和 `sep`。每篇文档独立分词、压缩，超过窗长（默认 128 个 token）时无重叠切分，保留尾窗。启用 `sep` 时仅在相邻窗口的记忆之间插入 `<SEP>`。QA 模板的用户消息依次包含记忆、两个换行符和问题，只对首个非空答案和 EOS 计算损失。

复用 Stage 1 中的 `data` 和 `train` 变量，以下单卡与双卡命令任选其一。两者都按[论文附录表 11](https://arxiv.org/html/2407.09252v3#A1.T11) 训练 2 轮，全局批量均为 64（卡数 × 每卡批量 × 累积批次）。

```bash
finetune=("${train[@]}" --stage finetune --init-checkpoint "$root/train/pretrain"
          --train-file "$data/finetune_multi_qa.jsonl" --output-dir "$root/train/finetune"
          --epochs 2 --topk-docs 5 --answer-field labels --max-query-tokens 128 --max-label-tokens 64)

# 单卡
CUDA_VISIBLE_DEVICES=0 "$scripts/train.sh" "${finetune[@]}" --batch-size 8 --grad-accum 8

# 双卡 DDP
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 -m reproductions.cocom.training \
  "${finetune[@]}" --batch-size 8 --grad-accum 4
```

- 自备数据也可用单篇 `input` 或 `context`，问题可用 `query`、`question` 或 `prompt`。默认 `--answer-field auto` 依次查找 `labels`、`label`、`answer`，只有显式指定 `--answer-field mistral_label` 才会读取该字段。训练时仅在指定长度上限时检查，超限即报错。
- 训练按批读取 JSONL。默认 `--max-encode-batch-size 0` 一次编码当前批次的所有窗口，正数限制单次编码的窗口数。每轮结束时用剩余批次完成最后一次更新。小规模验证可将 `--epochs` 及其值替换为 `--steps 2 --max-samples 8 --logging-steps 1`。
- 仅 rank 0 写入最终 `config.json`、`model.safetensors`、逐步记录损失与实际学习率的 `metrics.jsonl` 和 `training_summary.json`。各 checkpoint 均含完整模型，初始化下一阶段时优化器和步数从头开始。

### 训练加速与断点续训

训练只对用于预测监督目标的位置计算 `lm_head`。CUDA 下编码和解码均用 FlashAttention 2（FA2）原生 varlen 接口去掉补齐位置并打包，优化器使用融合版 AdamW。显存分配器默认设置 `expandable_segments:True`，Ampere 及更新架构启用 TF32。

CUDA 默认用 `torch.compile` 局部编译 MLP 和 RMSNorm，DataLoader 每卡用 4 个进程异步预取。CPU 默认关闭编译与预取。可用 `--compile`、`--no-compile` 和 `--num-workers` 调整。显存不足时可加 `--gradient-checkpointing`，用反向传播时的重计算节省显存。

- 开始训练时加 `--save-steps 500 --save-total-limit 2`，每 500 次更新保存一次中间断点，仅保留最近两个。两个参数默认均为 0，分别表示不保存中间断点、保留数量不限。最后一步只在输出根目录保存最终模型和摘要。
- 在原命令上追加 `--resume`，自动选择输出目录中最新的完整断点，跳过缺少 `trainer_state.pt` 的目录。也可改用 `--resume-from "$root/train/finetune/checkpoint-500"` 指定断点。两者互斥。
- 续训沿用原始数据、阶段、卡数和训练计划。可调整预取进程数、编译、梯度检查点、日志和保存间隔。校验通过后，`metrics.jsonl` 原子截断到断点步，从下一步追加，耗时累计。启用 SwanLab 时保留原输出目录的 `swanlab.json`，以沿用原 run。

### SwanLab 训练记录

训练默认使用 `--swanlab-mode online`，写入 `cocom-reproduction` 项目，按阶段分到 `cocom_pretrain` 或 `cocom_finetune`。在项目根目录的 `.env` 中配置 `SWANLAB_API_KEY`，仅当该文件不存在时读取同名环境变量。双卡训练仅由 rank 0 上报。

使用 `--swanlab-mode offline` 仅在本地记录，使用 `--swanlab-mode disabled` 关闭 SwanLab。两种模式均保留 `metrics.jsonl` 和 `training_summary.json`。以下命令可补传预训练曲线。

```bash
PYTHONPATH=src python -m reproductions.tracking --output-dir "$root/train/pretrain" --method cocom --stage pretrain
```

## 公共评估

先准备[公共数据](../../benchmarks/README.md)和 [LongMemEval 裁判凭据](../../benchmarks/longmemeval/README.md#问答评分)。以下命令使用上面的 4× 权重。若评估自训模型，先设 `checkpoint="$root/train/finetune"`。

```bash
for task in locomo longmemeval qasper musique longbench_qa; do
  bash benchmarks/scripts/download_benchmarks.sh --benchmark "$task"
done
args=(--model-path "$model" --checkpoint "$checkpoint" --enc-window 128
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

LoCoMo 按类别 1–4 汇总 F1，LongMemEval 自动评分并展示 Oracle 与 S 的准确率，QASPER test 计算 Answer F1。MuSiQue-Ans v1.0 的 test 未公开评分标签，按项目约定使用完整 dev 的 2,417 题计算 Answer F1 和 EM。[LongBench-QA](../../benchmarks/longbench_qa/README.md) 默认评估六个英文 QA 子集，按子集等权平均 Answer F1。

`--enc-window` 默认 128，须为压缩倍率的正整数倍。等长满窗按 `--max-encode-batch-size` 分批，0 表示一起处理，短尾单独编码。长度为 N 的正文产生 `ceil(N / compr_rate)` 个记忆槽，`sep=true` 时还包括 `ceil(N / enc_window) - 1` 个分隔位置。系统提示与记忆槽按 `--prefill-chunk-size` 预填，同一正文的多个问题共享只读前缀。

结果默认写到 `artifacts/reproductions/cocom/eval/<checkpoint 名>/cr<倍率>_w<窗长>_<任务>/`。`--output-id` 指定末级目录名，用原命令追加 `--resume` 续评。看板可同时接收多个 checkpoint 的评估目录，支持汇总和逐题对照。

## 统一诊断

下例使用 4× 权重、窗长 128，根据当前 checkpoint 的 Oracle 评分[构造独立题池](../../src/latent_working_memory/v3_3/exploration/README.md)（`independent`），默认抽 80 道判对的可答题和 20 道护栏题。

跨模型比较可将构造参数 `--oracle-details PATH` 换成 `--common-pool common-a120-g30`，在 `diag` 中加入 `--pool common-a120-g30`。共同题池（`common`）从全部可答题中分层抽取 120 道，另含 30 道护栏题，无需模型评分。已有题池时跳过构造命令。

运行目录为 `longmemeval/<分组>/cocom/<checkpoint>/<运行名>/`。独立题池归入 `independent`，借用其他 checkpoint 的独立题池时运行名追加 `__pool-<题池名>`。共同题池按题池名分组，例如 `common-a120-g30`。

```bash
pkg=latent_working_memory.v3_3.exploration
out=artifacts/v3-3/exploration
pool=(--alignment "$out/longmemeval_alignment.json" --pools-dir "$out/pools")
uv run --frozen python -m "$pkg.build_subset" "${pool[@]}" \
  --oracle-details "$eval_dir/cr4_w128_longmemeval_oracle/details.jsonl"

diag=(--method cocom --model-path "$model" --checkpoint "$checkpoint"
      --enc-window 128 "${pool[@]}")
python -u -m "$pkg.exp1_collapse_mechanism.step1" "${diag[@]}" --levels 0 all
python -u -m "$pkg.exp1_collapse_mechanism.step2" "${diag[@]}" --levels 0 all
python -u -m "$pkg.exp1_collapse_mechanism.step3" "${diag[@]}" --levels 0 all --gamma 0 1
for exp in exp1p_behavior_eval exp2_shallow_norm_decomp exp3_soft_token_geometry exp7_unified_xray_probe; do
  python -u -m "$pkg.$exp.run" "${diag[@]}" --levels 0 all
done
python -u -m "$pkg.exp7p_unified_xray_probe.run" "${diag[@]}" --source s
exp=exp7p_unified_xray_probe
uv run --frozen python -m "$pkg.$exp.summarize" --input-root "$out/$exp"
"src/latent_working_memory/v3_3/exploration/$exp/scripts/dashboard.sh" --input-root "$out/$exp"
```

诊断目录在默认窗长下用 `cr4`，其他窗长例如 `cr4_w256`。共享窗口的全部槽都覆盖相关会话，证据与干扰相交时优先归证据。exp7 和 exp7p 的 `cocom_window` 相位按满窗槽数计算，4×、窗长 128 时周期为 32，启用 `sep` 时为 33。[实验汇总与其他看板](../../src/latent_working_memory/v3_3/exploration/README.md)
