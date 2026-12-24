# 20261221_GMSA 两阶段训练、公共评估与统一诊断

创建时间：20261221 16:12:36 Asia/Shanghai

最后修订时间：20261224 16:11:05 Asia/Shanghai

GMSA（Group Merging and Layer Semantic Alignment）先用因果编码器处理正文，再对连续 token 分组取均值。浅层 Transformer 将全部组向量映射到解码器的输入空间。训练、评估和探索实验共用[模型实现](modeling.py)。[上游来源、权重映射与实现差异](UPSTREAM.md)

## 环境与权重

以下 Bash 命令从项目根目录执行。[公共安装器](../README.md#评估环境) 在 Linux x86-64 上为 GMSA 安装 Python 3.11 和[固定依赖](requirements-eval.txt)，复用 `~/wheels/` 的 PyTorch 2.8.0+cu128 与 FlashAttention 2.8.3。模型权重使用 BF16，关闭全局 autocast，CUDA 使用 FlashAttention 2，CPU 使用 eager。

```bash
bash reproductions/setup_eval_env.sh gmsa
source ~/envs/gmsa/bin/activate
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}" TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
scripts=reproductions/gmsa/scripts
root=artifacts/reproductions/gmsa
model="$HOME/models/Qwen3-4B-Instruct-2507"
checkpoint="$HOME/models/reproductions/gmsa/GMSA-Qwen3-4B"
```

`--model-path` 指向含模型、配置和 tokenizer 的本地基座目录，评估使用其 QA 模板和 EOS。所有模型加载均仅读取本地文件。以下两种权重都可以传给评估的 `--checkpoint` 和训练的 `--init-checkpoint`。

| 权重 | 输入路径 | 编码器与对齐层 |
|---|---|---|
| [Twwilght/GMSA-Qwen3-4B](https://huggingface.co/Twwilght/GMSA-Qwen3-4B) | 含 `pytorch_model.bin` 的官方目录，或直接给出 `.bin` 文件 | 从权重推断 16 层编码器、1 层对齐层、秩 128 的 q/v 投影 LoRA。权重未记录 alpha，默认 32，可用 `--lora-alpha` 指定 |
| 项目自训 | 同时含 `config.json` 和 `model.safetensors` 的目录 | 加载已保存的网络结构和 LoRA 设置。显式指定的 alpha 须与配置一致 |

## 两阶段训练

训练数据为 UTF-8 JSONL，每行一条样本。自编码只读取 `input`。微调还需 `prompt` 和 `answer`，后者可为字符串或字符串列表，列表取首个非空答案。

```json
{"input":"Ed lives in Oslo.","prompt":"Where does Ed live?","answer":["Oslo","Oslo, Norway"]}
```

将训练文件放在示例路径或替换 `--train-file`。两阶段可分别指定数据。以下示例每次前向使用一条样本，每步累积 4 条，在 8× 和 16× 两种倍率间逐样本随机选择。

```bash
data=data/reproductions/gmsa
train=(--model-path "$model" --merge-sizes 8,16 --enc-window 0 --max-len 2048
       --grad-accum 4 --lr 1e-5 --weight-decay 0.01 --max-grad-norm 1 --seed 42)
"$scripts/train.sh" "${train[@]}" --stage autoencoding \
  --train-file "$data/ae.jsonl" --output-dir "$root/train/ae" --steps 5000 \
  --encoder-layers 8 --fusion-layers 1 --lora-r 128 --lora-alpha 32 \
  --lora-dropout 0.05 --lora-targets all-linear
"$scripts/train.sh" "${train[@]}" --stage finetune \
  --init-checkpoint "$root/train/ae" --train-file "$data/ft.jsonl" \
  --output-dir "$root/train/ft" --steps 10000
```

- 自编码使用指令 `Restate the aforementioned Text.`，目标为正文加 EOS。只更新编码器 LoRA 和对齐层的 Transformer 块。对齐层末尾的 norm 与解码器固定。
- 指令微调将编码器和对齐层设为 `eval()` 并冻结，更新整个解码器。省略 `--init-checkpoint` 时从基座初始化。初始化新模型时，`--lora-targets` 也可指定 `q_proj,v_proj` 等投影名。
- `--max-len` 优先为指令留出空间，再截断正文。自编码目标也按该上限单独截断，微调保留完整答案。截断后须保留正文。默认 `--merge-sizes 16`。非零窗长须能被所有候选组长整除。
- 小规模验证可用 `--max-samples 8 --steps 2 --logging-steps 1`。输出根目录保存最终 checkpoint、逐步 `metrics.jsonl` 和 `training_summary.json`。默认 `--save-steps 0`，正数表示按间隔把中间权重写入 `checkpoint-<step>/`。各 checkpoint 都含完整解码器。

### SwanLab 训练记录

训练默认使用 `--swanlab-mode online`，记录到 `gmsa-reproduction`，按阶段分组为 `gmsa_autoencoding` 或 `gmsa_finetune`。从项目根目录的 `.env` 读取 `SWANLAB_API_KEY`，仅当文件不存在时读取同名环境变量。`--swanlab-mode offline` 只记录到本地，`disabled` 关闭 SwanLab。两种模式都保留训练日志。

以下命令使用已有的 `metrics.jsonl` 和 `training_summary.json` 补传自编码阶段的训练曲线。

```bash
PYTHONPATH=src python -m reproductions.tracking --output-dir "$root/train/ae" --method gmsa --stage autoencoding
```

## 公共评估

先准备[公共数据](../../benchmarks/README.md)。下例沿用官方目录，评估自训模型时先设 `checkpoint="$root/train/ft"`。LongMemEval 生成后自动调用主环境评分，需配置[裁判凭据](../../benchmarks/longmemeval/README.md#问答评分)。其余示例只计算官方指标。

```bash
for task in locomo longmemeval qasper musique longbench_qa; do
  bash benchmarks/scripts/download_benchmarks.sh --benchmark "$task"
done
args=(--model-path "$model" --checkpoint "$checkpoint" --merge-size 16 --enc-window 0
      --batch-size-per-gpu 1)
"$scripts/eval_locomo.sh" "${args[@]}" --no-llm-as-judge
"$scripts/eval_longmemeval.sh" "${args[@]}" --split longmemeval_oracle
"$scripts/eval_longmemeval.sh" "${args[@]}" --split longmemeval_s_cleaned
"$scripts/eval_qasper.sh" "${args[@]}" --split test --no-llm-as-judge
"$scripts/eval_musique.sh" "${args[@]}" --split dev --no-llm-as-judge
"$scripts/eval_longbench_qa.sh" "${args[@]}" --no-llm-as-judge

eval_dir="$root/eval/$(basename "$checkpoint" .bin)"
"$scripts/dashboard.sh" --output-dir "$eval_dir"
```

LoCoMo 统计类别 1–4 的 F1 和记忆用量，LongMemEval 比较 S 与 Oracle 的裁判准确率，QASPER test 使用 Answer F1。MuSiQue-Ans v1.0 的 test 没有公开标签，使用完整 dev 的 2,417 题计算 Answer F1 和 EM。[LongBench-QA](../../benchmarks/longbench_qa/README.md) 默认评估六个英文 QA 子集，按子集等权平均 Answer F1。

`--merge-size` 默认 16。长度为 N 的正文产生 `ceil(N / merge_size)` 个软槽，尾组按实际长度平均。`--enc-window 0` 表示整篇编码。正窗长须为组长的整数倍，满窗按 `--max-encode-batch-size` 分批（默认 32，0 表示一次处理全部满窗），尾窗单独编码。全部组向量拼接后只做一次语义对齐。解码器按 `--prefill-chunk-size` 分块预填共享前缀，默认 4096。

评估目录为 `artifacts/reproductions/gmsa/eval/<checkpoint 名>/cr<组长>_w<窗长>_<任务>/`。传目录时保留目录名，直接传文件时去掉 `.bin` 后缀。看板可同时读取多个 checkpoint 的评估目录。用 `--output-id` 指定末级目录名，比较不同 alpha 时应分别命名。续评用相同参数追加 `--resume`。

## 统一诊断

下例根据当前 checkpoint 的 Oracle 评分[构造独立题池](../../src/latent_working_memory/v3_3/exploration/README.md)（`independent`），默认抽 80 道判对的可答题和 20 道护栏题。诊断参数 `--gmsa-lora-alpha` 的取值规则与评估一致。

跨模型比较可将构造参数 `--oracle-details PATH` 换成 `--common-pool common-a120-g30`，在 `diag` 中加入 `--pool common-a120-g30`。共同题池（`common`）从全部可答题中分层抽取 120 道，另含 30 道护栏题，无需模型评分。已有题池时跳过构造命令。

运行目录为 `longmemeval/<分组>/gmsa/<checkpoint>/<运行名>/`。独立题池归入 `independent`，借用其他 checkpoint 的独立题池时运行名追加 `__pool-<题池名>`。共同题池按题池名分组，例如 `common-a120-g30`。

```bash
pkg=latent_working_memory.v3_3.exploration
out=artifacts/v3-3/exploration
pool=(--alignment "$out/longmemeval_alignment.json" --pools-dir "$out/pools")
uv run --frozen python -m "$pkg.build_subset" "${pool[@]}" \
  --oracle-details "$eval_dir/cr16_w0_longmemeval_oracle/details.jsonl"

diag=(--method gmsa --model-path "$model" --checkpoint "$checkpoint"
      --merge-size 16 --enc-window 0 "${pool[@]}")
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

诊断目录用 `cr16` 表示整篇编码，`cr16_w512` 表示每 512 个 token 独立编码。后者在 exp7 和 exp7p 中按 `gmsa_window` 统计干扰槽相位，周期为 32 个槽。整篇编码无分窗相位。其余汇总与看板入口见[各实验说明](../../src/latent_working_memory/v3_3/exploration/README.md)。
