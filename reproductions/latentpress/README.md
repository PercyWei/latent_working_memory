# 20261215_LatentPress 训练、公共评估与统一诊断

创建时间：20261215 11:11:14 Asia/Shanghai

最后修订时间：20261224 16:12:53 Asia/Shanghai

[LatentPress（arXiv:2609.01507）](https://arxiv.org/abs/2609.01507) 用冻结解码器的底层编码历史，学习一个投影和一个门控，将历史写成连续软槽。本项目用 `simple` 均匀压缩，支持 §4.2 的问答监督（`sourceqa`）和 UltraChat 重构与蒸馏（`uniform_fkl`）。评估时压缩用户与助手的全部历史，系统提示和问题留给解码器。[上游固定提交与掩码实现](UPSTREAM.md) · [公共评估](#公共评估) · [统一诊断](#统一诊断)

## 环境与数据

以下命令从 Linux x86-64 GPU 服务器的项目根目录执行。[公共安装器](../README.md#评估环境) 在 `~/envs/latentpress` 准备 Python 3.11 和[固定依赖](requirements-eval.txt)，复用 `~/wheels/` 中的 PyTorch 2.8.0+cu128 与 FlashAttention 2.8.3，缺失时按官方地址下载。训练与评估默认加载 BF16 基座，CUDA 使用 FlashAttention 2，关闭全局 autocast。FP32 投影与门控融合后转回基座精度。

```bash
bash reproductions/setup_eval_env.sh latentpress
source ~/envs/latentpress/bin/activate
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}" TOKENIZERS_PARALLELISM=false

model="$HOME/models/Qwen3-4B-Instruct-2507"
scripts=reproductions/latentpress/scripts
root=artifacts/reproductions/latentpress
```

基座目录须含 Hugging Face 模型和 tokenizer。SourceQA 训练与公共评估需要聊天模板和 EOS。也可以用其他提供 `model.embed_tokens`、`model.rotary_emb` 和同类因果层接口的本地 CausalLM。训练与读出使用同一基座。需要准备示例模型时运行 `hf download Qwen/Qwen3-4B-Instruct-2507 --local-dir "$model"`。

下载脚本从上游固定提交取数，默认保存到 `data/reproductions/latentpress/`，跳过已有的非空文件。按需选择 `--dataset sourceqa|ultrachat|all`。省略该参数时只下载 SourceQA，`all` 下载下表两份文件。

| 下载参数 | 训练目标 | 省略 `--train-file` 时使用的文件 |
|---|---|---|
| `--dataset sourceqa` | `--objective sourceqa`（默认） | `longbench_sourceqa_train_balanced.json` |
| `--dataset ultrachat` | `--objective uniform_fkl` | `ultrachat_train.json` |

```bash
bash "$scripts/download_data.sh" --dataset all
```

若下载时指定 `--output-dir PATH`，训练时用 `--train-file` 指向相应文件。为避免 LongMemEval Oracle 评估数据泄漏，两种训练均不使用上游的 `longmemeval_qa_train.json`，下载选项 `all` 也不包含它。

## 单卡训练

[训练入口](training.py) 也可用 `PYTHONPATH=src python -u -m reproductions.latentpress.training` 加相同参数启动。两种目标都使用 AdamW，仅更新投影和门控。默认倍率为 8×，下面两组命令各自依次训练 4×、8×、16×，分别保存 checkpoint。

### SourceQA 问答监督

输入为 JSON 数组，每项含 `passage` 和 `qas`，每条问答含 `q`、`a`。

```bash
for factor in 4 8 16; do
  bash "$scripts/train.sh" --model-path "$model" \
    --output-dir "$root/train/qwen3-4b-instruct-2507_sourceqa-2048_cr$factor" --factor "$factor" \
    --enc-layers 2 --max-len 2048 --steps 1000 --qa-accum 8 \
    --lr 1e-4 --max-grad-norm 1.0 --seed 0 --no-abstain
done
```

正文截断后整段编码，每步随机有放回抽取 8 条问答。聊天模板关闭思考，默认提示含 `Give a short answer.`，`--abstain` 改为允许回答 `NOT MENTIONED`。仅对答案和 EOS 计算 FP32 交叉熵。小规模试跑可另设输出目录并加 `--max-samples 8 --steps 2 --qa-accum 2`，这里 `--max-samples` 限制展平后的问答条数。

### UltraChat 重构与前向 KL 蒸馏

```bash
for factor in 4 8 16; do
  bash "$scripts/train.sh" --model-path "$model" --objective uniform_fkl \
    --output-dir "$root/train/qwen3-4b-instruct-2507_uniform-fkl-2048_cr$factor" --factor "$factor" \
    --enc-layers 2 --max-len 2048 --steps 1000 --n-chunks 400 \
    --batch-size 1 --grad-accum 1 --fkl-weight 1.0 \
    --lr 1e-4 --max-grad-norm 1.0 --seed 0
done
```

每个 JSON 数组元素是一段对话。从 `turns` 或 `messages` 逐轮读取，按 `role: content` 每轮一行拼接后分词。`--max-samples` 在切块前限制读取的对话数。短对话右侧补齐至 `--max-len`，长对话按该长度切成不重叠的整块，丢弃不足一块的尾段。按文件顺序最多保留 `--n-chunks` 块。

每步累积 `--grad-accum` 个批次，每批有放回均匀抽取 `--batch-size` 块。冻结解码器以软槽和原文为输入做下一词元预测，教师分布来自同一解码器只读原文的前向计算。重构交叉熵与前向 KL 散度先在每批有效目标位置上取平均，再对各批次等权平均。总损失为 `loss = recon_loss + fkl_weight × fkl_loss`，设 `--fkl-weight 0` 可跳过教师前向，只训练重构。

### 训练产物

两个目标共用 checkpoint 格式。`config.json` 和 `training_summary.json` 中的 `num_samples` 记录实际问答条数或实际对话块数。`uniform_fkl` 的 `n_chunks` 记录块数上限。

| 输出 | 用途 |
|---|---|
| `config.json`、`adapter.safetensors` | 评估和诊断所需的 checkpoint。三个 FP32 张量为 `adapter.weight`、`gate.weight`、`gate.bias` |
| `metrics.jsonl` | 每步的平均损失、指数移动平均（EMA）、裁剪前梯度范数、学习率、显存峰值、单步耗时、累计耗时和跳步标志。`uniform_fkl` 另记 `recon_loss` 和未加权的 `fkl_loss`。终端默认每 10 步输出一次，间隔由 `--logging-steps` 指定 |
| `training_summary.json` | 数据规模、超参数、实际更新步数、非有限值跳步数、所有训练步中的最大显存峰值和总耗时 |
| `checkpoint-<step>/` | `--save-steps` 为正时按间隔保存的中间权重，默认 0，仅在根目录保存最终权重 |

### SwanLab 训练记录

训练默认使用 `--swanlab-mode online`，记录到 `latentpress-reproduction`，按目标分组为 `latentpress_sourceqa` 或 `latentpress_uniform_fkl`。从项目根目录的 `.env` 读取 `SWANLAB_API_KEY`，仅当文件不存在时读取同名环境变量。`--swanlab-mode offline` 只记录到本地，`disabled` 关闭 SwanLab。两种模式都保留训练日志。

以下命令使用已有的 `metrics.jsonl` 和 `training_summary.json` 补传 UltraChat 8× 的训练曲线。

```bash
PYTHONPATH=src python -m reproductions.tracking \
  --output-dir "$root/train/qwen3-4b-instruct-2507_uniform-fkl-2048_cr8" --method latentpress --stage uniform_fkl
```

## 公共评估

先准备[公共数据](../../benchmarks/README.md)。示例使用 SourceQA 8× checkpoint。评估和诊断 UltraChat 8× 时将 `name` 设为 `qwen3-4b-instruct-2507_uniform-fkl-2048_cr8`。LongMemEval 生成后自动调用项目主环境评分，需预先设置[裁判凭据](../../benchmarks/longmemeval/README.md#问答评分)。其余任务示例只计算官方指标，去掉 `--no-llm-as-judge` 可同时计算裁判准确率。

```bash
for task in locomo longmemeval qasper musique longbench_qa; do
  bash benchmarks/scripts/download_benchmarks.sh --benchmark "$task"
done

name=qwen3-4b-instruct-2507_sourceqa-2048_cr8
checkpoint="$root/train/$name"
args=(--model-path "$model" --checkpoint "$checkpoint" --enc-window 512 --batch-size-per-gpu 1)
bash "$scripts/eval_locomo.sh" "${args[@]}" --no-llm-as-judge
bash "$scripts/eval_longmemeval.sh" "${args[@]}" --split longmemeval_oracle
bash "$scripts/eval_longmemeval.sh" "${args[@]}" --split longmemeval_s_cleaned
bash "$scripts/eval_qasper.sh" "${args[@]}" --split test --no-llm-as-judge
bash "$scripts/eval_musique.sh" "${args[@]}" --split dev --no-llm-as-judge
bash "$scripts/eval_longbench_qa.sh" "${args[@]}" --no-llm-as-judge
```

[评估适配器](evaluation/locomo_adapter.py) 对整段正文分词，不额外添加特殊标记。每 F 个 token 均值池化为一个槽，末组右侧补零，总计 `ceil(N/F)` 个槽。解码器预填模板前缀和全部槽，同一正文各题共享只读 KV 缓存，分别续接问题与模板后缀。生成结果保留模型输出中的多余对话轮次。

- `--enc-window` 默认 512，正数须为 F 的整数倍，0 表示整段前向。分窗时各窗独立做因果编码，窗内位置从零开始。
- `--max-encode-batch-size` 默认 32，限制每批满窗数。0 表示一次编码全部满窗。尾窗单独编码。
- `--prefill-chunk-size` 默认 4096，控制解码器每次预填的位置数。公共评估可用 `CUDA_VISIBLE_DEVICES=0,1` 分卡。

默认输出目录为 `artifacts/reproductions/latentpress/eval/<checkpoint 名>/cr<F>_w<窗长>_<任务>/`，包含 `evaluation_config.json`、`details.jsonl`、`summary.json`。用 `--output-id` 指定完整末级目录名，原命令追加 `--resume` 续评。

| 任务 | 默认后缀 | 主要指标 |
|---|---|---|
| LoCoMo 类别 1–4 | `locomo` | 按题平均 F1，按对话平均记忆槽数和保留比例 |
| LongMemEval S / Oracle | `longmemeval_s_cleaned` / `longmemeval_oracle` | 裁判准确率 |
| QASPER test | `qasper_test` | Answer F1 |
| MuSiQue-Ans v1.0 完整 dev（2,417 题） | `musique_dev` | Answer F1 和 EM，test 无公开标签 |
| [LongBench-QA](../../benchmarks/longbench_qa/README.md) 英文六子集 test | `longbench_qa` | Answer F1 和 Judge Accuracy 按子集等权平均 |

LongBench-QA 按子集使用官方生成预算。可追加 `--subsets qasper hotpotqa --output-id cr8_w512_longbench_qa_qasper-hotpotqa` 将指定子集单独保存，或用 `--max-new-tokens` 统一指定生成上限。

看板接收一个或多个 checkpoint 评估目录，按压缩倍率和编码窗长区分运行。

```bash
eval_dir="$root/eval/$name"
bash "$scripts/dashboard.sh" --output-dir "$eval_dir"
```

## 统一诊断

下例从 SourceQA 8× 权重的 Oracle 判对题中抽 80 道可答题，另抽 20 道护栏题，构造该 checkpoint 的[独立题池](../../src/latent_working_memory/v3_3/exploration/README.md)（`independent`）。

跨模型比较可将构造参数 `--oracle-details PATH` 换成 `--common-pool common-a120-g30`，将诊断参数 `--pool "$name"` 改为 `--pool common-a120-g30`。共同题池（`common`）从全部可答题中分层抽取 120 道，另含 30 道护栏题，无需模型评分。已有题池时跳过构造命令。

运行目录为 `longmemeval/<分组>/latentpress/<checkpoint>/<运行名>/`。独立题池归入 `independent`，借用其他 checkpoint 的独立题池时运行名追加 `__pool-<题池名>`。共同题池按题池名分组，例如 `common-a120-g30`。

```bash
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
pkg=latent_working_memory.v3_3.exploration
out=artifacts/v3-3/exploration
pool=(--alignment "$out/longmemeval_alignment.json" --pools-dir "$out/pools")
uv run --frozen python -m "$pkg.build_subset" "${pool[@]}" \
  --oracle-details "$eval_dir/cr8_w512_longmemeval_oracle/details.jsonl"

diag=(--method latentpress --model-path "$model" --checkpoint "$checkpoint"
      --enc-window 512 "${pool[@]}" --pool "$name" --levels 0 all)
python -u -m "$pkg.exp1_collapse_mechanism.step1" "${diag[@]}"
python -u -m "$pkg.exp1_collapse_mechanism.step2" "${diag[@]}"
python -u -m "$pkg.exp1_collapse_mechanism.step3" "${diag[@]}" --gamma 0 1
python -u -m "$pkg.exp2_shallow_norm_decomp.run" "${diag[@]}"
python -u -m "$pkg.exp3_soft_token_geometry.run" "${diag[@]}"
python -u -m "$pkg.exp7_unified_xray_probe.run" "${diag[@]}" --chunk-size 8192
```

诊断名称在默认 512 窗长时为 `cr8`，其他窗长带 `_w<窗长>`。会话以双换行拼接并整篇分词。跨会话的共享槽优先归证据。非零干扰下，exp1 Step 2、exp2、exp3 与 exp7 将软槽读出条件 `full` 和等长干扰文本替换条件 `text` 配对，保持证据和问题的绝对位置。这里的 `full` 是诊断条件名，编码器始终为 `simple`。

[exp7](../../src/latent_working_memory/v3_3/exploration/exp7_unified_xray_probe/README.md) 可用 `CUDA_VISIBLE_DEVICES=0,1` 双卡分题。分窗相位 `latentpress_window` 从正文首槽计数，周期为窗长除以 F，默认 8× 时为 64。整段编码（`--enc-window 0`）没有周期相位。

下列命令在各实验的 `report/` 生成汇总和报告。

```bash
uv run --frozen python -m "$pkg.exp1_collapse_mechanism.summarize_results" \
  --input-root "$out/exp1_collapse_mechanism"
uv run --frozen python -m "$pkg.exp2_shallow_norm_decomp.summarize" \
  --input-root "$out/exp2_shallow_norm_decomp"
uv run --frozen python -m "$pkg.exp3_soft_token_geometry.summarize" \
  --input-root "$out/exp3_soft_token_geometry"
uv run --frozen python -m "$pkg.exp7_unified_xray_probe.summarize" \
  --input-root "$out/exp7_unified_xray_probe"
```

## CPU 验证

从项目根目录用主环境运行。测试在临时目录生成微型 Qwen3、tokenizer、合成问答、对话和诊断题池，无需下载权重、训练集或调用裁判。

```bash
uv run --frozen pytest tests/test_latentpress_reproduction.py tests/v3_3/test_latentpress_exploration.py -q
```
