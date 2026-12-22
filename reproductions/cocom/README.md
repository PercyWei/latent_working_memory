# 20261221_COCOM 两阶段训练、公共评估与统一诊断

创建时间：20261221 16:27:12 Asia/Shanghai

最后修订时间：20261222 16:17:32 Asia/Shanghai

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

训练文件为 UTF-8 JSONL，每行一条样本。预训练读取 `text` 或 `input`。微调从 `input`、`context` 或 `docs` 读取正文，文档列表用两个换行符拼接。问题字段可用 `prompt`、`question` 或 `query`。答案字段可用 `answer` 或 `mistral_label`，字符串列表取首个非空答案。

| 文件 | 示例行 |
|---|---|
| `pretrain.jsonl` | `{"text":"Ed moved to Oslo in June. He works at the museum."}` |
| `finetune.jsonl` | `{"docs":["Ed moved to Oslo in June.","He works at the museum."],"question":"Where does Ed live?","answer":["Oslo","Oslo, Norway"]}` |

```bash
data=data/reproductions/cocom
train=(--model-path "$model" --enc-window 128 --grad-accum 4 --lr 1e-5
       --weight-decay 0.01 --max-grad-norm 1 --lora-dropout 0.1 --seed 42)
"$scripts/train.sh" "${train[@]}" --stage pretrain \
  --train-file "$data/pretrain.jsonl" --output-dir "$root/train/pretrain" \
  --compr-rate 4 --lora-r 16 --ae-ratio 0.5 --steps 5000
"$scripts/train.sh" "${train[@]}" --stage finetune \
  --init-checkpoint "$root/train/pretrain" --train-file "$data/finetune.jsonl" \
  --output-dir "$root/train/finetune" --steps 10000
```

- 预训练每次抽一篇正文。默认以 0.5 的概率做自编码，给解码器输入 `<AE>` 与一窗记忆，目标为该窗原文加 EOS。续写任务只输入前一窗记忆，目标为同篇的下一窗加 EOS。正文不足或恰好一窗时，续写按中点切开。启用续写时每篇至少需要两个 token。
- 微调从 `--init-checkpoint` 加载模型，沿用其中的压缩倍率、LoRA 秩和 `sep`。记忆放在 QA 聊天模板的用户消息开头，随后是两个换行符和问题。只对答案加 EOS 计算损失。两阶段均只更新共享 LoRA，每次前向使用一条样本，按 `--grad-accum` 累积后执行一次 AdamW 更新。
- 新建模型默认 `--compr-rate 4 --lora-r 16`，加 `--sep` 启用窗间分隔。小规模验证可用 `--max-samples 8 --steps 2 --logging-steps 1`。输出目录保存最终 `config.json`、`model.safetensors`、`metrics.jsonl` 与 `training_summary.json`。`--save-steps` 默认 0，设正数时按间隔另存 `checkpoint-<step>/`。各 checkpoint 均含完整模型，初始化下一阶段时优化器和步数从头开始。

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
