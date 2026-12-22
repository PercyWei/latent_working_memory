# 20261210_ICAE 防偏投影器 Stage 1

创建时间：20261210 10:41:51 Asia/Shanghai

最后修订时间：20261222 16:19:58 Asia/Shanghai

使用 Qwen3-ICAE 微调 checkpoint，保持 `mem=128` 和 `cr=4`。`P0` 是零初始化残差 MLP，`P1` 加入 EMA 中心化和可学习模长，`P2` 再加入跨文档去共线损失，`P3` 用原始词表方向的矩校准中心化后的表示。训练和推理使用 BF16 与 FlashAttention 2，投影器的几何运算和统计量使用 FP32。

## 运行准备

在已同步的服务器仓库根目录执行。训练和 dev 使用各自的 `{input, prompt, answer}` JSONL，同一正文的问答应保留在同一数据划分。默认从训练集抽取最多 128 篇不同正文初始化 EMA 和模长。

```bash
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
icae_python=~/envs/icae-v2/bin/python
exploration=latent_working_memory.v3_3.exploration
pkg="$exploration.exp5_antibias_projector"
out=artifacts/v3-3/exploration/exp5_antibias_projector
bench=data/benchmarks/longmemeval
train_data=data/reproductions/icae/finetune
common=(--model-path ~/models/Qwen3-4B-Instruct-2507
        --checkpoint ~/models/reproductions/icae/qwen3-4b-instruct-2507_finetune-e2_mem128-cr4.safetensors
        --train-file "$train_data/train.jsonl" --validation-file "$train_data/dev.jsonl")

train_exp5() {
  CUDA_VISIBLE_DEVICES=0 "$icae_python" -u -m "$pkg.train" "${common[@]}" "$@"
}
```

## Round 1 · 筛选投影结构

```bash
for proj in plain_mlp center_scale center_iso vocab_align; do
  train_exp5 --run-name "r1-${proj}_d0" --train-mode projector_only \
    --proj-mode "$proj" --num-distractors 0 --max-steps 500 || break
done
```

## Round 2 · 续训 Writer

先评估 Round 1，再将 `winner` 设置为选中的投影器。

```bash
winner=center_iso
train_exp5 --run-name "r2-${winner}_d0" --train-mode encoder_projector \
  --proj-mode "$winner" --num-distractors 0 --max-steps 1000
```

## Round 3 · Small-D 与可训练 Reader

保留固定三个干扰文档的 Writer 对照，并分别运行两个数据设置的 Reader LoRA。可用 `--num-distractors 2 4` 在指定区间均匀抽样。

```bash
train_exp5 --run-name "r3-${winner}-writer_small-d" --train-mode encoder_projector \
  --proj-mode "$winner" --num-distractors 3 --abstention-prob 0.15 --max-steps 1000
train_exp5 --run-name "r3-${winner}-joint_d0" --train-mode joint_unfreeze \
  --proj-mode "$winner" --num-distractors 0 --max-steps 1000
train_exp5 --run-name "r3-${winner}-joint_small-d" --train-mode joint_unfreeze \
  --proj-mode "$winner" --num-distractors 3 --abstention-prob 0.15 --max-steps 1000
```

双卡时，用 `CUDA_VISIBLE_DEVICES=0,1 "$icae_python" -m torch.distributed.run --standalone --nproc-per-node=2 -m "$pkg.train"` 替换单卡 Python 入口。默认产物在 `$out/runs/<run_name>/`，包含 `config.json`、`metrics.jsonl` 和 `checkpoints/step-*/`。训练指标按 optimizer step 记录，token 计数包含正文和实际送入 Writer、Reader 的非填充 token。需要高频率查看连续 `dev/*` 曲线时，可传入 `--max-dev-samples 512 --eval-steps 50` 在内存中按固定种子抽样验证（不落盘派生文件）。

## SwanLab 实时记录与回放

训练默认关闭 SwanLab。要在线记录，在训练命令末尾追加以下参数，并为同组对照使用相同的 `--swanlab-group`。

```bash
--swanlab-mode online \
  --swanlab-project latent-working-memory-v3-3-exploration \
  --swanlab-group exp5-round2
```

已完成的训练可用原有的 `config.json` 和 `metrics.jsonl` 回放，例如批量上传 Round 1。

```bash
.venv/bin/python -m "$pkg.tracking" \
  --run-dir "$out"/runs/r1-* \
  --swanlab-project latent-working-memory-v3-3-exploration \
  --swanlab-group exp5-round1
```

实时和回放共用仓库根环境中的 SwanLab worker、面板和指标定义。run ID 和在线 URL 保存在各 run 目录的 `swanlab.json` 中。

## 评估与汇总

评估加载指定 run 的最后一个 checkpoint，按训练配置中原始 ICAE 权重的文件名（去掉扩展名）选择 [LongMemEval 题池](../README.md)。可用 `--pool` 指定其他独立题池或共同题池，如 `--pool common-a120-g30`。按顺序拼接 `pools/<pool_name>.json` 中的可答题和护栏题。`--max-questions` 截取合并列表的前若干题。初筛可用 `--max-questions 20`，并指定独立的 `--output-root` 保存结果。结果写入 `<output-root>/eval/<run_name>/<phase>_<source>/`，切换题池时使用不同的输出根目录。中断后沿用原参数并追加 `--resume`。

```bash
root=artifacts/v3-3/exploration
run="r2-${winner}_d0"
for phase in d0 dall; do
  CUDA_VISIBLE_DEVICES=0 "$icae_python" -u -m "$pkg.eval_bridge" \
    --run-dir "$out/runs/$run" --phase "$phase" --benchmark-data "$bench" \
    --alignment "$root/longmemeval_alignment.json" --pools-dir "$root/pools" || break
  .venv/bin/python -m "$exploration.score_subset" --benchmark-data "$bench" \
    --predictions "$out/eval/$run/${phase}_s/predictions.jsonl" --resume || break
done
"$icae_python" -m "$pkg.summarize" --root "$out" \
  --exp4-summary artifacts/v3-3/exploration/exp4_causal_intervention/report/summary.json
```

`report/summary.json` 和 `report/report.md` 汇集裁判评分、生成退化率及诊断指标。可选的 exp4 汇总提供 Qwen3-ICAE 基线和 `kv_l0_6_lv0.5` 参照。
