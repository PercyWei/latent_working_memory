# 20261211_ICAE 虚拟干扰缩放

创建时间：20261211 11:42:31 Asia/Shanghai

最后修订时间：20261211 11:42:31 Asia/Shanghai

Virtual Distractor Scaling（VDS）在训练时把 `log(α)` 加到 Reader 对干扰记忆槽的 attention logit 上，相当于在 softmax 中将对应权重乘以 α。Writer 的原始槽位直接作为 Reader 输入。训练使用 BF16、SDPA 和梯度检查点，独立评估使用原生 FlashAttention 2。

| 设置 | `--train-mode` | `--vds-alpha-max` | `--vds-mask-mode` | 对照含义 |
|---|---|---:|---|---|
| V0 | `joint_unfreeze` | 1 | `cross_doc` | 同数据、同可训参数的常规训练 |
| V1 | `encoder_only` | 64 | `cross_doc` | 训练 Writer LoRA 和记忆嵌入 |
| V2 | `joint_unfreeze` | 64 | `cross_doc` | 在 V1 基础上同时训练 Reader LoRA |
| V3 | `joint_unfreeze` | 64 | `qa_only` | 仅问题、答案及其模板位置读取干扰槽时加偏置 |

`cross_doc` 也缩放后续其他文档对干扰槽的注意力，同一文档内部保留原权重。默认先以 20% 的概率抽纯正例（D=0），其余样本使用 `--num-distractors 3`，其中 15% 替换为全干扰拒答题。指定两个 D 值可从闭区间内均匀抽样。α 上限在前 10% 的 optimizer steps 内由 1 升至 4，接下来的 40% 升至 64，两段均按对数插值。每个 microbatch 内，各含干扰样本独立均匀采样 `log(α)`，纯正例固定为 0。

## 训练与记录

在 GPU 服务器仓库根目录使用 ICAE 复现环境。train 和 dev 各读取一个含 `input`、`prompt`、`answer` 字段的 JSONL 文件。

```bash
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
icae_python=~/envs/icae-v2/bin/python
exploration=latent_working_memory.v3_3.exploration
pkg="$exploration.exp6_virtual_distractor_scaling"
out=artifacts/v3-3/exploration/exp6_virtual_distractor_scaling
data_dir=data/reproductions/icae/finetune
common=(--model-path ~/models/Qwen3-4B-Instruct-2507
        --checkpoint ~/models/reproductions/icae/qwen3-4b-instruct-2507_finetune-e2_mem128-cr4.safetensors
        --train-file "$data_dir/train.jsonl" --validation-file "$data_dir/dev.jsonl")

CUDA_VISIBLE_DEVICES=0,1 "$icae_python" -m torch.distributed.run --standalone \
  --nproc-per-node=2 -m "$pkg.train" "${common[@]}" --run-name v2 \
  --train-mode joint_unfreeze --vds-alpha-max 64 --vds-mask-mode cross_doc
```

切换对照时按表替换三个参数及 `--run-name`。单卡入口为 `CUDA_VISIBLE_DEVICES=0 "$icae_python" -m "$pkg.train"`。默认写入 `$out/runs/<run_name>/` 下的 `config.json`、`metrics.jsonl` 和 `checkpoints/step-XXXXXX/`。每个 checkpoint 含 Writer adapter 和记忆嵌入，联合训练另存 Reader adapter。dev 在同一批样本上用 α=1 计算 `dev/loss`，若设置的上限大于 1，还用固定上限计算 `dev/vds_loss`。

实时记录可在训练命令追加 `--swanlab-mode online --swanlab-group exp6-vds`。补传沿用同一组指标和 optimizer step。

```bash
.venv/bin/python -m "$pkg.tracking" --run-dir "$out/runs/v2" --swanlab-group exp6-vds
```

## LongMemEval 评估

独立评估读取最后一个 checkpoint，在 D=0 和 D=all 上均使用原生注意力。以下命令使用 S 来源，Oracle 来源可传 `--source oracle`。中断后原参数追加 `--resume` 可继续生成。

```bash
for phase in d0 dall; do
  CUDA_VISIBLE_DEVICES=0 "$icae_python" -m "$pkg.eval_bridge" \
    --run-dir "$out/runs/v2" --phase "$phase" --source s || break
  .venv/bin/python -m "$exploration.score_subset" --benchmark-data data/benchmarks/longmemeval \
    --predictions "$out/eval/v2/${phase}_s/predictions.jsonl" --resume || break
done
.venv/bin/python -m "$pkg.summarize" --root "$out"
```

`report/summary.json` 和 `report/report.md` 按题等权汇总裁判结果及逐层诊断。L0 干扰有效 logit 按干扰 token 归一化，L1 Q 漂移取最后一个问题位置与同题 D=0 的余弦。默认从 exp4 汇总引入 Qwen3-ICAE 的 `baseline` 和 `kv_l0_6_lv0.5`，也可用 `--exp4-summary` 指定汇总文件。
