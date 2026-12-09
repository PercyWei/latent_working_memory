# 20261208_exp4_causal_intervention_软压缩在线因果干预

创建时间：20261208 16:24:55 Asia/Shanghai

最后修订时间：20261209 10:25:13 Asia/Shanghai

在 [LongMemEval 共用子集](../README.md)上干预 ICAE 和 SDCC 的 soft token。模块 A 在 `k=0` 的核心会话上检验输入模长、静态模板和 K/V 去偏对读出的影响。模块 B 在 `k=all` 的完整软前缀上检验相同机制能否改善问题表征、证据区分和答案生成。护栏题（ID 含 `_abs`）用于衡量应拒答场景的表现，其 `k=0` 使用清单指定的核心会话。

## 2-Fold Out-of-Sample 静态基

以 checkpoint 在 `subset.json` 的完整可答题列表和共用护栏列表分别按索引奇偶分折。每折扫描两类题在所选时间轴（`--clock s|oracle`）的全部核心和干扰会话，对角色与正文对的序列计算 SHA-1 内容哈希。静态拟合仅使用本折可答题，被选题仍按 `k=all` 编码。经互斥会话归属分配后，排除归属于跨折重复会话的位置，把剩余软位置合并为一个拟合集。在整篇双向编码和因果预填中，完整历史仍参与上下文计算。

每折在 FP64 下累计 L0 向量均值和模长均值。ICAE 额外按段内位置拟合模板，未见位置用全局向量均值填充，默认周期 128。逐层 K 取逆 RoPE 后的向量，逐层 V 直接读缓存。对每层每个 KV head 保留 K/V 均值与中心协方差前四个方向（最多 `head_dim` 个）。另外用读端词表输入矩阵计算全局模长参照，ICAE 使用原始生成词表。

评估每道题时只读对侧折静态基。可用 `--basis-max-questions N` 截取每折前 N 道拟合题，完整折号和重叠检查域保持固定。评估题数 `--max-questions` 独立控制。权重和元数据写入 `basis.pt`，通过 `weights_only=True` 加载。相邻的 `basis_summary.json` 记录模型配置、完整题目分折、拟合 ID、跨折重叠哈希、输入指纹、每折保留位置数及跨折均值余弦。

## 干预矩阵

干预接收有序的软位置并集。证据与干扰标签用于被动遥测。L0 模长缩放对所有软位置乘同一个常数，等于目标模长除以对侧折的平均 L0 模长。目标默认取词表模长参照，可用 `--norm-target` 指定。残差模式减去对侧折模板，静态模式以模板替换软输入。ICAE 按并集中的顺序循环使用位置模板，SDCC 在各软位置使用同一个向量均值。

V 去偏逐 head 去除沿静态均值单位方向的投影，去除比例为 `--lambda-v`。K 去偏在 RoPE 前处理，Mistral 使用 `k_proj` 的输出，Qwen3 使用 `k_norm` 的输出。K 均值模式按 `--lambda-k` 减去均值。Top-4 模式同时减去以均值为中心的 K 在拟合子空间上的投影。默认自动模式为 ICAE Top-4、SDCC 均值。K/V 干预发生在原生分块预填，以处理后的注意力输出驱动后续层。

| 模块 A 条件 | L0 输入 | V 去偏层 | K 去偏层 |
|---|---|---|---|
| `A0_baseline` | 原始 | — | — |
| `A1_norm_scale` | 模长缩放 | — | — |
| `A2_residual` | 输入减模板 | — | — |
| `A2_static` | 模板 | — | — |
| `A3_v_l0_6` | 原始 | L0–L6 | — |
| `A3_v_all` | 原始 | 全层 | — |
| `A3_k_l0` | 原始 | — | L0 |
| `A3_k_l0_6` | 原始 | — | L0–L6 |
| `A3_kv_l0_6` | 原始 | L0–L6 | L0–L6 |
| `A3_kv_all` | 原始 | 全层 | 全层 |

| 模块 B 条件 | L0 输入 | V 去偏层 | K 去偏层与模式 | 默认后端 |
|---|---|---|---|---|
| `B0_baseline` | 原始 | — | — | ICAE、SDCC |
| `B1_v_l0_6` | 原始 | L0–L6 | — | ICAE、SDCC |
| `B1_v_all` | 原始 | 全层 | — | ICAE、SDCC |
| `B2_k_l0` | 原始 | — | L0 自动 | ICAE、SDCC |
| `B2_k_l0_6` | 原始 | — | L0–L6 自动 | ICAE、SDCC |
| `B2_k_l0_mean_only` | 原始 | — | L0 均值 | ICAE |
| `B2_k_l0_6_mean_only` | 原始 | — | L0–L6 均值 | 显式选择 |
| `B3_kv_l0_6` | 原始 | L0–L6 | L0–L6 自动 | ICAE、SDCC |
| `B3_kv_all` | 原始 | 全层 | 全层自动 | ICAE、SDCC |
| `B4_norm_scale` | 模长缩放 | — | — | ICAE |

模块 A 默认运行全表。两个模块都可用 `--groups` 指定表内子集。对含相应去偏操作的分组，传入多个 `--lambda-v` 或 `--lambda-k` 值会展开强度组合。条件名用 `_lv`、`_lk`、`_nt` 记录偏离默认值的配置。保留对应的基线组可在同一运行内计算配对差。

## 遥测与生成

- 原生前缀预填记录每层 soft token 的 L0 方向余弦、相对残差更新与残差模长，以及证据区、干扰区各自的 L0 方向余弦。
- 问题末位记录四区注意力权重占比、输出投影前后模长、软区及两个子区的 V 偏置比，以及证据和干扰区的逐 token 有效 logit 及其差值。
- 问题后缀的层输入残差流用于计算 Q 模长和内部方向余弦。模块 B 对每题额外执行一次原始 `k=0` 预填和首步前向，以同一题的该残差流计算平均和末位 Q 漂移余弦，以及模长比。护栏题也执行此流程。
- 首步 logits 给出 EOS 相对最佳其他候选的 margin。随后贪心生成至 EOS 或预算上限，保存 token ID、答案文本和生成行为指标。分层统计中缺失的区域或无法取得的度量写为 `null`。

## A100 运行

在已同步的服务器仓库根目录执行以下 Bash 命令。正式读端使用 BF16 权重、原生 FlashAttention 2 和关闭的全局 `autocast`。ICAE 使用物理 GPU 0，SDCC 使用物理 GPU 1。模型与 checkpoint 路径取服务器已有配置。

```bash
cd /data/percyw/projects/latent_working_memory
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

exploration=latent_working_memory.v3_3.exploration
pkg="$exploration.exp4_causal_intervention"
data=data/benchmarks/longmemeval
manifest=artifacts/v3-3/exploration/subset.json
out=artifacts/v3-3/exploration/exp4_causal_intervention
exp4_common=(--manifest "$manifest" --benchmark-data "$data" --output-root "$out"
             --clock s --chunk-size 8192)

sdcc_name=ctxcomp-semi-dynamic-mean_pooling-doclen=1200to64-ratios=0.5_0.03125-enc=Qwen3-4B-Instruct-2507-lora-dec=Qwen3-4B-Instruct-2507-lora
mistral_icae=(--method icae --model-path ~/models/Mistral-7B-Instruct-v0.2
              --checkpoint ~/models/reproductions/icae/mistral_7b_ft_icae.safetensors)
qwen_icae=(--method icae --model-path ~/models/Qwen3-4B-Instruct-2507
           --checkpoint ~/models/reproductions/icae/qwen3-4b-instruct-2507_finetune-e2_mem128-cr4.safetensors)
sdcc=(--method sdcc --model-path ~/models/Qwen3-4B-Instruct-2507
      --checkpoint ~/models/reproductions/sdcc/semi-dynamic/"$sdcc_name")

run_exp4() {
  CUDA_VISIBLE_DEVICES=0 ~/envs/icae-v2/bin/python -u -m "$pkg.run" "${exp4_common[@]}" "${mistral_icae[@]}" "$@" &&
  CUDA_VISIBLE_DEVICES=0 ~/envs/icae-v2/bin/python -u -m "$pkg.run" "${exp4_common[@]}" "${qwen_icae[@]}" "$@" &&
  CUDA_VISIBLE_DEVICES=1 ~/envs/sdcc/bin/python -u -m "$pkg.run" "${exp4_common[@]}" "${sdcc[@]}" "$@"
}
```

### 静态基、模块 A 与模块 B

```bash
# 全量拟合静态基，供后续运行复用
run_exp4 --phase basis

# 模块 A，80 道可答题，k=0
run_exp4 --phase module_a --run-tag module-a

# 模块 B 初筛，清单前 20 道可答题，k=all
run_exp4 --phase module_b --run-tag module-b-screen-20 --max-questions 20 --lambda-v 0.5 1.0

# 模块 B 全量，80 道可答题和 20 道护栏题，k=all
run_exp4 --phase module_b --run-tag module-b-full-80-20 --include-guard
```

`--phase all` 在同一运行下依次处理两模块，并在需要时先拟合静态基。模块独立运行时先准备静态基。各运行的默认标签为 `module_a`、`module_b` 或 `all`。中断后用原命令追加 `--resume`，运行会验证计划、跳过已有逐题结果并重建完整的评分输入。可用 `--basis-path` 显式指定静态基文件，或在 `basis` / `all` 阶段用 `--overwrite-basis` 重新拟合。SDCC 默认使用动态压缩，`--ratio` 可指定固定保留比例。

默认路径为 `<output-root>/longmemeval/<method>/<checkpoint>/<compression>_<clock>/`。静态基位于 `basis/`，各运行位于 `<run-tag>/`，内含 `plan.json` 与完成标记 `done.json`。每个条件单独保存 `condition.json`、`records.jsonl` 与 `predictions.jsonl`。

### 裁判评分与汇总

在仓库根目录的 `.env` 或当前环境中设置 `OPENAI_API_KEY`。以下命令对模块 A 和模块 B 的各个条件执行 LongMemEval 裁判，支持从部分判定继续。

```bash
find "$out/longmemeval" -type f \( -path '*/module-a/*/predictions.jsonl' \
  -o -path '*/module-b-*/*/predictions.jsonl' \) -print0 |
while IFS= read -r -d '' predictions; do
  .venv/bin/python -m "$exploration.score_subset" --benchmark-data "$data" \
    --predictions "$predictions" --resume || exit 1
done

.venv/bin/python -m "$pkg.summarize" --root "$out"
```

`summarize` 在所选根路径下发现已完成的运行，写入 `report/summary.json` 和 `report/report.md`。报告含生成指标、总裁判准确率、可答题和护栏题准确率、L0 / L1 / L2 / L4–L6 / L6 / L7 / L8+ 层切片及 L7/L6 的 Q 模长比。按同一运行内的题目与 `A0_baseline` 或 `B0_baseline` 计算配对差。只有已获得逐题裁判判定的交集参与裁判配对差。

### 本地看板

在仓库根目录运行以下命令。默认读取 `artifacts/v3-3/exploration/exp4_causal_intervention`。通过 `--input-root` 可指定拉回本地的实验产物目录，也可直接打开 `report/summary.json`。逐题生成对照需要原始记录。

```bash
dashboard=src/latent_working_memory/v3_3/exploration/exp4_causal_intervention/scripts/dashboard.sh
"$dashboard"
"$dashboard" --input-root /path/to/exp4_causal_intervention
"$dashboard" --input-root /path/to/exp4_causal_intervention/report/summary.json
```
