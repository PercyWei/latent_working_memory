# 20261208_exp4_causal_intervention_软压缩在线因果干预

创建时间：20261208 16:24:55 Asia/Shanghai

最后修订时间：20261222 16:19:58 Asia/Shanghai

在 [LongMemEval 题池](../README.md)上干预 ICAE 和 SDCC 的 soft token。`source` 指定核心会话的数据来源，可选 `s` 或 `oracle`。干扰会话数 $D$ 由 `distractors` 记录。`D=0`（`d0`）组在核心会话上检验输入模长、静态模板和 K/V 去偏对读出的影响。`D=all`（`dall`）组在包含全部干扰会话的软前缀上检验这些机制对问题表征、证据区分和答案生成的影响。应拒答题的 ID 含 `_abs`，其 `D=0` 输入使用共享对齐文件指定的核心会话。

## 2-Fold Out-of-Sample 静态基

默认使用当前 checkpoint 的独立题池（`independent`）。跨模型对照可用 `--pool common-a120-g30` 选择与模型判分无关的共同题池（`common`）。拟合与评估须选择同一题池。两阶段都从 `pools/<pool_name>.json` 读取完整的可答题和护栏题列表，按各自列表的索引奇偶分折。`--max-questions` 仅限制评估的可答题数，`--include-guard` 在其后加入全部护栏题。每折扫描两类题在所选数据来源（`--source s|oracle`）的全部核心和干扰会话，对角色与正文对的序列计算 SHA-1 内容哈希。静态拟合仅使用本折可答题，被选题仍按 `D=all` 编码。经互斥会话归属分配后，排除归属于跨折重复会话的位置，把剩余软位置合并为一个拟合集。在整篇双向编码和因果预填中，完整历史仍参与上下文计算。

每折在 FP64 下累计 L0 向量均值和模长均值。ICAE 额外按段内位置拟合模板，未见位置用全局向量均值填充，默认周期 128。逐层 K 取逆 RoPE 后的向量，逐层 V 直接读缓存。对每层每个 KV head 保留 K/V 均值与中心协方差前四个方向（最多 `head_dim` 个）。另外用读端词表输入矩阵计算全局模长参照，ICAE 使用原始生成词表。

评估每道题时只读对侧折静态基。可用 `--basis-max-questions N` 截取每折前 N 道拟合题，完整折号和重叠检查域保持固定。评估题数 `--max-questions` 独立控制。权重和元数据写入 `basis.pt`，通过 `weights_only=True` 加载。相邻的 `basis_summary.json` 记录模型配置、完整题目分折、拟合 ID、跨折重叠哈希、输入指纹、每折保留位置数及跨折均值余弦。

## 干预矩阵

干预接收有序的软位置并集。证据与干扰标签用于被动遥测。L0 模长缩放对所有软位置乘同一个常数，等于目标模长除以对侧折的平均 L0 模长。目标默认取词表模长参照，可用 `--norm-target` 指定。残差模式减去对侧折模板，静态模式以模板替换软输入。ICAE 按并集中的顺序循环使用位置模板，SDCC 在各软位置使用同一个向量均值。

V 去偏逐 head 去除沿静态均值单位方向的投影，去除比例为 `--lambda-v`。K 去偏在 RoPE 前处理，Mistral 使用 `k_proj` 的输出，Qwen3 使用 `k_norm` 的输出。K 均值模式按 `--lambda-k` 减去均值。Top-4 模式同时减去以均值为中心的 K 在拟合子空间上的投影。默认自动模式为 ICAE Top-4、SDCC 均值。K/V 干预发生在原生分块预填，以处理后的注意力输出驱动后续层。

| 条件 | L0 输入 | V 去偏层 | K 去偏层与模式 | `D=0` 默认 | `D=all` 默认 |
|---|---|---|---|---|---|
| `baseline` | 原始 | — | — | ICAE、SDCC | ICAE、SDCC |
| `norm_scale` | 模长缩放 | — | — | ICAE、SDCC | ICAE |
| `residual` | 输入减模板 | — | — | ICAE、SDCC | — |
| `static` | 模板 | — | — | ICAE、SDCC | — |
| `v_l0_6` | 原始 | L0–L6 | — | ICAE、SDCC | ICAE、SDCC |
| `v_all` | 原始 | 全层 | — | ICAE、SDCC | ICAE、SDCC |
| `k_l0` | 原始 | — | L0 自动 | ICAE、SDCC | ICAE、SDCC |
| `k_l0_6` | 原始 | — | L0–L6 自动 | ICAE、SDCC | ICAE、SDCC |
| `k_l0_mean_only` | 原始 | — | L0 均值 | — | ICAE |
| `k_l0_6_mean_only` | 原始 | — | L0–L6 均值 | — | — |
| `kv_l0_6` | 原始 | L0–L6 | L0–L6 自动 | ICAE、SDCC | ICAE、SDCC |
| `kv_all` | 原始 | 全层 | 全层自动 | ICAE、SDCC | ICAE、SDCC |

两组干扰档位都可用 `--groups` 显式选择表内任意条件。对含相应去偏操作的分组，传入多个 `--lambda-v` 或 `--lambda-k` 值会展开强度组合。条件名用 `_lv`、`_lk`、`_nt` 记录偏离默认值的配置。保留同一运行的 `baseline` 可计算配对差。

## 遥测与生成

- 原生前缀预填记录每层 soft token 的 L0 方向余弦、相对残差更新与残差模长，以及证据区、干扰区各自的 L0 方向余弦。
- 问题末位记录四区注意力权重占比、输出投影前后模长、软区及两个子区的 V 偏置比，以及证据和干扰区的逐 token 有效 logit 及其差值。
- 问题后缀的层输入残差流用于计算 Q 模长和内部方向余弦。`D=all` 对每道可答题与应拒答题额外执行一次原始 `D=0` 预填和首步前向，以同题残差流为参照计算平均和末位 Q 漂移余弦，以及相对 `D=0` 的 Q 模长比（`q_norm_ratio_vs_d0`）。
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
root=artifacts/v3-3/exploration
out="$root/exp4_causal_intervention"
exp4_common=(--alignment "$root/longmemeval_alignment.json" --pools-dir "$root/pools"
             --benchmark-data "$data" --output-root "$out" --source s --chunk-size 8192)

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

### 静态基、`D=0` 与 `D=all`

```bash
# 全量拟合静态基，供后续运行复用
run_exp4 --phase basis

# D=0 无干扰读出，80 道可答题和 20 道应拒答题
run_exp4 --phase d0 --run-tag d0-80-20 --include-guard

# D=all 初筛，各题池前 20 道可答题
run_exp4 --phase dall --run-tag dall-screen-20 --max-questions 20 --lambda-v 0.5 1.0

# D=all 全量，80 道可答题和 20 道应拒答题
run_exp4 --phase dall --run-tag dall-80-20 --include-guard
```

`--phase` 可选 `basis`、`d0` 或 `dall`。先通过 `basis` 拟合静态基，再分别运行 `d0` 和 `dall`。未指定 `--run-tag` 时，评估运行使用阶段名作为默认标签。中断后用原命令追加 `--resume`，运行会验证计划、跳过已有逐题结果并重建完整的评分输入。可用 `--basis-path` 显式指定静态基文件。在 `basis` 阶段可用 `--overwrite-basis` 重新拟合，该选项与 `--resume` 互斥。SDCC 默认使用动态压缩，`--ratio` 可指定固定保留比例。

默认路径为 `<output-root>/longmemeval/<分组>/<method>/<checkpoint>/<compression>_<source>/`。独立题池归入 `independent`，借用其他 checkpoint 的独立题池时运行名追加 `__pool-<pool_name>`。共同题池以题池名分组。静态基位于 `basis/`，各运行位于 `<run-tag>/`，内含 `plan.json` 与完成标记 `done.json`。每个条件单独保存 `condition.json`、`records.jsonl` 与 `predictions.jsonl`。

### 裁判评分与汇总

在仓库根目录的 `.env` 或当前环境中设置 `OPENAI_API_KEY`。以下命令对各条件评分，支持从部分判定继续。`details.jsonl` 保存官方裁判的 `autoeval_label` 和语义拒答判定 `refusal_label`。应拒答题复用官方拒答判定。可答题的正确回答、空输出、生成失败和精确拒答模板由规则判定，其余错答送语义拒答裁判。`judge_summary.json` 按总体和题型汇总拒答率。

```bash
find "$out/longmemeval" -type f -name predictions.jsonl -print0 |
while IFS= read -r -d '' predictions; do
  .venv/bin/python -m "$exploration.score_subset" --benchmark-data "$data" \
    --predictions "$predictions" --resume || exit 1
done

.venv/bin/python -m "$pkg.summarize" --root "$out"
```

`summarize` 汇总已完成的运行，写入 `report/summary.json` 和 `report/report.md`。报告展示官方裁判的总准确率、可答题准确率和应拒答题准确率，以及可答题拒答率、应拒答题拒答率、生成行为、关键层切片与 L7/L6 Q 模长比。配对差使用同一运行的 `baseline`，评分差按双方均已有逐题判定的题目计算。

### 本地看板

在仓库根目录运行以下命令。默认读取 `artifacts/v3-3/exploration/exp4_causal_intervention`。通过 `--input-root` 可指定拉回本地的实验产物目录，也可直接打开 `report/summary.json`。逐题生成对照需要原始记录。

```bash
dashboard=src/latent_working_memory/v3_3/exploration/exp4_causal_intervention/scripts/dashboard.sh
"$dashboard"
"$dashboard" --input-root /path/to/exp4_causal_intervention
"$dashboard" --input-root /path/to/exp4_causal_intervention/report/summary.json
```
