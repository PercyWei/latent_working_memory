# 20261222_SeDeM 训练与公共问答评估

创建时间：20261222 22:05:55 Asia/Shanghai

最后修订时间：20261222 22:05:55 Asia/Shanghai

SeDeM 将正文编码为可共享的隐状态记忆。每个问题可以读出全部记忆，也可以先选择相关块再解压。当前复现从本地基座开始训练，没有配套的公开 SeDeM checkpoint。[来源与实现差异](UPSTREAM.md) · [训练](training.py) · [评估](evaluation/adapter.py)

## 环境

以下 Bash 命令在项目根目录执行。Linux x86-64、Python 3.11、CUDA 12.8 使用[公共安装器](../README.md#评估环境)，按[固定版本](requirements-eval.txt)从 `~/wheels/` 复用或下载 PyTorch 和 FlashAttention 2。单卡脚本默认使用 GPU 0，保留已有的 `CUDA_VISIBLE_DEVICES`。CUDA 使用 BF16 权重和 FlashAttention 2，CPU 离线验证使用 FP32 和 eager，均关闭全局 autocast。

```bash
bash reproductions/setup_eval_env.sh sedem
source ~/envs/sedem/bin/activate
scripts=reproductions/sedem/scripts
model="$HOME/models/Qwen3-4B-Instruct-2507"
data=data/reproductions/sedem
out=artifacts/reproductions/sedem/train
```

`--model-path` 指向含 tokenizer 的本地 Hugging Face 基座。模型维度和层数从配置读取。读端需要可逐层调用的 Transformer 解码器，层接口与 Qwen3 或 Llama 一致，并具有独立的 `q_proj`、`k_proj`、`v_proj`、`o_proj`。训练与评估应使用同一基座和 tokenizer。

## 训练数据

每个文件使用 UTF-8 JSONL。示例中的证据位置按字符计数，段落从 0 编号。

| 文件 | 示例记录 |
|---|---|
| `stage1.jsonl` | `{"text":"Ed moved to Oslo in June."}` |
| `qa.jsonl` | `{"paragraphs":["Bo likes tea.","Ed lives in Oslo."],"question":"Where does Ed live?","answer":"Oslo","supporting_indices":[1]}` |
| `qa.jsonl` | `{"context":"Ed lives in Oslo.","question":"Where does Ed live?","answer":"Oslo","supporting_spans":[[12,16]]}` |

- Stage 1 接收 `text` 或 `paragraphs`。Stage 2 和 Selector 接收 `context` 或 `paragraphs`，以及非空的 `question` 和 `answer`。
- `paragraphs` 是字符串列表，以两个换行符拼接。`--max-length` 默认 4096，只限制拼接后正文的总 token 数。整篇连续分词，默认每 128 个 token 一块，跨段继续填充。评估保留完整正文。
- Selector 使用 fast tokenizer 的字符偏移。每个 `supporting_spans` 区间为左闭右开，基于拼接后原文。`supporting_indices` 指向段落，使用 `context` 时按双换行区分段落。两者取并集，与证据重叠的块均为正例。未标注时使用答案在原文中的精确匹配区间。截取后没有正例会报错。只有正例的样本 InfoNCE 为零，计入 `all_positive_samples`。训练选择器请提供含负例块的长文档，上表短句仅展示格式。

## 训练顺序

```bash
common=(--model-path "$model" --epochs 1 --batch-size 1 --grad-accum 4 --seed 42)
"$scripts/train_stage1.sh" "${common[@]}" --train-file "$data/stage1.jsonl" \
  --output-dir "$out/stage1" --memory-slots 32 --compression-factor 4
"$scripts/train_stage2.sh" "${common[@]}" --train-file "$data/qa.jsonl" \
  --checkpoint "$out/stage1" --output-dir "$out/stage2" --lora-r 64 --lora-alpha 128
"$scripts/train_selector.sh" "${common[@]}" --train-file "$data/qa.jsonl" \
  --checkpoint "$out/stage2" --output-dir "$out/selector"
```

1. **Stage 1** 从正文记忆重构隐状态和随机短窗文本。默认在 `num_hidden_layers // 2` 层后提取，在前 `num_hidden_layers // 3` 层处理文本后注入。可用 `--extraction-layer` 和 `--injection-layer` 指定，0 表示嵌入层。
2. **Stage 2** 继承记忆结构，新增读端 LoRA，只监督答案与 EOS。两个阶段默认学习率均为 `1e-4`。
3. **Selector** 冻结 Stage 2，仅训练四头 LateInteractionSelector，默认学习率 `1e-3`。若只评估全量读出，可跳过此步。

各阶段可用 `--lr` 设置学习率。`--steps N` 可替换 `--epochs 1`，按优化器更新次数计。`--batch-size` 和 `--grad-accum` 分别是每卡每批样本数和累积批数，均默认 1。每步记入 `metrics.jsonl`，结束时将最终可训练权重、配置和 `training_summary.json` 写入输出目录。`--save-steps N` 另存中间的 `checkpoint-<step>/`，默认 0。

双卡训练直接启动模块，按需将 `stage1` 改为 `stage2` 或 `selector` 并指定前一阶段的 `--checkpoint`。

```bash
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  -m reproductions.sedem.training stage1 "${common[@]}" \
  --train-file "$data/stage1.jsonl" --output-dir "$out/stage1-dual"
```

## 公共评估

按[公共协议](../../benchmarks/README.md)准备数据。LongMemEval 需要[裁判配置](../../benchmarks/longmemeval/README.md)，LongBench Pro 的摘要题需要[本地评分模型](../../benchmarks/longbench_pro/README.md)，可用 `--skip-scoring` 仅生成。MuSiQue-Ans v1.0 使用完整 dev，其余沿用各基准的 test 或独立评估设置。

```bash
reader=(--model-path "$model" --checkpoint "$out/stage2")
select=(--selector-checkpoint "$out/selector" --top-k 8)
"$scripts/eval_locomo.sh" "${reader[@]}" "${select[@]}" --no-llm-as-judge
"$scripts/eval_longmemeval.sh" "${reader[@]}" "${select[@]}" --split longmemeval_s_cleaned
"$scripts/eval_qasper.sh" "${reader[@]}" "${select[@]}" --split test --no-llm-as-judge
"$scripts/eval_musique.sh" "${reader[@]}" "${select[@]}" --split dev --no-llm-as-judge
"$scripts/eval_longbench_qa.sh" "${reader[@]}" "${select[@]}" --no-llm-as-judge
"$scripts/eval_babilong.sh" "${reader[@]}" "${select[@]}" --no-llm-as-judge
"$scripts/eval_longbench_pro.sh" "${reader[@]}" "${select[@]}"
"$scripts/eval_locomo.sh" "${reader[@]}" --selection-mode off --no-llm-as-judge
```

`--selector-checkpoint` 接受目录或同目录有 `selector_config.json` 的权重文件。提供时默认 `--selection-mode learned`，至多选 `--top-k` 块，默认 8。省略时默认 `off`，读出全部块。`--prefill-chunk-size` 默认 4096，限制两段解码器预填每次处理的位置数。每篇正文一次编码，各题按原文顺序解压选中块，独立贪心生成。读入位置与生成预算之和超过模型窗口时，记录 `model_window_exceeded` 并跳过该题。

结果位于 `artifacts/reproductions/sedem/eval/<checkpoint 名>/<设置>_<任务>/`。默认设置名为 `k8_m32_c4` 或 `all_m32_c4`。比较不同选择器权重时可用 `--output-id` 区分目录，原命令追加 `--resume` 续评。逐题记录保留正文统计、选块数量、展开位置数和生成信息。`summary.json` 中 `method_metrics` 按文档去重统计记忆槽数和保留率，按已作答题目统计选块数、解压长度、生成长度及用尽预算的数量和比例。
