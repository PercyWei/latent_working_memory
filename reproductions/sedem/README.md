# 20261222_SeDeM 训练与公共问答评估

创建时间：20261222 22:05:55 Asia/Shanghai

最后修订时间：20261230 15:57:01 Asia/Shanghai

SeDeM 将正文编码为可共享的隐状态记忆。每个问题可以读出全部记忆，也可以先选择相关块再解压。当前复现从本地基座开始训练，没有配套的公开 SeDeM checkpoint。[来源与实现差异](UPSTREAM.md) · [训练](training.py) · [评估](evaluation/adapter.py)

## 环境

从项目根目录运行[公共安装器](../README.md#评估环境)，按[固定依赖](requirements-eval.txt)创建 Python 3.12 独立环境。训练脚本默认使用 GPU 0、1，评估脚本默认使用 GPU 0，均保留已有的 `CUDA_VISIBLE_DEVICES`。CUDA 使用 BF16 权重和 FlashAttention 2，CPU 离线验证使用 FP32 和 eager，均关闭全局 autocast。

```bash
bash reproductions/setup_eval_env.sh sedem
source ~/envs/sedem/bin/activate
scripts=reproductions/sedem/scripts
model="$HOME/models/Qwen3-4B-Instruct-2507"
data=data/reproductions/sedem
out=artifacts/reproductions/sedem/train
```

`--model-path` 指向含 tokenizer 的本地 Hugging Face 基座。模型维度和层数从配置读取。读端需要可逐层调用的 Transformer 解码器，层接口与 Qwen3 或 Llama 一致，并具有独立的 `q_proj`、`k_proj`、`v_proj`、`o_proj`。训练与评估应使用同一基座和 tokenizer。

## Protocol A 训练数据

```bash
"$scripts/prepare_data.sh" stage1 --model-path "$model"
"$scripts/prepare_data.sh" stage2
"$scripts/prepare_data.sh" selector
```

默认写入 `$data/<stage>/train.jsonl`，并在同目录的 `preparation.json` 记录来源、参数、数量与耗时。`scripts/prepare_data.sh` 默认将 `HF_ENDPOINT` 设为 `https://hf-mirror.com`（可通过环境变量覆盖）。各命令均可用 `--output` 指定 JSONL 路径，`--seed` 默认 42。Stage 2 和 Selector 未显式传入 `--<source>-file` 时，会自动优先复用 `data/raw/` 下已存在的本地训练文件（`squad/train-v1.1.json`、`hotpotqa/hotpot_train_v1.json`、`musique/musique_ans_v1.0_train.jsonl`、`2wikimultihopqa/train.parquet`、`long-llm/longalpaca/train.json`），缺失时再回退到 Hugging Face 流式读取。本地输入仅提供训练集，支持 JSON、JSONL 和 Parquet。

- **Stage 1** 使用 `DKYoon/SlimPajama-6B`，也可传入 `--input-files` 后接多个分片或 `--input-dir`。用基座 tokenizer 计数，跳过短于 128 token 的正文（`--min-tokens`），每篇最多保留 4096 token（`--max-doc-tokens`）。逐篇写入，累计达到 `--target-tokens 300000000` 后停止，最后一篇可能使总量略超目标。
- **Stage 2** 混合 SQuAD、HotpotQA-Distractor、MuSiQue 和 LongAlpaca-12k。可分别用 `--squad-file`、`--hotpotqa-file`、`--musique-file`、`--longalpaca-file` 替换来源。HotpotQA 保留干扰段，MuSiQue 仅取证据段。LongAlpaca 支持原始指令和 long-llm 的 `conversations`。书摘以 `Now the material ends.` 为界，双论文以 `Now the second paper ends.` 为界，正文内部的 `Question:` 不作为这两种模板的提问起点。单论文审稿任务的指南随问题保留。构造数据时跳过无法拆出正文与问题的样本。训练时在内存中按同一规则处理 LongAlpaca，保持已有 JSONL 的样本顺序和答案。
- **Selector** 混合 HotpotQA-Distractor、2WikiMultiHopQA 和 MuSiQue，使用 `--hotpotqa-file`、`--twowiki-file`、`--musique-file` 指定本地来源。只保留同时有证据段和干扰段的问答，排除 QASPER 及所有 dev/test 数据。

Stage 2 和 Selector 可用 `--max-per-source N` 限制每个来源的有效样本数，合并后按种子打乱。文件均为 UTF-8 JSONL，段落从 0 编号。

| 文件 | 示例记录 |
|---|---|
| `stage1/train.jsonl` | `{"text":"Ed moved to Oslo in June."}` |
| `stage2/train.jsonl` | `{"context":"Ed lives in Oslo.","question":"Where does Ed live?","answer":"Oslo","source":"squad"}` |
| `selector/train.jsonl` | `{"paragraphs":["Tea: Bo likes tea.","Ed: Ed lives in Oslo."],"question":"Where does Ed live?","answer":"Oslo","supporting_indices":[1],"source":"hotpotqa"}` |

- Stage 1 接收 `text` 或 `paragraphs`。Stage 2 和 Selector 接收 `context` 或 `paragraphs`，以及非空的 `question` 和 `answer`。
- `paragraphs` 是字符串列表，以两个换行符拼接。`--max-length` 仅限制拼接后正文的总 token 数，默认 Stage 1 为 `1536`，Stage 2 和 Selector 为 `4096`。整篇连续分词，默认每 128 个 token 一块，跨段继续填充。评估保留完整正文。
- Selector 使用 fast tokenizer 的字符偏移。每个 `supporting_spans` 区间为左闭右开，基于拼接后原文。`supporting_indices` 指向段落，使用 `context` 时按双换行区分段落。两者取并集，与证据重叠的块均为正例。未标注时使用答案在原文中的精确匹配区间。截取后没有正例会报错。只有正例的样本 InfoNCE 为零，计入 `all_positive_samples`。训练选择器请提供含负例块的长文档，上表短句仅展示格式。

## 训练顺序

```bash
common=(--model-path "$model" --epochs 1 --seed 42 --save-steps 250 --save-total-limit 2)
"$scripts/train_stage1.sh" "${common[@]}" --train-file "$data/stage1/train.jsonl" \
  --output-dir "$out/stage1" --memory-slots 32 --compression-factor 4
"$scripts/train_stage2.sh" "${common[@]}" --train-file "$data/stage2/train.jsonl" \
  --checkpoint "$out/stage1" --output-dir "$out/stage2" --lora-r 64 --lora-alpha 128
"$scripts/train_selector.sh" "${common[@]}" --train-file "$data/selector/train.jsonl" \
  --checkpoint "$out/stage2" --output-dir "$out/selector"
```

三个脚本均通过 `torchrun` 启动，默认每个可见设备一个进程，可用 `NPROC_PER_NODE` 覆盖。单卡训练可设置 `CUDA_VISIBLE_DEVICES=0`。DDP 各进程按 rank 依次加载模型，降低主机内存峰值。`--batch-size` 默认为 1，`--grad-accum` 默认按全局 batch 8 自动推导（双卡为 4，单卡为 8）。

1. **Stage 1** 从全文记忆预测随机连续窗口及 EOS，默认 `--max-length 1536`、`--lr 3e-4`（对齐上游 OOD 迁移配置 `slimpajama_stage1_3b`）。常规窗口长 `--pretrain-window-size 128`，以 `--memonly-fraction 0.0` 指定的概率改用 4–16 个 token 的随机短窗，均以正文长度为上限。默认在 `num_hidden_layers // 2` 层后提取（Qwen3-4B 为 18），在前 `num_hidden_layers // 3` 层处理文本后注入（Qwen3-4B 为 12）。可用 `--extraction-layer` 和 `--injection-layer` 指定，0 表示嵌入层。
2. **Stage 2** 继承记忆结构，新增读端 LoRA（默认秩 64、alpha 128），默认 `--max-length 4096`、`--lr 5e-5`（对齐上游 OOD 迁移配置 `ood_transfer_qasper_3b`）。训练时在记忆注入前后均对 Decoder 逐层启用非重入梯度检查点。问题参与注意力计算，词表投影和文本交叉熵仅覆盖预测答案和 EOS 的位置。默认保留隐状态重构监督。
3. **Selector** 采用分离训练，冻结 Stage 2，仅训练四头 LateInteractionSelector，默认 `--max-length 4096`、`--lr 1e-3`。若只评估全量读出，可跳过此步。

| 适用阶段 | 损失分项 | 默认设置 |
|---|---|---|
| Stage 1、2 | `loss_next_token`，文本下一词交叉熵 | 权重 1 |
| Stage 1、2 | `loss_rec`，归一化前的逐位置与分组隐状态重构 | `--rec-loss-weight`：Stage 1 为 `1.0`，Stage 2 为 `0.25` |
| Stage 1、2 | `loss_tok`，解压位置预测正文下一词的交叉熵 | `--ctx-token-loss-weight 0.0`（设正数时启用） |
| Stage 1 | `loss_distill`，全文教师与窗口学生之间的 KL 散度乘温度平方 | `--distill-loss-weight 0.5 --distill-temperature 2.0` |
| Selector | `loss_infonce`，多正例 InfoNCE | 权重 1，`--selector-temperature 0.07` |
| Selector | `loss_margin`，最低正例分数与最高负例分数之间的间隔损失 | `--lambda-margin 0.5 --margin 2.0` |

各阶段的总损失为对应分项的加权和。权重设为 0 时跳过该项计算，分项记为 0。Stage 2 和 Selector 的蒸馏权重只能为 0。每步的 `metrics.jsonl` 记录总损失和加权前的各分项，按本步所有微批、所有 rank 的样本取均值。

各阶段按 `--warmup-ratio 0.03` 线性预热至 `--lr` 峰值，再按余弦衰减。AdamW 权重衰减和梯度范数上限分别由 `--weight-decay 0.01`、`--grad-clip 1.0` 控制。`--steps N` 可替换 `--epochs 1`，按优化器更新次数计。训练结束时，输出目录根层保存最终可训练权重、配置和含采样与损失参数的 `training_summary.json`。

### 断点续训

[正式配置](../../configs/reproductions/train/sedem/)和上面的示例在训练期间每完成 250 次优化器更新保存一次断点，保留最近 2 个。最后一步只保存最终产物。中间断点 `checkpoint-<step>/` 包含 FP32 可训练权重、模型配置及 `training_state.pt`，可恢复 AdamW 状态、采样进度和每个 rank 的随机数状态。

同阶段中断后，在原命令末尾追加 `--resume`。保持训练参数、卡数、数据和输出目录一致。程序加载输出目录下最新的完整断点，从下一步继续训练。找不到可恢复的断点时会报错。Stage 2 和 Selector 仍须用 `--checkpoint` 指定上一阶段的权重。首次训练请使用新的输出目录。

例如，使用正式配置启动的 Stage 1 中断后，在项目根目录执行以下命令。

```bash
python -m reproductions.run_train_config \
  configs/reproductions/train/sedem/qwen3-4b-instruct-2507_stage1_m32-c4.json --resume
```

### SwanLab 训练记录

默认 `--swanlab-mode online`，项目为 `sedem-reproduction`。项目根目录有 `.env` 时只从中读取 `SWANLAB_API_KEY`，否则从环境变量读取，不使用已保存的登录凭据。`--swanlab-mode offline` 仅在本地记录，`--swanlab-mode disabled` 关闭追踪，两者均无需密钥。

rank 0 按优化器步数追加 `train/*` 和 `resources/*`，记录单步与累计耗时，CUDA 另记各卡峰值显存的最大值。各阶段单独保存 `swanlab.json`，在线续训时保留该文件以沿用原 run。

已完成的训练可从 `metrics.jsonl` 补传，配置取自已有的 `training_summary.json`。补传会新建 run 并更新 `swanlab.json`。其他阶段将目录末级和 `--stage` 一起改为 `stage2` 或 `selector`。

```bash
PYTHONPATH=src python -m reproductions.tracking --output-dir "$out/stage1" \
  --method sedem --stage stage1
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

`mean_ecr` 为已作答题目的平均有效压缩比，逐题计算 `context_tokens / decompressed_positions` 后取算术平均，全量读出时为 1。LongBench-QA 等多数据集评估还通过 `ecr_by_dataset` 给出各子集的均值。
