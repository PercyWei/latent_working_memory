# 20261221_COCOM 上游来源与复现边界

创建时间：20261221 16:26:19 Asia/Shanghai

最后修订时间：20261224 16:14:49 Asia/Shanghai

| 来源 | 固定提交与用途 |
|---|---|
| [naver/cocom-v1-128-mistral-7b](https://huggingface.co/naver/cocom-v1-128-mistral-7b/blob/ff7d9b7428ffa3f578e9f67eb98d70944af18c25/modeling_cocom.py) | `ff7d9b7428ffa3f578e9f67eb98d70944af18c25`，保存[原始模型源码](source/cocom/modeling_cocom.py)及[提交号](source/revision) |
| [janbakker/cocom-wikipedia-4-qwen3-4b](https://huggingface.co/janbakker/cocom-wikipedia-4-qwen3-4b/tree/02986e2cc8f036e720354c8264b5e94300a0ad7e) | `02986e2cc8f036e720354c8264b5e94300a0ad7e`，Qwen3-4B 的 4× 分片权重与配置 |

[本地实现](modeling.py) 使用 `compr_model_name=null` 的解码器压缩分支。基座与 tokenizer 均来自显式指定的本地目录。压缩和解码在同一个因果语言模型中完成，始终启用[同一套 LoRA](source/cocom/modeling_cocom.py#L144-L154)。适配器覆盖 `all-linear`，秩为 `lora_r`，alpha 为秩的两倍，默认 dropout 为 0.1。训练只更新适配器，保留从答案或重构目标到压缩端的梯度。

## Stage 2 数据与训练

[COCOM 论文第 4.2.2 节](https://arxiv.org/html/2407.09252v3#S4.SS2.SSS2) 发布的训练集为 [dmrau/multi_qa](https://huggingface.co/datasets/dmrau/multi_qa)。本地方案二复用 [maxoul/pisco_finetuning_data](https://huggingface.co/datasets/maxoul/pisco_finetuning_data) 已检索的文档和参考答案，样本范围与检索结果可能有差异。[准备脚本](prepare_data.py) 从 `data/reproductions/pisco/finetune_pisco_rag.jsonl` 生成独立的 `data/reproductions/cocom/finetune_multi_qa.jsonl`，移除 `mistral_label`，按本地 tokenizer 保留问题不超过 128 个 token、首个非空 `labels` 答案不超过 64 个 token 的样本。

[微调](training.py) 按[第 3.2.2 节](https://arxiv.org/html/2407.09252v3#S3.SS2.SSS2) 逐篇独立压缩前 5 篇文档，长文在篇内分窗。论文使用分隔标记，本地由预训练 checkpoint 的 `sep` 控制。按[附录表 11（`tab:ft_params`）](https://arxiv.org/html/2407.09252v3#A1.T11) 使用 AdamW，峰值学习率 `1e-4`，预热比例 0.05，线性衰减，权重衰减 0.1，全局批量 64，训练 2 轮。[表 10（`tab:pt_params`）](https://arxiv.org/html/2407.09252v3#A1.T10) 的预训练采用相同的优化器与调度，全局批量 256，训练 1 轮。

## 因果顺序与窗口边界

[上游 generate_from_text 第 283 行](source/cocom/modeling_cocom.py#L283) 将 `<MEM>` 拼在正文之前。因果注意力使这些位置无法读取后面的正文。本地实现按[论文第 3.2 节](https://arxiv.org/pdf/2407.09252v3)和 [PISCO 的编码顺序](https://huggingface.co/naver/pisco-mistral/blob/main/modelling_pisco.py#L704-L712)把记忆标记放在末尾。对一个有 `n` 个正文 token 的窗口，设 `k = ceil(n / compr_rate)`。

```text
<ENC> [原生 BOS] 正文 <EOS> <MEM> × k
```

`has_bos` 只看添加标记**之前**的基座 `bos_token_id` 是否为 `None`。Qwen3-4B-Instruct-2507 没有原生 BOS，即使为匹配权重补注册了 `<BOS>`，编码时也直接将正文接在 `<ENC>` 后面。每窗从位置 0 开始，取主干末层最后 `k` 个隐向量作为记忆槽。这样每个槽都能看到整窗正文和 EOS，正文内同名标记不会改变取槽数量。

训练按显式掩码取槽。CUDA 下用 HF 的 FlashAttention 2 varlen 接口分别打包各批编码窗口和解码样本，去掉右侧补齐，每行从位置 0 开始，以累积长度隔离注意力。稀疏 `lm_head` 只投影下一位有监督目标的隐向量，屏蔽跨样本预测。共享主干的 MLP 和 RMSNorm 通过 `nn.Module.compile(dynamic=True)` 原地启用 `torch.compile`，保留权重键名。`--gradient-checkpointing` 在两次主干调用中启用非重入式重计算。

评估与诊断将正文统一分词后从左向右切成不重叠的窗口。满窗按等长批次编码，末尾不足一窗的部分单独处理。`sep=true` 时只在相邻记忆块之间加入一个解码器 `<SEP>` 嵌入。诊断将会话映射到它触及的所有窗口，纯分隔位置归前一场，首尾空隙分别归首末场。与证据共窗的干扰内容共享证据槽。干扰槽相位按相对于记忆起点的物理位置计算，周期为 `enc_window // compr_rate + int(sep)`。

## 词表与权重

Qwen3 基座 tokenizer 长度为 151,669。janbakker 的 4× 和 16× 权重中，输入嵌入形状为 `[151674, 2560]`。新增的 151669 至 151673 五行逐位相同，均沿用基座第 151669 行。自训初始化用第一行预留嵌入填充四个标记，训练时词嵌入保持冻结。

1. 依次注册 `<MEM>`、`<AE>`、`<ENC>`、`<SEP>`。嵌入比基座 tokenizer 多五行时，再给无 BOS 的基座注册 `<BOS>`，已有 BOS 时注册 `<EPL>`。仅在缺少 PAD 时将其 ID 设为 BOS ID。词表长度必须与嵌入行数一致。
2. 从 `config.json` 读取正整数 `compr_rate` 和 `lora_r`，要求 `model_type="COCOM"`、`compr_model_name=null`、`lora=true`、`training_form="both"` 和布尔型 `sep`。可选的 `epl` 必须是布尔值。是否需要第五行由权重形状决定。
3. 按 `model.safetensors.index.json` 读取分片，或直接读取 `model.safetensors`。Qwen3 的 36 层绑定权重结构含 902 个键。去掉 `decoder.` 前缀后与 PEFT 模型对齐。若基座绑定输入与输出且文件省略 `base_model.model.lm_head.weight`，用 `base_model.model.model.embed_tokens.weight` 补入共享引用。核对完整键集后用 `strict=True` 加载，再调用 `tie_weights()`。
4. [公共评估](evaluation/locomo_adapter.py)使用基座聊天模板和项目的 QA 系统提示。贪心解码仅在添加标记前的词表内取最大值。统一诊断的生成、文本对照和词表基线沿用相同范围。

预训练按种子、rank、轮次和轮内批号确定每批随机采样，异步 DataLoader 的进程数不影响抽样。仅中间断点 `checkpoint-<step>/` 额外包含原子写入的 `trainer_state.pt`，记录训练配置、步数、批次进度、累计耗时、优化器、调度器和各 rank 的 Python、PyTorch CPU 与 CUDA 随机状态。`--resume` 或 `--resume-from` 校验同阶段配置后恢复这些状态，按批次索引跳过已用数据。`--save-total-limit` 只清理旧的中间断点。

[离线复现测试](../../tests/test_cocom_reproduction.py)使用微型 Qwen3 构造 902 键分片，验证因果依赖、训练目标、严格重载与共享前缀解码。[探索测试](../../tests/v3_3/test_cocom_exploration.py)覆盖两种分隔设置和六个实验。训练数据、单卡与双卡命令见[使用说明](README.md)。
