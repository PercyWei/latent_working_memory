# 20261221_PISCO 上游来源与复现边界

创建时间：20261221 16:41:36 Asia/Shanghai

最后修订时间：20261224 16:14:49 Asia/Shanghai

复现基于 [naver/pisco 的固定提交](https://github.com/naver/pisco/tree/e1250cc5512c6b5bea498eb496b9c26599888cc2)（`master`，`e1250cc5512c6b5bea498eb496b9c26599888cc2`）。[提交号](source/revision)与[原始源码](source/pisco/)保存在本目录。下文的 PISCO 均指该实现的单一 `<MEM>` 标记和两层连接器方案，始终采用 `query_dependent=False`。

## 压缩与读出

[上游模型](source/pisco/pisco/model.py)使用独立的因果压缩器和解码器。[本地实现](modeling.py)沿用[预训练配置](source/pisco/pisco/configs/pretraining.yaml)的 Qwen3-0.6B 压缩器、4096 维 MLP 中间层和 16× 设置，读端采用项目的 Qwen3-4B-Instruct-2507。压缩器注册 `<MEM>`，解码器依次注册 `<MEM>` 和 `<AE>`，两端按各自 tokenizer 长度调整嵌入。缺少 PAD 时沿用 BOS。

[上游槽数计算](source/pisco/pisco/collator_utils.py#L149-L169)对每个长度为 `L` 的正文块追加 `L // compr_rate + 1` 个 `<MEM>`。128 个正文 token 在 16×、4× 下分别得到 9、33 个槽。每块从位置 0 独立编码，槽都能看到整块正文。压缩器主干末层的槽向量按原顺序经 Linear、ReLU、Linear 投影到解码器维度，直接替换读端对应的占位嵌入。推理只提取每窗尾部追加的位置，正文中出现同名文本不会改变槽数。

压缩器全参数参与训练，连接器与读端 LoRA、词嵌入和输出头一同更新。使用 `get_peft_model`，LoRA 作用于 `all-linear`，默认秩为 64，alpha 为秩的两倍，dropout 为 0.1。`modules_to_save` 包含 `embed_tokens` 和 `lm_head`。读出时启用同一套适配器，生成、文本替换和词表基线均以扩展前解码器词表长度为上限。

## 两阶段监督

[本地训练](training.py)复用上游的随机分块和 `mask_before_mem`，所有输入均显式分词并右侧补齐。两个阶段对特殊标记和填充位置使用 `-100`，在每行的有效末尾单独监督 EOS。若目标过长，保留完整前缀和终止符，截短目标正文。前缀无法容纳至少一个目标 token 和 EOS 时直接报错。

1. **预训练**。在[上游 PretrainingCollator](source/pisco/pisco/collator.py)中，`mask_special_tokens` 先将 `<MEM>` 改成 `-100`，随后 `mask_before_mem` 就找不到记忆位置。续写时，明文前段也会进入损失。本地先从原始 `decoder_input_ids` 找到最后一个 `<MEM>`，屏蔽该位置及之前的全部 token，再屏蔽特殊标记。自编码读入 `<AE>` 和记忆，重建原文。续写读入短明文和中段记忆，预测后段。单 token 样本只做自编码。
2. **问答微调**。[上游 FineTuningCollator](source/pisco/pisco/collator.py)以 `torch.LongTensor(..., device=labels.device)` 构造长度张量，在 CUDA 上会失败，并用 `n_pad - 4` 估算边界。本地用 [QAInputBuilder](../../src/latent_working_memory/prompts.py) 和 `QA_SYSTEM_PROMPT` 分段构造系统前缀、连续记忆槽、双换行与问题、聊天模板生成提示、答案和 EOS。精确记录每行答案起点，只对答案和 EOS 计算交叉熵。四项公共评估和统一诊断共用这个读端布局，QASPER 和 MuSiQue 使用各自评测协议的提示词。压缩器只读文档，问题与答案均留在解码器侧。

[上游微调设置](source/pisco/pisco/configs/finetune.yaml)沿用 collator 默认的前五篇文档。本地通过 `--topk-docs 5` 复现这一选择，省略时使用全部文档。逐篇按 `--compressor-max-length` 截断。训练直接使用指定 JSONL 中的样本，按需限制条数，无自动验证集切分。

CUDA 训练用 HF 的 FlashAttention 2 varlen 接口分别打包压缩器和解码器输入，去掉右侧补齐，每行位置归零，以累积长度隔离注意力。稀疏 `lm_head` 通过 PEFT 的 `modules_to_save` 只投影下一位有监督目标的隐向量，屏蔽跨样本预测。两端主干的 MLP 和 RMSNorm 通过 `nn.Module.compile(dynamic=True)` 原地启用 `torch.compile`，保留权重键名。`--gradient-checkpointing` 在两端启用非重入式重计算。

## 本地 checkpoint

| 路径 | 内容与约束 |
|---|---|
| `config.json` | `method="pisco"`、`stage`、`compr_rate`、`compressor_mlp_hidden_dim`、`lora_decoder=true`、`lora_r_decoder`、两端的 `hidden_size` 和 `vocab_size`，以及训练参数和步数 |
| `compressor/` | 完整 Hugging Face 模型的 `model.safetensors`、`config.json` 与含 `<MEM>` 的 tokenizer |
| `connector.safetensors` | 严格加载 `0.weight`、`0.bias`、`2.weight`、`2.bias` |
| `decoder_adapter.safetensors` | 解码器所有可训练参数的原名和独立张量，包含 LoRA 和可训练的嵌入及输出头 |

加载时从 `--model-path` 重建同一解码器、扩展词表和 PEFT 结构。检查两端隐藏维度及词表大小，逐项核对连接器和解码器可训练部分的键集、形状和 dtype。解码器基座单独保管。该格式用于阶段间初始化和评估，优化器与调度器从新阶段起点开始。上游 `.pt` 文件不属于这个格式。

预训练按种子、rank、轮次和轮内批号确定每批随机采样，异步 DataLoader 的进程数不影响抽样。仅中间断点 `checkpoint-<step>/` 额外包含原子写入的 `trainer_state.pt`，记录训练配置、步数、批次进度、累计耗时、优化器、调度器和各 rank 的 Python、PyTorch CPU 与 CUDA 随机状态。`--resume` 或 `--resume-from` 校验同阶段配置后恢复这些状态，按批次索引跳过已用数据。`--save-total-limit` 只清理旧的中间断点。

[离线模型测试](../../tests/test_pisco_reproduction.py)用不同维度、不同 tokenizer 的微型 Qwen3 对照上游 `PISCO.compress`，检查逐 token 损失、梯度、两阶段训练和权重读写。[诊断测试](../../tests/v3_3/test_pisco_exploration.py)覆盖会话边界、文本对照、干扰槽相位和六组实验。运行命令见[使用说明](README.md)。
