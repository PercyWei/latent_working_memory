# 20261221_GMSA 上游来源与复现边界

创建时间：20261221 16:13:48 Asia/Shanghai

最后修订时间：20261221 16:16:56 Asia/Shanghai

[论文](https://arxiv.org/abs/2505.12215) · [Twilightaaa/GMSA 固定提交](https://github.com/Twilightaaa/GMSA/tree/2da109e7da39805430e1efebe620f2c5cc6e94c9) · [本地提交号](source/revision) · [MIT 许可](source/gmsa/LICENSE) · [运行说明](README.md)

[source/gmsa](source/gmsa/) 保存提交 `2da109e7da39805430e1efebe620f2c5cc6e94c9` 的 README、许可、模型、训练和推理源码。[本地模型](modeling.py) 实现上游的 Transformer 语义对齐分支，训练和评估均以本地基座为准。

## 编码与语义对齐

按[上游池化与融合](source/gmsa/modeling_gmsa.py#L271-L314)，截断的因果编码器对有效正文 token 产生末层隐态。每组连续的 `merge_size` 个向量取均值。末组不足时，分母为该组实际 token 数。例如 11 个 token 按 4 合并时三组的分母分别为 4、4、3。

项目按单条无填充样本训练和编码，直接调用 PEFT 编码器内部的主干，跳过词表投影。默认整篇编码。可选分窗仅作用于编码器，每窗重新计算位置，满窗边界必须与组边界重合。所有组向量按正文顺序拼接，统一送入 `fusion.model` 的因果层和最终 norm。保留旋转位置编码，输入直接为嵌入，输出等价于上游融合模型的 `hidden_states[-1]`。软槽总数不得超出融合模型的位置上限。

## 权重契约

[官方权重](https://huggingface.co/Twwilght/GMSA-Qwen3-4B) 的 `pytorch_model.bin` 不含配置。使用 `torch.load(..., map_location="cpu", weights_only=True)` 读取，按键名和形状推断层数、LoRA 投影、秩和词表大小。下表中的键数对应发布的 Qwen3-4B 结构。加载器按推断出的结构严格匹配参数，允许使用相同格式的微型模型做离线验证。

| 官方前缀 | 本地前缀 | 发布结构 | 原始键数 |
|---|---|---|---:|
| `llm_encoder.` | `encoder.` | 16 层，`q_proj` 和 `v_proj` 带秩 128 的 LoRA | 243 |
| `memory_fusion_layer.model.` | `alignment.` | 1 层与最终 norm，原始键数包含下述两个无用权重 | 14 |
| `llm.` | `decoder.` | 全参数微调的 36 层解码器 | 399 |

656 个原始键中只丢弃 `memory_fusion_layer.model.embed_tokens.weight` 和 `memory_fusion_layer.lm_head.weight`，并要求这两个键都存在。余下 654 个键与模型的完整键集比对后，使用 `strict=True` 加载。LoRA 的 alpha 无法从权重恢复，默认采用上游参数定义的 32，允许显式覆盖。发布权重词嵌入有 151,670 行，隐藏维为 2,560。加载前将编码器和解码器词表调整到权重的行数。基座绑定输入嵌入和输出头、权重却存有不同值时，先解除绑定，避免覆盖。

自训目录由 `model.safetensors` 和 `config.json` 组成。配置记录 `method=gmsa`、`stage`、`encoder_layers`、`fusion_layers`、`lora_r`、`lora_alpha`、`lora_dropout`、`lora_target_modules`、`merge_sizes`、`base_hidden_size` 与 `vocab_size`。存储时复制共享张量以保留完整键集，加载时校验配置和显式 alpha，严格匹配所有参数。

## 训练与评估

[训练入口](training.py) 直接使用[上游分词器封装](source/gmsa/training_utils.py)，保留指令优先截断、首个有效答案和 EOS 规则。解码器输入依次为软槽、指令与目标嵌入，软槽和指令的标签设为 `-100`，仅对目标计算下一 token 交叉熵。两阶段可训练范围见[运行说明](README.md#两阶段训练)。

项目使用单卡训练循环，每轮打乱样本顺序，按配置累积梯度并裁剪全局范数。AdamW 以固定学习率直接更新 BF16 参数，包括 LoRA。上游 Trainer 的预热、余弦调度、分布式训练与自动续训不在此入口中。初始化 checkpoint 提供模型权重，优化器和训练步数从头开始。

[公共评估](evaluation/locomo_adapter.py) 使用统一的 `QAInputBuilder`，正文压缩为软槽，系统提示和问题留给解码器。同一正文共享预填的只读 KV 前缀。为与其他方法的贪心解码协议一致，关闭上游生成时的 `repetition_penalty=1.3`。当模型词表大于基座 tokenizer 的长度时，只在有效词表内取最大值。探索实验的生成、等长文本对照和词表统计沿用这一限制。

[复现测试](../../tests/test_gmsa_reproduction.py) 用本地微型 Qwen3 对照上游前向、模拟官方键集并实际训练两阶段。[诊断测试](../../tests/v3_3/test_gmsa_exploration.py) 覆盖整篇和分窗的六组实验。两组测试均无需下载模型或访问裁判服务。
