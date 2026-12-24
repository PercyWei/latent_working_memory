# 20261222_SeDeM 上游来源与本地适配

创建时间：20261222 22:06:36 Asia/Shanghai

最后修订时间：20261224 15:51:36 Asia/Shanghai

[上游仓库 maryamhgf/SeDeM](https://github.com/maryamhgf/SeDeM/tree/3aa56af18143ed2ee58338c0b60d6ef46bd2e4a2) 固定于 [`3aa56af18143ed2ee58338c0b60d6ef46bd2e4a2`](source/revision)。作者为 Maryam Haghifam、Jason Cong 和 Yizhou Sun，使用 [MIT 许可](source/sedem/LICENSE)。

[source/sedem/](source/sedem/) 按该提交导出 LICENSE、README、完整的 Python 包 `sedem/`、`train_stage1.py`、`train_stage2.py`、`train_selector.py`、`eval_multihop.py`、`eval_qa.py`。上游脚本保留作方法参照，项目入口和依赖见[使用说明](README.md)。数据集、模型权重、实验配置、分析脚本和 Git 元数据均在导出范围之外。

## 上游文件中的改动

仅调整以下两个文件，其余导出文件沿用原文。

- [sedem/modeling.py](source/sedem/sedem/modeling.py) 改用包内相对导入，集中导入 Decompressor 与 Transformers 缓存类。编码器和读端按设备选择 BF16、FlashAttention 2 或 CPU FP32、eager。原有提前退出钩子禁用编码器 KV 缓存。
- `forward_with_injection` 与 `forward_with_injection_cached` 共用因果掩码逻辑。连续无填充序列在 FlashAttention 2 下传 `attention_mask=None`。eager 和 SDPA 使用四维加性掩码，包含已有 KV 的偏移。简化解码层返回值解包，仅在请求重构位置的 logits 时将这些位置传入语言模型输出头。
- 缓存路径按 Transformers 4.57.3 的 `past_key_values`、`cache_position` 和 `rotary_emb(hidden, position_ids)` 接口分块运行。低层缓存只有文本，高层缓存在首次预填时写入解压前缀及文本。文本的旋转位置编码在两段中均包含前缀长度。FlashAttention 2 只使用 `DynamicCache`，其他后端保留上游可选的静态缓存。上游 `generate_with_injection` 在 FlashAttention 2 下也走缓存分支。
- [sedem/selector.py](source/sedem/sedem/selector.py) 将 LateInteractionScorer 拆为文档键投影和按题打分。保留原始参数名、归一化及 MaxSim 计算，即各头每个查询 token 对块内所有槽的余弦相似度取最大值，再按 token 求和、按头求均值。

## 项目训练与读出

[模型](modeling.py) 继承上游 SeDeMModel，采用与上游 [Selector 训练入口](source/sedem/train_selector.py) 一致的局部均值池化、共享线性投影、线性跨槽混合和逐槽 MLP 解压。沿用记忆归一化与可学习缩放、AE 重构嵌入、FT 问答嵌入。基座只加载一次。Stage 2 复制解码器模块结构并共享冻结参数，PEFT 只替换读端投影，编码器保持冻结和评估模式。

[连续分窗](windowing.py) 将全文按 `memory_slots × compression_factor` 切成互不重叠的等长块。每块对应一个选择单元。尾块右侧补齐，编码后将无效隐状态清零，保留固定槽数。解压和重构损失只覆盖真实位置。段落边界用于映射证据，长段落可跨多个块，短段落可共享一个块。

[训练入口](training.py) 采用本地 JSONL、AdamW、梯度累积与 torchrun 分布式数据并行。训练脚本默认使用 GPU 0、1，`--grad-accum` 自动按全局 batch 8 对齐，每批逐样本处理无填充的读端序列。CUDA 前反向权重使用 BF16，关闭全局 autocast，优化器在 FP32 主权重上累积更新。默认学习率、正文截断长度及 Stage 1、2 损失权重沿用上游 OOD 迁移配置（`slimpajama_stage1_3b`、`ood_transfer_qasper_3b`），提取与注入层（Qwen3-4B 为 `18`/`12`）及 LoRA 规模（`r=64, alpha=128`）沿用[上游 Qwen3 示例](source/sedem/README.md#L83-L90)。

[训练追踪](../tracking.py) 默认使用 `--swanlab-mode online` 和 `sedem-reproduction`，在线模式要求显式提供 `SWANLAB_API_KEY`。rank 0 为每个阶段创建独立 run，将身份写入 `swanlab.json`。记录时保护 Python、PyTorch 和 CUDA 随机数状态，保留各阶段的 `loss_*` 分项。`python -m reproductions.tracking` 补传与训练共用指标映射和原始优化器步数，见[运行示例](README.md#swanlab-训练记录)。

| 阶段 | 项目监督与参数范围 |
|---|---|
| Stage 1 | 按[上游窗口采样](source/sedem/sedem/data.py#L690-L772)预测随机文本窗口和 EOS，默认 `max_length=1536`、`lr=3e-4`，叠加隐状态重构（权重 `1.0`）和全文教师蒸馏（权重 `0.5`）。正文 token 重构默认权重为 `0.0`，显式传入正数时启用。训练 SegmentCompressor、Decompressor、归一化、缩放和特殊嵌入。 |
| Stage 2 | 使用全量记忆和项目 QA 模板，默认 `max_length=4096`、`lr=5e-5`，预测答案和 EOS，保留隐状态重构损失（权重 `0.25`）。正文 token 重构默认权重为 `0.0`，显式传入正数时启用。继续训练 Stage 1 模块，在解码器四个注意力投影上增加 LoRA，默认秩 64、alpha 128、dropout 0.05。 |
| Selector | 采用分离训练，冻结 Stage 2，仅训练 LateInteractionSelector，默认 `max_length=4096`、`lr=1e-3`。使用[上游多正例 InfoNCE 和间隔损失](source/sedem/sedem/selector.py#L184-L220)。以 FP64 计算块分数上的损失，避免两个接近的 logsumexp 相减时丢失精度，分项转回 FP32 后加权。 |

两阶段读端沿用[上游注入与损失定义](source/sedem/sedem/modeling.py#L1500-L1666)。隐状态重构直接使用归一化和缩放之前的解压结果。每段取有效位置的平均余弦距离，加上 0.5 倍的分组均值余弦距离，再对各段等权平均。分组时按槽数均分，舍去不足整组的余数，尾段短于槽数时仅计算逐位置项。

注入时对解压结果做归一化和缩放。正文位置按因果移位预测下一词，默认每 512 个位置分块计算词表投影与 FP32 交叉熵之和，再除以有效预测数。反向时用非重入检查点逐块重算。Stage 1 教师使用不带 LoRA 的冻结基座读取全文和 EOS，仅将窗口对应的隐状态投影到词表。学生跳过 AE 位置，逐位置计算 FP32 的 `T² × KL(教师 || 学生)` 并取均值。两条路径均避免保存整篇正文的词表 logits。

Stage 1 和 Stage 2 使用 `model.safetensors`、`sedem_config.json`。Selector 使用 `selector.safetensors`、`selector_config.json`。权重文件仅保存当前阶段的可训练参数，格式为 FP32，加载时转为目标精度。配置记录层、维度、窗口、LoRA 参数及阶段。阶段间只加载权重，优化器重新初始化。原作者数据集协议、联合训练、跨模型消融和独立评估脚本的结果不能与这些设置直接等同。

[评估适配器](evaluation/adapter.py) 实现 [DocumentAdapter](../../benchmarks/documents.py)。正文块和选择器查询分别占独立批次行，冻结编码器一次前向抵达提取层。同一正文的各题共享形状为 `(块数, 槽数, 隐藏维度)` 的只读记忆和一次投影的选择键。每题先选块，再按原文顺序解压。读端顺序为解压位置、一个 FT 位置和完整问题模板。使用 [QAInputBuilder](../../src/latent_working_memory/prompts.py) 保留各基准的系统提示，LongBench Pro 使用 `system_prompt=None`。无聊天模板的基座采用纯文本格式。

越界判断计入解压位置、FT、问题模板和最大生成预算。`off` 模式整篇越界时跳过编码，`learned` 模式在选择后检查，两种模式均在解压前跳过越界题。每题单独维护两段 KV 缓存。保留率为固定记忆槽总数除以正文实际 token 数，短尾窗也占完整槽数。测试见 [test_sedem_reproduction.py](../../tests/test_sedem_reproduction.py)。
