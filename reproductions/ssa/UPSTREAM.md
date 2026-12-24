# 20261222_SSA 源码来源与训练推理适配

创建时间：20261222 22:42:17 Asia/Shanghai

最后修订时间：20261224 15:51:36 Asia/Shanghai

[论文](https://arxiv.org/abs/2604.20920) · [上游仓库](https://github.com/yuzhenmao/simplified-sparse-attention/tree/c47ca56ef550847c821d127078e14bb9dc32355f) · [MIT 许可证](source/ssa/LICENSE) · [官方模型](https://huggingface.co/collections/gist-sparse-attention/ssa)

## 源码范围

[source/revision](source/revision) 固定提交 `c47ca56ef550847c821d127078e14bb9dc32355f`。[source/ssa](source/ssa/) 按白名单保留 LICENSE、README、Qwen2 与 Llama 模型、attention dispatcher、生成和缓存工具、四个 trainer、`src/`、`kernels/sparse_decode_attn.cu`、`stage*.json` 和 `step*.yaml`。本目录的 Git 忽略规则仅对 `source/ssa/src/data/` 放行 Python 源码。

完整排除上游 `benchmark/`，包括 LongBench、`nq-open-10_0.jsonl` 和其他随附数据。源码目录不含 Git 元数据、模型权重或数据文件。项目的七个评估入口使用 [benchmarks](../../benchmarks/README.md) 的数据、任务提示、预算、评分和输出协议。支持官方 GSA-FT-Qwen2-7B-Instruct 推理，以及本地 Qwen3 两阶段训练与推理。

## 上游文件改动

| 文件 | 本地适配 |
|---|---|
| [gist_caching.py](source/ssa/gist_caching.py)、[gist_qwen2.py](source/ssa/gist_qwen2.py)、[attn_candidate.py](source/ssa/attn_candidate.py) | 以包导入时使用相对路径，直接运行上游脚本时保留原导入方式。项目不改写 `sys.path` 或注册顶层 `src`、`gist_utils` 等别名。 |
| [gist_input_preprocessor.py](source/ssa/src/data/gist_input_preprocessor.py) | 包内导入 collator 时相对引用 `gist` 和 `gist_utils`，确保掩码、模型和训练入口共用同一份 `Global_data`。 |
| [gist_utils.py](source/ssa/gist_utils.py) | `Global_data` 增加评估期的 attention、预填、解码选择和 top-k 设置。`selection_k` 保留自适应算法，显式 K 以该级实际 gist 数为上限。 |
| [gist_qwen2.py](source/ssa/gist_qwen2.py) | 用 Transformers 4.57.3 的 `@check_model_inputs()`。根据已有 KV 拼接 `tmp_ids`，支持多 token 后缀。参考解码补充组内求和选择。将参考路径预测行的实际可见集合交给统计器。 |
| [attn_candidate.py](source/ssa/attn_candidate.py) | 接入评估设置及缓存清理。FlexAttention 构造块掩码时保护末块补齐索引，按列直接累加可见数，省去整张 FP32 掩码。后缀预填只计算选择分支。传出预填末行掩码和 CUDA 内核实际使用的第 0 级组选择集合。 |
| 两个预填实现 | 首个后缀下标为当前查询序列内的 `max(0, last_gist + 1 - (k_len - q_len))`。纯前缀算完基础注意力即返回。后缀先按查询块取出加性掩码行，再比较阈值。 |

[稀疏解码 CUDA 内核](source/ssa/kernels/sparse_decode_attn.cu) 和 [gist 插入及掩码函数](source/ssa/src/data/gist.py) 保持原样。内核使用 BF16、单样本、单查询、128 维头。Qwen2 的 28 个查询头每 7 个共享一个 KV 头，Qwen3-4B 的 32 个查询头每 4 个共享一个 KV 头。加载器在 CUDA 可用且环境没有指定 `TORCH_CUDA_ARCH_LIST` 时，按当前设备的 major、minor 设置 JIT 架构。该内核仅用于稀疏单步推理。`nvcc 13.0` 与 PyTorch cu128 混用时可按 [README](README.md#运行七项评估) 选择参考路径。

## Qwen3 适配

[modeling_qwen3.py](modeling_qwen3.py) 复用 Transformers 的 Qwen3 投影和归一化。Q、K 在转置和 RoPE 前按 `head_dim` 做 RMSNorm。Qwen3-4B 的注意力输出展平所有查询头后经 `o_proj` 从 4,096 维映射回 2,560 维。物理 KV 位置保留所有 gist，RoPE 位置为 `position_ids - cumsum(gist_mask)`。第 0 层始终用基础掩码。

[prepare_data.py](prepare_data.py) 和训练入口都以追加方式注册 `<gist>`、`<Gist>`、`<MGist>`，按字符串解析 ID，保留聊天模板标记。Qwen3-4B-Instruct-2507 使用词表预留行 151669–151671，权重仍为 151936 行。分词器长度超过嵌入行数时才扩容。只初始化新增行，取排除三行后的均值。共享权重仅写入一次，独立输出头另算均值。FT 复用 PT 学到的行。

[training.py](training.py) 按长度分组读取 JSONL。单级训练在 CPU 左填充，传入二维有效位置掩码并启用 `compact_gist_mask`。两级训练在目标设备用上游分层 collator 构造四维掩码。非重入梯度检查点按层和 KV 组重算。仅将移位后标签有效的隐藏状态分块投影到词表，每块至多 1,024 个位置，按本次更新跨批、跨进程的有效标签总数归一化。

[compact_attention.py](compact_attention.py) 每批按实际 gist 位置计算块号，保留词边界偏移。PT 全序列、FT 第 0 层及其余层的前缀共用逐位置元数据和 128 × 128 的块索引。RoPE 后将 sink 和 gist 对应的 KV 列稳定排到最前，FlexAttention 在原始位置上判断因果性和局部可见性。左填充查询只读自身。CUDA 用 `torch.compile(dynamic=True)` 延迟编译，CPU 用 eager。静态路径沿用 Qwen3 的 `attention_dropout=0` 设置。

FT 后缀每块至多 512 个查询，从未复制的 K 取 gist 键，以未缩放的 FP64 内积逐头做 top-k 或 top-p 选择。四维掩码参考路径的 `SSARefMeta` 在 Qwen3 无缓存预填时一次计算各级 gist 位置、父子关系和后缀回填下标。每个头独立完成各级选择后，紧凑路径和参考路径都先在 KV 组内合并选择，再展开为原文及 gist 位置。单组重算时 SDPA 广播一份掩码。

两阶段的后缀监督和超参数参考[论文 §3.4 与表 2](https://arxiv.org/html/2604.20920v1#S3.SS4)及[上游训练入口](source/ssa/gist_trainer_long.py)。未启用 CPU 卸载且全部参数在 CUDA 上时使用 fused AdamW，其余情况 AdamW 设 `foreach=False`。FSDP 的 `--cpu-offload` 仅支持 `--grad-accum 1`。AdamW 与可选的 Adafactor 共用学习率调度及权重衰减分组。偏置、归一化参数及其他低于二维的参数免衰减。FSDP 暴露的一维分片按所属投影层或嵌入层识别原始矩阵，Adafactor 在完整行组成的本地矩阵上分解二阶矩。

CUDA 下的 `torchrun` 使用 PyTorch FSDP，双卡采用 `FULL_SHARD`。rank 0 在 CPU 加载 FP32 权重，其他进程在 meta 设备创建同精度模型。注册 gist 后按层分配和同步，保留输入嵌入与输出头的共享关系。优化器更新 FP32 主权重，计算参数和普通缓冲区使用 BF16，梯度以 FP32 归约，RoPE 频率在本卡保持 FP32。可选 `--cpu-offload` 通过 `CPUOffload(offload_params=True)` 将分片参数、梯度与 AdamW 状态卸载至 CPU 内存以缓解显存压力。单进程直接运行时以 FP32 训练。CUDA 训练由 rank 0 在 CPU 将权重转为 BF16 并写入 Hugging Face checkpoint，CPU 训练保留 FP32。启动示例见 [Qwen3 两阶段训练](README.md#qwen3-两阶段训练)。

同阶段的 `--resume` 和 `--resume-from` 只读取已提交的中间断点。非分片训练由 rank 0 汇集各进程的 PyTorch 和 CUDA 随机数状态，与 FP32 参数和优化器状态一起写入 `training_state.pt`。FSDP 每个 rank 独立保存本地参数、优化器和随机数状态到 `training_state_rank<rank>.pt`。各文件先写临时文件再原子重命名，所有分片就绪后 rank 0 才原子提交 `trainer_state.json`（`format_version: 1`），记录训练配置、步数、下一批的 epoch 和偏移及累计耗时。

恢复时校验配置和分片布局，原位复制 FP32 参数，重新绑定 Adafactor 的矩阵视图，再加载优化器与本进程随机数状态。为限制磁盘占用，FSDP 每次保存前先清除旧断点的续训文件，只保留一套分片。最后一步也执行清理，仅导出 Hugging Face 模型和分词器。

[训练追踪](../tracking.py) 默认使用 `--swanlab-mode online` 和 `ssa-reproduction`，在线模式要求显式提供 `SWANLAB_API_KEY`。校验断点与分片布局后，rank 0 按 `swanlab.json` 续接原 run。记录时保护 Python、PyTorch 和 CUDA 随机数状态，并以 `optimizer:<名称>` 标记优化器。`python -m reproductions.tracking` 补传与训练共用指标映射和原始优化器步数，见[运行示例](README.md#swanlab-训练记录)。

## 评估路径

[模型加载器](evaluation/model.py) 按本地 `model_type` 分派 Qwen2 或 Qwen3，检查三个 gist 标记并加载 BF16 权重。默认 CUDA 选择 `sparse/head/flex`，CPU 选择 `ref/head/dense`。上游的 `ATTN_IMPL`、`DECODE_SELECT`、`PREFILL_KERNEL` 在项目中分别通过同义 CLI 参数配置。全局 autocast 关闭。上游第 0 层也使用四维 gist mask，因此该层在 GPU 上走 SDPA，在 CPU 上走 eager。

[适配器](evaluation/adapter.py) 按 [DocumentAdapter](../../benchmarks/documents.py) 工作。

1. 以完整聊天分词为准，把跨正文末尾的 BPE token 留给各题。LongBench Pro 传入 `system_prompt=None` 并去掉 [Qwen2 模板](https://huggingface.co/gist-sparse-attention/GSA-FT-Qwen2-7B-Instruct-chunk8/blob/main/chat_template.jinja) 自动补入的默认 system 消息。
2. 采用上游词边界插入或分层插入，保留开头 3 个 sink 位置，基础掩码可读前 1 块。按增强后的前缀长、题目后缀长和生成预算判断窗口，在构造平方掩码及模型前向前完成整篇跳过判断。
3. 文档预填一次。构造 mask 时在末尾临时加一个普通位置以提取后缀可见列，该位置不进入模型。保存只读 `DynamicCache`、前缀 ID、后缀可见列和各块额外可读的原文数。各题浅复制缓存及各层容器，Transformers 4.57.3 的 `DynamicLayer.update` 以 `torch.cat` 写回新张量。物理 KV 位置包含 gist，后缀 RoPE 从非 gist 前缀长度继续。
4. 每次预填或独立回答期间持有进程内互斥锁。进入和离开时清理层内选择缓存，使 `_DecodeKernelStepCache`、`_SharedExtend1D` 和预填缓存失效，退出时释放 `tmp_ids` 并还原 `Global_data`，包括 `last_pos`。每题独立贪心解码，取最大值前将 `<gist>`、`<Gist>`、`<MGist>` 三个 logits 置为负无穷。停止条件采用 checkpoint 的 EOS 集合及题目预算。

## 选择与 KV 计数

设当前 KV 长度为 L，分块参数的乘积为 C，第一个分块参数为 c，每组查询头数为 h。默认每级先取 `k = floor(L / (C × h × c)) + 1`，该级有 G 个 gist 时取 `min(k, max(1, floor(G / 4)))`。显式指定 `--top-k K` 时取 `min(K, G)`。两级均先选父块，再从选中的父块内选子块。问题后缀预填和 `head` 解码逐头选择再取组内并集。`group` 解码对组内分数求和后选择。

统计单位是共享文档前缀的不同 KV 位置。一个位置的 K 和 V 合计一次。存储量为非 gist 位置数加各级 gist 数，包含聊天前缀，不含问题和生成部分。逐题 `context` 按文档记录固定布局。续评只剩超窗题时仍可与早先的记录合并。通过正文的 `document_id` 排除全部题目均跳过的文档，存储均值只计实际预填的前缀。

每个输出 token 取一个预测行，首行是问题后缀的最后一个查询。对任意步、层和 KV 组，记基础 mask 可见原文为 B，可见 gist 为 A，第 0 级组选择集合为 S，块 j 的原文位置为 Rⱼ。

- 基础层访问 `|B|` 个原文和 `|A|` 个 gist。第 0 层固定是基础层，关闭 selective 后所有层都是基础层。
- 选择层访问 `|B| + Σ(j∈S) |Rⱼ ∖ B|` 个原文。块长按实际位置计算，边界移位、尾块、sink 及最近块重叠均已计入。各级 gist 都在父块筛选前参与打分，计所有 gist 位置各一次。
- 参考路径及后缀预填直接读取最终 mask。CUDA 解码用传给内核的 `sel0_any` 和预存的 `|Rⱼ ∖ B|` 计算相同的并集大小，无需重建逐头全长掩码。各步、各层、各 KV 组等权平均后报告两类访问量及其和。时间与汇总字段见 [README](README.md#kv-统计)。

[离线行为测试](../../tests/test_ssa_reproduction.py) 使用微型 Qwen2 和 Qwen3 比较共享前缀与独立完整预填的逐步 logits、输出 token 和 KV 快照，并从实际注意力掩码独立核对访问计数。Qwen3 另验证 HF 数值对齐、损失与梯度、两阶段训练和评估重载。
