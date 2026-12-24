# 20261222_Activation Beacon 源码来源与训练评估适配

创建时间：20261222 22:22:35 Asia/Shanghai

最后修订时间：20261224 15:51:36 Asia/Shanghai

[Activation Beacon 论文](https://arxiv.org/abs/2401.03462) · [固定提交的上游目录](https://github.com/FlagOpen/FlagEmbedding/tree/897baa67c0ffddbfccf4e6776ff55310d67809d4/research/Long_LLM/activation_beacon) · [评估命令](README.md)

## 来源和范围

[FlagOpen/FlagEmbedding](https://github.com/FlagOpen/FlagEmbedding) 的提交 `897baa67c0ffddbfccf4e6776ff55310d67809d4` 记录于 [source/revision](source/revision)。[source/activation_beacon](source/activation_beacon/) 仅迁入该子目录的 README、`examples/training.md`、`main/train.py`、`src/` 下的参数、聊天、数据、指标、训练器、通用工具、Memory、模型工具及 Qwen2、Llama、Mistral 三个模型目录。附上仓库根目录的 [MIT LICENSE](source/activation_beacon/LICENSE)，各源文件保留原许可声明。上游训练入口与示例供溯源。Qwen3 模型和本地训练入口位于 `source/` 目录外。

本地加载 [namespace-Pt/beacon-qwen-2-7b-instruct](https://huggingface.co/namespace-Pt/beacon-qwen-2-7b-instruct) 或 [namespace-Pt/beacon-qwen-2-7b-instruct-pretrain](https://huggingface.co/namespace-Pt/beacon-qwen-2-7b-instruct-pretrain)。两者均使用交错插入、全覆盖因果注意力和独立的 Beacon Q/K/V 投影。固定倍率命令见 [README](README.md#公共评估)。

## 源码改动

- [src/__init__.py](source/activation_beacon/src/__init__.py) 仅在上游独立的 `src` 包入口导入训练和数据组件并配置日志。评估直接导入本地 Qwen2 类，避开上游通用加载器、数据集和 vLLM 依赖。
- [src/modeling_beacon.py](source/activation_beacon/src/modeling_beacon.py) 在 CPU 显式创建 Beacon 标记，避免空权重构造时生成 meta 张量。掩码使用 Transformers 4.57.3 的 `config.dtype`，直接构造模型未指定精度时使用 PyTorch 默认精度。上游 `Memory` 的分窗、插入、位置和 KV 更新逻辑保持原样。
- [src/qwen2/modeling_qwen2.py](source/activation_beacon/src/qwen2/modeling_qwen2.py) 导出 `BeaconQwen2ForCausalLM` 作为本地 `Qwen2ForCausalLM` 的别名。显式继承 `GenerationMixin`，在构造函数内创建 `Memory`，使直接构造和加载后调用 `eval()` 都能切换其状态。保留原权重键和绑权规则，单行 `beacon_embed_tokens` 不使用普通词表的 padding 索引。`from_pretrained` 支持返回加载报告，评估拒绝缺失或额外的权重键。
- 模型声明 `_is_stateful=True`，由 Memory 持有每层旋转前的 KV、Beacon 数量和索引，避免生成器注入 `DynamicCache`。后续解码只传最新 token 和对应掩码。上游 [get_rope](source/activation_beacon/src/modeling_utils.py) 按每步保留 KV 与新输入重算位置，查询取末段对应的旋转角。预填和贪心生成设置 `logits_to_keep=1`，先选最后一个普通 token 再做词表投影，尤其覆盖末位恰为 Beacon 的情况。
- CUDA 通过 `_supports_flash_attn` 和 `attn_implementation="flash_attention_2"` 选择上游 FA2 路径。固定的 2.8.3 使用右下对齐因果掩码，移除旧版方向判断，按五项返回值解包 `unpad_input`。FlashAttention 导入保留可用性条件，CPU 评估选择 `eager`。

## 本地 Qwen3 与训练

[modeling_qwen3.py](modeling_qwen3.py) 继承 Transformers 4.57.3 的 `Qwen3Config`、`Qwen3Attention` 和 `Qwen3RotaryEmbedding`。Qwen3-4B-Instruct-2507 的 32 个查询头各宽 128，注意力输出按 4096 维拼接，经 O 投影回 2560 维。Q、K 先逐头归一化，缓存旋转前的 K 和原始 V。每窗按保留 KV 和新输入的位置计算一次 FP32 旋转角，各层共用，Q 取末段。eager、SDPA 和 FlashAttention 2 使用 Transformers 的 Qwen3 注意力接口。

仅 Qwen3 使用上游 `Memory` 的子类 `Qwen3Memory`。`prepare()` 在输入设备上保留序列、掩码和左移后的标签。交错插入时按压缩倍率和前一分块的余数直接计算普通 token 与 Beacon 的位置，Beacon 标签为 `-100`。评估仍按层缓存单个 K 和 V 张量。

加载普通 Qwen3 时，缺失的 Beacon 投影按层复制对应普通投影，独立嵌入从 EOS 或指定的 BOS 初始化。训练按层保留各窗独立、可求导的 Beacon KV 切片，在非重入梯度检查点内拼接历史 KV，末窗监督可回传到前窗。完整窗口仅需保留当前 Beacon 时，注意力层内直接提取对应 KV。带标签训练默认跳过末窗缓存。启用梯度检查点时，每次最多对 1024 个有效目标做词表投影并计算交叉熵，各块独立重算。损失跨窗按有效 token 总数归一化，全掩码时为零。

[选择性提取脚本](scripts/extract_long_llm.sh) 只写出[上游两阶段配方](source/activation_beacon/examples/training.md)用到的六份训练文件。[训练入口](training.py) 按文件偏移建立内存索引，沿用[上游数据处理](source/activation_beacon/src/data.py)的长度规则。分词后长度低于下限的样本一律跳过。`text` 达到上限时按前缀截断，仅在有剩余空间且末尾缺少 EOS 时补 EOS。`conversations` 使用 Qwen3 聊天模板定位助手回复，超长时整条跳过。

仅 rank 0 建立索引，`--num-workers` 默认为 `min(32, os.cpu_count() or 1)`。进程数大于 1 且文件至少为 1 MiB 时，rank 0 使用 `spawn` 进程池并行分词，通过 `imap` 按输入顺序收集结果，保证固定 seed 下的 `[N]` 抽样与单进程一致。DDP 通过 `broadcast_object_list` 将索引广播给其余 rank。进程组超时设为 30 分钟，CUDA 下显式绑定当前设备。

与上游 [StrideGroupedSampler](source/activation_beacon/src/trainer.py) 一致，按每卡微批大小乘以 DDP 进程数确定全局微批大小，先按窗口数分组再分配到各 rank。使用两张 80 GB GPU 时，可设 `--batch-size 4 --grad-accum 1` 或 `--batch-size 2 --grad-accum 2`，保持全局 batch 为 8 并提高吞吐量。

等长微批使用 `attention_mask=None`，省去 CPU 端的掩码构造和传输。不等长微批在 FlashAttention 2 训练时一次性统计各窗是否含填充。CUDA 训练使用 BF16 权重，关闭全局 autocast，以 fused AdamW 更新 FP32 主权重。

各 DDP 进程依次加载权重，以降低主机内存峰值。仅主进程保存 Hugging Face 权重和 tokenizer，下一阶段从该目录重新建立优化器。命令见 [README](README.md#qwen3-两阶段训练)。

同阶段的 `--resume` 和 `--resume-from` 使用 `training_state.pt`（`format_version: 1`）。中间保存时，所有 rank 汇集 PyTorch、CUDA 和 Memory 压缩倍率采样器的随机数状态。rank 0 将模型、分词器、可训练参数的 FP32 主权重、优化器状态、训练配置、步数、已用微批数和耗时写入 `.checkpoint-<step>.tmp`，写完后原子重命名。恢复时校验配置，按参数名还原主权重并同步 BF16 参数，按原 seed 重建批次并跳过已用微批。最终模型直接写入输出目录，不含续训状态。

[训练追踪](../tracking.py) 默认使用 `--swanlab-mode online` 和 `activation-beacon-reproduction`，在线模式要求显式提供 `SWANLAB_API_KEY`。校验断点后，rank 0 按 `swanlab.json` 续接原 run。初始化和逐步记录时保护 Python、PyTorch、CUDA 及 `model.memory.rng` 的随机数状态，保持压缩倍率采样序列一致。`python -m reproductions.tracking` 补传与训练共用指标映射和原始优化器步数，见[运行示例](README.md#swanlab-训练记录)。

## 评估接入

[加载器](evaluation/model.py) 根据 `config.json` 的 `model_type` 选择上游 Qwen2 或本地 Beacon Qwen3 配置和模型，标准 `AutoTokenizer` 关闭远程代码。两种设备均使用 BF16 权重、关闭全局 autocast。将运行时倍率设为单元素 `beacon_ratio=[r]`、`beacon_ratio_mix="step-random"`，按命令覆盖窗口和步长。保留 checkpoint 的 `beacon_attn`、`beacon_attend_prev`、`beacon_sink_size` 和 RoPE 配置。为使 LongBench Pro 的 `system_prompt=None` 生效，模板省去 Qwen2 无 system 消息时自动插入的默认英文提示，显式 system 消息原样保留。

[适配器](evaluation/adapter.py) 实现 [DocumentAdapter](../../benchmarks/documents.py) 协议，复用公共聊天分词与前缀切分逻辑。共享前缀仅取“模板开头及正文”和各完整题面均一致的 token。每篇预填一次，每题复制 Memory 的窗口游标、压缩余数、历史列表、各层 KV 容器及随机数状态。上游通过拼接和重新赋值更新张量，因此分支可共享只读张量。预填和逐题生成结束均在 `finally` 中重置模型状态。

`get_memory_size()` 的第三项包含尾窗内已插入的 Beacon。对未满窗，根据 `_beacon_indices` 把这些位置从 raw 数量转入 `beacon_tokens`，剩余为 `tail_tokens`。完整窗口的 Beacon 已经转入长期缓存，只计一次。汇聚位置按独立的 sink KV 实际长度计数。

## 位置预算

正文单独分词的长度仅用于 `--max-context-tokens` 和保留比例。超过该上限时整篇以 `max_context_tokens_exceeded` 跳过。模型位置上限取 `max_position_embeddings`。以下两项只要有一项超过上限，就以 `model_window_exceeded` 跳过，等于上限可以执行。

1. 读出预算为 `retained_kv_tokens + len(问题后缀) + max_new_tokens`，后缀包含聊天模板结束和生成起始标记。
2. 流式计算还需容纳当前窗口回收前的临时 KV。设窗长与步长同为 `W`、倍率为 `r`，累计送入 `N = kW + t` 个普通 token。最后一个满窗的峰值为 `W + kW/r`（仅当 `k > 0`），最终尾窗占 `floor(N/r) + t`。各步再计入此前已缓存的 sink，取两者最大值。预填前检查共享前缀，生成前按前缀、问题后缀和最多 `max_new_tokens - 1` 个回送 token 检查。最后一个预测无需再前向。

[离线行为测试](../../tests/test_activation_beacon_reproduction.py) 覆盖 Qwen3 数值对齐、跨窗梯度、掩码损失与两阶段训练，以及权重读写、末位 logits、混合批次、跨边界分词、只读快照与整段重算的生成一致性、真实 KV 计数和七项公共入口。
