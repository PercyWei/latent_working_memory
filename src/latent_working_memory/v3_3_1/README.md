# 20261202_记忆耦合隐式循环阅读

创建时间：20261202 16:58:32 Asia/Shanghai

最后修订时间：20261202 19:15:00 Asia/Shanghai

同一个 Qwen3 基座挂载两套 PEFT LoRA。写入端把每个块独立编码为 `m` 个连续向量。读取端在生成答案前，按轮决定是否展开原文。模块编号、训练轨道和损失定义见[架构规范](../../../notes/v3-3/memory_coupled_latent_loop/20261201_02_architecture_and_modules.md)与[训练方案](../../../notes/v3-3/memory_coupled_latent_loop/20261201_03_training_plan.md)。

| 文件 | 职责 |
| --- | --- |
| `config.py` | 四组配置及 JSON 读写。模型配置选择 M2、M4、M8 和读出范围。`router_layers` 从零编号，默认为最后一层。 |
| `chunking.py` | 每次切分一个文档或会话。输入段落保留原文分隔符。`continuation_header` 传入由同一 tokenizer 编码的短标题或会话日期头。`pack_multihop` 用连续的多跳样本序号控制分散比例，返回重排后的块和从零编号的证据集合。 |
| `modules.py` | M2 汇聚、M3 投影、M4 边界、M6–M9 控制器。`num_latent_tokens=0` 时读取问题末位。 |
| `attention.py` | 每层缓存经 `k_norm` 的 Pre-RoPE key 和 value。私有 sink 在局部因果预填后移除。短后缀按紧凑位置读取所有可见键，使用 FP32 logits 计算门控与路由。 |
| `model.py` | 阶段前向、隐式循环与显式动作解码。原文以 CPU int32 保留。常驻粗 KV、按需展开的 LRU 缓存及双塔路由所需的粗向量由会话持有。 |
| `losses.py`、`engine.py` | 监督损失、粗向量有效秩与块间相似度、verl 优化器、Stage C GradCache、分布式梯度归约与 checkpoint。 |

## 训练

`save_config(config, path)` 和 `load_config(path)` 读写一份包含 `model`、`chunking`、`loop`、`training` 的 JSON。模型从 `model_name_or_path` 加载本地权重，也可传入已构造的 `Qwen3ForCausalLM`。CUDA 使用 BF16 基座和 FlashAttention 2，方法参数保留 FP32。双卡进程通过 `CUDA_VISIBLE_DEVICES=0,1` 启动。

每个 optimizer step 传入一组样本字典。各 rank 传入相同的列表，引擎按 rank 分片。常用字段有 `chunks`、`system_ids`、`question_ids`、`answer_ids`。问题和答案均为 token ID 序列。`evidence` 按教师跳序给出从零编号的块索引。Gold 对剩余正例等权，LOO 样本另外提供长度为块数的 `loo_scores`。

| 阶段 | 样本及监督 |
| --- | --- |
| `stage0_1`、`stage0_2` | `kind="ntp"` 交替输入压缩块与原文块，从首块压缩开始。`kind="ae"` 用问题字段传入重构提示。两类样本按全局 batch 内的监督 token 数计算统一 CE。 |
| `stage_a` | `qa_collab` 默认展开证据，可用 `expanded` 指定含干扰块的视图。`zero_expand_reg` 只读粗块，`native_anchor` 用系统前缀和问题直接预测答案。 |
| `stage_b` | `qa_collab` 逐轮监督剩余证据及覆盖停机。Easy 样本传入空证据。前 40% 步数使用教师展开，之后自选概率线性增至 0.8。`native_anchor` 走原生读取。 |
| `stage_b_explicit` | 构造模型时传入 tokenizer。E-Direct 从证据与答案生成动作，也可传入完整的 `actions: list[str]`，如可选的 `<think>…</think>`、`<expand>2</expand>` 与终轮 `<answer>…</answer>`。文本块号从 1 开始。 |
| `stage_c` | `qa_collab` 在决策轮对候选原文的所有可见列加入对数门控，Pass 3 重算全部证据及叶子梯度范数最大的难负例。`zero_expand_reg` 分微批重算全部块。`native_anchor` 直接训练 M5。 |

`training.attribution_control` 可设为 `full`、`c1_frozen_comp`、`c2_no_route_grad`、`c3_single_step_q`、`c4_route_only` 或 `c4_soft_gate_only`。C2 保留直接阅读梯度。C3 单独训练单步问题检索的写入端。C4 的两种设置分别隔离路由 KL 和软门控答案 CE 对写入端的贡献。软门控版本也接受省略 `evidence` 的 QA 样本。训练调用方负责组织 QA、正则和原生样本的混合比例。

```python
from latent_working_memory.v3_3_1 import (
    MemoryCoupledLatentLoopModel, TrainingEngine, load_config,
)

config = load_config("stage_c.json")
model = MemoryCoupledLatentLoopModel(config)
engine = TrainingEngine(model)
engine.load_checkpoint("stage_b.pt")
sample = dict(kind="qa_collab", chunks=chunks, system_ids=system_ids,
              question_ids=question_ids, answer_ids=answer_ids, evidence=(0, 2))
metrics = engine.step([sample])
engine.save_checkpoint("stage_c.pt")
```

checkpoint 保存全部方法权重及当前训练状态。恢复时使用与写入 checkpoint 时相同的基座权重。相同阶段恢复优化器、调度器和各 rank 的 RNG。新阶段在新引擎中加载方法权重。Stage C 默认关闭 M1 dropout。开启时，Pass 1 保存逐块 RNG，Pass 3 重放并在结束后恢复读取端留下的随机流。

## 推理与计量

```python
import torch

model.eval()
with torch.inference_mode():
    memory = model.prefill_memory(chunks, system_ids)
    result = model.read_loop(memory, question_ids, max_new_tokens=32)
```

同一份 memory 可用于同一模型版本下的多个问题。每个问题从零展开开始，`expansions` 依次记录每轮新增的块。显式分支用 `prefill_memory(..., explicit=True)` 生成带编号的粗块，再调 `explicit_read_loop`，返回答案文本和动作终止状态。解码采用贪心选词，每个生成步重算当前短后缀。

ECR 分子为原历史 token 数。分母按本次视图计算，包含系统前缀、可见的边界和编号、未展开的粗块、展开原文及其续块头。问题、latent token 和生成答案属于读取后缀。被丢弃的私有 sink 或粗块起始 KV 不占分母。展开数和最低 ECR 约束当前问题的选择。`max_cached_expanded` 限制可跨次复用的原文 KV 数，超出容量的块再次读取时会局部重算。
