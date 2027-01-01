# 20261213_LCLM 源码来源与推理适配

创建时间：20261213 15:59:45 Asia/Shanghai

最后修订时间：20261228 12:14:04 Asia/Shanghai

| 组件 | 来源 |
|---|---|
| 论文 | [End-to-End Context Compression at Scale（arXiv:2606.09659）](https://arxiv.org/abs/2606.09659) |
| Latent Context Language Models（LCLM） | [LeonLixyz/LCLM](https://github.com/LeonLixyz/LCLM/tree/45de65087d910c7d6e5e478e0930a716c34d4d10)，固定提交 `45de65087d910c7d6e5e478e0930a716c34d4d10` 记于 [source/revision](source/revision) |
| 公开 checkpoint | [0.6b-4b-LCLM-4x](https://huggingface.co/latent-context/0.6b-4b-LCLM-4x)、[8x](https://huggingface.co/latent-context/0.6b-4b-LCLM-8x)、[16x](https://huggingface.co/latent-context/0.6b-4b-LCLM-16x)。各倍率分别使用随权重提供的编码器、投影层和解码器 |

## 迁入范围

[source/lclm](source/lclm/) 保留[上游说明](source/lclm/README.md)、[latent_context](source/lclm/latent_context/) 模型包、[inference/hf.py](source/lclm/inference/hf.py) 和 [utils/checkpointing.py](source/lclm/utils/checkpointing.py) 及其包入口。权重按需下载到仓库外。复现范围为公开 checkpoint 的本地推理与项目 QA 评估，训练、vLLM 服务、在线压缩和论文计时实验在上游仓库维护。

[模型加载](evaluation/model.py) 直接导入 `latent_context` 的 `LCLM` 和 `LCLMProcessor`，用 JSON 读取根目录 `model_config.json`。上游 `utils/__init__.py` 还依赖训练工具，因此推理路径避开该包入口。编码器和解码器各自从本地 Hugging Face 目录加载，投影层按配置构造并严格匹配 `adapter/adapter.safetensors` 的全部参数。

## LCLM-Agent

上游 [agent/](source/lclm/agent/) 中的 `__init__.py`、[README.md](source/lclm/agent/README.md)、[ruler_tools.py](source/lclm/agent/ruler_tools.py)、[tool_eval.py](source/lclm/agent/tool_eval.py)、[tool_tasks.py](source/lclm/agent/tool_tasks.py) 和 [docs/agent.md](source/lclm/docs/agent.md) 均按固定提交原样保留。上游文档中的 vLLM 后端、RULER 抽样清单与启动脚本在上游仓库运行。

[Agent 适配器](evaluation/agent_adapter.py) 直接复制 `TOOLS["expand"]` 的工具定义。上游两个协议模块通过顶层 `agent` 包导入依赖，适配器保留同样的停止指令、严格 JSON 解析和 `execute_expand` 定义。[CPU 测试](../../tests/test_lclm_reproduction.py) 加载原模块对照分段、提示、调用解析与执行结果。分段按字符无损切片，使用可扩展的局部窗口取得编码器分词偏移，优先在切点前 256 个字符内的换行处切分，并复核段长。

上游 `run_agent` 在 RULER NIAH 上使用 vLLM 从提示嵌入生成，按长度选择调用上限。本项目七项公共评估用 `--mode agent` 选择同一交互协议（`expand=on`），按各项任务提供的正文和问题组装消息，沿用对应评分器。每题默认 16 次调用，可显式指定。生成采用 HF Transformers、BF16 和 FlashAttention 2，窗口取解码器配置，每轮预算取任务与 Agent 两个上限中的较大值。[使用说明](README.md#lclm-agent) 列出参数、逐题结果和 `method_metrics` 的统计口径。

## 输入与边界

- [Encoder](source/lclm/latent_context/encoder.py) 将正文分成宽度为 `W` 的无重叠窗口，在窗内做因果注意力。从每窗首个有效 token 开始按 `C` 个一组取均值，末组按有效长度求均值。`W` 是 `C` 的整数倍，长度 `N` 的单个输入序列产生 `ceil(N / C)` 个槽。输入不额外追加 EOS。
- [LCLM](source/lclm/latent_context/model.py) 的 `_project_latent_embeddings_synced` 用 [Adapter](source/lclm/latent_context/adapter.py) 将各个输入序列投影到解码器嵌入空间。带注意力的投影在序列内计算，`compressed` 每篇一个序列，`agent` 每段一个序列。`adapter_type` 支持 `mlp`、`mlp_attn` 和 `attn_mlp`，注意力层数由 `num_adapter_layers` 指定。
- `compressed` 的[评估适配器](evaluation/locomo_adapter.py) 用聊天模板中的 `<|memory_start|><|memory|><|memory_end|>` 确定替换边界，以整篇投影槽替换中间占位符。系统提示、问题与生成起始均由解码器读取。公共评估预填至 `<|memory_end|>`，诊断将该标记作为问题后缀的第一项。两条路径保留相同的输入顺序和绝对位置。
- `agent` 先为每段插入 `ceil(N / C)` 个占位符，再用聊天模板渲染并以 `add_special_tokens=False` 分词。上游后端分词时使用 `add_special_tokens=True`，本地由模板提供控制标记。普通轮复用截至最后一个 `<|memory_end|>` 的只读 KV。强制作答时移除工具定义，系统消息随之改变，需用缓存的分段投影重新预填。工具返回的原文不参与占位符替换。
- `full_context` 直接使用所选 checkpoint 的解码器。三种模式的生成词表均截止于三个记忆控制 token 中的最小 ID。公共评估的纯文本路径按完整聊天分词切分共享前缀，诊断则单独对拼接后的正文分词，以便将 offset 映射回各场会话。

[使用说明](README.md) · [公共评估测试](../../tests/test_lclm_reproduction.py) · [诊断测试](../../tests/v3_3/test_lclm_exploration.py)
