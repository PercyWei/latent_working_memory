# 20261213_LCLM 源码来源与推理适配

创建时间：20261213 15:59:45 Asia/Shanghai

最后修订时间：20261213 15:59:45 Asia/Shanghai

| 组件 | 来源 |
|---|---|
| 论文 | [End-to-End Context Compression at Scale（arXiv:2606.09659）](https://arxiv.org/abs/2606.09659) |
| Latent Context Language Models（LCLM） | [LeonLixyz/LCLM](https://github.com/LeonLixyz/LCLM/tree/45de65087d910c7d6e5e478e0930a716c34d4d10)，固定提交 `45de65087d910c7d6e5e478e0930a716c34d4d10` 记于 [source/revision](source/revision) |
| 公开 checkpoint | [0.6b-4b-LCLM-4x](https://huggingface.co/latent-context/0.6b-4b-LCLM-4x)、[8x](https://huggingface.co/latent-context/0.6b-4b-LCLM-8x)、[16x](https://huggingface.co/latent-context/0.6b-4b-LCLM-16x)。各倍率分别使用随权重提供的编码器、投影层和解码器 |

## 迁入范围

[source/lclm](source/lclm/) 保留[上游说明](source/lclm/README.md)、[latent_context](source/lclm/latent_context/) 模型包、[inference/hf.py](source/lclm/inference/hf.py) 和 [utils/checkpointing.py](source/lclm/utils/checkpointing.py) 及其包入口。权重按需下载到仓库外。复现范围为公开 checkpoint 的本地推理与项目 QA 评估，训练、vLLM 服务、在线压缩和论文计时实验在上游仓库维护。

[模型加载](evaluation/model.py) 直接导入 `latent_context` 的 `LCLM` 和 `LCLMProcessor`，用 JSON 读取根目录 `model_config.json`。上游 `utils/__init__.py` 还依赖训练工具，因此推理路径避开该包入口。编码器和解码器各自从本地 Hugging Face 目录加载，投影层按配置构造并严格匹配 `adapter/adapter.safetensors` 的全部参数。

## 输入与边界

- [Encoder](source/lclm/latent_context/encoder.py) 将正文分成宽度为 `W` 的无重叠窗口，在窗内做因果注意力。从每窗首个有效 token 开始按 `C` 个一组取均值，末组按有效长度求均值。`W` 是 `C` 的整数倍，长度 `N` 的正文总共产生 `ceil(N / C)` 个槽。输入不额外追加 EOS。
- [LCLM](source/lclm/latent_context/model.py) 的 `_project_latent_embeddings_synced` 用 [Adapter](source/lclm/latent_context/adapter.py) 将各篇正文投影到解码器嵌入空间。带注意力的投影在篇内计算。`adapter_type` 支持 `mlp`、`mlp_attn` 和 `attn_mlp`，注意力层数由 `num_adapter_layers` 指定。
- [评估适配器](evaluation/locomo_adapter.py) 用聊天模板中的 `<|memory_start|><|memory|><|memory_end|>` 确定替换边界，以整篇投影槽替换中间占位符。系统提示、问题与生成起始均由解码器读取。公共评估预填至 `<|memory_end|>`，诊断将该标记作为问题后缀的第一项。两条路径保留相同的输入顺序和绝对位置。
- `full_context` 直接使用所选 checkpoint 的解码器。两种模式的生成词表均截止于三个记忆控制 token 中的最小 ID。公共评估的纯文本路径按完整聊天分词切分共享前缀，诊断则单独对拼接后的正文分词，以便将 offset 映射回各场会话。

[使用说明](README.md) · [公共评估测试](../../tests/test_lclm_reproduction.py) · [诊断测试](../../tests/v3_3/test_lclm_exploration.py)
