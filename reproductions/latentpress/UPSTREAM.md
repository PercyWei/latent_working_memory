# 20261215_LatentPress 来源与实现边界

创建时间：20261215 11:10:08 Asia/Shanghai

最后修订时间：20261215 11:13:32 Asia/Shanghai

| 依据 | 对应内容 |
|---|---|
| [LatentPress: Context Compression Beyond Text and Vision](https://arxiv.org/abs/2609.01507) | §4.2 的长文档问答适配，复现范围为均匀压缩的 `simple` 方案 |
| [HJSang/LatentPress](https://github.com/HJSang/LatentPress/tree/cae57c4f168a66aa3a66ead2e18c3c9bbff5e0a3) | 固定提交 `cae57c4f168a66aa3a66ead2e18c3c9bbff5e0a3`，见 [source/revision](source/revision) |
| [scripts/longbench.sh](https://github.com/HJSang/LatentPress/blob/cae57c4f168a66aa3a66ead2e18c3c9bbff5e0a3/experiments/vtc_memory_validation/scripts/longbench.sh) | `sourceqa`、冻结两层、均值池化、答案监督和默认超参数 |
| [longbench_official/pred_softtoken.py](https://github.com/HJSang/LatentPress/blob/cae57c4f168a66aa3a66ead2e18c3c9bbff5e0a3/experiments/vtc_memory_validation/longbench_official/pred_softtoken.py) | 正文不加额外特殊标记，默认独立编码 512-token 窗口，在聊天模板中插入连续软槽 |

## 参考源码

[source/latentpress](source/latentpress/) 保留上游根目录 [README](source/latentpress/README.md) 和 `experiments/vtc_memory_validation/softtoken/` 下的 [compressor.py](source/latentpress/softtoken/compressor.py)、[prompting.py](source/latentpress/softtoken/prompting.py)、[train.py](source/latentpress/softtoken/train.py)。补入空包入口，按项目 Ruff 规则整理导入、拆开同一行中的两条赋值。训练数据、Docker、模型与结果均在此目录之外。

项目入口只从上述源码调用聊天模板辅助函数。原始训练脚本依赖上游完整实验目录，仅供查阅。[训练](training.py)、[评估](evaluation/locomo_adapter.py)与[诊断](../../src/latent_working_memory/v3_3/exploration/backends.py)共用 [LatentPressCompressor](modeling.py)，限定 `mode=simple`、`pool_mode=mean`、`train_encoder=false`。所有角色的正文 token 都经过同一压缩头。项目公共 QA 协议、示例基座和题池见[运行说明](README.md)，论文中按角色保留原文的 LongMemEval 结果不适用于该设置。

## 编码与注意力

冻结解码器的输入嵌入为 `emb`，复用其旋转位置编码和前 `enc_layers` 个因果层得到 `h`。可训练参数为无偏置的方阵投影 `adapter` 和逐 token 标量门 `gate`。前者初始化为单位阵，后者权重为零、偏置为 −2。两者均以 FP32 计算。

```text
alpha = sigmoid(gate(h))
fused = alpha * adapter(h) + (1 - alpha) * emb
```

将融合结果转回嵌入精度，再按固定倍率 F 分组取均值。最后一组在右侧补零，分母仍为 F。满窗长度必须是 F 的整数倍，因此并行编码多个满窗、单独编码尾窗与上游逐窗 `encode_long` 具有相同的槽边界。

上游 `_make_causal_mask` 显式分配形状为 `(B, 1, N, N)` 的浮点掩码，长输入占用的显存随 N 平方增长，且 FlashAttention 2 不接收该格式。项目按解码器配置调用 Transformers 的 `create_causal_mask`，传入窗内从零开始的绝对位置，编码不使用 KV 缓存。全有效输入直接传 `None`。FlashAttention 2 仅在有 padding 时使用二维掩码。

CPU 对照使用 eager 或 SDPA。填充列保留上游的加法语义。未来且被填充的位置为负无穷，其他填充位置为该精度的最小有限值。这一区别会影响左侧 padding 开头没有可见键的查询，其输出仍参与池化。[数值测试](../../tests/test_latentpress_reproduction.py)逐元素比较加法掩码和最终软槽，并在进入内核前检查 FlashAttention 2 的掩码维度。

## 训练与读出

[训练入口](training.py) 按上游 `_run_qa_training` 的顺序有放回抽取三元组，正文单独截断并一次编码，问题和答案保留在解码器端。模板关闭思考，答案后追加 EOS。每条先按答案位置平均交叉熵，再按累积条数等权平均。训练中解码器保持 `eval()`，梯度通过解码器传至压缩头。任一条损失或梯度范数非有限时跳过整步并计数。

[公共评估](evaluation/model.py) 只加载本地基座和 `config.json`、`adapter.safetensors`。读取时核对方法、压缩模式、层数、倍率、隐藏维度及三个 FP32 参数的键和形状。公共 QA 模板提供系统提示、正文边界与回答起始标记，历史只占软槽位置。生成保留模型的实际回答，方便与[统一诊断](../../tests/v3_3/test_latentpress_exploration.py)中观察到的生成行为对照。
