# 20261215_LatentPress 来源与实现边界

创建时间：20261215 11:10:08 Asia/Shanghai

最后修订时间：20261221 15:58:49 Asia/Shanghai

| 依据 | 对应内容 |
|---|---|
| [LatentPress: Context Compression Beyond Text and Vision](https://arxiv.org/abs/2609.01507) | §4.2 的长文档问答适配，复现范围为均匀压缩的 `simple` 方案 |
| [HJSang/LatentPress](https://github.com/HJSang/LatentPress/tree/cae57c4f168a66aa3a66ead2e18c3c9bbff5e0a3) | 固定提交 `cae57c4f168a66aa3a66ead2e18c3c9bbff5e0a3`，见 [source/revision](source/revision) |
| [scripts/longbench.sh](https://github.com/HJSang/LatentPress/blob/cae57c4f168a66aa3a66ead2e18c3c9bbff5e0a3/experiments/vtc_memory_validation/scripts/longbench.sh) | `sourceqa`、冻结两层、均值池化、答案监督和默认超参数 |
| [scripts/softtoken_simple.sh](https://github.com/HJSang/LatentPress/blob/cae57c4f168a66aa3a66ead2e18c3c9bbff5e0a3/experiments/vtc_memory_validation/scripts/softtoken_simple.sh) 与 [run_validation.py](https://github.com/HJSang/LatentPress/blob/cae57c4f168a66aa3a66ead2e18c3c9bbff5e0a3/experiments/vtc_memory_validation/run_validation.py) | UltraChat 对话格式、均匀压缩与重构蒸馏设置，项目内目标名为 `uniform_fkl` |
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

## 训练数据与目标

[下载脚本](scripts/download_data.sh) 的 `--dataset sourceqa|ultrachat|all` 只选择固定提交中 `experiments/vtc_memory_validation/` 下的两份训练数据，默认 `sourceqa`。`all` 同时下载两份，训练时按目标选用其中一份。为防止 LongMemEval Oracle 评估数据泄漏，不下载或使用上游的 `longmemeval_qa_train.json`。

| 数据集 | 上游相对路径 | 训练目标 |
|---|---|---|
| `sourceqa` | `longbench_evaluation_training_data/longbench_sourceqa_train_balanced.json` | `sourceqa` |
| `ultrachat` | `longmemeval_evaluation_training_data/ultrachat_train.json` | `uniform_fkl` |

[训练入口](training.py) 对两种目标均保持解码器为 `eval()`，梯度通过解码器传至压缩头。遇到非有限损失或梯度范数，跳过整步并计数。

- `sourceqa` 按上游 `_run_qa_training` 的顺序有放回抽取三元组，正文单独截断并一次编码，问题和答案保留在解码器端。模板关闭思考，答案后追加 EOS。每条先按答案位置平均交叉熵，再按累积条数等权平均。
- `uniform_fkl` 对齐上游 [make_chunks](source/latentpress/softtoken/train.py#L121-L160) 和[重构与蒸馏损失](source/latentpress/softtoken/train.py#L841-L865)。每段对话独立分词，短对话右侧补齐，长对话只取不重叠的完整块。按 [forward_with_soft](source/latentpress/softtoken/compressor.py#L252-L262) 将软槽置于原文嵌入之前，槽位的注意力掩码全为 1。去掉槽位的输出后，用原文位置的 logits 预测下一词元。教师只读原文且不计算梯度。每批在有效目标位置分别平均重构交叉熵与 `KL(教师分布 ‖ 带软槽的分布)`，再按 `--fkl-weight` 加权 KL 项。多个批次累积时等权平均。

按[环境与数据](README.md#环境与数据)设置变量后，可用以下命令分别训练 4×、8×、16× 的 UltraChat 压缩头。

```bash
bash "$scripts/download_data.sh" --dataset ultrachat
for factor in 4 8 16; do
  bash "$scripts/train.sh" --model-path "$model" --objective uniform_fkl --factor "$factor" \
    --output-dir "$root/train/qwen3-4b-instruct-2507_uniform-fkl-2048_cr$factor" \
    --max-len 2048 --n-chunks 400 --steps 1000 --batch-size 1 --grad-accum 1 --fkl-weight 1.0
done
```

## 读出

[公共评估](evaluation/model.py) 只加载本地基座和 `config.json`、`adapter.safetensors`。读取时核对方法、压缩模式、层数、倍率、隐藏维度及三个 FP32 参数的键和形状。公共 QA 模板提供系统提示、正文边界与回答起始标记，历史只占软槽位置。生成保留模型的实际回答，方便与[统一诊断](../../tests/v3_3/test_latentpress_exploration.py)中观察到的生成行为对照。
