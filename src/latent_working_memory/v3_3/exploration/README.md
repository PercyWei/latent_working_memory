# 20261204_路线一软压缩诊断实验

创建时间：20261204 16:11:30 Asia/Shanghai

最后修订时间：20261213 16:02:05 Asia/Shanghai

根层保存跨实验共用的后端、输入、探针和子集清单。各实验按 `exp<N>_<缩减名>` 建立独立子目录，专属入口、汇总与说明放在目录内。产物镜像为 `artifacts/v3-3/exploration/exp<N>_<缩减名>/`，新实验的测试镜像为 `tests/v3_3/test_exp<N>_<缩减名>.py`。exp1 的测试按入口、汇总和看板分布在 `tests/v3_3/` 的对应文件中。

| 实验 | 完整名称 | 研究目的 | 使用说明 | 产物路径 |
|---|---|---|---|---|
| `exp1_collapse_mechanism` | 超长软压缩崩溃机理三步验证 | 用干扰梯度、等长文本对照和中深层校准诊断生成退化 | [README](exp1_collapse_mechanism/README.md) | `artifacts/v3-3/exploration/exp1_collapse_mechanism/` |
| `exp2_shallow_norm_decomp` | 浅层输出模长与方向同向性分解 | 分解末位查询注意力输出的模长来源，检验浅层干扰注入与 L6 → L7 跳变 | [README](exp2_shallow_norm_decomp/README.md) | `artifacts/v3-3/exploration/exp2_shallow_norm_decomp/` |
| `exp3_soft_token_geometry` | 软上下文压缩几何特征与模态偏置解剖 | 全层解剖 soft token 多阶能量、低秩谱、残差惯性与 2-Fold K/V 静态偏置 | [README](exp3_soft_token_geometry/README.md) | `artifacts/v3-3/exploration/exp3_soft_token_geometry/` |
| `exp4_causal_intervention` | 软压缩在线因果干预 | 用对侧折静态基干预 L0 输入与逐层 K/V，比较核心和完整软前缀的表征及生成 | [README](exp4_causal_intervention/README.md) | `artifacts/v3-3/exploration/exp4_causal_intervention/` |

## 共用模块

| 模块 | 职责 |
|---|---|
| `__init__.py` | 定义四个物理区域，解析并校验模型、checkpoint 和实验目录名 |
| `backends.py` | 加载 ICAE、SDCC 和 LCLM，封装各自的编码与解码协议 |
| `soft_inputs.py` | 映射正文与软槽区间，按需剥离证据切片或等长替换干扰区 |
| `build_subset.py` | 按 checkpoint 分层抽取可答题，生成共用护栏与干扰顺序，按 S / Oracle 数据来源组装历史 |
| `probe.py` | 预填前缀 KV 缓存，提供注意力读出、校准与生成，以及共用几何统计 |
| `results.py` | 计算生成行为指标并持久化逐条件结果 |
| `score_subset.py` | 对 LongMemEval 子集逐条件执行官方裁判 |

## exp1–3 的模型与题池

`--method lclm` 从 `--checkpoint` 指定的自包含目录加载模型。`--lclm-mode compressed` 使用权重固定的压缩倍率，`full_context` 直接使用该解码器读正文，只运行 `full` 条件。ICAE 和 SDCC 需额外传入 `--model-path`，固定保留比例 `--ratio` 仅适用于 SDCC。[LCLM 环境、分区与运行示例](../../../../reproductions/lclm/README.md#统一诊断)

LongMemEval 默认从清单的 `answerable[checkpoint]` 取题。显式传入 `--pool-checkpoint` 可让不同 checkpoint 使用同一份可答题号。题池键和实际加载的 checkpoint 分别记录，产物目录按实际 checkpoint 与压缩设置命名。

## 构造共用子集

从仓库根目录运行。每个 checkpoint 使用对应的 Oracle 判分文件，可重复传入 `--oracle-details`。向既有清单增加 checkpoint 时使用 `--append`。标准评估路径自动提供 checkpoint 名，其他布局使用 `<checkpoint>=<path>`。

```bash
uv run --frozen python -m latent_working_memory.v3_3.exploration.build_subset \
  --benchmark-data data/benchmarks/longmemeval --seed 42 \
  --oracle-details artifacts/reproductions/icae/eval/mistral_7b_ft_icae/mem128_cr4_longmemeval_oracle/details.jsonl \
  --output artifacts/v3-3/exploration/subset.json
```
