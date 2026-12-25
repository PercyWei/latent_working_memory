# 20261108_LaCT 源码来源与接入边界

创建时间：20261108 17:03:39 Asia/Shanghai

最后修订时间：20261225 11:16:20 Asia/Shanghai

## 来源与迁入范围

| 组件 | 官方来源 | 固定 revision | 本地目录 |
|---|---|---|---|
| LaCT | [a1600012888/LaCT](https://github.com/a1600012888/LaCT) | `a648340f9798f173227a0626fde66a6e9b65879a` | `source/lact/` |
| flame | [fla-org/flame](https://github.com/fla-org/flame) | `24dea9133e2166da89a563afbdcefb7c55615646` | `source/flame/` |

LaCT 对应论文 [Test-Time Training Done Right v1](https://arxiv.org/abs/2505.23884v1)，官方来源由[作者项目页](https://tianyuanzhang.com/projects/ttt-done-right/)的 Code 链接确认。两份仓库的 MIT LICENSE 保存在各自根目录。

迁入 LaCT 的语言模型相关内容：顶层 `README.md`、`LICENSE`、完整 `lact_llm/` 和 `minimal_implementations/`。flame 保存固定 revision 的 tracked 文件；根 `.gitignore` 由本仓库统一管理，`.gitmodules` 保留上游元信息。

## 代码职责

| 位置 | 职责 |
|---|---|
| `source/lact/` | 官方模型、配置、TTT 计算函数和最小示例；`original` 调用此实现 |
| `source/flame/`、`configs/760m_muon_paper_single_gpu.toml` | 原训练框架、Transformers 注册接入和单卡训练配置 |
| `optimized/` | 本地增量缓存、混长输入调度及独立 TTT 状态的批量计算 |
| `scripts/eval.sh`、`evaluation/evaluate_parallel.py` | 单卡／多卡启动、样本分配与续评调度 |
| `evaluation/` | checkpoint 加载、组批、评估协议、记录收集、计分和结果比较，包含[论文对照数据](evaluation/ruler_paper_reference.json) |
| `../evaluation_runtime.py` | 三方法共用的进程清理、时间、严格 JSON、基础 Git 来源，以及 `WorkerProgress` 快照和 `EvaluationProgress` 展示 |

[LaCT 注意力层](source/lact/lact_llm/lact_model/layer_lact_swiglu.py) 直接导入 FlashAttention 2.8.3。左填充的多 token 查询按五项返回值解包 `unpad_input`，使用有效查询、索引、累计长度和最大长度。

备用单卡训练入口 [train_760m_muon.sh](scripts/train_760m_muon.sh) 调用 `flame.train`，由 `source/flame/custom_models/__init__.py` 注册 `lact_model`。[语言模型依赖](source/lact/lact_llm/requirement.txt) 引用[共用 CUDA 环境](../requirements-cuda.txt)，与评估环境共用 PyTorch 和 FlashAttention 的本地 wheel。训练另需 [flame](source/flame/pyproject.toml) 和 [torchtitan 固定提交](source/flame/README.md#setup)。

## LoCoMo 接入

`evaluation/eval_locomo.py` 与 `scripts/eval_locomo.sh` 调用项目公共调度，`evaluation/locomo_adapter.py` 加载模型，`evaluation/locomo_state.py` 负责完整前缀状态的独立分支。输入采用带统一 QA 指令的普通文本续写，问题及答案继续原生状态更新；完整评估范围与参数见 [LoCoMo 说明](README.md#locomo-评估)。`evaluation/validate_locomo.py` 提供无需下载权重的小模型状态与生成对照。

[Benchmark 结果看板](evaluation/dashboard.py)复用[公共 LoCoMo 组件](../../benchmarks/locomo/dashboard.py)，由 [dashboard.sh](scripts/dashboard.sh) 启动；论文复现对照继续使用 `compare_results.py`。

## 推理实现改进

| 路径 | 行为 |
|---|---|
| `original`（默认） | 使用官方完整前缀推理，每个生成步骤重新计算历史 chunk；每卡 B1 |
| `optimized` | 缓存窗口 KV、fast weights 和待提交 chunk，复用历史计算；单样本、等长和混长输入共用状态路径 |

`optimized/` 面向公开 Momentum／Muon checkpoint 的非 fused TTT 推理，改进包括：

- **真实进度与位置。** 左 padding 从 attention 的有效序列和 TTT 写入中排除；每条样本按真实 token 数维护 RoPE 位置、窗口 KV 与更新进度。
- **批量 TTT。** 独立权重沿 batch × heads 合并读出，提交按各样本的 chunk 进度及状态 dtype 分组；沿用原始 Momentum／Muon、PreNorm／PostNorm 的计算公式与精度。
- **减少同步。** mask 在入口解析为长度和整数索引，各层使用切片、整数 gather／scatter。HF 标准生成追加的全有效 decode mask 通过张量对象和修改计数确认后复用进度；外部 mask 按实际内容解析。
- **固定待提交缓冲。** 缓冲复用替代逐 token 的小张量列表，保持原先读后写的边界。处理 $n>0$ 个真实 token 后，提交次数为 $\lfloor(n-1)/C\rfloor$，其中 $C$ 为 chunk 大小，恰好填满的末 chunk 在下一真实 token 到来时提交。

两种路径均通过显式矩阵公式在 `torch.no_grad()` 下执行 TTT 更新。性能、数值差异与验证范围统一见[复现状态](../20261110_ttt_reproduction_status.md)。

## 评估流程改进

- **统一组批。** 同一 RULER 长度内按真实 token 数稳定降序，相邻组批，左 padding 到批内最长输入；可按长度分别设置每卡 batch 上限。
- **保留评估协议。** 严格加载完整 checkpoint；输入为 `input + answer_prefix`，greedy 最多生成 128 tokens，按物理输入宽度与各自 EOS 截取，沿用 RULER 原生评分。数据路径固定在 `evaluation/records.py`。
- **多卡与续评。** 每卡评估互斥样本，按全局样本 ID 收集历史原始预测、分配未完成输入并核对完整覆盖；固定模型和评估协议，GPU 数量、顺序及 batch 设置可按轮调整。运行目录锁与存活 worker 检查协调并发启动。
- **来源与汇总。** 分别记录上游 revision、本地 commit、Git 改动状态、实际实现路径及每轮执行设置，保留历史来源的组批信息；合并时读取原始预测重新计分。
- **进度上报。** 使用公共 `WorkerProgress` 和展示器保存独立观测快照，不改变生成、TTT 更新、评分或续评流程；展示规则见[公共说明](../README.md#进度展示)。
- **结果展示。** [compare_results.py](evaluation/compare_results.py) 从 `output-id` 总目录读取 `ruler/` 中已完成的完整六任务、四长度结果，在总目录生成 `comparison.html`，渲染复用 [reporting/](../reporting/comparison.py)。Momentum 对照论文两头／四头结果，两个 Muon 共用论文 Muon 四头结果；参照数据与适用范围见 [ruler_paper_reference.json](evaluation/ruler_paper_reference.json)。

运行参数、输出命名与目录结构见 [README](README.md#22-ruler-评估)。

## 公开语言模型权重

作者在[官方发布回复](https://github.com/a1600012888/LaCT/issues/2#issuecomment-3282879455)中提供 [YunjinZhang/lact_llm](https://huggingface.co/YunjinZhang/lact_llm/tree/main)。这些 760M 模型按论文设置重新训练，与论文表格来自不同训练运行。

20261109 读取三个 safetensors 头部元数据，确认实际权重与配置的 fast-weight heads 一致。目录保留发布原名，加载以实际配置和权重形状为准：

| 子目录 | `config.num_lact_heads` | 第 0 层 `attn.w1` | 第 0 层 `attn.w0.w_left` |
|---|---:|---|---|
| `lact-momentum-rope-prenorm-nheads4-chunk2048-760m` | 2 | `[2,768,768]` | `[2,768,32]` |
| `lact-muon-nope-postnorm-nheads2-chunk2048-760m` | 4 | `[4,384,384]` | `[4,384,32]` |
| `lact-muon-nope-prenorm-nheads2-chunk2048-760m` | 4 | `[4,384,384]` | `[4,384,32]` |

### 与论文版本的已知差异

论文 Appendix 的 Muon 描述采用五轮相同的 `(a,b,c)=(3.4445,-4.7750,2.0315)`；迁入官方 [ttt_operation.py](source/lact/lact_llm/lact_model/ttt_operation.py) 的 `zeropower_via_newtonschulz5` 采用五组逐轮变化的系数，并注明参考后续实现。当前 Muon 评估沿用该固定源码；纯 Momentum 分支使用自身更新规则。

这里记录的是本次迁入的固定快照；论文训练使用的精确 LaCT／flame revision 待确认。配套依赖版本见[评估环境](../20261109_environment_setup.md)。
