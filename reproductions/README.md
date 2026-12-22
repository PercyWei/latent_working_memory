# 论文复现

最后修订时间：20261222 22:40:33 Asia/Shanghai

本目录保存论文方法的独立复现。训练和评估入口、依赖环境、源码来源及结果分别在各方法目录维护。

| 方法 | 入口 | 范围 |
|---|---|---|
| ICAE | [icae](icae/README.md) | ICAE v2 预训练与指令微调（示例基座 Qwen3-4B-Instruct-2507），以及自训权重和 Mistral 公开权重的 LoCoMo、LongMemEval、QASPER、MuSiQue-Ans 和 LongBench-QA 评估 |
| AutoCompressors | [autocompressors](autocompressors/README.md) | 官方 Llama-2-7B-6k 摘要向量在 LoCoMo、LongMemEval、QASPER、MuSiQue-Ans 和 LongBench-QA 上的评估 |
| SDCC | [sdcc](sdcc/README.md) | 官方 Qwen3-4B 半动态压缩权重在 LoCoMo、LongMemEval、QASPER、MuSiQue-Ans 和 LongBench-QA 上的评估 |
| LCLM | [lclm](lclm/README.md) | 4×、8×、16× 压缩及同一解码器的纯文本对照，支持五个公共 QA 评估和 v3.3 诊断 exp1–3 |
| LatentPress | [latentpress](latentpress/README.md) | sourceqa 单卡训练、全历史均匀软槽压缩、五个公共 QA 评估和 v3.3 诊断 exp1–3、exp7 |
| GMSA | [gmsa](gmsa/README.md) | 两阶段自编码与指令微调、官方及自训权重的五个公共 QA 评估和 v3.3 诊断 exp1、exp1p、exp2、exp3、exp7、exp7p |
| COCOM | [cocom](cocom/README.md) | Qwen3 共享 LoRA 分窗压缩、两阶段训练、公开及自训权重的五个公共 QA 评估和 v3.3 诊断 exp1、exp1p、exp2、exp3、exp7、exp7p |
| PISCO | [pisco](pisco/README.md) | Qwen3-0.6B 分窗压缩与 Qwen3-4B-Instruct-2507 读出，两阶段训练、五个公共 QA 评估和 v3.3 诊断 exp1、exp1p、exp2、exp3、exp7、exp7p |
| SeDeM | [sedem](sedem/README.md) | 两阶段压缩与问答训练、选择器训练，支持 LoCoMo、LongMemEval、QASPER、MuSiQue-Ans、LongBench-QA、BABILong 和 LongBench Pro 评估 |
| Activation Beacon | [activation_beacon](activation_beacon/README.md) | 官方 Qwen2-7B Instruct 和 Pretrain 权重的流式 KV 压缩，支持 LoCoMo、LongMemEval、QASPER、MuSiQue-Ans、LongBench-QA、BABILong 和 LongBench Pro 评估 |
| SSA | [ssa](ssa/README.md) | 官方 Qwen2-7B-Instruct 权重的单层与两层 gist 稀疏注意力，支持 LoCoMo、LongMemEval、QASPER、MuSiQue-Ans、LongBench-QA、BABILong 和 LongBench Pro 评估 |
| C-DIC | [cdic](cdic/README.md) | 多轮记忆、MSC 训练与评估 |
| LaCT | [lact](lact/README.md) | 760M 模型的 RULER、LoCoMo 和 LongMemEval 评估 |
| E²-TTT | [e2_ttt](e2_ttt/README.md) | 1.3B 模型的 RULER、SQuAD completion、SWDE、LoCoMo 和 LongMemEval 评估 |
| In-Place TTT | [in_place_ttt](in_place_ttt/README.md) | Qwen3-4B 32K TTT／baseline 的 RULER、LoCoMo 和 LongMemEval 评估 |

## 根目录文件

| 文件 | 职责与适用范围 |
|---|---|
| `README.md` | 方法入口、目录约定与公共文档索引 |
| [评估数据准备](20261108_ttt_data_preparation.md) | 三种 TTT 方法的数据规模、下载和构造命令 |
| [评估环境](20261109_environment_setup.md) | 三种 TTT 方法的依赖版本、环境安装及安装记录 |
| [复现状态](20261110_ttt_reproduction_status.md) | 正式评估进度、小样本验证结论、数值差异、资源测量及历史 B1 耗时外推 |
| [setup_eval_env.sh](setup_eval_env.sh) | 安装 ICAE v2、AutoCompressors、SDCC、LCLM、LatentPress、GMSA、COCOM、PISCO、SeDeM、Activation Beacon、SSA、LaCT、E²-TTT 或 In-Place TTT 的独立评估环境 |
| [evaluation_runtime.py](evaluation_runtime.py) | 三方法共用的进程清理、时间、严格 JSON、基础 Git 来源、worker 进度快照与统一展示 |
| [reporting/](reporting/comparison.py) | 三方法共用的论文对比图表与 HTML 渲染 |

运行命令和当前参数由各方法 README 维护，来源与实现改进由各方法 `UPSTREAM.md` 维护；公共文档按上表分工。

## 评估环境

从 Linux x86-64 服务器的项目根目录运行安装器，确保 `uv` 已在 PATH 中，所需 Python 已安装。各方法使用独立环境，依赖按其 `requirements-eval.txt` 安装，其中包含[共用看板依赖](requirements-dashboard.txt)。各方法环境用于评估和论文复现对照。Benchmark 看板启动脚本使用项目根目录的 `.venv/bin/python`。

安装器显式读取 uv 用户配置：默认 `${XDG_CONFIG_HOME:-$HOME/.config}/uv/uv.toml`，通常为 `~/.config/uv/uv.toml`；可用 `UV_CONFIG_FILE` 指定其他配置文件。该文件须已存在，普通 Python 依赖沿用其中的 PyPI 索引或镜像，主项目的 `pyproject.toml` 不参与配置。PyTorch 和 FlashAttention 仍使用各方法指定的 wheel 下载地址，不随 PyPI 镜像切换。

| 方法参数 | Python | 默认环境目录 |
|---|---|---|
| `icae` | 3.11 | `~/envs/icae-v2` |
| `autocompressors` | 3.11 | `~/envs/autocompressors` |
| `sdcc` | 3.11 | `~/envs/sdcc` |
| `lclm` | 3.11 | `~/envs/lclm` |
| `latentpress` | 3.11 | `~/envs/latentpress` |
| `gmsa` | 3.11 | `~/envs/gmsa` |
| `cocom` | 3.11 | `~/envs/cocom` |
| `pisco` | 3.11 | `~/envs/pisco` |
| `sedem` | 3.11 | `~/envs/sedem` |
| `activation_beacon` | 3.11 | `~/envs/activation_beacon` |
| `ssa` | 3.11 | `~/envs/ssa` |
| `lact` | 3.11 | `~/envs/lact` |
| `in_place_ttt` | 3.11 | `~/envs/in_place_ttt` |
| `e2_ttt` | 3.12 | `~/envs/e2_ttt` |

`--env-root` 指定环境根目录，默认 `~`，实际路径为 `<env-root>/envs/<环境名>`。例如：

```bash
# 默认位置
bash reproductions/setup_eval_env.sh icae
source ~/envs/icae-v2/bin/activate

# 自定义位置
bash reproductions/setup_eval_env.sh icae --env-root /data
source /data/envs/icae-v2/bin/activate
```

激活环境后执行对应方法的评估脚本。安装器复用已有环境并检查依赖。各方法声明的 FlashAttention 和 PyTorch 预编译 wheel 均按文件名从 `~/wheels/` 读取，缺失时从官方地址下载至同一目录。安装 CUDA、Triton 等依赖时，若 `~/wheels/` 存在，uv 默认也会在其中查找。可通过 `UV_FIND_LINKS` 指定普通依赖的其他查找位置。

## 软上下文压缩的 LoCoMo 评估

[ICAE](icae/README.md)、[AutoCompressors](autocompressors/README.md)、[SDCC](sdcc/README.md)、[LCLM](lclm/README.md)、[LatentPress](latentpress/README.md)、[GMSA](gmsa/README.md)、[COCOM](cocom/README.md)、[PISCO](pisco/README.md)、[SeDeM](sedem/README.md)、[Activation Beacon](activation_beacon/README.md) 和 [SSA](ssa/README.md) 共用[公共 LoCoMo 框架](../benchmarks/locomo/README.md)。各方法的 README 提供源码、权重、独立环境和评估命令。用以下命令准备数据。

```bash
bash benchmarks/scripts/download_benchmarks.sh --benchmark locomo
```

每段对话按时间顺序准备一次共享前缀，再独立回答所属问题。Activation Beacon 和 SSA 将系统提示写入共享前缀，各题的问题文本只进入自己的生成分支。通过 `CUDA_VISIBLE_DEVICES` 分配 GPU，`--batch-size-per-gpu` 设置每卡批量。结果按 `<output-root>/eval/<checkpoint_name>/<output-id>/` 保存，默认 ID 为 `<压缩设置>_locomo`，例如 ICAE 的 `mem128_cr4_locomo`、AutoCompressors 的 `seg2048_locomo`、SDCC 的 `scale0_locomo`、LCLM 的 `cr8_locomo` 和 `full_context_locomo`、LatentPress 的 `cr8_w512_locomo`、GMSA 的 `cr16_w0_locomo`、COCOM 的 `cr4_w128_locomo`、PISCO 的 `cr16_w128_locomo`、SeDeM 的 `k8_m32_c4_locomo`、Activation Beacon 的 `cr4_w2048_locomo` 和 SSA 的 `chunk8_head_locomo`。显式指定 `--output-id` 时以该值作为完整目录名。用相同命令加 `--resume` 可续评，自定义 ID 须沿用原值。

| 产物 | 内容 |
|---|---|
| `evaluation_config.json` | 数据身份、模型和权重设置、评估协议 |
| `details.jsonl` | 每题预测、参考答案、类别、F1 和该对话的记忆用量，完成后按数据集原序汇总 |
| `summary.json` | `metrics` 保存总体和分题型 F1（0–1）；`conversations` 保存各对话的正文与记忆 token 数；`method_metrics` 保存方法汇总指标 |

总体 F1 按题等权。压缩模式只将对话记忆交给解码器，LCLM 的纯文本模式直接读取完整对话。记忆用量按对话等权平均，保留比例为记忆 token 数除以正文 token 数。ICAE 的两套 v2 权重使用同一 Mistral 基座，默认平均压缩率为 4，可通过 `--mean-compression-rate` 调整；比较指令微调前后的 F1 时应使用相同压缩率。

AutoCompressors 默认每 2,048 个 token 写 50 个槽。按发布的 tokenizer 对这 10 段对话计数，实际倍率为 37.51×–40.75×。与多倍率压缩器对照时可另开输出目录，使用 `--segment-length 800` 测名义 16×：10 段均能放入原生 4,096 位置窗口，实际为 15.29×–15.89×。若改为 200 个 token 写 50 槽（4×），10 段均会超窗。上述数值为输入预算统计，F1 由独立评估生成。

SDCC 在 Qwen3-4B-Instruct-2507 上按整段对话选择 2×、4×、8×、16× 或 32×。通过 `--compress-ratio-scale` 调整选择倾向，各对话的实际档位和保留比例随 F1 一起保存。

LCLM 的压缩倍率由各自的 checkpoint 固定。纯文本对照使用相同的解码器和生成词表，记忆位置数等于正文 token 数。两种模式可在[统一诊断](lclm/README.md#统一诊断)中共用题池。

LatentPress 只用连续软槽表示历史。压缩倍率由 checkpoint 固定，`--enc-window` 默认 512，设为 0 时整篇编码。训练、评估和[统一诊断](latentpress/README.md#统一诊断)复用同一个冻结解码器和压缩头。

GMSA 默认按 `--merge-size 16` 整段编码，尾组按实际 token 数取均值。分窗时 `--enc-window` 须为组长的正整数倍，各窗口独立编码，拼接全部组向量后统一对齐。[权重与评估参数](gmsa/README.md#公共评估)

COCOM 使用同一套 LoRA 压缩和解码，压缩倍率由 checkpoint 固定。`--enc-window` 默认 128，须为倍率的正整数倍。各窗的 `<MEM>` 放在正文和 EOS 之后，启用 `sep` 时记忆用量计入窗间分隔位置。[训练与评估参数](cocom/README.md#公共评估)

PISCO 用独立的压缩器对正文分窗编码，通过两层 MLP 将记忆槽映射到解码器。窗长须至少为 checkpoint 的压缩倍率。每窗槽数为 `L // compr_rate + 1`，其中 `L` 是该窗的正文 token 数。默认 128 个 token 在 16× 设置下对应 9 个槽。[训练与评估参数](pisco/README.md#公共评估)

SeDeM 默认连续切分 128 个 token 为一块，每块压缩为 32 个记忆槽。同一正文的各题共享记忆，按题选择得分最高的 K 块或读出全部块。读出时按所选块的实际 token 数展开，超出模型窗口的题目单独跳过。

Activation Beacon 默认按 4× 压缩，窗口和步长取自 checkpoint。同一对话的所有问题共享预填充后的 KV 缓存快照，保留位置数包括 beacon、未压缩的尾部和注意力汇聚位置（sink）。

SSA 在同一文档的各题间共享原文和 gist 的 KV 缓存，默认按查询头选择原文块，在同一 KV 头内取并集。评估分别统计缓存保留和解码访问的位置数。

## LongMemEval-S 与 Oracle

已接入 LoCoMo 的复现方法，均可通过各自的 `scripts/eval_longmemeval.sh` 评估 S 或 Oracle。先用 `bash benchmarks/scripts/download_benchmarks.sh --benchmark longmemeval` 准备数据，并配置裁判 API。脚本生成全部回答后自动评分。ICAE、AutoCompressors、SDCC、LCLM、LatentPress、GMSA、COCOM、PISCO、SeDeM、Activation Beacon 和 SSA 在 checkpoint 下使用默认目录名 `<压缩设置>_longmemeval_s_cleaned` 或 `<压缩设置>_longmemeval_oracle`，可用 `--output-id` 指定完整目录名；用相同命令加 `--resume` 续评，自定义 ID 须沿用原值。三个 TTT 方法续评时须指定原 `--output-id`。各方法 README 给出对应的 checkpoint、评估命令和结果看板入口。[LongMemEval 公共评估协议](../benchmarks/longmemeval/README.md#评估约定)

## QASPER

ICAE v2、AutoCompressors、SDCC、LCLM、LatentPress、GMSA、COCOM、PISCO、SeDeM、Activation Beacon 和 SSA 通过各自的 `scripts/eval_qasper.sh` 评估 QASPER test，可与 Full-context 比较。预测和 Answer F1 默认保存到 `<output-root>/eval/<checkpoint_name>/<压缩设置>_qasper_test/`；`--output-id` 可替换最后一级目录名。用相同命令加 `--resume` 续评，自定义 ID 须沿用原值。[评估入口](../benchmarks/README.md#公共-qasper-评估) · [QASPER 公共评估协议](../benchmarks/qasper/README.md#评估约定)

## MuSiQue-Ans

上述方法通过各自的 `scripts/eval_musique.sh` 评估完整 dev，按总体和跳数汇总 Answer F1、EM。结果默认写入 `<output-root>/eval/<checkpoint_name>/<压缩设置>_musique_dev/`。用 `--output-id` 可指定末级目录，用相同命令加 `--resume` 可续评。[评估入口](../benchmarks/README.md#公共-musique-评估) · [MuSiQue 评估协议](../benchmarks/musique/README.md#评估约定) · [公共看板](../benchmarks/musique/README.md#跨运行比较)

## LongBench-QA

上述方法通过各自的 `scripts/eval_longbench_qa.sh` 评估六个英文 QA 子集的 test 数据。用 `bash benchmarks/scripts/download_benchmarks.sh --benchmark longbench_qa` 准备数据。默认按子集使用官方生成预算，`--subsets` 可选取部分子集，`--max-new-tokens` 可统一指定上限。总体 Answer F1 与 Judge Accuracy 均按子集等权平均，`--no-llm-as-judge` 仅计算 F1。

默认结果目录为 `<output-root>/eval/<checkpoint_name>/<压缩设置>_longbench_qa/`。不同子集组合用 `--output-id` 区分，原命令追加 `--resume` 可续评。[数据与评估协议](../benchmarks/longbench_qa/README.md)

## TTT 模型评估

三个方法的既有评估进度与验证范围见[复现状态](20261110_ttt_reproduction_status.md)，LoCoMo 接入状态见各方法 README。评估使用各自的独立环境，命令均从项目根目录执行。

三个方法采用相同的外层目录分工：

| 位置 | 职责 |
|---|---|
| `source/<repo>/` | 按来源仓库保存迁入源码，保留仓库内部布局 |
| `optimized/` | 本地推理优化 |
| `evaluation/` | 各方法的 Python 评估模块，包含 `evaluate_parallel.py` 启动器、加载、续评、结果处理及论文参照数据 |
| `scripts/` | Shell 评估入口 `eval.sh`、`eval_locomo.sh`、`eval_longmemeval.sh` 和实际使用的训练启动脚本 |
| `configs/` | 实际使用的本地配置，按需设置 |
| `requirements-eval.txt` | 方法独立评估环境的依赖 |
| `README.md`、`UPSTREAM.md` | 使用方式、源码来源及本地改进 |

LaCT 的来源目录为 `source/lact/`、`source/flame/`；E²-TTT 为 `source/e2_ttt/`，In-Place TTT 为 `source/in_place_ttt/`。各方法的评估入口如下：

| 方法 | 入口 | 默认评估范围 | 完整命令与环境 |
|---|---|---|---|
| LaCT | [lact/scripts/eval.sh](lact/scripts/eval.sh) | 六项 RULER，4K／8K／16K／32K | [LaCT 说明](lact/README.md) |
| E²-TTT | [e2_ttt/scripts/eval.sh](e2_ttt/scripts/eval.sh) | 两项 RULER，512–16K；SQuAD completion、SWDE | [E²-TTT 说明](e2_ttt/README.md) |
| In-Place TTT | [in_place_ttt/scripts/eval.sh](in_place_ttt/scripts/eval.sh) | 十三项 RULER，4K–256K | [In-Place TTT 说明](in_place_ttt/README.md) |

上述 `eval.sh` 默认使用 `original`，保留 B1 路径；`optimized` 支持单样本、等长及混长左 padding batch，通过 `--batch-size` 和 `--batch-size-by-length` 设置每卡上限。各样本的 attention／TTT 状态独立，验证范围见[复现状态](20261110_ttt_reproduction_status.md)。

三个方法的新运行均使用 `--output-root`／`--output-id`，各 benchmark 分别保存在 `<output-root>/eval/<output-id>/<benchmark>/`；续评须指定原 ID 并追加 `--resume`，GPU 数量、顺序及 batch 设置可调整。模型目录为 `~/models/reproductions/<method>/`，数据位于 `data/`，结果位于 `artifacts/reproductions/<method>/`。

三个方法另有 `scripts/eval_locomo.sh`，均通过[公共 LoCoMo 接口](../benchmarks/locomo/README.md)按对话分片并复用前缀状态。该入口固定使用 `optimized`，通过 `--batch-size-per-gpu` 设置每卡批量，使用普通文本 QA 提示与原生缓存续写。评估全量类别 1–4，最多生成 50 tokens，以官方 F1 评分；读取 `locomo/summary.json` 和 `locomo/details.jsonl`。运行命令及小模型检查见各方法 README 的 LoCoMo 一节。

## 进度展示

三个 TTT 方法的 `eval.sh` 使用同一展示方式；`eval_locomo.sh` 使用公共 LoCoMo 调度的题数进度和 worker 日志。以下说明适用于 `eval.sh`：

- 启动时显示一次方法、checkpoint、推理模式和物理 GPU。
- 总体完成数统计本次选择的 benchmark／长度范围，以已评分 JSONL 为准，显示总量、百分比、历史完成数与本轮完成数，以及阶段和耗时。
- 每个物理 GPU 一行，显示当前 benchmark、RULER 长度档位、阶段、生成数、完成数、当前 batch 上限、近期处理速度和当前 benchmark／长度档位的生成剩余时间；不估算跨长度的总剩余时间。`B` 表示当前上限，尾批可小于该值。

生成数按本轮待评请求逐条统计，包含原生缓存复用，重复 prompt 不合并计数。E²-TTT 的生成数随原生 batch 实时更新，完成数在原生任务评分并写出后成批增加；两者暂时不同是正常现象。处理速度包含缓存复用，不等同于模型推理吞吐。

阶段变化及时刷新；常规刷新间隔为交互终端 5 秒、重定向输出 30 秒。worker 的 `progress.json` 仅为观测快照，不作为续评依据。

## Benchmark 结果看板

各方法的 `scripts/dashboard.sh` 直接调用项目根目录的 `.venv/bin/python`。侧边栏可切换「总览与指标对比」和「逐题回答对照」，也可点击「刷新数据」清空缓存。悬停图例可高亮序列，单击可切换显隐。

- ICAE、AutoCompressors、SDCC、LCLM、LatentPress、GMSA、COCOM 和 PISCO 的 `--output-dir` 接收一个或多个 `<output-root>/eval/<checkpoint_name>/`，可连续列出目录或重复指定参数。任务和运行默认全选。多配置 checkpoint 默认折叠，展开后可单独勾选。总览按任务展示指标、详细统计与运行配置，LoCoMo 另列记忆用量。逐题视图可选择任务并筛选问题。[checkpoint 看板入口](../benchmarks/checkpoint_dashboard.py) · [多目录示例](icae/README.md#32-结果展示)
- LaCT、In-Place TTT 和 E²-TTT 的 `--output-dir` 指向包含 `locomo/`、`longmemeval_s_cleaned/` 或 `longmemeval_oracle/` 的单个运行目录。加载多个任务时，在侧边栏选择一个已评分任务。

ICAE 的 `pretrained` 排在 `finetuned` 前。参数能区分同一方法的不同 checkpoint 时，按参数升序使用同色系由深到浅的颜色。参数重叠时用不同色系区分 checkpoint。同一设置跨任务保持配色，筛选时颜色固定。

跨方法比较可使用 [LoCoMo](../benchmarks/locomo/README.md#跨运行比较)、[LongMemEval](../benchmarks/longmemeval/README.md#跨运行比较)、[MuSiQue](../benchmarks/musique/README.md#跨运行比较)、[QASPER](../benchmarks/qasper/README.md#跨运行比较) 和 [LongBench-QA](../benchmarks/longbench_qa/README.md) 公共看板。用 `--run DIR [DIR...]` 指定直接包含 `summary.json` 和 `details.jsonl` 的结果目录，也可用 `--run-file` 读取每行一个目录的 UTF-8 清单。两种入口可合用，相对路径以项目根目录为基准，重复目录报错。

## 结果对比

三个 TTT 方法各自通过 `evaluation/compare_results.py` 读取汇总和模型配置，`--eval-dir` 均指向 `<output-root>/eval/<output-id>/`，使用 [reporting/](reporting/comparison.py) 在该目录生成离线 `comparison.html`。图表展示复现与论文分数，论文数值旁标注差值（论文 − 复现，百分点）；论文未报告的数值显示为 `—`。

LaCT、In-Place TTT 读取 `ruler/` 中已完成的完整评估结果。E²-TTT 固定展示 RULER、SQuAD completion、SWDE；未计划、尚无汇总或未完成的 benchmark，复现分数显示 `—`，不计算差值或绘制复现数据点。RULER 整项完成后才展示复现分数。命令和论文参照范围见各方法 README。

## 模型下载约定

使用 `hf download` 下载模型；如果尚未安装 `hf` CLI，可执行：

```bash
uv tool install huggingface_hub
```

下载命令见 [LaCT](lact/README.md#模型下载)、[E²-TTT](e2_ttt/README.md#模型下载) 和 [In-Place TTT](in_place_ttt/README.md#模型与数据准备)。首批共五个 checkpoint：LaCT Momentum、两个 E²-TTT 1.3B 模型，以及第三方 In-Place TTT 32K 的 TTT／baseline；LaCT Muon 为可选下载。
