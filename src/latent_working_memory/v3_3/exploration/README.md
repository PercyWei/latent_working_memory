# 20261204_路线一软压缩诊断实验

创建时间：20261204 16:11:30 Asia/Shanghai

最后修订时间：20261221 16:35:07 Asia/Shanghai

根层保存跨实验共用的后端、输入构造、探针和题池管理代码。各实验按 `exp<编号>_<缩减名>` 建立独立子目录，编号可带 `p` 后缀。专属入口、汇总与说明放在目录内，产物放在 `artifacts/v3-3/exploration/<实验目录名>/`，新实验的测试放在 `tests/v3_3/test_<实验目录名>.py`。exp1 的测试按入口、汇总和看板分布在 `tests/v3_3/` 的对应文件中。

| 实验 | 完整名称 | 研究目的 | 使用说明 | 产物路径 |
|---|---|---|---|---|
| `exp1_collapse_mechanism` | 超长软压缩崩溃机理三步验证 | 用干扰梯度、等长文本对照和中深层校准诊断生成退化 | [README](exp1_collapse_mechanism/README.md) | `artifacts/v3-3/exploration/exp1_collapse_mechanism/` |
| `exp1p_behavior_eval` | 外显行为评测 | 比较干扰会话数、证据位置和输入变体对生成、拒答与退化的影响 | [README](exp1p_behavior_eval/README.md) | `artifacts/v3-3/exploration/exp1p_behavior_eval/` |
| `exp2_shallow_norm_decomp` | 浅层输出模长与方向同向性分解 | 分解末位查询注意力输出的模长来源，检验浅层干扰注入与 L6 → L7 跳变 | [README](exp2_shallow_norm_decomp/README.md) | `artifacts/v3-3/exploration/exp2_shallow_norm_decomp/` |
| `exp3_soft_token_geometry` | 软上下文压缩几何特征与模态偏置解剖 | 全层解剖 soft token 多阶能量、低秩谱、残差惯性与 2-Fold K/V 静态偏置 | [README](exp3_soft_token_geometry/README.md) | `artifacts/v3-3/exploration/exp3_soft_token_geometry/` |
| `exp4_causal_intervention` | 软压缩在线因果干预 | 用对侧折静态基干预 L0 输入与逐层 K/V，比较核心和完整软前缀的表征及生成 | [README](exp4_causal_intervention/README.md) | `artifacts/v3-3/exploration/exp4_causal_intervention/` |
| `exp7_unified_xray_probe` | 软上下文统一诊断 | 分开统计可答题与不可答题，联合分析问题漂移、干扰注意力集中度、槽位相位和跨折 K/V 静态偏置 | [README](exp7_unified_xray_probe/README.md) | `artifacts/v3-3/exploration/exp7_unified_xray_probe/` |
| `exp7p_unified_xray_probe` | 上游表示机理统一探针 | 分析四区 L0 输入、干扰区周期槽位与注意力注入、问题区 Attn / MLP 写入及全层 K/V 几何与文本对齐 | [README](exp7p_unified_xray_probe/README.md) | `artifacts/v3-3/exploration/exp7p_unified_xray_probe/` |

## 共用模块

| 模块 | 职责 |
|---|---|
| `__init__.py` | 定义四个物理区域，解析模型和目录名，读取并校验 LongMemEval 对齐文件与题池 |
| `backends.py` | 加载原生纯文本基线、ICAE、SDCC、LCLM、LatentPress、GMSA、COCOM 和 PISCO，封装各自的编码与解码协议 |
| `soft_inputs.py` | 映射正文与软槽区间，按需剥离证据切片或等长替换干扰区 |
| `build_subset.py` | 对齐 Oracle 与 S 的全部题目，生成共用护栏与干扰顺序，按 checkpoint 分层抽取可答题，按来源组装历史 |
| `probe.py` | 预填前缀 KV 缓存，提供注意力读出、校准与生成，以及共用几何统计 |
| [`runtime.py`](runtime.py) | 供 exp1p 和 exp7p 复用设备解析、按题分片、双折划分、LongMemEval 会话组装、输入与后端元数据、分片状态和报告写入 |
| `results.py` | 计算生成行为指标并持久化逐条件结果 |
| `score_subset.py` | 对 LongMemEval 子集逐条件执行官方裁判 |

## exp1–3、exp7、exp1p 和 exp7p 的模型与题池

exp7、exp1p 和 exp7p 的原生纯文本基线在项目根目录的 `.venv/` 中运行。用 `--method full_context --model-path <基座目录> --pool-checkpoint <题池名>` 直接加载基座模型并复用指定题池，不传 `--checkpoint`。各干扰级别只运行 `full`。运行目录中的 checkpoint 和默认题池名均取基座目录名。

`--method lclm` 从 `--checkpoint` 指定的自包含目录加载模型。`--lclm-mode compressed` 使用权重固定的压缩倍率，`full_context` 直接使用该解码器读正文，只运行 `full` 条件。ICAE、SDCC、LatentPress、GMSA、COCOM 和 PISCO 需额外传入 `--model-path`，固定保留比例 `--ratio` 仅适用于 SDCC。[LCLM 环境、分区与运行示例](../../../../reproductions/lclm/README.md#统一诊断)

`--method latentpress` 从 `--checkpoint` 目录的 `config.json` 读取压缩倍率 `factor`。全部历史在拼接后统一分词，每组 `factor` 个 token 产生一个软槽，末组不足时右侧补零。`--enc-window` 默认 512，正数须为 `factor` 的整数倍，0 表示整篇编码。默认窗长的诊断目录使用 `cr<factor>`，其他窗长使用 `cr<factor>_w<enc_window>`。例如 8× 整篇编码对应 `cr8_w0`。[LatentPress 训练、题池与诊断命令](../../../../reproductions/latentpress/README.md#统一诊断)

`--method gmsa` 接受官方 `pytorch_model.bin` 所在目录、该文件路径或自训 checkpoint 目录。官方权重的编码器 LoRA 默认使用 alpha 32，可用 `--gmsa-lora-alpha` 指定。自训权重按配置加载，显式指定的 alpha 必须与配置一致。[GMSA 训练与评估](../../../../reproductions/gmsa/README.md)

GMSA 对拼接历史统一分词，每 `--merge-size` 个 token 取一次均值，末组按实际长度取均值。默认每组 16 个 token，`--enc-window 0` 整篇编码，运行目录使用 `cr16`。正窗长须为组宽的整数倍，逐窗编码、组内池化后，拼接所有软槽并统一融合。例如 `--merge-size 8 --enc-window 512` 对应 `cr8_w512`，exp7 和 exp7p 记录 `gmsa_window` 相位，每 64 个槽为一个周期。整篇编码不统计周期相位。

`--method cocom` 从 `--checkpoint` 目录的 `config.json` 读取压缩倍率 `compr_rate` 和窗间分隔开关 `sep`。`--enc-window` 默认 128，须为压缩倍率的正整数倍。默认窗长的诊断目录使用 `cr<compr_rate>`，其他窗长使用 `cr<compr_rate>_w<enc_window>`。[COCOM 训练与评估](../../../../reproductions/cocom/README.md)

COCOM 对拼接历史统一分词，各窗独立压缩。每个 `<MEM>` 都可见整窗正文，因此共享窗口中的全部记忆槽都归入相交会话，末窗按实际长度向上取整。`sep=true` 时相邻窗口之间插入一个 `<SEP>`，末窗之后不插入。exp7 和 exp7p 的 `cocom_window` 相位从历史首槽起算，周期为窗长除以压缩倍率，启用分隔时再加 1。例如 128 个 token 的窗口按 4× 压缩，其周期分别为 32 和 33。生成、文本对照与词表基线使用基座词表。

`--method pisco` 使用 `--model-path` 指定的基座解码器，从 `--checkpoint` 加载压缩器、连接层和解码器适配器，并读取 `config.json` 中的正整数 `compr_rate`。`--enc-window` 默认 128，须大于或等于 `compr_rate`，允许不能整除的窗长。诊断目录沿用 `cr<compr_rate>`，非默认窗长追加 `_w<enc_window>`。[PISCO 训练与评估](../../../../reproductions/pisco/README.md)

PISCO 用压缩器对双换行拼接的历史分词，问题只传给解码器。每窗按实际长度 `L` 产生 `L // compr_rate + 1` 个槽，跨会话窗口的全部槽归各相交会话。exp7 和 exp7p 的 `pisco_window` 相位以历史首槽为起点，周期为 `enc_window // compr_rate + 1`。例如 128 个 token 按 16× 压缩时，每个完整窗口有 9 个槽。生成、文本对照和词表基线以解码器扩展前的词表为准。

LatentPress、GMSA、COCOM 和 PISCO 的 `full` 条件将完整软槽序列放在系统前缀和问题后缀之间。存在干扰时，exp1 Step 2、exp2、exp3、exp7、exp1p 和 exp7p 默认另测 `text`，仅将干扰槽等长替换为普通文本嵌入。核心与干扰会话的共用边界槽归核心。

LongMemEval 默认读取当前 checkpoint 的可答题池。ICAE 取权重文件名去掉扩展名，SDCC、LCLM、LatentPress、COCOM 和 PISCO 取 checkpoint 目录名。GMSA 取目录名，直接传 `.bin` 文件时取去掉扩展名的文件名。用 `--pool-checkpoint <名称>` 可让不同模型共用指定题池，运行目录仍按实际 checkpoint 与压缩设置命名。

## 构造 LongMemEval 对齐文件与题池

构造和实验入口共用两个路径参数，默认目录为 `artifacts/v3-3/exploration/`。

| 参数 | 默认目录下的文件 | 内容 |
|---|---|---|
| `--alignment` | `longmemeval_alignment.json` | `questions` 保存全部 Oracle 题目与 S 的会话配对、日期和干扰排列。`date_audit` 汇总全量日期审计。`guard_pool_size` 记录所有 `_abs` 候选数，`guards` 保存共用的 20 道护栏题号 |
| `--pools-dir` | `pools/<checkpoint>.json` | 每个 checkpoint 独立保存从 Oracle 判对的可答题中分层抽取的 80 道题号（`answerable`）、数量（`answerable_count`）、分层统计（`strata`）和判分来源（`oracle_details`） |

从仓库根目录运行。省略 `--oracle-details` 时只构造或复用对齐文件。有判分结果后可直接运行第二条命令，对齐文件缺失时会一并生成。

```bash
pkg=latent_working_memory.v3_3.exploration
root=artifacts/v3-3/exploration
lme=(--alignment "$root/longmemeval_alignment.json" --pools-dir "$root/pools")

uv run --frozen python -m "$pkg.build_subset" "${lme[@]}" \
  --benchmark-data data/benchmarks/longmemeval --seed 42

uv run --frozen python -m "$pkg.build_subset" "${lme[@]}" \
  --oracle-details artifacts/reproductions/icae/eval/mistral_7b_ft_icae/mem128_cr4_longmemeval_oracle/details.jsonl
```

`--oracle-details` 可重复传入，每个 checkpoint 仅指定一次。标准路径 `eval/<checkpoint>/<output_id>/details.jsonl` 自动提取 checkpoint 名，其他布局用 `<checkpoint>=<path>` 显式命名。新增 checkpoint 时只传对应的判分文件。

两类文件都记录 `seed`（默认 42）和 `data_fingerprints`（Oracle、S 原始文件各自的 SHA-256）。复用对齐文件时，构造器核对种子和本地数据指纹。实验入口要求题池与对齐文件的种子、指纹一致，跨机器使用时无需访问 `oracle_details` 的原始路径。

已存在的目标题池默认拒绝覆盖。`--overwrite` 会重建对齐文件和本次指定的题池，其他题池保持原样。更换种子或数据后，需为所有要使用的 checkpoint 重新构造题池。
