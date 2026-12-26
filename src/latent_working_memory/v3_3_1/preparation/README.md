# 20261202_各阶段数据构造逻辑

创建时间：20261202 20:24:00 Asia/Shanghai

最后修订时间：20261227 01:18:11 Asia/Shanghai

本文档介绍路线二（`v3.3.1`）的基础数据原则、各训练阶段的数据构造逻辑，以及各阶段训练数据集的数据结构与特征，不涉及底层代码实现。设计动机与训练公式衔接见[训练方案 §4](../../../../notes/v3-3/memory_coupled_latent_loop/20261201_03_training_plan.md#4-训练数据体系与数据构造流程)，原始语料下载指令、目录布局及具体执行命令见[运行指南](../scripts/README.md)，整体模块分工见[包说明](../README.md)。

---

## 1. 全局数据约束与防捷径原则

* **训练与评测严格隔离**：训练集与在线验证集从训练素材中划分。`Wikipedia` 按文章标题固定划出 **10%** 文章供 `musique-dev-ext/dev.jsonl` 与 `lm/test.jsonl` 使用，其余 **90%** 留作训练与在线验证。构造 MuSiQue-dev-ext 时，重复传入 `--train-pool` 指定 `multihop-gold-qa/train.jsonl` 和 `multihop-gold-qa/dev.jsonl`，从新增干扰段排除两份文件中的段落标题，并校验题目 ID 是否重叠。
* **同源干扰防文体捷径**：`FineWeb` 语料仅用于通用无标注长文数据，严禁混入维基百科多跳问答的上下文或负例语料，防止路由器仅凭网页与百科的文体差异走捷径。
* 基础数据**按段落存储**，仅保留自然段落与段落级标注。训练和验证按需选择段落顺序并分块，各长度档共享同一份正文。

---

## 2. 基础语料与监督信号构造

- **通用无标注长文数据（`lm/{train,dev,test}.jsonl`）**
  - Stage 0 训练与在线验证语料直接从原始 Parquet 分片构造，默认从 FineWeb 与未预留的 Wikipedia 文档分别抽取 17,500 条（70%）和 7,500 条（30%）。每个来源按词元长度 `2048–4095`、`4096–6143`、`6144–8192` 分配 25%、35%、40% 的配额。先按文档字符数分层做水库抽样，再对候选前缀按自然段批量分词，按实际词元长度填满配额。每篇文档保留一条前缀，词元数含标题与段落分隔符，超长首段可切分。
  - `split-lm` 将 `lm/all.jsonl` 划分为 `lm/train.jsonl` 和 `lm/dev.jsonl`，切分成功后删除临时输入，保留 `lm/preparation-train.json`。
  - 独立测试集默认从相同分片各抽取 500 篇 FineWeb 和 Wikipedia 文档，采用相同长度配额。Wikipedia 候选来自按标题预留的 10% 文章。测试集根据 `lm/{train,dev}.jsonl` 排除训练与在线验证使用的 FineWeb 文档 ID 和 Wikipedia 归一化标题。
  - `--exclude-qa-titles` 可排除指定 QA 评估文件中出现的 Wikipedia 标题。支持顶层 `title`、`paragraphs` 中的段落标题（如 MuSiQue）和 `context` 中的文档标题（如 HotpotQA 或 2Wiki）。Parquet 模式将来源、长度桶配额的实际计数及排除统计写入 `lm/preparation-{train,test}.json`。已有 JSONL 文档也可直接构造训练语料，单篇可生成多个片段。
* **多跳问答过滤与扩长（`multihop-gold-qa/{train,dev}.jsonl`）**
  * **候选池**由 [benchmarks.qa_extension](../../../../benchmarks/qa_extension/README.md) 从 Wikipedia 和同划分全部原题的去重段落构建。按标题哈希为 Wikipedia 分配 512 或 2,048 token 的拼接上限。先建立候选池，再对各来源的训练题做筛选或抽样。
  * **训练题筛选**由 `qa_pool.py` 控制。可选用冻结基座 `Qwen3-4B-Instruct-2507` 无上下文贪心作答，剔除规范化后命中答案的题，保留二元 `yes`/`no` 题。正式评估集 MuSiQue-dev-ext 保留全部问题。
  * **同源扩长**保留 MuSiQue、HotpotQA、2WikiMultihopQA 或无标注问答的原题段落。以问题和支撑、桥接实体检索，按约 1∶1 混合 BM25 高相关和随机干扰段，扩长至 16K–32K tokens。新增段落排除原题已有标题及正文含非二元最终答案或别名的候选。高相关候选耗尽时继续随机抽取。
  * **训练与推理共用切块规则**。Stage A 按课程选段，Stage B/C 按长度档选段。各阶段拼接纯文本后按 `[448, 512]` 边界回退切块，再按不含末尾 `\n\n` 的字符区间交叠反推块级证据。
  * Gold QA 扩长后由 `split-qa` 划分训练集和在线验证集。切分成功后删除临时输入 `multihop-gold-qa/all.jsonl`，保留 `multihop-gold-qa/preparation.json`。MuSiQue-dev-ext 直接写入 `musique-dev-ext/dev.jsonl`，构造记录保存在 `musique-dev-ext/preparation.json`。公共评估用 `uv run --frozen -m benchmarks.musique.extend` 从该池生成固定正文及按正文顺序排列的支撑段字符区间。推理输入不含证据标注，分析时可[单独读取证据](../../../../benchmarks/musique/README.md#公共接口)。
* **单跳问答（`singlehop-gold-qa/{train,dev}.jsonl`）**仅供连续收益版 B/C 使用。
  * SQuAD 1.1 采用 train 中答案字符区间与正文一致的题。Natural Questions 采用官方 simplified train，按原始 token 下标取出一个段落型长答案和其内部的唯一短答案，排除无答案、是非题、列表、表格及多段答案。单跳指只有一个标注支撑段，切块后可能对应多个真值块。
  * 按归一化问题去重，排除已有多跳问题、MuSiQue 正式评估题及其拆解子问题（含代入前跳答案的形式）。排除 MuSiQue 正式评估和多跳内部验证的支撑标题、支撑段正文及预留 Wikipedia 标题。沿用冻结基座的裸答过滤。每个来源默认最多保留 20,000 道题。
  * 按归一化证据段跨来源分组，整组划入训练或验证。已作多跳训练证据的段落仅可分配给训练。内部验证每个来源至少留 150 题，同段多问可能使数量略多。
  * 干扰段来自训练侧 Wikipedia，排除单跳支撑标题及标题或正文含非二元答案的段落。BM25 高相关干扰段与随机干扰段各约占一半。先补至 2,048–3,072 词元，打乱所有候选并记录支撑段号，用作 `original`。再追加干扰段至 16K–32K。每题只存一行，各长度档共享该行。构造参数、裸答过滤及各划分数量保存在 `preparation.json`。
* **通用指令数据（`instruct/{train,dev}.jsonl`）**分别保存原文 `context` 和提问 `question`。通用指令训练与在线验证用 `\n\n` 拼接两者，直接输入解码器。Stage A 的压缩指令问答（`instruct_ctx`）对 `context` 单独切块并压缩。

---

## 3. 各训练阶段的数据构造逻辑

### Stage 0：写入端通用热启

* **数据范围与长度变化**：仅消费通用无标注长文数据；前段投影预热限制在 `4K` 窗口内，解冻写入端微调后放开至 `8K`。
* **双任务动态配比**：同一段长文在运行时动态拆分为两类自监督任务，并控制全局累计可监督词元占比为 **交错续写（80%–85%）: 保真重构（15%–20%）**（重构占比严格不超过 20%）：
  * **交错续写（NTP）**将 `M` 个基础块划分为 `P` 对变长“连续压缩段 → 连续原文段”（`M ≤ 3` 固定取 `P = 1`，`M ≥ 4` 随机取 `P ∈ [1, min(4, M // 2)]`，每段至少 1 块，压缩段总数占约 50%–70%）。`spans` 记录每对的压缩和原文块数，保留原始块序，只在原文段上预测下一词元，输入不含 ChatML。
  * **保真重构（AE）**随机截取连续 `1–2` 块压入 ChatML 用户消息的记忆槽，从八条逐字复述指令中随机选一条。监督所选块的原文词元，并在 tokenizer 提供 `eos_token_id` 时将其追加到目标末尾。
* **M4 包裹**按配置为 LM 的每个压缩段、AE 的整个记忆槽加 `<|mem_*|>`，并为内部各粗块加 `<|coarse_*|>`。`<|fine_*|>` 与 `ephemeral sink` 从 Stage A 起随 M5 和 Block Attention 使用。

### Stage A：粗细混合视图与长度课程适配

* **任务混配与长度课程**：固定写入端，按 **60% 混合视图问答 + 25% 零展开阅读 + 15% 通用指令数据** 混配样本；上下文预算随训练进度按 **`4K → 16K → 32K`** 三档逐步拉长（真值支撑段已超出当前课程预算的样本会递延到后续长窗口档位）。
* **混合视图问答（60%）**使用 `multihop-gold-qa/train.jsonl` 训练和 `multihop-gold-qa/dev.jsonl` 验证。组装样本时优先保留全部支撑段，再用打乱的干扰段填满当前长度预算。拼成纯文本前先按规则排布段落，保证 **至少 90% 的多跳样本在各支撑段间至少插入 512 词元干扰段**（其余 10% 将一对支撑段相邻放置）。统一按 `[448, 512]` 词元回退切块，再按不含末尾 `\n\n` 的字符区间交叠将段落级真值映射为块级证据。展开全部真值证据块，默认额外随机展开 `0–2` 个干扰块，其余块保持粗表示。可用 [DAT 干扰增强训练](../README.md#dat-干扰增强训练)的 `random` 或 `mixed` 策略调整额外块数和来源。
* **零展开阅读（25%）**由通用长文续写和通用指令数据中的压缩问答组成，各约占总样本的 `12.5%`。两路窗口均限制为 `min(当前档位, 8K)`。长文压缩前缀后续写末块，问答仅用 `context` 的粗表示和 `question` 预测 `answer`，证据置空。
* **通用指令数据（15%）**：直接以无压缩原文监督短文本问答或指令。

### Stage B：隐式循环路由与停机校准

Stage B 和 C 的教师展开与路由监督共用 `evidence`。打包时按 `supporting_indices` 的原始段落编号升序依次取出各段覆盖的块，段内按块号排列，跨段共享块只保留第一次出现的位置。`hop_order` 仅用于构造逐跳评估的 `evidence_hops`。

Stage B 和 C 共用 `multihop-gold-qa` 基础池和以下五档构造规则。每题的原生段落由 `native_paragraph_count` 界定。四个扩长档保留全部原生候选，从本题已有的额外干扰段中选取完整段落，按 Stage A 的证据分散规则排列。段落顺序由实验种子和样本索引确定。

| 长度档 | 主 QA 份额 | 输入构造 |
| --- | ---: | --- |
| `original` | 20% | 全部原生候选，保留原始顺序 |
| `4k` | 15% | 预算 4,096 词元 |
| `8k` | 15% | 预算 8,192 词元 |
| `8k-16k` | 20% | 每题在 8,193–16,384 中均匀抽目标，加入整段直至达到目标或没有可容纳的段落，实际长度须超过 8,192 |
| `16k-32k` | 30% | 使用基础池中已扩长至 16,384–32,768 的全部段落 |

4K 和 8K 档允许比预算少至多 512 词元。若原文超窗、无法加入额外段落或达不到最低长度，仅跳过该题的对应档。长度预算不含问答模板。

#### 在线展开收益（Stage B 与 Stage C）

两版都直接读取基础 QA、LM 和通用指令文件。主 QA 占 75%。各进程推进相同的全局游标，负责实际样本的进程才构造段落顺序。遇到当前长度档不可用的题目时在同组确定性补抽。全程保留原始真值证据，M8 监督剩余证据，M9 按当前轨迹的净收益监督。

| `halt_supervision` | 主 QA 内部配额 | 抽样与在线验证 |
| --- | --- | --- |
| `online_gain` | 全部多跳 | 五档各自洗牌，按累计长度配额抽样。验证按来源和可用长度分层 |
| `continuous_gain` | MuSiQue、HotpotQA、2Wiki 均分 70%，SQuAD 与 NQ 各 15% | 先按 `qa_source_ratios` 补足累计来源配额，再在该来源内按 `qa_length_ratios` 补足长度配额。25 组独立洗牌。默认验证 140 个多跳、60 个单跳视图，两池内部按来源与可用长度分层 |

零展开正则只使用最多 8K 的 LM 续写（10%）。主 QA 在 R0 和最终状态监督答案。PwC 仅用于原文通用指令（15%）和原文指令验证。输入和损失细节见[在线展开收益](../README.md#stage-b--c-在线展开收益)。

Stage B 默认在前 40% 的训练步中使用教师轨迹，随后将每轮自主选块的概率线性提升至 0.8。教师每轮选一个合法的剩余证据块，`router_teacher_order=evidence` 按证据顺序选择，`oracle_greedy` 选择当前路由分数最高的证据块。

### Stage C：压缩端与读取端端到端协同

Stage C 沿用 Stage B 的三类任务。每题以 `self_expand_prob`（默认 0.5）的概率使用自主硬展开，其余使用教师轨迹。训练中沿同一条轨迹计算 R0 与终轮答案损失、路由损失和收益加权停机损失。轨迹在收齐证据、达到轮次上限或没有合法选择时结束。连续收益版的 `c1_frozen_comp` 对照沿用 `dense_hard` 的采样与展开规则。

---

## 4. 各阶段训练数据集的静态特征与训练期使用方式

下文数据路径相对于 `data/v3-3-1/`。

### 4.1 数据集静态特征

| 数据集 | 涉及训练阶段 | 来源构成 | 长度与规模分布 | 单条数据结构与字段 |
| :--- | :--- | :--- | :--- | :--- |
| `lm/{train,dev}.jsonl` | `Stage 0`、`Stage A`、`Stage B`、`Stage C` | 由无标注长文档截取而成，包含两类来源：1）`FineWeb` 占 `70%`（开放域网页，无标题）；2）`Wikipedia` 训练划分占 `30%`（百科词条，带标题） | 1）默认总计 `25,000` 条（按源文档留 `5%` 为 `dev`）；2）两个来源各自数据的长度分布为 `2K–4K` `25%`、`4K–6K` `35%`、`6K–8K` `40%` | `id`、`source`、`split`、`title`（FineWeb 为空）、`paragraphs: list[str]`、`token_count` |
| `multihop-gold-qa/{train,dev}.jsonl` | Stage A–C | 对 `MuSiQue-Ans`、`HotpotQA`、`2WikiMultihopQA` 的原生段落添加同源干扰段（`50%` BM25 高相关干扰段 + `50%` 随机干扰段） | 运行指南示例限制每个来源最多 `20,000` 题，合计留 `300` 题为 `dev`。原生段落约 `2K–3K` 词元，扩展后总长为 `16K–32K` 词元，每条额外干扰段最多 `2048` 词元 | `id`、`source`、`split`、`question`、`answer`、`answer_aliases`、`paragraphs: list[{title, text}]`、`native_paragraph_count`、`supporting_indices`、`hop_order`、`token_count` |
| `singlehop-gold-qa/{train,dev}.jsonl` | Stage B、C 连续收益 | SQuAD 1.1 与 Natural Questions | 短档 2K–3K，完整池 16K–32K | 与多跳池字段相同。`source` 取 `squad` 或 `nq`，`supporting_indices` 与 `hop_order` 均指向同一支撑段 |
| `instruct/{train,dev}.jsonl` | `Stage A`、`Stage B`、`Stage C` | 来自 `PwC_train.jsonl`，按 `context`、`question`、`answer` 去重 | 默认留 `200` 条为 `dev`。`context` 和 `question` 以 `\n\n` 拼接后最多 `6,000` 字符 | `id`、`source`（`"pwc"`）、`split`、`context`（原 `input`）、`question`（原 `prompt`）、`answer` |

* 多跳 QA 每段按 `[<title>]\n<text>\n\n` 格式化，`supporting_indices` 与 `hop_order` 均以 `0` 起始指向 `paragraphs`。LM 样本有标题时在首段前加 `[<title>]\n`，段间以 `\n\n` 分隔。
* 多跳 QA **先保存原生段落，再追加干扰段**。`native_paragraph_count` 标出两者的分界。Stage B/C 在训练采样和验证集索引时确定各档段落顺序。
* **来源标注与划分边界**：多跳 QA 中，`MuSiQue-Ans` 原生提供 `supporting_indices`、`hop_order` 与 `answer_aliases`，而 `HotpotQA` 与 `2WikiMultihopQA` 仅原生提供 `supporting_indices`（`hop_order` 为空）。LM 同一源文档的全部记录整体归入 `train` 或 `dev`。

### 4.2 训练期各阶段对数据集的使用方式

训练监督目标包括 **LM（续写）**、**AE（重构）**与 **QA（问答）**。

压缩问答、AE 重构与零展开 LM 续写共用 ChatML 与 `M4` 记忆槽排布。用户消息按 `Context:\n`、经 `M4` 包裹的记忆序列、`\n\n` 与任务指令（QA 为 `Question: {question}`）组装。QA 使用 `QA_SYSTEM_PROMPT` 要求基于上下文仅给出简短答案，AE 与续写使用默认系统提示。Stage 0 独立 QA 评估采用单一 `causal` 读取模式。

| 训练阶段 | 数据集与抽样配比 | 子集筛选与证据设定 | 运行时窗口与打包方式 | 输入形态与监督目标 |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 0** | `lm/train.jsonl` 的交错 **LM** 续写（监督词元 `80%–85%`）与局部 **AE** 重构（监督词元 `15%–20%`） | 全量随机抽样，无证据标注 | 预热阶段 `≤ 4K`，解冻写入端后 `≤ 8K`。有标题时首段前加 `[<title>]\n`，按统一纯文本回退切块（`[448, 512]` 词元，优先句子或换行边界） | **LM** 交错压缩段和原文段，监督原文段。**AE** 用 ChatML 复述连续 `1–2` 块的原文并监督 EOS（若提供） |
| **Stage A** | `multihop-gold-qa/train.jsonl` 提供主 QA（`60%`），`lm/train.jsonl` 提供零展开 LM（约 `12.5%`），`instruct/train.jsonl` 提供零展开问答（约 `12.5%`）与通用指令（`15%`） | 主 QA 保留原证据，零展开问答仅抽取含 `context` 的指令并置空证据 | 主 QA 使用 `4K → 16K → 32K` 课程窗口，零展开两路最多 `min(当前档位, 8K)`，通用指令原长直入 | 主 QA 用粗细混合视图作答，零展开两路分别凭粗表示续写与作答，通用指令用无压缩原文作答 |
| **Stage B / C 在线二值收益** | 多跳 QA 75%、LM 续写 10%、原文指令 15% | 主 QA 按五档长度抽样，保留全部证据 | 主 QA 五档，LM 最多 8K | R0 与终轮答案、路由损失、二值质量净收益停机 |
| **Stage B / C 在线连续收益** | 多跳 QA 52.5%、单跳 QA 22.5%、LM 续写 10%、原文指令 15% | 各来源独立分配五档长度，保留全部证据 | 主 QA 五档，LM 最多 8K | R0 与终轮答案、路由损失、连续质量净收益及收齐停机 |
