# 20261222_段落集多跳问答扩长

创建时间：20261222 20:58:26 Asia/Shanghai

最后修订时间：20261222 20:58:26 Asia/Shanghai

`benchmarks.qa_extension` 处理每题自带一组可独立重排的候选段落、以段号或标题标注证据的问答。所有分词操作都使用调用方传入的 `tokenizer`，不加载模型。固定评测正文的命令见 [MuSiQue 扩长版](../musique/README.md#生成扩长版)。

## 输入

每题含 `id` 或 `_id`、`question`、`answer` 和可选的 `answer_aliases`。支持 JSONL 和以 `.json` 保存的数组。

| `source` | 原生段落与证据 |
|---|---|
| `musique` | 从 `paragraphs` 读取 `title`、`paragraph_text` 和 `is_supporting`，用 `idx` 将分解问题的 `paragraph_support_idx` 映射到段号 |
| `hotpotqa` | 拼接 `context` 各标题下的句子，按 `supporting_facts` 的标题确定支撑段 |
| `2wiki` | 沿用上述标题匹配，另从 `evidences` 提取主语和宾语参与检索 |
| `unlabeled` | `paragraphs` 每段含 `title`、`text`，支撑段和跳序为空，标题参与检索 |

FineWeb 不能作为 QA 上下文或干扰语料。QASPER 依赖论文章节结构，LoCoMo 和 LongMemEval 依赖会话顺序。LongBench-QA 和 LongBench Pro 使用发布的完整正文，RULER 和 BABILong 有独立的任务与长度设置。这些评测沿用各自的输入协议。

## 公共接口

- [检索](bm25.py)中的 `normalized` 按 NFKC、大小写折叠和 Unicode 词项归一化。`BM25Text.rank` 返回文本下标。`BM25` 按标题去重，`negative_filter` 排除指定标题及正文命中非二元答案或别名的段落。
- [构造](pool.py)中的 `extract_native_qa` 返回段落、支撑段号、跳序和检索实体。`load_wiki_distractors` 按归一化标题的 BLAKE2b 哈希预留约 10% 的文章供评估，默认按标题分配 512 或 2,048 token 的拼接上限。首段超过 512 时可单独保留到 2,048。`load_qa_distractors` 从同划分原题中选取其他标题。`expand_qa_sample` 按约 1∶1 追加高相关和随机干扰段。
- `build_extended_qa_pool(qa_path, wikipedia_path, output_dir, tokenizer, source, ...)` 先建干扰池，再按输入顺序调用可选的 `row_filter(rows, source_seed)`。训练用 `split="train", reserved_wiki=False`，评估用 `split="dev", reserved_wiki=True`。`excluded_pools` 指定用于核对题号和排除干扰段标题的文件列表。输出为 `all.jsonl`（训练）或 `dev.jsonl`（开发集）及 `preparation.json`。
- [排段](ordering.py)中的 `qa_paragraph_order` 先用 `select_qa_paragraphs` 保留完整支撑段、按预算填充干扰段，再用 `order_qa_paragraphs` 分散证据。支撑段超出预算时抛出 `ContextBudgetError`。`render_ordered_paragraphs` 返回正文、原段号到字符区间的映射和按正文顺序排列的支撑区间。
- `materialize_extended_rows(read_qa_rows(path), tokenizer)` 逐题生成固定正文。每段为 `[标题]\n正文\n\n`，`supporting_spans` 中的 `[start, end]` 可直接用于 `context[start:end]`，包含标题并排除段尾换行。
