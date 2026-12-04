# 20261204_通用数据清洗

创建时间：20261204 10:11:14 Asia/Shanghai

最后修订时间：20261204 10:15:04 Asia/Shanghai

## 数据契约

`data/raw/` 存放原始下载。清洗按原顺序保留全部有效样本，写入 `data/processed/` 下的 UTF-8 JSONL，并标记 `split="train"`。有效样本须有非空答案和上下文，`supporting_facts` 须存在且值为非 `null`，其中每个支撑标题规范化后都能在上下文中找到。抽样由各实验的准备流程负责。

| 模块 | 职责 |
| --- | --- |
| `common.py` | 标题规范化、多跳 QA 校验及 JSONL 原子写入 |
| `two_wiki.py` | 从 `data/raw/2wikimultihopqa/train.parquet` 解码并清洗至 `data/processed/2wikimultihopqa/train.jsonl` |
| `hotpotqa.py` | 从 `data/raw/hotpotqa/hotpot_train_v1.json` 清洗至 `data/processed/hotpotqa/train.jsonl`，支持 JSON 数组和 JSONL 输入 |

## 命令行

在项目根目录运行。

```bash
uv run --frozen python -m latent_working_memory.data_preparation.cleaning
uv run --frozen python -m latent_working_memory.data_preparation.cleaning --dataset 2wiki
```

`--dataset` 可选 `all`（默认）、`2wiki` 或 `hotpotqa`。统一入口接受 `--two-wiki-input`、`--two-wiki-output`、`--hotpot-input` 和 `--hotpot-output`。单独运行 `cleaning.two_wiki` 或 `cleaning.hotpotqa` 时用 `--input` 和 `--output` 覆盖路径。
