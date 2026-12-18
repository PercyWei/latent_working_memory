# 20261216_exp1p_外显行为评测

创建时间：20261216 16:28:29 Asia/Shanghai

最后修订时间：20261216 21:22:29 Asia/Shanghai

在 LongMemEval 的同一批题上比较干扰会话数 D、证据位置和输入变体对回答的影响。只记录生成、首步 EOS 余量和输入统计，不采集逐层隐态或注意力。

## 运行

从仓库根目录执行。先按[共用说明](../README.md)准备 Oracle、S、会话对齐文件与可答题池。各方法复用原有评估环境和模型加载入口。GPU 推理采用 BF16 和 FlashAttention 2，关闭全局 autocast。双卡按题轮转，每个进程只加载一次模型。单卡可指定 `CUDA_VISIBLE_DEVICES=0`，直接运行，勿用 `torchrun`。

```bash
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0,1 TOKENIZERS_PARALLELISM=false
pkg=latent_working_memory.v3_3.exploration
out=artifacts/v3-3/exploration/exp1p_behavior_eval

~/envs/lclm/bin/python -u -m "$pkg.exp1p_behavior_eval.run" \
  --method lclm --checkpoint ~/models/reproductions/lclm/0.6b-4b-LCLM-8x \
  --benchmark longmemeval --source s --levels 0 2 4 8 16 32 all --output-root "$out"
```

- `full_context` 只传 `--model-path` 和所需的 `--pool-checkpoint`。ICAE、SDCC、LatentPress 传 `--model-path` 与 `--checkpoint`。LCLM 自带解码器，支持 `--lclm-mode full_context`。LatentPress 的 `--enc-window` 默认 512，0 表示整篇编码。
- 默认读 `data/benchmarks/longmemeval`，可用 `--benchmark-data` 指定。默认 `--source s --levels 0 all --position chronological`。选择 `oracle` 时用 Oracle 的核心会话与提问日期，两种来源的干扰均取自 S。位置设为 `front`、`middle`、`back` 时只保留单核心单会话可答题。
- `--max-questions` 与 `--max-guards` 分别截取符合条件的前 N 道可答题和不可答题，后者可为 0。默认全部入选。生成预算 `--max-new-tokens` 默认 128，前缀预填块长 `--chunk-size` 默认 8192。

## 条件与产物

`full` 保留原输入。非零 D 的压缩模式同时测 `text`，按每场干扰自己的正文等长替换其 soft token，共用边界优先归证据，位置和总长度与 `full` 相同。可用 `--no-text` 关闭。SDCC 指定固定保留比例（如 `--ratio 0.125`）时可加 `--with-slice`，在非零 D 下单独读出证据切片，与同来源 D=0 的证据比较余弦和范数比。仅为比较而计算的 D=0 不额外写出。

运行目录为 `<output-root>/<benchmark>/<method>/<checkpoint>/<compression>_<source>/`，与 exp7 对齐。指定非自然位置时末级为 `<compression>_<position>_<source>`。已有运行目录拒绝覆盖。根层保存 `plan.json` 和完成标记 `done.json`。每个 `<source>_d<D>_<variant>/` 含 `condition.json`、原题序的 `records.jsonl` 与可独立送评的 `predictions.jsonl`。

## 评分、汇总与看板

裁判可选。下面第一条 Python 命令对单个条件调用外部裁判并写出 `details.jsonl`，续评时追加 `--resume`。汇总和看板只读本地评测结果。

```bash
cond="$out/longmemeval/lclm/0.6b-4b-LCLM-8x/cr8_s/s_dall_full"
.venv/bin/python -m "$pkg.score_subset" --predictions "$cond/predictions.jsonl"
.venv/bin/python -m "$pkg.exp1p_behavior_eval.summarize" --input-root "$out"
src/latent_working_memory/v3_3/exploration/exp1p_behavior_eval/scripts/dashboard.sh --input-root "$out"
```

汇总写入 `report/summary.json` 和 `report/report.md`。看板直接读取运行目录，两个视图共用侧栏中的题群、运行、干扰与变体选择。

- **总览与指标对比**依次展示任务表现与拒答、异常与退化行为、长度统计（存在实际超窗样本时在顶部告警，全为零时隐藏超窗信息）。横轴为干扰会话数 D，`all` 表示全部可用干扰。拒答率固定使用堆叠柱状图，其余指标默认显示分组柱状图，选中至少三个 D 档位时可切换折线图。每个运行仅在选中多个变体时显示图例后缀。图表下方依次列出条件汇总、同题配对差值和有数据时的证据切片保真度。
  - 裁判准确率与 Token F1 跟随侧栏题群。拒答率按可答题（误拒，越低越好）和不可答题（应拒，越高越好）分图展示，缺少某题群时省略对应图。单序列用深蓝和暖橙分别表示模板拒答和非模板拒答。多序列沿用各序列的颜色，下段实心表示模板拒答，上段用浅色填充和原色描边表示非模板拒答。
  - 三个板块按已选条件数、D 档位数和序列数（运行与变体的组合）调整每行图数。三项分别不超过 8、4、4 时每行最多 4 图，否则分别不超过 20、8、10 时每行最多 2 图，其余情况每行 1 图。末行按实际图数等分宽度。
- **逐题回答对照**支持搜索题号或问题文本，有题型信息时可按中文题型筛选。按首步 EOS、复读、模板拒答或裁判正误筛选时，只需一条回答命中即可查看该题的全部已选回答。至少两个运行对同一题有判定时，可筛选“存在分歧”，查看判定同时包含正确和错误的题目。回答卡片标注已有的正误与语义拒答判定，以及首步 EOS、复读、模板拒答和实际超窗等状态。

### 指标与配对口径

- 按全部题、可答题和不可答题分别取题均值。复读率为耗尽生成预算且 token 三元组独特率低于 0.2 的题占比，异常率为首步 EOS 或复读的题占比。`delta_eos` 为首步 EOS logit 减最高非 EOS logit。模板拒答匹配归一化后的 “no information available”。
- 生成长度含 EOS。实际超窗比较输入长度加生成长度减一与读端窗口（仅汇总与按需告警，不再单列预算超窗）。有效压缩比为编码长度除以读端历史长度。`text` 只计证据 soft token，纯文本模式 soft token 数为 0。
- 裁判准确率和语义拒答率按各自有效判定统计，缺失记为 `null`。拒答柱的两段均以有拒答判定的题数为分母，将判为拒答的回答按是否命中模板拆分，柱高为语义拒答率。表中的模板拒答率按该题群全部题目计算。某条件在该题群中没有拒答判定时，图中仅展示这一项。
- 同题差值先按题号配对，再对双方有值的题取均值。比较项为 `full` 的 D=all 减 D=0，以及各非零 D 的 `full − text`、`slice − full`。

## 接入新 benchmark

在 [benchmarks.py](benchmarks.py) 实现 `BehaviorBenchmark` 并将实例加入 `BENCHMARKS`。适配器定义默认参数、题目计划、条件与运行目录，按分片构建从 `BehaviorItem` 到 `PreparedItem` 的加载器，并负责读取裁判判定及可选的逐题附加分。题目索引须能写入 JSON，参考答案与送入模型的文本分开传递。
