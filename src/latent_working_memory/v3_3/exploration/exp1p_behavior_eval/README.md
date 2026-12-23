# 20261216_exp1p_外显行为评测

创建时间：20261216 16:28:29 Asia/Shanghai

最后修订时间：20261223 11:32:49 Asia/Shanghai

在 LongMemEval 的同一批题上比较干扰会话数 D、证据位置和输入变体对回答的影响。只记录生成、首步 EOS 余量和输入统计，不采集逐层隐态或注意力。

## 运行

从仓库根目录执行。先按[共用说明](../README.md)准备 Oracle、S、会话对齐文件与题池。各方法复用原有评估环境和模型加载入口。GPU 推理采用 BF16 和 FlashAttention 2，关闭全局 autocast。双卡按题轮转，每个进程只加载一次模型。单卡可指定 `CUDA_VISIBLE_DEVICES=0`，直接运行，勿用 `torchrun`。

```bash
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0,1 TOKENIZERS_PARALLELISM=false
pkg=latent_working_memory.v3_3.exploration
out=artifacts/v3-3/exploration/exp1p_behavior_eval

~/envs/lclm/bin/python -u -m "$pkg.exp1p_behavior_eval.run" \
  --method lclm --checkpoint ~/models/reproductions/lclm/0.6b-4b-LCLM-8x \
  --benchmark longmemeval --source s --levels 0 2 4 8 16 32 all --output-root "$out"
```

- 默认使用当前 checkpoint 的独立题池（`independent`）。跨模型对照可用 `--pool common-a120-g30` 选择与模型判分无关的共同题池（`common`）。SDCC 的 `--ratios` 各倍率共用同一题池。
- `--method full_context` 必须传 `--model-path` 和 `--pool`，不传 `--checkpoint`。ICAE、SDCC、LatentPress 传 `--model-path` 与 `--checkpoint`。LCLM 自带解码器，支持 `--lclm-mode full_context`。LatentPress 的 `--enc-window` 默认 512，0 表示整篇编码。
- 默认读 `data/benchmarks/longmemeval`，可用 `--benchmark-data` 指定。默认 `--source s --levels 0 all --position chronological`。选择 `oracle` 时用 Oracle 的核心会话与提问日期，两种来源的干扰均取自 S。位置设为 `front`、`middle`、`back` 时只保留单核心单会话可答题。
- `--max-questions` 与 `--max-guards` 分别截取符合条件的前 N 道可答题和不可答题，后者可为 0。默认全部入选。生成预算 `--max-new-tokens` 默认 128，预填块预算 `--chunk-size` 默认 8192 个 token。
- `--max-batch-size` 默认 16，设为 1 时逐条解码。`--max-batch-tokens` 限制批大小乘以批内最长输入的 token 数，单条超限时单独运行。默认按每张卡的总显存选择，至少 70 GiB 用 131072，35 至不足 70 GiB 用 49152，不足 35 GiB 用 16384，CPU 用 4096。各档按历史长度组批，ICAE 按最大档分组并在组内复用会话编码。

## 条件与产物

各档均运行 `full`，保留原输入。以下两个档位列表都只能选取 `--levels` 中的非零档，列表内不能重复。

- 压缩模式默认在所有非零档运行 `text`，按每场干扰自己的正文等长替换其 soft token，共用边界优先归证据，位置和总长度与 `full` 相同。`--text-levels` 限定运行档位，与关闭对照的 `--no-text` 互斥。纯文本模式只运行 `full`。
- 固定保留比例的 SDCC 可用 `--slice-levels` 指定运行 `slice` 的档位，或用 `--with-slice` 选择所有非零档，两者互斥。`slice` 单独读出证据切片，与同来源 D=0 的证据比较余弦和范数比。仅为比较而计算的 D=0 不额外写出。

SDCC 用 `--ratio 0.125` 指定单个保留比例，或用 `--ratios 0.25 0.125` 在每题每档共享一次双向编码，按比例分别写出标准运行目录。两者互斥，比例须在 `(0, 1]` 内且互不重复。两者都省略时动态预测。例如 `--ratios 0.25 0.125 --levels 0 2 all --text-levels all --slice-levels all` 在两个倍率下都只为 D=all 增加两种对照。

运行目录为 `<output-root>/longmemeval/<分组>/<method>/<checkpoint>/<compression>_<source>/`。指定非自然位置时运行名为 `<compression>_<position>_<source>`。独立题池归入 `independent`，借用其他 checkpoint 的独立题池时运行名追加 `__pool-<pool_name>`。共同题池以题池名分组。任一目标目录已存在时，整次运行在创建目录前退出。根层保存 `plan.json` 和完成标记 `done.json`。计划与各条件均记录 `pool` 和 `pool_kind`。每个 `<source>_d<D>_<variant>/` 含 `condition.json`、原题序的 `records.jsonl` 与可独立送评的 `predictions.jsonl`。

## 评分、汇总与看板

裁判可选。下面第一条 Python 命令对单个条件调用外部裁判并写出 `details.jsonl`，续评时追加 `--resume`。汇总和看板只读本地评测结果。

```bash
cond="$out/longmemeval/independent/lclm/0.6b-4b-LCLM-8x/cr8_s/s_dall_full"
.venv/bin/python -m "$pkg.score_subset" --predictions "$cond/predictions.jsonl"
.venv/bin/python -m "$pkg.exp1p_behavior_eval.summarize" --input-root "$out"
src/latent_working_memory/v3_3/exploration/exp1p_behavior_eval/scripts/dashboard.sh --input-root "$out"
```

汇总写入 `report/summary.json` 和 `report/report.md`。看板直接读取运行目录，将产物中的 `full` 标为 `di=orig`（原输入）、`text` 标为 `di=text`（干扰换文本），`slice`（证据切片）保持原名。

侧栏依次提供可折叠的符号说明、题池选择、带节内大纲的视图切换、题群选择（默认「可答题」）、按方法分组的运行选择器和「干扰与变体」筛选。两个视图共用筛选条件，有多个运行时可点击「反选」。只有一个题池分组时，侧栏摘要显示分组名。多个分组时，默认选中按名称排序的第一个共同题池，可切换到独立题池或「全部题池」。重名运行的标签会附加题池名。

图例与配色沿用 `exp7p` 的规则。多变体图使用「序列」字段，图例左侧以加粗的方法名和压缩倍数（如 **LCLM 8×**）作为分组标题，右侧列出 `di=orig`、`di=text` 或 `slice`。单变体图使用「设置」字段，图例按方法分组。同一方法的颜色随压缩倍数增大由深到浅，同一运行的同一变体在各个 D 档位保持同色。

- **总览与指标对比**依次展示任务表现与拒答、异常与退化行为、长度统计（存在实际超窗样本时在顶部告警，全为零时隐藏超窗信息）。横轴为干扰会话数 D，`all` 表示全部可用干扰。拒答率固定使用堆叠柱状图，其余指标默认显示分组柱状图，选中至少三个 D 档位时可切换折线图。图表下方依次列出条件汇总、同题配对差值和有数据时的证据切片保真度。
  - 裁判准确率与 Token F1 跟随侧栏题群。拒答率按可答题（误拒，越低越好）和不可答题（应拒，越高越好）分图展示，缺少某题群时省略对应图。单序列用深蓝和暖橙分别表示模板拒答和非模板拒答。多序列沿用各序列的颜色，下段实心表示模板拒答，上段用浅色填充和原色描边表示非模板拒答。
  - 三个板块按已选条件数、D 档位数和序列数（运行与变体的组合）调整每行图数。三项分别不超过 8、4、4 时每行最多 4 图，否则分别不超过 20、8、10 时每行最多 2 图，其余情况每行 1 图。末行按实际图数等分宽度。
- **逐题回答对照**支持搜索题号或问题文本，有题型信息时可按中文题型筛选。按首步 EOS、复读、模板拒答或裁判正误筛选时，只需一条回答命中即可查看该题的全部已选回答。至少两个运行对同一题有判定时，可筛选“存在分歧”，查看判定同时包含正确和错误的题目。回答卡片标注已有的正误与语义拒答判定，以及首步 EOS、复读、模板拒答和实际超窗等状态。

### 指标与配对口径

- 按全部题、可答题和不可答题分别取题均值。复读率为耗尽生成预算且 token 三元组独特率低于 0.2 的题占比，异常率为首步 EOS 或复读的题占比。`delta_eos` 为首步 EOS logit 减最高非 EOS logit。模板拒答匹配归一化后的 “no information available”。
- 生成长度含 EOS。实际超窗比较输入长度加生成长度减一与读端窗口（仅汇总与按需告警，不再单列预算超窗）。有效压缩比为编码长度除以读端历史长度。`text` 只计证据 soft token，纯文本模式 soft token 数为 0。
- 裁判准确率和语义拒答率按各自有效判定统计，缺失记为 `null`。拒答柱的两段均以有拒答判定的题数为分母，将判为拒答的回答按是否命中模板拆分，柱高为语义拒答率。表中的模板拒答率按该题群全部题目计算。某条件在该题群中没有拒答判定时，图中仅展示这一项。
- 同题差值先按题号配对，再对双方有值的题取均值。比较项为 `full` 的 D=all 减 D=0，以及各非零 D 的 `full − text`、`slice − full`。

## 接入新 benchmark

在 [benchmarks.py](benchmarks.py) 实现 `BehaviorBenchmark` 并将实例加入 `BENCHMARKS`。适配器的 `plan_items` 返回题目列表和各倍率共用的设置，随后由 `conditions` 和 `run_directory` 确定条件与运行目录。适配器按分片构建从 `BehaviorItem` 到 `PreparedItem` 的加载器，并负责读取裁判判定及可选的逐题附加分。题目索引须能写入 JSON，参考答案与送入模型的文本分开传递。
