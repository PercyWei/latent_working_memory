# 20261216_按主题组织的临时看板

创建时间：20261216 17:29:59 Asia/Shanghai

最后修订时间：20261216 20:29:24 Asia/Shanghai

每个主题使用独立的 `tmp/<主题>/` 目录。`spec.py` 定义设置和统计口径，`prepare.py`
离线准备数据，`dashboard.py` 仅读取预计算结果，`scripts/dashboard.sh` 从仓库根目录启动。
产物写入 `artifacts/v3-3/exploration/tmp/<主题>/`。

## downstream_dynamics · 下游动力学演化

以下命令均在仓库根目录执行。

1. 在保存 exp7 记录的机器上运行提取。每个设置按自身的 `plan.json` 划分题群，
   从 `s_dall_full` 提取逐题指标。有 `s_d0_full` 时一并提取同题的问题区注意力质量。

   ```bash
   .venv/bin/python -m latent_working_memory.v3_3.exploration.tmp.downstream_dynamics.prepare extract
   ```

2. 将 `artifacts/v3-3/exploration/tmp/downstream_dynamics/probe_extract.json` 复制到
   本地仓库同一相对路径。按 `spec.py` 中的路径准备 LCLM、固定比例 SDCC 的复现结果和
   ICAE、动态 SDCC 的 exp1 结果。合并时按 `question_id` 匹配作答，离线计算问题区漂移、
   检索分布和结局统计，写入 `dashboard_data.json`。原生基线及未匹配作答的题目无标签，
   不计入 AUC。

   ```bash
   .venv/bin/python -m latent_working_memory.v3_3.exploration.tmp.downstream_dynamics.prepare merge
   ```

两类输入在同一台机器时，可用 `all` 一次完成两步。使用以下命令启动看板，
可在末尾追加 `--input-path <文件路径>` 指定其他合并结果。

```bash
src/latent_working_memory/v3_3/exploration/tmp/downstream_dynamics/scripts/dashboard.sh
```

第 4 个视图「静态展示图预览（论文 / 报告用图）」沿用侧边栏选择的题群和设置，
在内存中渲染三阶段退化谱系、深层检索分布与覆盖率两张主图，默认附带代表设置的
跨层检索窗补充图 S1。可切换 180 DPI 快速预览和 300 DPI 高清校验。
点击「导出 PNG + SVG 到 artifacts」后，才会按当前选择将图写入
`artifacts/v3-3/exploration/tmp/downstream_dynamics/figures/`，同名文件会被覆盖。

主图 1 将复读占比过半的设置归入复读退化区。其余设置按 L22–L29 证据区注意力
占比的逐题中位数分区，低于 1% 为证据漏检区，达到 1% 为正常作答区。缺少检索窗
记录时单独标明。L7 标注取自当前可答题设置的中位数，仅作组间对照。

也可从 `dashboard_data.json` 直接导出。以下命令默认选择可答题的全部设置，
以 300 DPI 输出两张主图和 S1 的 PNG 及对应 SVG。

```bash
.venv/bin/python -m latent_working_memory.v3_3.exploration.tmp.downstream_dynamics.figures
```

可用 `--input-path` 和 `--output-dir` 指定输入文件和输出目录，`--cohort` 选择
`answerable`、`guard` 或 `all`，`--dpi` 调整清晰度，`--no-supplement` 仅导出主图。

主题转为正式实验时，将目录移至 `exploration/exp<编号>_<主题>/`，同步调整包导入、
启动路径、产物根目录和测试，在正式实验目录补齐说明并登记到探索实验索引。
