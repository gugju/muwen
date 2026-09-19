---
feature: train-observability
status: delivered
updated: 2026-09-18
branch: feat/train-observability
commits: f510be6..8f5977f
---

# 训练可观测性（Canvas 对比图 + 进度反馈）

## Report

**What was built** — 多模型训练结果 Canvas 对比与训练进度条。

新增 `ui_charts.py`（零第三方依赖）：`MetricBarChart` 横向条形图 + `CompareWindow`（mAP50 / mAP50-95 / 用时 + 明细表）。批次结束时在原有文字汇总基础上：打印 best.pt 路径、写入 `<项目根>/result/compare_summary.csv`（utf-8-sig）、自动弹出对比窗（带打开结果/关闭）。状态栏下增加 Progressbar：训练日志 `i/N` epoch 与抽帧 `PROGRESS` 驱动；队列切换模型时进度复位。图表使用当前 `ui_theme` palette 字体/颜色。`tool_core` 与 7 页签语义未改。

**Verification** — 2026-09-18：

| 命令 | 结果 |
|------|------|
| `python -m py_compile ui_charts.py yolo_tool.py tool_core.py` | PASS |
| `python docs/e2e_train_observability.py` | PASS（metrics/CSV/epoch 解析/Chart/CompareWindow） |
| App 冒烟：进度 2/10→20%、3/5→60%；map50=0.77；CSV 落盘；对比窗可开 | PASS |
| 评审 general-2 | success，criticals=0 |

**Journey log**

- 对比图选 Canvas 而非 matplotlib，保持工具离线、零新依赖。
- CSV 路径优先 `var_root`，与界面「项目根目录」一致，回退 config。
- epoch 解析对 `2/10` 宽松匹配（isdigit），文档记为有意容忍。
- 评审非关键项已修：对比窗「关闭」按钮、队列切换进度复位、ui_charts 复用 ui_theme 字体。

---

## [S1] Problem

多模型排队训练结束后，GUI 只在日志区打印文字 mAP 表，无法直观对比优劣；训练过程中也几乎只有流水日志，看不到当前 epoch 进度。TECH_DOC 已将「对比仅报告 mAP 数值」列为已知限制。需要在不改 7 页签工作流与 `tool_core` 业务语义的前提下，补上训练可观测性。

## [S2] Design

### 2.1 范围

| 项 | 做 | 不做 |
|----|----|------|
| 多模型对比 | 文字表 + **Canvas 条形图** 弹窗 + 落盘 CSV | 不改训练算法/参数 |
| 训练进度 | 解析 ultralytics stdout 的 `i/N` epoch，驱动底部进度条 | 不改子进程协议主路径 |
| 结果导航 | 汇总行含 best.pt 路径；保留「打开结果文件夹」 | 不自动上传/打包权重 |
| 依赖 | **不新增**第三方库（纯 tkinter Canvas） | 不用 matplotlib |

### 2.2 指标与数据

从 `tool_core.read_results_summary(save_dir)` 读取 `results.csv` 末行：

- `metrics/mAP50(B)` → mAP50
- `metrics/mAP50-95(B)` → mAP50-95
- `item["elapsed"]` → 用时（秒）
- `item["ok"]` / `item["save_dir"]` → 是否成功与产物目录

批次结束时生成结构化列表并写：

`<项目根>/result/compare_summary.csv`  
列：`model,status,map50,map50_95,elapsed_sec,save_dir`  
utf-8-sig；路径优先界面 `var_root`，回退 `config.project_root`。

### 2.3 Canvas 对比图 `ui_charts.py`

- `MetricBarChart`：横向条形 + 空态「暂无可对比数据」；失败灰条
- `CompareWindow`：三图（mAP50 / mAP50-95 / 用时）+ Treeview 明细；按钮：打开结果文件夹、**关闭**
- 字体与颜色来自 `ui_theme`（UI_FONT / MONO_FONT / palette）

### 2.4 训练进度

- 状态栏下 `ttk.Progressbar`
- `_on_job_line`：`PROGRESS cur/total`；训练 desc 以 `训练 ` 开头时解析 `i/N` epoch（对裸 `2/10` 宽松匹配）
- 队列切换下一模型时进度复位；批次结束复位

### 2.5 与现有代码契约

- `_print_training_summary` 扩展而非删除；JobRunner 队列逻辑不变
- `tool_core.py` 零改动

## [S3] Out of Scope

- 半自动标注质量页、resume、拆分 yolo_tool
- matplotlib / 网络图表
- 修改 7 步流程或 tool_core 训练默认参数

## Tasks

- [x] T1: 新增 `ui_charts.py`（MetricBarChart + 空态） — acceptance: 可 set_data 绘制条形，空数据有提示（covers: S2.3）
- [x] T2: `_collect_batch_metrics` + `compare_summary.csv` 落盘 — acceptance: 批次结束后 CSV 列齐全（covers: S2.2）
- [x] T3: `CompareWindow` 挂到批次结束汇总 — acceptance: 成功 run≥1 时弹窗含图+表+关闭（covers: S2.3,2.5）
- [x] T4: 进度条 + epoch 行解析 — acceptance: 模拟训练日志行可更新 progress/status（covers: S2.4）
- [x] T5: 主题色接入图表 — acceptance: 打开对比窗使用当前 palette 与 ui_theme 字体（covers: S2.3; depends: T1,T3）
- [x] T6: 编译 + 单元/冒烟验证 — acceptance: py_compile + e2e + App 冒烟通过（covers: S2; depends: T1–T5）
