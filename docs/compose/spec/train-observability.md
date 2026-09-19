---
feature: train-observability
status: in-progress
updated: 2026-09-18
branch: feat/train-observability
commits: f510be6..
---

# 训练可观测性（Canvas 对比图 + 进度反馈）

## Report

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

批次结束时生成结构化列表（内存）并写：

`<项目根>/result/compare_summary.csv`  
列：`model,status,map50,map50_95,elapsed_sec,save_dir`  
utf-8-sig，便于 Excel 打开。

### 2.3 Canvas 对比图 `ui_charts.py`

```python
class MetricBarChart(tk.Canvas):
    def set_data(self, rows, metric_key, metric_label, unit=""): ...
    # rows: [{model, status, map50, map95, elapsed, save_dir}]
```

- 横向条形：每个模型一根条，长度按该 metric 相对最大值（失败/缺失画灰色虚位 + 「失败」）
- 条右侧标注数值；顶部标题写 metric 名
- 背景/文字/条色从 `ui_theme` palette 注入，随主题
- 空数据：居中提示「暂无可对比数据」

对比窗口 `CompareWindow(Toplevel)`：

- 两个子图：mAP50、mAP50-95（或 Notebook 两页）
- 第三区：用时条形（越短越好，仍用长度表示秒）
- 底部 Treeview/文本表：模型 | 状态 | mAP50 | mAP50-95 | 用时 | save_dir
- 按钮：打开结果目录、关闭
- 批次结束若至少 1 个成功 run，自动 `after` 弹出；用户可关掉只看日志

### 2.4 训练进度

- 状态栏下增加 `ttk.Progressbar`（`EPOCH` 模式）+ 进度文案 `epoch 2/10 · yolov8n`
- `_on_job_line` 解析训练日志：正则 `r'^\s*(\d+)/(\d+)\s+\S+'` 且当前任务 desc 以 `训练 ` 开头 → 更新 progress + status
- 抽帧仍用现有 `PROGRESS cur/total` → 同一进度条 `determinate`
- 任务结束/切换：progress 归零或 100 后复位
- 不改 `tool_core` 命令行协议；解析失败则只打日志、不影响训练

### 2.5 与现有代码契约

- `_print_training_summary` 保留，并调用 `_collect_batch_metrics` / `_show_compare_window` / `_write_compare_csv`
- `set_busy` / JobRunner 队列逻辑不变
- 主题切换后打开对比窗应使用**当前** palette（打开时读 `self.pal`）

## [S3] Out of Scope

- 半自动标注质量页、resume 续训、拆分 yolo_tool 大文件
- matplotlib / 网络图表
- 修改 7 步流程语义或 tool_core 训练默认参数

## Tasks

- [ ] T1: 新增 `ui_charts.py`（MetricBarChart + 空态） — acceptance: 可 set_data 绘制条形，空数据有提示（covers: S2.3）
- [ ] T2: `_collect_batch_metrics` + `compare_summary.csv` 落盘 — acceptance: 批次结束后 CSV 列齐全（covers: S2.2）
- [ ] T3: `CompareWindow` 挂到批次结束汇总 — acceptance: 成功 run≥1 时弹窗含图+表（covers: S2.3,2.5）
- [ ] T4: 进度条 + epoch 行解析 — acceptance: 模拟训练日志行可更新 progress/status（covers: S2.4）
- [ ] T5: 主题色接入图表 — acceptance: dark/light 切换后新开对比窗使用当前 palette（covers: S2.3; depends: T1,T3）
- [ ] T6: 编译 + 单元/冒烟验证 — acceptance: py_compile；chart 数据与 CSV 解析脚本 exit 0（covers: S2; depends: T1–T5）
