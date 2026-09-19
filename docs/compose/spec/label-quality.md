---
feature: label-quality
status: delivered
updated: 2026-09-18
branch: feat/label-quality
commits: f27f2aa..f682ef3
---

# 半自动标注质量（预测报告 + 划分前防呆）

## Report

**What was built** — 步骤⑤预测后的标签质量报告，以及步骤⑥划分前的空/缺标签防呆。

`tool_core.analyze_label_quality` 统计 images + labels：有框/空 txt/缺 txt/框总数、`empty_ratio`、有框图均框数。页签⑤ 预测成功回填 `rest_labels` 后输出质量报告；`empty_ratio≥0.5` 红色警告，`≥0.25` 提示抽查。页签⑥ 新增可配置「空/缺标签警告阈值」（默认 0.3，写入 `config.tab6.empty_warn_ratio`）：划分前重算统计，超阈值 `askokcancel` 确认；`n_with_box==0` 且未勾选「无检出当背景」时直接拒绝划分。未做置信度过滤与低质量图清单（用户未选）。

**Verification** — 2026-09-18：

| 命令 | 结果 |
|------|------|
| `python -m py_compile tool_core.py yolo_tool.py` | PASS |
| `python docs/e2e_label_quality.py` | PASS（stats 10/4/2/4 ratio0.6；空目录；decide 表；默认阈值0.3） |
| App：`var_empty_warn` 默认 0.3 | PASS |
| 评审 general-3 | success，criticals=0 |

**Journey log**

- 质量分析放在 `tool_core` 纯函数，便于无 GUI 冒烟。
- 防呆顺序：配对检查 → 质量拒绝/确认 → 原有划分数量确认 → `run_split`。
- 评审指出：`if not pairs` 仍会在「完全没有任何 txt」时挡住 `empty_bg=True` 全背景路径（历史行为）；本轮按 spec 不改 run_split 语义。
- 分支叠在 `feat/train-observability` 之上，合并本分支会一并带上对比图/进度条。

---

## [S1] Problem

步骤⑤预测回填 `rest_labels` 后，GUI 只提示拷贝了几个 txt，不反映**质量**：空标签/缺标签比例高时，步骤⑥若勾选「空标签当背景」或直接划分，会把大量漏检图教成背景，污染最终数据集。需要：预测后给出可读质量报告；划分前对高空标签比例做二次确认。

**本轮范围（用户已选）**：预测质量报告 + 划分前防呆确认。  
**不做**：置信度过滤回填、低质量图清单打开。

## [S2] Design

### 2.1 质量分析契约

`tool_core.analyze_label_quality(images_dir, labels_dir) -> dict`

| 字段 | 含义 |
|------|------|
| `n_images` | images_dir 下图片数（IMG_EXTS） |
| `n_with_box` | 存在同名 txt 且至少 1 个有效框行 |
| `n_empty_label` | 有 txt 但 0 框（空文件或无有效行） |
| `n_missing_label` | 无同名 txt |
| `n_boxes` | 有效框行总数 |
| `empty_ratio` | `(n_empty_label + n_missing_label) / n_images`，n_images=0 时为 0.0 |
| `avg_boxes` | 有框图的平均框数，无则 0.0 |

有效框行：strip 后非空、非 `#` 开头，且按空白 split 后 ≥5 段（class cx cy w h）。

### 2.2 页签⑤ 预测质量报告

预测任务成功结束（`_after_predict` 回填 labels 之后）调用 `analyze_label_quality(images_all, rest_labels)` 并写日志（见 Report）。`self._last_label_stats` 缓存。

### 2.3 页签⑥ 划分前防呆

点击「执行最终划分」时在 `run_split` 前重算 stats：

1. 阈值 `tab6.empty_warn_ratio`（默认 0.3，Spinbox 0.05~0.95）
2. `empty_ratio >= threshold` → `askokcancel`，取消则不划分
3. `n_with_box == 0` 且 `empty_bg=False` → error 拒绝；`empty_bg=True` 时警告文案后仍可走原有确认流程（受历史 `if not pairs` 限制时仍会提示无配对）

### 2.4 配置

`tab6.empty_warn_ratio` 默认 0.3；旧配置 merge 兼容；非法回退 0.3。

### 2.5 不改动

7 步语义、predict 协议、`run_split` 复制逻辑本体。

## [S3] Out of Scope

置信度过滤、低质量图清单、标注向导化 UI。

## Tasks

- [x] T1: `tool_core.analyze_label_quality` — acceptance: 空/缺/有框/比例计算正确（covers: S2.1）
- [x] T2: 页签⑤ `_after_predict` 质量报告日志 — acceptance: 预测成功后日志含统计与比例提醒（covers: S2.2; depends: T1）
- [x] T3: `tab6.empty_warn_ratio` 配置 + UI Spinbox — acceptance: 默认 0.3，可读写 config（covers: S2.4）
- [x] T4: 划分前防呆 askokcancel / 拒绝无框 — acceptance: 高比例取消则不 run_split；n_with_box=0 且无 empty_bg 被拒（covers: S2.3; depends: T1,T3）
- [x] T5: 冒烟与编译 — acceptance: py_compile + 单测 stats/阈值逻辑 exit 0（covers: S2; depends: T1–T4）
