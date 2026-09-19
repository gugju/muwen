---
feature: label-quality
status: in-progress
updated: 2026-09-18
branch: feat/label-quality
commits: f27f2aa..
---

# 半自动标注质量（预测报告 + 划分前防呆）

## Report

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

预测任务成功结束（`_after_predict` 回填 labels 之后）调用：

`stats = core.analyze_label_quality(images_all, rest_labels)`

日志输出（失败/警告用 `error=True` 高亮条件）：

```
—— 预测标签质量报告 ——
剩余图片 N ｜ 有框 A ｜ 空标签 E ｜ 缺标签 M ｜ 框总数 B
空/缺比例: xx.x% ｜ 有框图平均框数: x.xx
```

- `empty_ratio >= 0.5`：日志 **error** 提醒「超过一半无有效框，建议降低 conf 重预测或人工补标」
- `0.25 <= empty_ratio < 0.5`：日志普通提醒
- 统计缓存 `self._last_label_stats`（dict）供页签⑥使用；预测失败不写入

### 2.3 页签⑥ 划分前防呆

点击「执行最终划分」时，在调用 `run_split` **之前**：

1. `stats = analyze_label_quality(images_all, rest_labels)`（或优先用 `_last_label_stats` 若 images/labels 路径未变；本轮**总是重算**以免陈旧）
2. 阈值：`config` → `tab6.empty_warn_ratio`，默认 **0.3**，界面 Spinbox 0.05~0.95 可调（步骤②比例设置旁或页签⑥划分区）
3. 若 `stats["n_images"] > 0` 且 `stats["empty_ratio"] >= threshold`：
   - `messagebox.askokcancel` 文案包含：图片数、空+缺数、比例、阈值
   - 说明：取消=返回微调/重预测；确定=继续（仍尊重已有 empty_bg 勾选）
   - 用户取消 → **不**调用 `run_split`，日志记录取消原因
4. `n_with_box == 0`：**强制** error 提示并拒绝划分（无有效配对即使 empty_bg 也无意义时仍允许 empty_bg 全背景？）——约定：`n_with_box==0` 且 `empty_bg=False` 时拒绝；若 `empty_bg=True` 仍警告但允许（全背景集边缘用法）

### 2.4 配置

```json
"tab6": { ..., "empty_warn_ratio": 0.3 }
```

`DEFAULT_CONFIG` 增加该字段；旧 config 由 tab dict merge 兼容；非法值回退 0.3。

### 2.5 不改动

- 7 步语义、predict/label 子进程协议、`run_split` 复制逻辑
- 不引入 matplotlib；报告纯文本+可选简单日志

## [S3] Out of Scope

- 置信度二次过滤、空标签自动生成策略
- 低质量图清单 / 资源管理器打开
- 半自动标注向导化 UI

## Tasks

- [ ] T1: `tool_core.analyze_label_quality` — acceptance: 空/缺/有框/比例计算正确（covers: S2.1）
- [ ] T2: 页签⑤ `_after_predict` 质量报告日志 — acceptance: 预测成功后日志含统计与比例提醒（covers: S2.2; depends: T1）
- [ ] T3: `tab6.empty_warn_ratio` 配置 + UI Spinbox — acceptance: 默认 0.3，可读写 config（covers: S2.4）
- [ ] T4: 划分前防呆 askokcancel / 拒绝无框 — acceptance: 高比例取消则不 run_split；n_with_box=0 且无 empty_bg 被拒（covers: S2.3; depends: T1,T3）
- [ ] T5: 冒烟与编译 — acceptance: py_compile + 单测 stats/阈值逻辑 exit 0（covers: S2; depends: T1–T4）
