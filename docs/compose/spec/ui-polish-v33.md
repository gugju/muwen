---
feature: ui-polish-v33
status: delivered
updated: 2026-09-18
branch: feat/ui-polish-v33
commits: c06f89f..eb12f6f
---

# UI v3.3 — 工作流步骤指示 + 多主题 + 交互打磨

## Report

**What was built** — 7 步工作流状态指示、5 套主题选择器、Tooltip 随主题。

顶栏主题由二元按钮改为 **Combobox**，可选：深色专业 / 浅色简洁 / 午夜蓝 / 纸感浅色 / 高对比；选择即写入 `config.ui.theme`。项目根下方增加步骤条 `①抽帧…⑦二训`，按目录产物推断完成态（`✓` + accent 色），「下一个」步骤高亮；点击跳转对应页签；完成页签标题加 `✓`。Tooltip 使用当前 palette 的 tooltip_bg/fg。版本徽标 **v3.3**。

**Verification** — 2026-09-18：

| 命令 | 结果 |
|------|------|
| `python -m py_compile ui_theme.py yolo_tool.py ui_charts.py` | PASS |
| `python docs/e2e_ui_v33.py` | PASS（5 主题 token；infer_steps 1→7；App 步骤条+主题切换） |

**Journey log**

- 步骤状态只读文件系统推断，不改 7 步业务语义。
- ⑦ 需要 final_dataset 且 result 中 ≥2 个 best.pt run。
- Theme 列表用 `label_to_mode` 兼容中文显示名与 id。

---

## [S1] Problem

v3.2 已有深/浅双主题，但：① 7 页签无完成状态；② 只有两套主题；③ Tooltip 固定浅黄底。用户要求：工作流步骤指示 + 交互细节 + 更多主题。

## [S2] Design

### 2.1 多主题

`THEME_ORDER = dark, light, midnight, paper, contrast`；token 键与 v3.2 一致，并增加 `tooltip_*`、`step_*_fg`。顶栏 Combobox 切换并持久化。

### 2.2 工作流步骤指示

`infer_workflow_steps(root) -> list[bool]`：images_all → dataset train+classes → labels/train txt → result best.pt → rest_labels txt → final_dataset train → ⑦ 且 best.pt run≥2。指示条可点击跳转；页签标题 done 时加 `✓`。

### 2.3 交互

Tooltip 颜色来自 `ui_theme.CURRENT_PAL`；主题切换刷新指示条与页签标题。

## [S3] Out of Scope

表单大重构、向导化、tool_core 业务逻辑变更。

## Tasks

- [x] T1: ui_theme 5 套主题 + THEME_ORDER
- [x] T2: 主题 Combobox + apply_theme/config
- [x] T3: 步骤指示条 + 推断 + 点击跳转
- [x] T4: 页签 ✓ 前缀与主题刷新
- [x] T5: Tooltip 主题色
- [x] T6: 编译与冒烟 e2e_ui_v33
