# Changelog

## [3.3] — 2026-09-18

### Added
- **训练可观测性**：多模型 Canvas 对比图、`compare_summary.csv`、epoch 进度条
- **半自动标注质量**：预测后标签质量报告；划分前空/缺标签比例防呆（`tab6.empty_warn_ratio`）
- **UI v3.3**：7 步工作流指示条（按项目产物推断）；主题扩展为 5 套（深色/浅色/午夜蓝/纸感/高对比）Combobox 切换；Tooltip 随主题
- **DPI + 字号**：Windows Per-Monitor DPI 感知 + Tk scaling 校正；默认字号 10/13/9/10，减轻高分屏字体发糊

## [3.2] — 2026-09-18

UI 版本更新（功能工作流不变）。

### Added
- 深色专业 / 浅色简洁 **双主题**（`ui_theme.py` + ttk Style），顶栏一键切换
- `config.json` → `ui.theme` 持久化；非法值回退 `dark`
- 顶栏：应用标题 + `v3.2` 徽标 + 主题切换 + 项目根目录
- 主动作按钮 `Accent.TButton`、停止 `Danger.TButton`
- 日志区 / 状态栏 / 页签选中态随主题刷新；Windows 标题栏尽量同步深浅色

### Changed
- GUI `yolo_tool.py` 版本徽标与文档同步为 **3.2**
- 提示类 Label 使用主题化 `Muted/Info/Warn.TLabel`，不再写死 `#666`

### Unchanged
- 7 页签工作流语义、`tool_core` 训练/抽帧/划分逻辑、防呆与参数记忆

### Verification
- `py_compile`、主题冒烟、`App()` 构建 + 双次主题切换均通过
- 评审子代理：无 critical

## [3.1] — 2026-08-26
- 训练高级参数 ❓ 悬停中文说明

## [3.0] — 2026-08-26
- 训练高级选项（可折叠）

## [2.0]
- 多模型对比训练 / 抽帧去重 / 背景图 / 便利功能

## [1.1]
- 环境路径自动探测，clone 即用

## [1.0]
- 初版：数据集制作 + 训练 GUI
