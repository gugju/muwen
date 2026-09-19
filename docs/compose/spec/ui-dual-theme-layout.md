---
feature: ui-dual-theme-layout
status: delivered
updated: 2026-09-18
branch: mimo/takeover
commits: 35050dc..5c23baa  # release tag v3.2
---

# UI 双主题 + 布局打磨

## Report

**What was built** — 为 YOLO 数据集工具箱 GUI 增加深色专业 / 浅色简洁两套主题，并完成顶栏与控件层级打磨。

新增 `ui_theme.py`：双色板 tokens + `apply_ttk_theme`（clam + Accent/Danger/Notebook/Status 等 Style）。`yolo_tool.py` 升至 v3.2：顶栏含标题、版本徽标、主题切换（显示目标主题名）与项目根目录；主动作按钮为 Accent、停止为 Danger；日志区/状态栏/页签选中态随主题；`config.json` 的 `ui.theme` 持久化，非法值回退 dark；切换即时生效并尽量同步 Windows 标题栏深浅色。7 页签工作流与 `tool_core` 业务逻辑未改。

**Verification** — 2026-09-18（conda yolo python）：

| 命令 | 结果 |
|------|------|
| `python -m py_compile ui_theme.py yolo_tool.py tool_core.py` | PASS |
| `python docs/e2e_ui_theme_smoke.py` | PASS（palette/normalize/toggle 文案） |
| App() 构建 + 双次 toggle_theme | PASS（7 页签仍在；Accent/Danger 样式；config.ui.theme 写入） |
| `apply_ttk_theme` dark→light 真实 Tk | PASS |
| 评审子代理 general-1 | success，criticals=none |

**Journey log**

- ui-ux-pro-max 的 `--design-system` 曾偏向文档站 FAQ 模式，改用 `style/product/color` 域结果：工具类 → Dark OLED + 浅色专业海军蓝/绿强调。
- 评审指出 spec API 名 `theme_toggle_label` 与实现 `theme_toggle_text` 不一致，已统一为实现名；打开标注按钮保留 Accent 与 spec 文案对齐。
- 修复评审非关键项：启动时 `ui` 非 dict 安全读取；标题栏深浅色双向设置。
- Tooltip 气泡仍用固定浅黄底，属弹层惯例，未纳入主题 tokens。

---

## [S1] Problem

YOLO 数据集工具箱 GUI 使用系统默认 ttk 样式：无品牌色、按钮主次不清、日志区与表单观感陈旧，长时间盯训练日志时深浅对比也不够可控。用户要求提供 **深色专业工具风** 与 **浅色简洁专业风** 两套主题，并在主题之外做布局打磨（顶栏、页签、按钮层级、日志区、状态栏），**不改动 7 页签工作流语义与 tool_core 业务逻辑**。

## [S2] Design

### 2.1 视觉方向（ui-ux-pro-max）

| 角色 | 深色 Dark | 浅色 Light |
|------|-----------|------------|
| 背景 Background | `#0F172A` | `#F8FAFC` |
| 表面 Surface | `#1B2336` | `#FFFFFF` |
| 抬升 Elevated | `#1E293B` | `#FFFFFF` |
| 正文 Foreground | `#F8FAFC` | `#0F172A` |
| 次要 Muted FG | `#94A3B8` | `#475569` |
| 边框 Border | `#475569` | `#E2E8F0` |
| 强调 Accent | `#22C55E` | `#059669` |
| 强调上文字 | `#0F172A` | `#FFFFFF` |
| 危险 Danger | `#EF4444` | `#DC2626` |
| 日志底 | `#0B1220` | `#FFFFFF` |
| 日志文字 | `#E2E8F0` | `#0F172A` |
| 日志错误 | `#F87171` | `#DC2626` |

- UI 字体：`Microsoft YaHei UI`（Windows 中文可用）
- 日志/等宽：`Consolas`
- 强调色语义：主操作（开始/执行/训练/抽帧/打开标注）、成功提示；危险：停止

### 2.2 主题模块 `ui_theme.py`

```python
THEMES = {"dark": {...}, "light": {...}}
def get_palette(mode) -> dict
def apply_ttk_theme(root, palette) -> ttk.Style
def theme_toggle_text(mode) -> str  # "切到浅色" / "切到深色"
```

- 使用 `clam` 作为 ttk base theme，再 configure 全套 style 名：
  `TFrame, TLabelframe, TLabelframe.Label, TLabel, TButton, Accent.TButton,
   Danger.TButton, TEntry, TCombobox, TCheckbutton, TRadiobutton, TSpinbox,
   TNotebook, TNotebook.Tab, Horizontal.TProgressbar, Status.TLabel, Header.TLabel`
- 焦点可见：Accent/Danger 按钮 focus 高亮用 accent 描边色
- 文字对比：正文 fg on background ≥ 4.5:1（深色 #F8FAFC/#0F172A、浅色 #0F172A/#F8FAFC）

### 2.3 布局契约（仅 UI 层）

1. **顶栏 Header**（`TFrame`）：
   - 左：应用标题 `YOLO 数据集工具箱` + 版本徽标 `v3.2`
   - 右：`主题` 切换按钮（显示*目标*主题名：当前深色则按钮文案「切到浅色」）
   - 次行：`项目根目录` Combobox +「浏览…」
2. **页签 Notebook**：七页签标题文案不变；选中态用 accent 指示（Tab background / foreground）
3. **按钮层级**：
   - `Accent.TButton`：主动作（开始抽帧/执行抽取/开始训练/执行划分/预测/打开标注 等）
   - `Danger.TButton`：停止
   - 默认 `TButton`：浏览、辅助、打开结果目录等
4. **日志区**：底部 `Labelframe「日志」` + 等宽字体；背景/文字/错误色随主题；`err` 标签颜色来自 palette
5. **状态栏**：底部通栏，`Status.TLabel`，文案「空闲 / 运行中…」不变
6. **配置**：`config.json` 新增 `ui: {"theme": "dark"|"light"}`；非法值回退 `dark`；切换立即 `Config.save()`
7. **实时切换**：切换时 `apply_ttk_theme` + 刷新 logbox/status/顶栏明文颜色；不强制重启

### 2.4 不改动的契约

- 7 页签语义、`tool_core` CLI 协议、JobRunner、config 业务字段
- 防呆逻辑、路径记忆、训练参数
- 不引入第三方 GUI 库（仍为 tkinter/ttk）

## [S3] Out of Scope

- 重写页签内部表单结构（字段重组、向导化）
- Web/GUI 框架迁移、打包 exe
- tool_core 业务逻辑与 E2E 训练行为
- 推送 GitHub / 合并到 main

## Tasks

- [x] T1: 新增 `ui_theme.py`（双 palette + apply_ttk_theme） — acceptance: 模块可 import，Style 名齐全（covers: S2.2）
- [x] T2: config 增加 ui.theme 读写与回退 — acceptance: 默认 dark，切换写盘，坏值回退（covers: S2.3.6）
- [x] T3: 顶栏标题/版本/主题切换/项目根 布局 — acceptance: 启动可见 Header，按钮文案随当前主题（covers: S2.3.1; depends: T1,T2）
- [x] T4: 主动作/停止按钮样式接入各页签 — acceptance: 开始类为 Accent，停止为 Danger（covers: S2.3.3; depends: T1）
- [x] T5: 日志区/状态栏/Notebook Tab 接 palette — acceptance: 三处颜色随主题切换更新（covers: S2.3.4,5,7; depends: T1,T3）
- [x] T6: 语法编译 + 无显示环境 import/主题应用冒烟 — acceptance: py_compile 通过；palette/apply 单测脚本 exit 0（covers: S2; depends: T1–T5）
