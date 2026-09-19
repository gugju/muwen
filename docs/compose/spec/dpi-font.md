---
feature: dpi-font
status: delivered
updated: 2026-09-18
branch: feat/dpi-font
commits: a57dded..2d7be47
---

# DPI 感知 + 字号微调（高分屏字体发糊）

## Report

**What was built** — 高分屏字体发糊的修复：进程 DPI 感知 + Tk scaling + 字号上调。

新增 `ui_dpi.py`：`enable_windows_dpi_awareness()`（Per-Monitor DPI Aware，失败则 System DPI Aware）返回 dpi/96；`apply_tk_scaling()` 设置 `tk scaling = dpi/72`；`scaled_geometry()` 按缩放适度放大主窗口（补偿系数 50%，上限 1.5）。`yolo_tool.main()` 在创建窗口前调用 awareness，`App.__init__` 再 best-effort 一次并在日志打印 DPI/scaling。默认字号升为 UI 10 / 标题 13 / 徽标 9 / 等宽 10。业务逻辑与 7 页签未改。

**Verification** — 2026-09-18：

| 命令 | 结果 |
|------|------|
| `py_compile` ui_dpi/ui_theme/yolo_tool | PASS |
| `docs/e2e_dpi_font.py` | PASS（DPI_FONT_SMOKE_PASS） |
| 评审 general-6 | success，criticals=0 |
| 文档 finalize | `639566b` |

**Journey log**

- Tk `scaling` 公式是 **物理DPI/72**（每点像素），不是 dpi/96；100% 缩放下与 Windows 默认几乎相同，125%+ 才拉开差距。
- DPI 感知 API 进程只生效一次；`main` + `__init__` 双调用是防御性写法，后者失败无害。
- 开启感知后固定 `geometry` 在屏幕上会「变小」，需部分补偿而非简单乘 DPI。
- 非关键：`minsize` 补偿系数与 geometry 不完全一致；`CompareWindow` 未套同一缩放；未处理 `WM_DPICHANGED` 动态换屏缩放。

---

## [S1] Problem

Windows 高缩放（125%/150%）下 GUI 字体发糊：进程未声明 DPI 感知时系统用位图拉伸整个窗口；tkinter 默认字号 9pt 在高分屏上可读性差。

## [S2] Design

### 2.1 DPI（`ui_dpi.py`）

- awareness 在创建窗口前调用；`apply_tk_scaling` 使用 dpi/72
- 主窗口 geometry 按 scale 部分放大（见 Report）

### 2.2 字号

UI 10 / TITLE 13 bold / BADGE 9 / MONO 10

### 2.3 不改动

业务逻辑、7 页签语义、tool_core。

## [S3] Out of Scope

字号设置界面、WM_DPICHANGED 动态缩放、CompareWindow 独立 DPI。

## Tasks

- [x] T1: ui_dpi awareness + tk scaling
- [x] T2: yolo_tool 启动接入
- [x] T3: 字号上调
- [x] T4: 编译与 e2e_dpi_font
