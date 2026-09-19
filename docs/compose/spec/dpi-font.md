---
feature: dpi-font
status: in-progress
updated: 2026-09-18
branch: feat/dpi-font
commits: a57dded..2d7be47
---

# DPI 感知 + 字号微调（高分屏字体发糊）

## Report

## [S1] Problem

Windows 高缩放（125%/150%）下 GUI 字体发糊：进程未声明 DPI 感知时系统用位图拉伸整个窗口；tkinter 默认字号 9pt 在高分屏上可读性差。需要启动时声明 Per-Monitor DPI Awareness，校正 Tk `scaling`，并略增默认字号。

## [S2] Design

### 2.1 DPI（`ui_dpi.py`）

- `enable_windows_dpi_awareness() -> float`：`SetProcessDpiAwareness(2)`，失败则 `SetProcessDPIAware`；返回 dpi/96
- `apply_tk_scaling(root, dpi_scale)`：`tk scaling = dpi/72`
- 在 `main()` 创建窗口前调用；`App.__init__` 内再 best-effort 调用并记录日志
- `scaled_geometry`：按 scale 适度放大初始窗口（上限 1.5，补偿系数 50%）

### 2.2 字号（`ui_theme.py`）

UI_FONT 10 / TITLE 13 bold / BADGE 9 / MONO 10。charts、Tooltip 自动跟随。

### 2.3 不改动

业务逻辑、7 页签语义、tool_core。

## [S3] Out of Scope

字号设置界面、非 Windows 专项。

## Tasks

- [x] T1: ui_dpi awareness + tk scaling — acceptance: import 可用，返回 float（covers: S2.1）
- [x] T2: yolo_tool 启动接入 — acceptance: App() 可构建（covers: S2.1; depends: T1）
- [x] T3: 字号上调 — acceptance: UI_FONT==10 等（covers: S2.2）
- [x] T4: 编译与 e2e_dpi_font — acceptance: PASS（covers: S2; depends: T1–T3）
