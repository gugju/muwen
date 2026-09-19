---
feature: dpi-font
status: designed
updated: 2026-09-18
branch: feat/dpi-font
commits: a57dded..
---

# DPI 感知 + 字号微调（高分屏字体发糊）

## Report

## [S1] Problem

Windows 高缩放（125%/150%）下 GUI 字体发糊：进程未声明 DPI 感知时系统用位图拉伸整个窗口；tkinter 默认字号 9pt 在高分屏上可读性差。需要启动时声明 Per-Monitor DPI Awareness，校正 Tk `scaling`，并略增默认字号。

## [S2] Design

### 2.1 DPI（`ui_dpi.py`）

```python
def enable_windows_dpi_awareness() -> float
    # SetProcessDpiAwareness(2) 失败则 SetProcessDPIAware()
    # 返回 dpi/96 缩放因子，异常时 1.0

def apply_tk_scaling(root, dpi_scale=None) -> None
    # root.tk.call("tk", "scaling", dpi/72.0)
```

- 在 `yolo_tool.main()` **创建窗口之前**、以及 `App.__init__` 内 `super().__init__()` **之前**调用 awareness（双重保险；后者若过晚则仅 best-effort）
- `super()` 之后 `apply_tk_scaling(self)`
- 日志打印探测到的 DPI 与 scaling（无 GUI 冒烟可测返回值）
- 失败静默回退，不阻断启动

### 2.2 字号（`ui_theme.py`）

| Token | 旧 | 新 |
|-------|----|----|
| UI_FONT | YaHei UI 9 | **10** |
| UI_FONT_TITLE | 12 bold | **13 bold** |
| UI_FONT_BADGE | 8 | **9** |
| MONO_FONT | Consolas 9 | **10** |

- `ui_charts` 使用 `ui_theme.UI_FONT` 自动跟随
- Tooltip 已用 `ui_theme.UI_FONT`
- geometry：`1040x800` → 按 dpi_scale 略放大上限（`min(scale,1.5)`），避免 DPI 感知后窗口过小

### 2.3 不改动

业务逻辑、7 页签语义、tool_core。

## [S3] Out of Scope

自定义字号设置界面、非 Windows 平台专项调优。

## Tasks

- [ ] T1: `ui_dpi.enable_windows_dpi_awareness` + `apply_tk_scaling` — acceptance: 可 import，返回合理 float（covers: S2.1）
- [ ] T2: yolo_tool 启动接入 DPI + scaling 日志 — acceptance: App() 可构建，不抛异常（covers: S2.1; depends: T1）
- [ ] T3: ui_theme 字号上调 — acceptance: UI_FONT size==10 等（covers: S2.2）
- [ ] T4: 冒烟与编译 — acceptance: py_compile + 新 e2e 脚本 PASS（covers: S2; depends: T1–T3）
