#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Windows 高 DPI：进程感知 + Tk scaling 校正，减轻高分屏字体发糊。"""

from __future__ import annotations

import sys


def enable_windows_dpi_awareness() -> float:
    """
    尽早声明 DPI 感知（须在创建窗口前）。
    返回 dpi/96 缩放因子；失败返回 1.0。
    """
    dpi = 96.0
    if sys.platform != "win32":
        return 1.0
    try:
        import ctypes
    except Exception:
        return 1.0
    try:
        # PROCESS_PER_MONITOR_DPI_AWARE = 2 (Win 8.1+)
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass
    try:
        # LOGPIXELSX = 88
        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32
        hdc = user32.GetDC(0)
        if hdc:
            dpi = float(gdi32.GetDeviceCaps(int(hdc), 88))
            user32.ReleaseDC(0, hdc)
    except Exception:
        dpi = 96.0
    if not dpi or dpi <= 0:
        dpi = 96.0
    return max(0.5, min(4.0, dpi / 96.0))


def apply_tk_scaling(root, dpi_scale=None) -> float:
    """设置 Tcl/Tk scaling，使 point 字号按物理 DPI 渲染。返回实际 scaling。"""
    try:
        if dpi_scale is None:
            dpi = float(root.winfo_fpixels("1i"))
        else:
            dpi = 96.0 * float(dpi_scale)
        if dpi <= 0:
            dpi = 96.0
        scaling = dpi / 72.0
        root.tk.call("tk", "scaling", scaling)
        return float(scaling)
    except Exception:
        return 0.0


def scaled_geometry(base_w: int, base_h: int, dpi_scale: float) -> str:
    """按 DPI 略放大初始窗口，避免感知后显得过小。scale 上限 1.5。"""
    try:
        s = float(dpi_scale)
    except (TypeError, ValueError):
        s = 1.0
    s = max(1.0, min(1.5, s))
    # 完全按 scale 会过大，取 50% 补偿
    factor = 1.0 + (s - 1.0) * 0.5
    w = int(base_w * factor)
    h = int(base_h * factor)
    return f"{w}x{h}"
