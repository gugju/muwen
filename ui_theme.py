#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""YOLO 数据集工具箱 — 双主题 ttk 视觉层（不改业务逻辑）。"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

UI_FONT = ("Microsoft YaHei UI", 9)
UI_FONT_TITLE = ("Microsoft YaHei UI", 12, "bold")
UI_FONT_BADGE = ("Microsoft YaHei UI", 8)
MONO_FONT = ("Consolas", 9)

THEMES = {
    "dark": {
        "name": "dark",
        "label": "深色",
        "toggle_to": "light",
        "toggle_text": "切到浅色",
        "background": "#0F172A",
        "surface": "#1B2336",
        "elevated": "#1E293B",
        "foreground": "#F8FAFC",
        "muted": "#94A3B8",
        "border": "#475569",
        "accent": "#22C55E",
        "accent_on": "#0F172A",
        "danger": "#EF4444",
        "danger_on": "#0F172A",
        "log_bg": "#0B1220",
        "log_fg": "#E2E8F0",
        "log_err": "#F87171",
        "tab_selected_bg": "#22C55E",
        "tab_selected_fg": "#0F172A",
        "tab_bg": "#1E293B",
        "tab_fg": "#CBD5E1",
        "entry_bg": "#0B1220",
        "entry_fg": "#F8FAFC",
        "select_bg": "#22C55E",
        "select_fg": "#0F172A",
        "status_bg": "#1E293B",
        "status_fg": "#E2E8F0",
        "header_bg": "#0B1220",
        "badge_bg": "#334155",
        "badge_fg": "#22C55E",
    },
    "light": {
        "name": "light",
        "label": "浅色",
        "toggle_to": "dark",
        "toggle_text": "切到深色",
        "background": "#F8FAFC",
        "surface": "#FFFFFF",
        "elevated": "#FFFFFF",
        "foreground": "#0F172A",
        "muted": "#475569",
        "border": "#E2E8F0",
        "accent": "#059669",
        "accent_on": "#FFFFFF",
        "danger": "#DC2626",
        "danger_on": "#FFFFFF",
        "log_bg": "#FFFFFF",
        "log_fg": "#0F172A",
        "log_err": "#DC2626",
        "tab_selected_bg": "#059669",
        "tab_selected_fg": "#FFFFFF",
        "tab_bg": "#E8ECF1",
        "tab_fg": "#334155",
        "entry_bg": "#FFFFFF",
        "entry_fg": "#0F172A",
        "select_bg": "#059669",
        "select_fg": "#FFFFFF",
        "status_bg": "#E8ECF1",
        "status_fg": "#0F172A",
        "header_bg": "#FFFFFF",
        "badge_bg": "#D1FAE5",
        "badge_fg": "#047857",
    },
}

VALID_MODES = ("dark", "light")


def normalize_mode(mode) -> str:
    m = (mode or "").strip().lower()
    return m if m in VALID_MODES else "dark"


def get_palette(mode=None) -> dict:
    return dict(THEMES[normalize_mode(mode)])


def theme_toggle_text(mode=None) -> str:
    return get_palette(mode)["toggle_text"]


def apply_ttk_theme(root: tk.Misc, mode=None) -> dict:
    """把 palette 应用到 root 及 ttk.Style；返回当前 palette。"""
    pal = get_palette(mode)
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    bg = pal["background"]
    fg = pal["foreground"]
    surf = pal["surface"]
    elev = pal["elevated"]
    muted = pal["muted"]
    border = pal["border"]
    accent = pal["accent"]
    accent_on = pal["accent_on"]
    danger = pal["danger"]
    danger_on = pal["danger_on"]
    entry_bg = pal["entry_bg"]
    entry_fg = pal["entry_fg"]

    style.configure(".", background=bg, foreground=fg, font=UI_FONT,
                    bordercolor=border, darkcolor=surf, lightcolor=elev,
                    troughcolor=surf, focuscolor=accent)
    style.configure("TFrame", background=bg)
    style.configure("Surface.TFrame", background=surf)
    style.configure("Header.TFrame", background=pal["header_bg"])
    style.configure("TLabel", background=bg, foreground=fg, font=UI_FONT)
    style.configure("Header.TLabel", background=pal["header_bg"], foreground=fg,
                    font=UI_FONT_TITLE)
    style.configure("Muted.TLabel", background=bg, foreground=muted, font=UI_FONT)
    style.configure("Info.TLabel", background=bg, foreground=accent, font=UI_FONT)
    style.configure("Warn.TLabel", background=bg, foreground=danger, font=UI_FONT)
    style.configure("Header.Muted.TLabel", background=pal["header_bg"],
                    foreground=muted, font=UI_FONT)
    style.configure("Badge.TLabel", background=pal["badge_bg"],
                    foreground=pal["badge_fg"], font=UI_FONT_BADGE, padding=(6, 2))
    style.configure("Status.TLabel", background=pal["status_bg"],
                    foreground=pal["status_fg"], font=UI_FONT, padding=(8, 4))
    style.configure("TLabelframe", background=bg, foreground=fg, bordercolor=border)
    style.configure("TLabelframe.Label", background=bg, foreground=muted,
                    font=UI_FONT)

    style.configure("TButton", background=elev, foreground=fg, bordercolor=border,
                    padding=(10, 5), font=UI_FONT)
    style.map("TButton",
              background=[("active", pal["surface"]), ("disabled", bg)],
              foreground=[("disabled", muted)])

    style.configure("Accent.TButton", background=accent, foreground=accent_on,
                    bordercolor=accent, padding=(12, 6), font=UI_FONT)
    style.map("Accent.TButton",
              background=[("active", accent), ("disabled", elev)],
              foreground=[("disabled", muted)],
              bordercolor=[("disabled", border)])

    style.configure("Danger.TButton", background=danger, foreground=danger_on,
                    bordercolor=danger, padding=(12, 6), font=UI_FONT)
    style.map("Danger.TButton",
              background=[("active", danger), ("disabled", elev)],
              foreground=[("disabled", muted)],
              bordercolor=[("disabled", border)])

    style.configure("TEntry", fieldbackground=entry_bg, foreground=entry_fg,
                    insertcolor=entry_fg, bordercolor=border)
    style.map("TEntry",
              fieldbackground=[("readonly", elev)],
              bordercolor=[("focus", accent)])

    style.configure("TCombobox", fieldbackground=entry_bg, foreground=entry_fg,
                    background=elev, arrowcolor=fg, bordercolor=border)
    style.map("TCombobox",
              fieldbackground=[("readonly", entry_bg), ("active", entry_bg)],
              foreground=[("readonly", entry_fg)],
              bordercolor=[("focus", accent)])

    style.configure("TCheckbutton", background=bg, foreground=fg)
    style.map("TCheckbutton", background=[("active", bg)])
    style.configure("TRadiobutton", background=bg, foreground=fg)
    style.map("TRadiobutton", background=[("active", bg)])
    style.configure("TSpinbox", fieldbackground=entry_bg, foreground=entry_fg,
                    arrowcolor=fg, bordercolor=border,
                    background=elev)
    style.map("TSpinbox", bordercolor=[("focus", accent)])

    style.configure("TNotebook", background=bg, bordercolor=border, tabmargins=(6, 4, 6, 0))
    style.configure("TNotebook.Tab", background=pal["tab_bg"],
                    foreground=pal["tab_fg"], padding=(12, 6), font=UI_FONT)
    style.map("TNotebook.Tab",
              background=[("selected", pal["tab_selected_bg"])],
              foreground=[("selected", pal["tab_selected_fg"])])

    style.configure("Horizontal.TProgressbar", background=accent,
                    troughcolor=surf, bordercolor=border)

    # 全局选择色（Entry/Combobox/Text）
    try:
        root.option_add("*TCombobox*Listbox*background", entry_bg)
        root.option_add("*TCombobox*Listbox*foreground", entry_fg)
        root.option_add("*TCombobox*Listbox*selectBackground", pal["select_bg"])
        root.option_add("*TCombobox*Listbox*selectForeground", pal["select_fg"])
    except tk.TclError:
        pass

    try:
        root.configure(bg=bg)
    except tk.TclError:
        pass
    return pal


def style_logbox(widget, pal: dict):
    """给 ScrolledText/Text 应用日志配色（theme 切换时也要调用）。"""
    widget.configure(
        background=pal["log_bg"],
        foreground=pal["log_fg"],
        insertbackground=pal["log_fg"],
        selectbackground=pal["select_bg"],
        selectforeground=pal["select_fg"],
        font=MONO_FONT,
        relief=tk.FLAT,
        highlightthickness=1,
        highlightbackground=pal["border"],
        highlightcolor=pal["accent"],
        padx=6,
        pady=4,
    )
    widget.tag_configure("err", foreground=pal["log_err"])
    widget.tag_configure("ok", foreground=pal["accent"])


def try_dark_titlebar(root: tk.Misc, dark: bool) -> None:
    """Windows 11：尽量同步标题栏深浅色；失败则忽略。"""
    if not dark:
        return
    try:
        import ctypes
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
        if not hwnd:
            return
        DWMWA_USE_IMMERSIVE_DARK_MODE = 20
        value = ctypes.c_int(1)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(
            hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE,
            ctypes.byref(value), ctypes.sizeof(value))
    except Exception:
        pass
