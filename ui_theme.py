#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""YOLO 数据集工具箱 — 多主题 ttk 视觉层（不改业务逻辑）。"""

from __future__ import annotations

import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk

UI_FONT = ("Microsoft YaHei UI", 10)
UI_FONT_TITLE = ("Microsoft YaHei UI", 13, "bold")
UI_FONT_BADGE = ("Microsoft YaHei UI", 9)
MONO_FONT = ("Consolas", 10)

THEME_ORDER = ("dark", "light", "midnight", "paper", "contrast")

THEMES = {
    "dark": {
        "name": "dark",
        "label": "深色专业",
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
        "header_bg": "#0F172A",
        "badge_bg": "#334155",
        "badge_fg": "#22C55E",
        "tooltip_bg": "#1B2336",
        "tooltip_fg": "#F8FAFC",
        "step_done_fg": "#22C55E",
        "step_next_fg": "#F8FAFC",
        "step_idle_fg": "#94A3B8",
        "step_pill_bg": "#243147",
        "step_pill_fg": "#F8FAFC",
        "step_pill_outline": "#334155",
    },
    "light": {
        "name": "light",
        "label": "浅色简洁",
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
        "header_bg": "#F8FAFC",
        "badge_bg": "#D1FAE5",
        "badge_fg": "#047857",
        "tooltip_bg": "#FFFFFF",
        "tooltip_fg": "#0F172A",
        "step_done_fg": "#059669",
        "step_next_fg": "#0F172A",
        "step_idle_fg": "#94A3B8",
        "step_pill_bg": "#FFFFFF",
        "step_pill_fg": "#0F172A",
        "step_pill_outline": "#D7DEE8",
    },
    "midnight": {
        "name": "midnight",
        "label": "午夜蓝",
        "background": "#020617",
        "surface": "#0B1220",
        "elevated": "#111C33",
        "foreground": "#E0F2FE",
        "muted": "#7DD3FC",
        "border": "#1E3A5F",
        "accent": "#38BDF8",
        "accent_on": "#020617",
        "danger": "#FB7185",
        "danger_on": "#020617",
        "log_bg": "#01040F",
        "log_fg": "#E0F2FE",
        "log_err": "#FB7185",
        "tab_selected_bg": "#38BDF8",
        "tab_selected_fg": "#020617",
        "tab_bg": "#111C33",
        "tab_fg": "#BAE6FD",
        "entry_bg": "#01040F",
        "entry_fg": "#E0F2FE",
        "select_bg": "#38BDF8",
        "select_fg": "#020617",
        "status_bg": "#111C33",
        "status_fg": "#E0F2FE",
        "header_bg": "#020617",
        "badge_bg": "#0C4A6E",
        "badge_fg": "#7DD3FC",
        "tooltip_bg": "#0B1220",
        "tooltip_fg": "#E0F2FE",
        "step_done_fg": "#38BDF8",
        "step_next_fg": "#E0F2FE",
        "step_idle_fg": "#64748B",
        "step_pill_bg": "#13203A",
        "step_pill_fg": "#E0F2FE",
        "step_pill_outline": "#1E3A5F",
    },
    "paper": {
        "name": "paper",
        "label": "纸感浅色",
        "background": "#F7F3EA",
        "surface": "#FFFDF8",
        "elevated": "#FFFFFF",
        "foreground": "#292524",
        "muted": "#78716C",
        "border": "#E7E0D4",
        "accent": "#B45309",
        "accent_on": "#FFFDF8",
        "danger": "#B91C1C",
        "danger_on": "#FFFDF8",
        "log_bg": "#FFFDF8",
        "log_fg": "#292524",
        "log_err": "#B91C1C",
        "tab_selected_bg": "#B45309",
        "tab_selected_fg": "#FFFDF8",
        "tab_bg": "#EDE6D8",
        "tab_fg": "#44403C",
        "entry_bg": "#FFFFFF",
        "entry_fg": "#292524",
        "select_bg": "#B45309",
        "select_fg": "#FFFDF8",
        "status_bg": "#EDE6D8",
        "status_fg": "#292524",
        "header_bg": "#F7F3EA",
        "badge_bg": "#FED7AA",
        "badge_fg": "#9A3412",
        "tooltip_bg": "#FFFDF8",
        "tooltip_fg": "#292524",
        "step_done_fg": "#B45309",
        "step_next_fg": "#292524",
        "step_idle_fg": "#A8A29E",
        "step_pill_bg": "#FFFDF8",
        "step_pill_fg": "#292524",
        "step_pill_outline": "#E7E0D4",
    },
    "contrast": {
        "name": "contrast",
        "label": "高对比",
        "background": "#000000",
        "surface": "#111111",
        "elevated": "#1A1A1A",
        "foreground": "#FFFFFF",
        "muted": "#D4D4D4",
        "border": "#525252",
        "accent": "#FACC15",
        "accent_on": "#000000",
        "danger": "#F87171",
        "danger_on": "#000000",
        "log_bg": "#000000",
        "log_fg": "#FFFFFF",
        "log_err": "#F87171",
        "tab_selected_bg": "#FACC15",
        "tab_selected_fg": "#000000",
        "tab_bg": "#222222",
        "tab_fg": "#F5F5F5",
        "entry_bg": "#000000",
        "entry_fg": "#FFFFFF",
        "select_bg": "#FACC15",
        "select_fg": "#000000",
        "status_bg": "#222222",
        "status_fg": "#FFFFFF",
        "header_bg": "#000000",
        "badge_bg": "#333333",
        "badge_fg": "#FACC15",
        "tooltip_bg": "#222222",
        "tooltip_fg": "#FFFFFF",
        "step_done_fg": "#FACC15",
        "step_next_fg": "#FFFFFF",
        "step_idle_fg": "#A3A3A3",
        "step_pill_bg": "#FFFFFF",
        "step_pill_fg": "#000000",
        "step_pill_outline": "#FFFFFF",
    },
}

# 运行时当前 palette（Tooltip 等无 root 引用的组件使用）
CURRENT_PAL = dict(THEMES["dark"])

VALID_MODES = tuple(THEME_ORDER)


def normalize_mode(mode) -> str:
    m = (mode or "").strip().lower()
    return m if m in VALID_MODES else "dark"


def theme_display_names() -> list:
    return [f"{THEMES[k]['label']} ({k})" for k in THEME_ORDER]


def label_to_mode(label_or_mode) -> str:
    """Combobox 显示名或 id → 模式 id"""
    s = (label_or_mode or "").strip()
    if s in VALID_MODES:
        return s
    for k in THEME_ORDER:
        if s == THEMES[k]["label"] or s.startswith(f"{THEMES[k]['label']} ("):
            return k
        if s.endswith(f"({k})"):
            return k
    return normalize_mode(s)


def get_palette(mode=None) -> dict:
    pal = dict(THEMES[normalize_mode(mode)])
    # 兼容旧 toggle 字段
    idx = THEME_ORDER.index(pal["name"])
    nxt = THEME_ORDER[(idx + 1) % len(THEME_ORDER)]
    pal["toggle_to"] = nxt
    pal["toggle_text"] = f"切到{THEMES[nxt]['label']}"
    return pal


def theme_toggle_text(mode=None) -> str:
    return get_palette(mode)["toggle_text"]


# ------------------------------------------------------------------ #
# 圆角按钮皮肤：Pillow 抗锯齿绘制（无 Pillow 时回退纯 tkinter 逐像素）  #
# 9 宫格拉伸 + 背景同色角，四态（正常/悬停/按下/禁用）                  #
# ------------------------------------------------------------------ #

try:
    from PIL import Image as _PILImage, ImageDraw as _PILDraw
    _PIL_OK = True
except Exception:                    # GUI 进程无 Pillow 时走纯 tk 回退
    _PIL_OK = False

_ROUND_CACHE: dict = {}
_ROUND_KEY = "#ff00ff"          # 纯 tk 回退用的透明键色

# 按钮三档自适应：字号 / 内边距 / 皮肤(宽倍数, 高附加值)，随窗口宽度换档。
# 皮肤刻意小：9 宫格只把中带拉伸，圆角区(=border)不拉伸，故小图无损。
_BUTTON_TIERS = {
    "s": {"size": 9,  "pad": (2, 1), "w": 0.6, "h_add": -6},
    "m": {"size": 10, "pad": (3, 1), "w": 0.7, "h_add": -6},
    "l": {"size": 11, "pad": (4, 2), "w": 0.8, "h_add": -4},
}


def button_tier_for(width) -> str:
    if width < 1000:
        return "s"
    if width < 1300:
        return "m"
    return "l"


def button_font(root) -> tuple:
    """当前档位对应的按钮/导航字号（元组字体）"""
    cache = _ROUND_CACHE.get(str(root)) or {}
    size = _BUTTON_TIERS[cache.get("tier") or "m"]["size"]
    return (UI_FONT[0], size)


def update_button_scale(root, width, mode=None):
    """窗口宽度变化时换档；档位没变不做任何事，变了全量重刷返回 True"""
    tier = button_tier_for(width)
    cache = _ROUND_CACHE.get(str(root))
    if cache is not None and cache.get("tier") == tier:
        return False
    if cache is not None:
        cache["tier"] = tier
    apply_ttk_theme(root, mode)
    return True


def _hex_rgb(c: str):
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def _rgb_hex(rgb) -> str:
    return "#{:02x}{:02x}{:02x}".format(
        *(max(0, min(255, int(v))) for v in rgb))


def _mix(c1: str, c2: str, t: float) -> str:
    a, b = _hex_rgb(c1), _hex_rgb(c2)
    return _rgb_hex([a[i] + (b[i] - a[i]) * t for i in range(3)])


def _rounded_inside(x, y, w, h, r) -> bool:
    if r <= x < w - r or r <= y < h - r:
        return True
    cx = r if x < r else w - 1 - r
    cy = r if y < r else h - 1 - r
    return (x - cx) ** 2 + (y - cy) ** 2 <= r * r


def _paint_round(photo, dims, fill: str, outline: str, corner: str,
                 root=None):
    """把圆角矩形重绘进已存在的 PhotoImage（dims=(w, h, r)）。

    圆角外的像素直接画成页面背景色 corner：ttk 透明角会透出控件自身
    background（被 label 底色设置占用），画背景色才能真正『圆』起来。
    """
    w, h, r = dims
    if _PIL_OK:
        import io
        ss = 4                                  # 4 倍超采样 → 抗锯齿圆角
        img = _PILImage.new("RGB", (w * ss, h * ss), corner)
        d = _PILDraw.Draw(img)
        d.rounded_rectangle([0, 0, w * ss - 1, h * ss - 1], radius=r * ss,
                            fill=fill, outline=outline or None,
                            width=2 * ss if outline else 0)
        # PIL 图 → PPM 字节 → 直接写进常驻命名照片（-format PPM 解析）
        buf = io.BytesIO()
        img.resize((w, h), _PILImage.LANCZOS).save(buf, format="PPM")
        photo.tk.call(str(photo), "put", buf.getvalue(),
                      "-format", "PPM", "-to", "0", "0", str(w), str(h))
        return
    for y in range(h):
        row = []
        for x in range(w):
            if not _rounded_inside(x, y, w, h, r):
                row.append(corner)
            elif outline and not _rounded_inside(
                    x + 1, y + 1, w - 2, h - 2, max(0, r - 1)):
                row.append(outline)
            else:
                row.append(fill)
        photo.put("{" + " ".join(row) + "}", to=(0, y, w, y + 1))


def _state_colors(base: str, outline: str, fg: str, bg: str) -> dict:
    """四态配色：hover/按下朝文字色混合，禁用朝背景色压平"""
    return {
        "n": (_mix(base, fg, 0.0), _mix(outline, fg, 0.12)),
        "a": (_mix(base, fg, 0.10), _mix(outline, fg, 0.20)),
        "p": (_mix(base, fg, 0.20), _mix(outline, fg, 0.28)),
        "d": (_mix(base, bg, 0.55), _mix(outline, bg, 0.55)),
    }


def _setup_rounded_buttons(root, pal: dict, style):
    """为 TButton / Accent.TButton / Danger.TButton 换圆角皮肤"""
    fg, bg = pal["foreground"], pal["background"]
    kinds = {
        "Plain": (pal["elevated"], pal["border"]),
        "Accent": (pal["accent"], pal["accent"]),
        "Danger": (pal["danger"], pal["danger"]),
    }
    elem_of = {
        "Plain": "Rounded.TButton.button",
        "Accent": "Rounded.Accent.button",
        "Danger": "Rounded.Danger.button",
    }
    style_of = {
        "Plain": "TButton",
        "Accent": "Accent.TButton",
        "Danger": "Danger.TButton",
    }

    cache = _ROUND_CACHE.get(str(root))
    if cache is None:
        cache = {"photos": {}, "tier": None, "dims": None, "retired": []}
        _ROUND_CACHE[str(root)] = cache

    # 当前档位决定字号/内边距/皮肤尺寸（窗口自适应三档）
    tier = cache.get("tier") or "m"
    t = _BUTTON_TIERS[tier]
    font = (UI_FONT[0], t["size"])
    lh = tkfont.Font(font=font).metrics("linespace")
    dims = (int(lh * t["w"]), lh + t["h_add"], (lh + t["h_add"]) // 2 - 2)

    if cache.get("dims") != dims:
        cache["dims"] = dims
        # 换档重建皮肤图：旧图对象退役保留（GC 会连同同名 Tk 图一起删）
        for kind in kinds:
            for st in ("n", "a", "p", "d"):
                key = (kind, st)
                if key in cache["photos"]:
                    old = cache["photos"][key]
                    cache["retired"].append(old)
                    root.tk.call("image", "delete", str(old))
                cache["photos"][key] = tk.PhotoImage(
                    name=f"rb_{kind}_{st}_{id(root)}", master=root)

    # 每档独立的圆角元素（border 随圆角半径变化），layout 指向当前档
    for kind in kinds:
        elem = f"{elem_of[kind]}.{tier}"
        if elem not in cache.setdefault("elements", set()):
            p = cache["photos"]
            style.element_create(
                elem, "image", p[(kind, "n")],
                ("active", p[(kind, "a")]),
                ("pressed", p[(kind, "p")]),
                ("disabled", p[(kind, "d")]),
                border=(dims[2],) * 4)
            cache["elements"].add(elem)
        style.layout(style_of[kind], [
            (elem, {"sticky": "nswe", "children": [
                ("Button.padding", {"sticky": "nswe", "children": [
                    ("Button.label", {"sticky": "nswe"})]})]})])
    for kind in kinds:
        style.configure(style_of[kind], font=font, padding=t["pad"])

    # 按当前主题重绘皮肤；label 底色与皮肤同色才不会露出直角矩形
    for kind, (base, outl) in kinds.items():
        cols = _state_colors(base, outl, fg, bg)
        for st in ("n", "a", "p", "d"):
            f2, o2 = cols[st]
            _paint_round(cache["photos"][(kind, st)], dims, f2, o2, bg,
                         root=root)
        style.configure(style_of[kind], background=cols["n"][0])
        style.map(style_of[kind],
                  background=[("active", cols["a"][0]),
                              ("pressed", cols["p"][0]),
                              ("disabled", cols["d"][0])])


def apply_ttk_theme(root: tk.Misc, mode=None) -> dict:
    """把 palette 应用到 root 及 ttk.Style；返回当前 palette。"""
    global CURRENT_PAL
    pal = get_palette(mode)
    CURRENT_PAL = dict(pal)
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

    _setup_rounded_buttons(root, pal, style)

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

    style.configure("TNotebook", background=bg, bordercolor=border,
                    tabmargins=(0, 0, 0, 0))
    # 原生页签条隐藏：由 SegmentedBar 分段选择器接管（ui-polish）
    style.layout("TNotebook.Tab", [])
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
    """Windows 10/11：尽量同步标题栏深浅色；失败则忽略。"""
    try:
        import ctypes
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
        if not hwnd:
            return
        DWMWA_USE_IMMERSIVE_DARK_MODE = 20
        value = ctypes.c_int(1 if dark else 0)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(
            hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE,
            ctypes.byref(value), ctypes.sizeof(value))
    except Exception:
        pass


def is_dark_palette(mode_or_pal=None) -> bool:
    """按背景亮度判断是否深色主题（midnight/contrast 等也算深色）。"""
    pal = mode_or_pal if isinstance(mode_or_pal, dict) else get_palette(mode_or_pal)
    bg = str(pal.get("background", "#0F172A")).lstrip("#")
    if len(bg) >= 6:
        try:
            r, g, b = int(bg[0:2], 16), int(bg[2:4], 16), int(bg[4:6], 16)
            return (0.299 * r + 0.587 * g + 0.114 * b) < 128
        except ValueError:
            pass
    return pal.get("name") in ("dark", "midnight", "contrast")
