#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""YOLO 数据集工具箱 — Qt 主题层（5 套配色 + QSS 生成 + 三档字号）。

对应旧 tkinter 版 ui_theme.py：palette 字典保持同名同值，
QSS 替代 ttk style，圆角按钮/胶囊/分段条由 QSS 原生实现。
"""

from __future__ import annotations

import hashlib
import os
import struct
import tempfile
import zlib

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
        "header_bg": "#0B1220",
        "badge_bg": "#334155",
        "badge_fg": "#22C55E",
        "tooltip_bg": "#1B2336",
        "tooltip_fg": "#F8FAFC",
        "step_done_fg": "#22C55E",
        "step_next_fg": "#F8FAFC",
        "step_idle_fg": "#94A3B8",
        "step_pill_bg": "#1E293B",
        "step_pill_fg": "#F8FAFC",
        "step_pill_outline": "#475569",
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
        "header_bg": "#FFFFFF",
        "badge_bg": "#D1FAE5",
        "badge_fg": "#047857",
        "tooltip_bg": "#FFFFFF",
        "tooltip_fg": "#0F172A",
        "step_done_fg": "#059669",
        "step_next_fg": "#0F172A",
        "step_idle_fg": "#94A3B8",
        "step_pill_bg": "#FFFFFF",
        "step_pill_fg": "#0F172A",
        "step_pill_outline": "#E2E8F0",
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
        "header_bg": "#01040F",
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
        "label": "海报暖色",
        "background": "#F5F0E6",
        "surface": "#FFFFFF",
        "elevated": "#FFFFFF",
        "foreground": "#26221D",
        "muted": "#8C8272",
        "border": "#E2D9C8",
        "accent": "#C05A2B",
        "accent_on": "#FFF8EE",
        "danger": "#B3402F",
        "danger_on": "#FFF8EE",
        "btn_primary_bg": "#1E8A5C",
        "btn_primary_fg": "#FFFFFF",
        "btn_danger_bg": "#E68A92",
        "btn_danger_fg": "#6E2B2B",
        "log_bg": "#FBF7EE",
        "log_fg": "#26221D",
        "log_err": "#B3402F",
        "tab_selected_bg": "#C05A2B",
        "tab_selected_fg": "#FFF8EE",
        "tab_bg": "#EAE3D1",
        "tab_fg": "#5C5346",
        "entry_bg": "#FFFFFF",
        "entry_fg": "#26221D",
        "select_bg": "#C05A2B",
        "select_fg": "#FFF8EE",
        "status_bg": "#EAE3D1",
        "status_fg": "#26221D",
        "header_bg": "#F5F0E6",
        "badge_bg": "#E6EC8C",
        "badge_fg": "#4C4A22",
        "tooltip_bg": "#FFFFFF",
        "tooltip_fg": "#26221D",
        "step_done_fg": "#C05A2B",
        "step_next_fg": "#26221D",
        "step_idle_fg": "#A2957F",
        "step_pill_bg": "#FFFFFF",
        "step_pill_fg": "#26221D",
        "step_pill_outline": "#E2D9C8",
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

VALID_MODES = tuple(THEME_ORDER)

# 三档字号（窗口宽度自适应）。按钮为方角圆角矩形（btn_r），非胶囊
TIER_FONTS = {
    "s": {"base": 9, "title": 12, "badge": 8, "btn_r": 7, "btn_pad": "4px 10px",
          "page": 16},
    "m": {"base": 10, "title": 13, "badge": 9, "btn_r": 8, "btn_pad": "6px 14px",
          "page": 18},
    "l": {"base": 11, "title": 15, "badge": 9, "btn_r": 10, "btn_pad": "8px 18px",
          "page": 21},
}


def normalize_mode(mode) -> str:
    m = (mode or "dark").strip().lower()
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
    idx = THEME_ORDER.index(pal["name"])
    nxt = THEME_ORDER[(idx + 1) % len(THEME_ORDER)]
    pal["toggle_to"] = nxt
    pal["toggle_text"] = f"切到{THEMES[nxt]['label']}"
    return pal


def tier_for(width: int) -> str:
    if width < 1000:
        return "s"
    if width < 1300:
        return "m"
    return "l"


def is_dark_palette(mode_or_pal=None) -> bool:
    pal = mode_or_pal if isinstance(mode_or_pal, dict) else get_palette(mode_or_pal)
    bg = str(pal.get("background", "#0F172A")).lstrip("#")
    if len(bg) >= 6:
        try:
            r, g, b = int(bg[0:2], 16), int(bg[2:4], 16), int(bg[4:6], 16)
            return (0.299 * r + 0.587 * g + 0.114 * b) < 128
        except ValueError:
            pass
    return pal.get("name") in ("dark", "midnight", "contrast")


def try_dark_titlebar(widget, dark: bool) -> None:
    """Windows 10/11：同步标题栏深浅色；失败则忽略。"""
    try:
        import ctypes
        hwnd = int(widget.winId())
        if not hwnd:
            return
        DWMWA_USE_IMMERSIVE_DARK_MODE = 20
        value = ctypes.c_int(1 if dark else 0)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(
            hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE,
            ctypes.byref(value), ctypes.sizeof(value))
    except Exception:
        pass


def make_icon(kind: str, color: str, size: int = 20):
    """程序化画线性图标（跟随主题色），返回 QIcon。需在 QApplication 创建后调用。"""
    import math

    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    c = QColor(color)
    u = size / 20.0
    pen = QPen(c, max(1.4, 1.7 * u))
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)

    if kind == "folder":
        path = QPainterPath()
        path.moveTo(2.5 * u, 16.5 * u)
        path.lineTo(2.5 * u, 4.5 * u)
        path.lineTo(8.5 * u, 4.5 * u)
        path.lineTo(10.6 * u, 6.8 * u)
        path.lineTo(17.5 * u, 6.8 * u)
        path.lineTo(17.5 * u, 16.5 * u)
        path.closeSubpath()
        p.drawPath(path)
    elif kind == "box":
        p.drawRoundedRect(QRectF(3 * u, 5 * u, 14 * u, 11 * u), 1.5 * u, 1.5 * u)
        p.drawLine(QPointF(3 * u, 9.6 * u), QPointF(17 * u, 9.6 * u))
        p.drawLine(QPointF(8.5 * u, 12.6 * u), QPointF(11.5 * u, 12.6 * u))
    elif kind == "chart":
        p.drawLine(QPointF(3.5 * u, 3.5 * u), QPointF(3.5 * u, 16.5 * u))
        p.drawLine(QPointF(3.5 * u, 16.5 * u), QPointF(17.5 * u, 16.5 * u))
        p.drawLine(QPointF(7.5 * u, 14 * u), QPointF(7.5 * u, 11 * u))
        p.drawLine(QPointF(11.5 * u, 14 * u), QPointF(11.5 * u, 8 * u))
        p.drawLine(QPointF(15.5 * u, 14 * u), QPointF(15.5 * u, 10 * u))
    elif kind == "refresh":
        rect = QRectF(3.8 * u, 3.8 * u, 12.4 * u, 12.4 * u)
        p.drawArc(rect, 60 * 16, 295 * 16)
        cx, cy, r = 10 * u, 10 * u, 6.2 * u
        ang = math.radians(60)
        px = cx + r * math.cos(ang)
        py = cy - r * math.sin(ang)
        tri = QPainterPath()
        tri.moveTo(px + 2.4 * u, py - 2.4 * u)
        tri.lineTo(px + 2.4 * u, py + 2.2 * u)
        tri.lineTo(px - 1.8 * u, py - 0.2 * u)
        tri.closeSubpath()
        p.fillPath(tri, c)
    elif kind == "stop":
        p.setBrush(c)
        p.drawRoundedRect(QRectF(5.5 * u, 5.5 * u, 9 * u, 9 * u), 2 * u, 2 * u)
    else:
        p.drawEllipse(QRectF(4 * u, 4 * u, 12 * u, 12 * u))
    p.end()
    return QIcon(pm)


def arrow_image(color: str, up: bool = False) -> str:
    """生成微型三角 PNG（Qt6 QSS 边框画不出三角，只能用图片），返回路径。"""
    key = hashlib.md5(f"{color}|{up}".encode()).hexdigest()[:10]
    path = os.path.join(tempfile.gettempdir(), f"yolo_tool_arrow_{key}.png")
    if os.path.isfile(path):
        return path.replace("\\", "/")
    c = color.lstrip("#")
    r, g, b = int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
    w, h = 12, 8
    rows = b""
    for y in range(h):
        # 下三角：顶宽底尖；上三角反过来
        half = ((y + 1) if up else (h - y)) * (w / 2.0) / h
        row = bytearray([0])  # PNG filter: None
        for x in range(w):
            if abs((x + 0.5) - w / 2.0) <= half:
                row += bytes((r, g, b, 255))
            else:
                row += bytes((0, 0, 0, 0))
        rows += bytes(row)

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(rows))
    png += chunk(b"IEND", b"")
    try:
        with open(path, "wb") as f:
            f.write(png)
    except Exception:
        return ""
    return path.replace("\\", "/")


def build_qss(pal: dict, tier: str = "m") -> str:
    """整套 QSS：按钮圆角胶囊、输入框、分组框、日志、进度条、滚动条等。"""
    f = TIER_FONTS.get(tier, TIER_FONTS["m"])
    base, title, badge, page = f["base"], f["title"], f["badge"], f["page"]
    r = f["btn_r"]            # 按钮圆角（方角圆角矩形，非胶囊）
    pad = f["btn_pad"]
    bg, fg = pal["background"], pal["foreground"]
    arrow_down = arrow_image(fg) or "none"
    arrow_up = arrow_image(fg, up=True) or "none"
    surf, elev, muted, border = pal["surface"], pal["elevated"], pal["muted"], pal["border"]
    accent, accent_on = pal["accent"], pal["accent_on"]
    danger, danger_on = pal["danger"], pal["danger_on"]
    entry_bg, entry_fg = pal["entry_bg"], pal["entry_fg"]
    select_bg, select_fg = pal["select_bg"], pal["select_fg"]
    # 动作按钮可独立于强调色（海报风：主按钮绿 / 停止粉）；缺省跟随 accent/danger
    pbg = pal.get("btn_primary_bg", accent)
    pfg = pal.get("btn_primary_fg", accent_on)
    dbg = pal.get("btn_danger_bg", danger)
    dfg = pal.get("btn_danger_fg", danger_on)
    return f"""
* {{
    font-family: "Microsoft YaHei UI";
    font-size: {base}pt;
}}
QMainWindow, QDialog {{
    background: {bg};
    color: {fg};
}}
QWidget {{
    color: {fg};
}}
QLabel {{
    background: transparent;
    color: {fg};
}}
QLabel[kind="muted"] {{ color: {muted}; }}
QLabel[kind="info"]   {{ color: {accent}; }}
QLabel[kind="warn"]   {{ color: {danger}; }}
QLabel[kind="title"] {{
    font-size: {title}pt;
    font-weight: bold;
    color: {fg};
}}
QLabel[kind="pagetitle"] {{
    font-size: {page}pt;
    font-weight: bold;
    color: {fg};
    background: transparent;
}}
QLabel[kind="badge"] {{
    background: {pal["badge_bg"]};
    color: {pal["badge_fg"]};
    border-radius: 4px;
    padding: 1px 6px;
    font-size: {badge}pt;
}}
QLabel[kind="status"] {{
    background: {pal["status_bg"]};
    color: {pal["status_fg"]};
    padding: 4px 8px;
}}
QFrame#header {{
    background: {pal["header_bg"]};
}}
QPushButton {{
    background: {elev};
    color: {fg};
    border: 1px solid {border};
    border-radius: {r}px;
    padding: {pad};
}}
QPushButton:hover  {{ background: {surf}; }}
QPushButton:pressed {{ background: {bg}; }}
QPushButton:disabled {{
    background: {bg};
    color: {muted};
    border-color: {border};
}}
QPushButton[kind="primary"] {{
    background: {pbg};
    color: {pfg};
    border: 1px solid {pbg};
    font-weight: bold;
}}
QPushButton[kind="primary"]:hover  {{ background: {pbg}; }}
QPushButton[kind="primary"]:pressed {{ background: {pbg}; }}
QPushButton[kind="primary"]:disabled {{
    background: {elev};
    color: {muted};
    border-color: {border};
    font-weight: normal;
}}
QPushButton[kind="danger"] {{
    background: {dbg};
    color: {dfg};
    border: 1px solid {dbg};
    font-weight: bold;
}}
QPushButton[kind="danger"]:hover  {{ background: {dbg}; }}
QPushButton[kind="danger"]:pressed {{ background: {dbg}; }}
QPushButton[kind="danger"]:disabled {{
    background: {elev};
    color: {muted};
    border-color: {border};
    font-weight: normal;
}}
QPushButton#qa {{
    padding: 0;
    border-radius: 21px;
}}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit, QPlainTextEdit {{
    background: {entry_bg};
    color: {entry_fg};
    border: 1px solid {border};
    border-radius: 4px;
    padding: 3px 6px;
    selection-background-color: {select_bg};
    selection-color: {select_fg};
}}
QComboBox::drop-down {{
    border: none;
    background: transparent;
    width: 22px;
}}
QComboBox::down-arrow {{
    image: url({arrow_down});
    width: 12px;
    height: 8px;
    margin-right: 8px;
}}
QSpinBox::up-button, QDoubleSpinBox::up-button {{
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 20px;
    background: {elev};
    border-left: 1px solid {border};
    border-bottom: 1px solid {border};
    border-top-right-radius: 3px;
}}
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: padding;
    subcontrol-position: bottom right;
    width: 20px;
    background: {elev};
    border-left: 1px solid {border};
    border-bottom-right-radius: 3px;
}}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    image: url({arrow_up});
    width: 10px;
    height: 6px;
}}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    image: url({arrow_down});
    width: 10px;
    height: 6px;
}}
QComboBox QAbstractItemView {{
    background: {entry_bg};
    color: {entry_fg};
    border: 1px solid {border};
    selection-background-color: {select_bg};
    selection-color: {select_fg};
    outline: none;
}}
QCheckBox, QRadioButton {{
    background: transparent;
    color: {fg};
    spacing: 6px;
}}
QCheckBox:disabled, QRadioButton:disabled {{ color: {muted}; }}
QCheckBox::indicator:unchecked {{
    border: 1px solid {muted};
    border-radius: 3px;
    background: {entry_bg};
}}
QCheckBox::indicator:unchecked:hover {{ border-color: {accent}; }}
QCheckBox::indicator:unchecked:disabled {{ border-color: {border}; }}
QGroupBox {{
    border: 1px solid {border};
    border-radius: 6px;
    margin-top: 12px;
    padding-top: 6px;
    background: {bg};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 8px;
    padding: 0 4px;
    color: {muted};
}}
QTabWidget::pane {{
    border: none;
    background: {bg};
}}
QScrollArea {{
    background: {bg};
    border: none;
}}
QScrollArea > QWidget > QWidget {{
    background: {bg};
}}
QTabBar::tab {{
    width: 0;
    height: 0;
    margin: 0;
    padding: 0;
}}
QTabBar#classicPreprocessTabs::tab {{
    width: 64px;
    height: 24px;
    padding: 4px 3px;
    margin: 0 1px 4px 0;
    border: 1px solid {border};
    border-radius: 4px;
    background: {surf};
    color: {fg};
}}
QTabBar#classicPreprocessTabs::tab:selected {{
    background: {select_bg};
    color: {select_fg};
    border-color: {accent};
}}
QTabBar#classicPreprocessTabs::tab:disabled {{
    color: {muted};
    background: {bg};
}}
QSpinBox[classicParameter="true"]:disabled,
QDoubleSpinBox[classicParameter="true"]:disabled,
QComboBox[classicParameter="true"]:disabled,
QCheckBox[classicParameter="true"]:disabled {{
    color: {muted};
}}
QTextEdit#logbox {{
    background: {pal["log_bg"]};
    color: {pal["log_fg"]};
    border: 1px solid {border};
    border-radius: 4px;
    font-family: "Consolas", "Microsoft YaHei UI";
    font-size: 10pt;
}}
QProgressBar {{
    background: {surf};
    border: none;
    height: 12px;
    text-align: center;
    color: {fg};
    font-size: {max(badge, 8)}pt;
}}
QProgressBar::chunk {{
    background: {accent};
}}
QTableWidget, QTreeWidget {{
    background: {surf};
    alternate-background-color: {pal['tab_bg']};
    color: {fg};
    border: 1px solid {border};
    gridline-color: {border};
    selection-background-color: {select_bg};
    selection-color: {select_fg};
}}
QListWidget {{
    background: {surf};
    color: {fg};
    border: 1px solid {border};
    selection-background-color: {select_bg};
    selection-color: {select_fg};
}}
QHeaderView::section {{
    background: {elev};
    color: {fg};
    border: none;
    border-right: 1px solid {border};
    padding: 4px;
}}
QScrollBar:vertical {{
    background: {bg};
    width: 12px;
    margin: 0;
}}
QScrollBar::handle:vertical {{
    background: {border};
    border-radius: 6px;
    min-height: 24px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}
QScrollBar:horizontal {{
    background: {bg};
    height: 12px;
    margin: 0;
}}
QScrollBar::handle:horizontal {{
    background: {border};
    border-radius: 6px;
    min-width: 24px;
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0;
}}
QToolTip {{
    background: {pal["tooltip_bg"]};
    color: {pal["tooltip_fg"]};
    border: 1px solid {border};
    padding: 8px 10px;
    font-size: {base}pt;
}}
"""


def chip_style(pal: dict, tier: str, selected: bool, fg: str) -> str:
    """步骤项样式：未选中透明文字，当前项 = 白色圆角卡片（细边框，小圆角）。"""
    f = TIER_FONTS.get(tier, TIER_FONTS["m"])
    if selected:
        return (
            f"QPushButton {{ background: {pal['step_pill_bg']}; color: {fg};"
            f" border: 1px solid {pal['step_pill_outline']};"
            f" border-radius: 6px; padding: 4px 12px; font-size: {f['base']}pt; }}"
        )
    return (
        f"QPushButton {{ background: transparent; color: {fg};"
        f" border: 1px solid transparent;"
        f" border-radius: 6px; padding: 4px 12px; font-size: {f['base']}pt; }}"
        f"QPushButton:hover {{ background: {pal['step_pill_bg']}; }}"
    )


def seg_style(pal: dict, tier: str, selected: bool) -> str:
    """分段条单段样式：当前项 = 通栏高度的方块色块（直角，非胶囊）。"""
    f = TIER_FONTS.get(tier, TIER_FONTS["m"])
    bg = pal["tab_selected_bg"] if selected else "transparent"
    fg = pal["tab_selected_fg"] if selected else pal["tab_fg"]
    hover = bg if selected else pal["elevated"]
    return (
        f"QPushButton {{ background: {bg}; color: {fg}; border: none;"
        f" border-radius: 1px; padding: 7px 10px; font-size: {f['base']}pt; }}"
        f"QPushButton:hover {{ background: {hover}; }}"
    )


def metric_card(pal: dict, label, value, badge=None, tone: str = "normal"):
    """指标卡片（方案02 大数字卡）：小标签 + 大数字 + 可选胶囊徽标。

    tone: normal=前景色 / accent=强调色 / warn=危险色 / muted=弱化色
    """
    from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout

    pal = pal or {}
    surface = pal.get("surface", "#FFFFFF")
    border = pal.get("border", "#E2E8F0")
    muted = pal.get("muted", "#666666")
    fg = pal.get("foreground", "#000000")
    tone_color = {
        "accent": pal.get("accent", fg),
        "warn": pal.get("danger", fg),
        "muted": muted,
    }.get(tone, fg)

    card = QFrame()
    card.setObjectName("metric")
    card.setStyleSheet(
        f"QFrame#metric {{ background: {surface}; border: 1px solid {border};"
        f" border-radius: 10px; }}"
        f"QFrame#metric QLabel {{ background: transparent; border: none; }}")
    v = QVBoxLayout(card)
    v.setContentsMargins(12, 8, 12, 10)
    v.setSpacing(2)

    top = QHBoxLayout()
    lb = QLabel(str(label))
    lb.setStyleSheet(f"color: {muted}; font-size: 9pt;")
    top.addWidget(lb)
    top.addStretch(1)
    if badge:
        bd = QLabel(str(badge))
        bd.setStyleSheet(
            f"background: {pal.get('badge_bg', '#EEEEEE')};"
            f" color: {pal.get('badge_fg', fg)}; border-radius: 8px;"
            f" padding: 1px 8px; font-size: 8pt;")
        top.addWidget(bd)
    v.addLayout(top)

    val = QLabel(str(value))
    val.setStyleSheet(
        f"color: {tone_color}; font-size: 20pt; font-weight: bold;")
    v.addWidget(val)
    return card
