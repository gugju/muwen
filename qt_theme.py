#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Shared desktop and browser colors, widget rules and vector icons."""
from __future__ import annotations

import hashlib
import os
import struct
import tempfile
import zlib

import json
from pathlib import Path

THEMES = json.loads((Path(__file__).with_name("web_console") / "themes.json").read_text("utf8"))
THEMES["system"] = {"label": "跟随系统"}
THEME_ORDER = tuple(THEMES)

VALID_MODES = tuple(THEME_ORDER)

TIER_FONTS = {
    "s": dict(base=9, title=11, badge=8, btn_r=6, btn_pad="4px 9px", page=14),
    "m": dict(base=10, title=13, badge=9, btn_r=6, btn_pad="6px 12px", page=16),
    "l": dict(base=11, title=14, badge=10, btn_r=6, btn_pad="7px 14px", page=18),
}


def normalize_mode(mode) -> str:
    m = (mode or "dark").strip().lower()
    return m if m in VALID_MODES else "dark"


def theme_display_names() -> list:
    return [THEMES[k]["label"] for k in THEME_ORDER]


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
    return {"深色专业": "dark", "浅色简洁": "light", "午夜蓝": "midnight",
            "海报暖色": "paper"}.get(s, normalize_mode(s))


def system_mode():
    from PySide6.QtGui import QGuiApplication
    if os.name == "nt":
        import winreg
        try:
            key = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as settings:
                return "light" if winreg.QueryValueEx(settings, "AppsUseLightTheme")[0] else "dark"
        except OSError:
            pass
    app = QGuiApplication.instance()
    return "light" if app and app.palette().window().color().lightness() > 127 else "dark"


def get_palette(mode=None) -> dict:
    name = normalize_mode(mode)
    source = system_mode() if name == "system" else name
    pal = dict(THEMES[source], name=name, resolved=source, label=THEMES[name]["label"])
    for key, roles in {
        "background": "log_bg entry_bg",
        "foreground": "log_fg entry_fg step_next_fg tooltip_fg tab_fg",
        "surface": "header_bg status_bg",
        "elevated": "tooltip_bg tab_bg",
        "error": "log_err",
        "focus": "tab_selected_fg badge_fg step_pill_fg step_pill_outline",
        "tint": "tab_selected_bg badge_bg step_pill_bg",
        "accent": "select_bg", "accent_on": "select_fg",
        "success": "step_done_fg", "muted": "step_idle_fg status_fg",
    }.items():
        pal.update(dict.fromkeys(roles.split(), pal[key]))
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

    paths = {
        "logo": "M3 8V3h5m4 0h5v5m0 4v5h-5m-4 0H3v-5m3 1 3-4 2 2 3-4",
        "home": "M3 3h5v5H3zM12 3h5v5h-5zM3 12h5v5H3zM12 12h5v5h-5z",
        "dataset": "M2 6l8-4 8 4-8 4zM2 10l8 4 8-4M2 14l8 4 8-4",
        "train": "M5 3l12 7-12 7z",
        "live": "M2 4h16v12H2zM8 8l4 2-4 2z",
        "classic": "M3 5h14M3 10h14M3 15h14M7 3v4m6 1v4m-6 1v4",
        "deploy": "M3 13v4h14v-4M10 13V3M5 8l5-5 5 5",
        "monitor": "M2 3v14h16M5 13l4-5 3 2 5-6",
        "edit": "M3 17l4-1L17 6l-3-3L4 13zM11 6l3 3",
        "back": "M12 4l-6 6 6 6",
        "next": "M8 4l6 6-6 6",
    }
    if kind in paths:
        from PySide6.QtSvg import QSvgRenderer
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20">'
               f'<path d="{paths[kind]}" fill="none" stroke="{color}" stroke-width="1.6" '
               'stroke-linejoin="round" stroke-linecap="round"/></svg>')
        pm = QPixmap(size*2, size*2)
        pm.fill(Qt.transparent)
        painter = QPainter(pm)
        QSvgRenderer(svg.encode()).render(painter)
        painter.end()
        pm.setDevicePixelRatio(2)
        return QIcon(pm)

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
QLabel[kind="info"]   {{ color: {pal['focus']}; }}
QLabel[kind="compare"] {{ color: {pal['compare']}; }}
QLabel[kind="success"] {{ color: {pal['success']}; }}
QLabel[kind="error"] {{ color: {pal['error']}; }}
QLabel[kind="number"] {{ font: bold {page}pt "Consolas"; color: {fg}; }}
QLabel[kind="section"] {{ font-size: {base+1}pt; font-weight: bold; }}
QFrame#panel {{ background: {surf}; border-radius: 10px; }}
QFrame#header {{ border-bottom: 1px solid {border}; }}
QAbstractItemView::item:hover {{ background:{pal['tint']}; color:{pal['focus']}; }}
QPushButton:focus, QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus,
QComboBox:focus, QTextEdit:focus, QPlainTextEdit:focus {{ border-color:{pal['focus']}; }}
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{ color:{muted}; }}
QPushButton:checked {{ background:{pal['tint']}; color:{pal['focus']}; border-color:{pal['focus']}; }}
QLabel[kind="warn"]   {{ color: {pal['warning']}; }}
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
QPushButton:hover  {{ background: {pal['tint']}; border-color:{pal['focus']}; }}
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
QPushButton[kind="primary"]:hover, QPushButton[kind="primary"]:focus {{ border-color:{fg}; }}
QPushButton[kind="primary"]:pressed {{ background:{pal['tint']}; color:{pal['focus']}; }}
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
QPushButton[kind="danger"]:hover, QPushButton[kind="danger"]:focus {{ border-color:{fg}; }}
QPushButton[kind="danger"]:pressed {{ background:{pal['tint']}; color:{pal['focus']}; }}
QPushButton[kind="danger"]:disabled {{
    background: {elev};
    color: {muted};
    border-color: {border};
    font-weight: normal;
}}
QPushButton#qa {{
    padding: 0;
    border-radius: 6px;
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
    background: {surf};
    border: 1px solid {border};
    border-radius: 10px;
    margin-top: 8px;
    padding-top: 24px;
}}
QGroupBox::title {{
    subcontrol-origin: padding;
    subcontrol-position: top left;
    top: 7px;
    left: 10px;
    font-weight: bold;
    color: {fg};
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
QTextEdit#logbox, QPlainTextEdit#logbox {{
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
    background: {pal["focus"]};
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
    """Step highlight independent of the primary action."""
    f = TIER_FONTS.get(tier, TIER_FONTS["m"])
    bg = pal["tab_selected_bg"] if selected else "transparent"
    fg = pal["tab_selected_fg"] if selected else pal["tab_fg"]
    hover = bg if selected else pal["elevated"]
    return (
        f"QPushButton {{ background: {bg}; color: {fg}; border: none;"
        f" border-radius: 6px; padding: 8px 4px; font-size: {f['base']}pt; }}"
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
        "accent": pal.get("focus", fg),
        "warn": pal.get("warning", fg),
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
