#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""训练可观测性：Qt 横向条形对比图 + 明细表（替代 tkinter Canvas 版）。"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (QDialog, QFrame, QHBoxLayout, QLabel,
                               QHeaderView, QPushButton, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

try:
    import qt_theme
    FONT_FAMILY = "Microsoft YaHei UI"
    MONO_FAMILY = "Consolas"
except Exception:  # pragma: no cover
    FONT_FAMILY = "Microsoft YaHei UI"
    MONO_FAMILY = "Consolas"


class MetricBarChart(QWidget):
    """单指标横向条形图：模型名 + 数值标注；主题色由 palette 注入。"""

    def __init__(self, title="", height=120, parent=None):
        super().__init__(parent)
        self.title = title
        self.rows = []
        self.metric_key = "map50"
        self.metric_label = "mAP50"
        self.pal = {
            "background": "#0F172A",
            "foreground": "#F8FAFC",
            "muted": "#94A3B8",
            "accent": "#22C55E",
            "border": "#475569",
            "surface": "#1B2336",
        }
        self.setMinimumHeight(height)

    def apply_palette(self, pal: dict):
        if pal:
            self.pal.update(pal)
        self.update()

    def set_data(self, rows, metric_key, metric_label, pal=None):
        self.rows = list(rows or [])
        self.metric_key = metric_key
        self.metric_label = metric_label
        if pal:
            self.pal.update(pal)
        self.update()

    def _metric_of(self, row):
        v = row.get(self.metric_key)
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        bg = QColor(self.pal.get("background", "#0F172A"))
        fg = QColor(self.pal.get("foreground", "#F8FAFC"))
        muted = QColor(self.pal.get("muted", "#94A3B8"))
        accent = QColor(self.pal.get("accent", "#22C55E"))
        border = QColor(self.pal.get("border", "#475569"))
        surface = QColor(self.pal.get("surface", "#1B2336"))
        p.fillRect(self.rect(), bg)

        p.setPen(fg)
        f = QFont(FONT_FAMILY, 10)
        f.setBold(True)
        p.setFont(f)
        p.drawText(8, 8, w - 16, 22, Qt.AlignLeft | Qt.AlignVCenter,
                   self.title or self.metric_label)

        if not self.rows:
            p.setPen(muted)
            p.setFont(QFont(FONT_FAMILY, 10))
            p.drawText(self.rect(), Qt.AlignCenter, "暂无可对比数据")
            p.end()
            return

        valid = [(r, self._metric_of(r)) for r in self.rows]
        vals = [v for _, v in valid if v is not None]
        max_v = max(vals) if vals else 0.0
        if max_v <= 0:
            max_v = 1.0

        pad_top = 28
        pad_left = 100
        pad_right = 56
        row_h = max(22, min(36, (h - pad_top - 8) // max(len(self.rows), 1)))
        bar_max_w = max(40, w - pad_left - pad_right)
        p.setFont(QFont(FONT_FAMILY, 9))

        for i, (row, val) in enumerate(valid):
            y = pad_top + i * row_h + row_h // 2
            name = str(row.get("model", f"#{i+1}")).replace("\\", "/").rsplit("/", 1)[-1][:16]
            p.setPen(fg)
            p.drawText(8, y - 10, pad_left - 16, 20,
                       Qt.AlignLeft | Qt.AlignVCenter, name)
            p.setPen(QPen(border, 1))
            p.setBrush(surface)
            p.drawRect(pad_left, y - 7, bar_max_w, 14)
            if val is None:
                p.setPen(muted)
                p.setFont(QFont(FONT_FAMILY, 8))
                p.drawText(pad_left + 8, y - 10, bar_max_w - 16, 20,
                           Qt.AlignLeft | Qt.AlignVCenter, "失败/无数据")
                p.setFont(QFont(FONT_FAMILY, 9))
            else:
                bw = int(bar_max_w * (val / max_v))
                color = accent if row.get("ok", True) else muted
                p.setPen(QPen(color, 1))
                p.setBrush(color)
                p.drawRect(pad_left, y - 7, max(bw, 2), 14)
                label = f"{val:.3f}" if abs(val) < 10 else f"{val:.1f}"
                if self.metric_key == "elapsed":
                    label = f"{val:.1f}s"
                p.setPen(fg)
                p.setFont(QFont(MONO_FAMILY, 9))
                p.drawText(pad_left + bar_max_w + 6, y - 10, 52, 20,
                           Qt.AlignLeft | Qt.AlignVCenter, label)
                p.setFont(QFont(FONT_FAMILY, 9))
        p.end()


class CompareWindow(QDialog):
    """多模型训练结果对比：三张条形图 + 明细表。"""

    def __init__(self, app, rows, pal=None):
        super().__init__(app)
        self.app = app
        self.rows = rows
        self.pal = pal or {}
        metric_kind = "轮廓" if rows and rows[0].get("task") == "segment" else "检测框"
        self.setWindowTitle("多模型训练对比")
        self.resize(720, 520)
        self.setMinimumSize(560, 400)

        root = QVBoxLayout(self)
        top = QHBoxLayout()
        lab = QLabel("多模型训练对比")
        top.addWidget(lab)
        top.addStretch(1)
        btn_close = QPushButton("关闭")
        btn_close.clicked.connect(self.close)
        top.addWidget(btn_close)
        btn_open = QPushButton("打开结果文件夹")
        btn_open.clicked.connect(self._open_result)
        top.addWidget(btn_open)
        root.addLayout(top)

        # —— 汇总指标卡片（P2 卡片化）——
        cards = QHBoxLayout()
        cards.setSpacing(8)
        n_total = len(rows)
        n_ok = sum(1 for r in rows if r.get("ok"))
        m50s = [float(r["map50"]) for r in rows if r.get("map50") is not None]
        m95s = [float(r["map95"]) for r in rows if r.get("map95") is not None]
        total_t = sum(float(r.get("elapsed") or 0) for r in rows)

        def card(label, value, badge=None, tone="normal"):
            return qt_theme.metric_card(self.pal or {}, label, value, badge, tone)

        cards.addWidget(card("参与模型", n_total))
        cards.addWidget(card("成功训练", n_ok,
                             None, "accent" if n_ok == n_total else "warn"))
        cards.addWidget(card(metric_kind + " mAP50",
                             f"{max(m50s):.3f}" if m50s else "-", None, "accent"))
        cards.addWidget(card(metric_kind + " mAP50-95",
                             f"{max(m95s):.3f}" if m95s else "-"))
        cards.addWidget(card("总用时", f"{total_t:.0f}s"))
        root.addLayout(cards)

        self.c50 = MetricBarChart(title=f"mAP50 · {metric_kind}", height=110)
        self.c95 = MetricBarChart(title=f"mAP50-95 · {metric_kind}", height=110)
        self.ct = MetricBarChart(title="用时 (秒，越短越好)", height=110)
        for c in (self.c50, self.c95, self.ct):
            root.addWidget(c)
            if self.pal:
                c.apply_palette(self.pal)

        self.c50.set_data(rows, "map50", "mAP50", self.pal)
        self.c95.set_data(rows, "map95", "mAP50-95", self.pal)
        self.ct.set_data(rows, "elapsed", "elapsed", self.pal)

        tablef = QFrame()
        tv = QVBoxLayout(tablef)
        tv.setContentsMargins(0, 0, 0, 0)
        tv.addWidget(QLabel("明细"))
        self.tree = QTableWidget(0, 6)
        self.tree.setHorizontalHeaderLabels(
            ["模型", "状态", f"{metric_kind} mAP50", f"{metric_kind} mAP50-95", "用时s", "结果目录"])
        self.tree.horizontalHeader().setStretchLastSection(True)
        self.tree.setEditTriggers(QTableWidget.NoEditTriggers)
        widths = [100, 70, 70, 80, 60, 280]
        for i, wd in enumerate(widths):
            self.tree.setColumnWidth(i, wd)
        for i in range(5):
            self.tree.horizontalHeader().setSectionResizeMode(i, QHeaderView.ResizeToContents)
        self.tree.verticalHeader().setVisible(False)
        self.tree.setSelectionBehavior(QTableWidget.SelectRows)
        self._fill_table()
        tv.addWidget(self.tree)
        root.addWidget(tablef, 1)

    def _fill_table(self):
        def fmt(v, nd=3):
            if v is None:
                return "-"
            try:
                return f"{float(v):.{nd}f}"
            except (TypeError, ValueError):
                return str(v)

        self.tree.setRowCount(len(self.rows))
        for ri, r in enumerate(self.rows):
            vals = [
                str(r.get("model", "")).replace("\\", "/").rsplit("/", 1)[-1],
                str(r.get("status", "")),
                fmt(r.get("map50")),
                fmt(r.get("map95")),
                fmt(r.get("elapsed"), 1) if r.get("elapsed") is not None else "-",
                r.get("save_dir") or "-",
            ]
            for ci, v in enumerate(vals):
                item = QTableWidgetItem(v)
                item.setToolTip(str(r.get("model", "")) if ci == 0 else v)
                self.tree.setItem(ri, ci, item)

    def _open_result(self):
        if hasattr(self.app, "open_result_dir"):
            self.app.open_result_dir()
