#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""训练可观测性：tkinter Canvas 横向条形对比图（无第三方依赖）。"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

try:
    import ui_theme
    UI_FONT = ui_theme.UI_FONT
    MONO_FONT = ui_theme.MONO_FONT
except Exception:
    UI_FONT = ("Microsoft YaHei UI", 9)
    MONO_FONT = ("Consolas", 9)


class MetricBarChart(tk.Canvas):
    """单指标横向条形图：模型名 + 数值标注；主题色由 palette 注入。"""

    def __init__(self, master, title="", height=160, **kw):
        super().__init__(master, height=height, highlightthickness=0, **kw)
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
        self.bind("<Configure>", lambda e: self.redraw())

    def apply_palette(self, pal: dict):
        if pal:
            self.pal.update(pal)
        try:
            self.configure(background=self.pal.get("background", "#0F172A"))
        except tk.TclError:
            pass
        self.redraw()

    def set_data(self, rows, metric_key, metric_label, pal=None):
        self.rows = list(rows or [])
        self.metric_key = metric_key
        self.metric_label = metric_label
        if pal:
            self.pal.update(pal)
        self.redraw()

    def _metric_of(self, row):
        v = row.get(self.metric_key)
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    def redraw(self):
        self.delete("all")
        w = max(self.winfo_width(), 240)
        h = max(self.winfo_height(), 80)
        bg = self.pal.get("background", "#0F172A")
        fg = self.pal.get("foreground", "#F8FAFC")
        muted = self.pal.get("muted", "#94A3B8")
        accent = self.pal.get("accent", "#22C55E")
        border = self.pal.get("border", "#475569")
        surface = self.pal.get("surface", "#1B2336")
        self.configure(background=bg)

        self.create_text(8, 12, anchor="w", text=self.title or self.metric_label,
                         fill=fg, font=(UI_FONT[0], 10, "bold"))

        if not self.rows:
            self.create_text(w // 2, h // 2, text="暂无可对比数据",
                             fill=muted, font=UI_FONT)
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

        for i, (row, val) in enumerate(valid):
            y = pad_top + i * row_h + row_h // 2
            name = str(row.get("model", f"#{i+1}"))[:16]
            self.create_text(8, y, anchor="w", text=name, fill=fg, font=UI_FONT)
            self.create_rectangle(pad_left, y - 7, pad_left + bar_max_w, y + 7,
                                  outline=border, fill=surface)
            if val is None:
                self.create_text(pad_left + 8, y, anchor="w", text="失败/无数据",
                                 fill=muted, font=(UI_FONT[0], 8))
            else:
                bw = int(bar_max_w * (val / max_v))
                color = accent if row.get("ok", True) else muted
                self.create_rectangle(pad_left, y - 7, pad_left + max(bw, 2), y + 7,
                                      outline=color, fill=color)
                label = f"{val:.3f}" if abs(val) < 10 else f"{val:.1f}"
                if self.metric_key == "elapsed":
                    label = f"{val:.1f}s"
                self.create_text(pad_left + bar_max_w + 6, y, anchor="w",
                                 text=label, fill=fg, font=MONO_FONT)


class CompareWindow(tk.Toplevel):
    """多模型训练结果对比：三张条形图 + 表格。"""

    def __init__(self, app, rows, pal=None):
        super().__init__(app)
        self.app = app
        self.rows = rows
        self.pal = pal or {}
        self.title("多模型训练对比")
        self.geometry("720x520")
        self.minsize(560, 400)
        try:
            self.configure(bg=self.pal.get("background", "#0F172A"))
        except tk.TclError:
            pass

        top = ttk.Frame(self, padding=8)
        top.pack(fill=tk.X)
        ttk.Label(top, text="多模型训练对比（Canvas）").pack(side=tk.LEFT)
        ttk.Button(top, text="打开结果文件夹",
                   command=self._open_result).pack(side=tk.RIGHT)
        ttk.Button(top, text="关闭",
                   command=self.destroy).pack(side=tk.RIGHT, padx=(0, 6))

        charts = ttk.Frame(self, padding=(8, 0, 8, 8))
        charts.pack(fill=tk.BOTH, expand=True)
        self.c50 = MetricBarChart(charts, title="mAP50", height=120)
        self.c95 = MetricBarChart(charts, title="mAP50-95", height=120)
        self.ct = MetricBarChart(charts, title="用时 (秒，越短越好)", height=120)
        for c in (self.c50, self.c95, self.ct):
            c.pack(fill=tk.X, pady=2)
            if self.pal:
                c.apply_palette(self.pal)

        self.c50.set_data(rows, "map50", "mAP50", self.pal)
        self.c95.set_data(rows, "map95", "mAP50-95", self.pal)
        self.ct.set_data(rows, "elapsed", "elapsed", self.pal)

        tablef = ttk.LabelFrame(self, text="明细", padding=4)
        tablef.pack(fill=tk.BOTH, padx=8, pady=(0, 8))
        cols = ("model", "status", "map50", "map95", "elapsed", "save_dir")
        self.tree = ttk.Treeview(tablef, columns=cols, show="headings", height=6)
        heads = {
            "model": "模型", "status": "状态", "map50": "mAP50",
            "map95": "mAP50-95", "elapsed": "用时s", "save_dir": "结果目录",
        }
        widths = {"model": 100, "status": 70, "map50": 70, "map95": 80,
                  "elapsed": 60, "save_dir": 280}
        for c in cols:
            self.tree.heading(c, text=heads[c])
            self.tree.column(c, width=widths[c], anchor="w")
        for r in rows:
            def fmt(k, nd=3):
                v = r.get(k)
                if v is None:
                    return "-"
                try:
                    return f"{float(v):.{nd}f}"
                except (TypeError, ValueError):
                    return str(v)
            self.tree.insert("", tk.END, values=(
                r.get("model"), r.get("status"),
                fmt("map50"), fmt("map95"),
                fmt("elapsed", 1) if r.get("elapsed") is not None else "-",
                r.get("save_dir") or "-",
            ))
        self.tree.pack(fill=tk.BOTH, expand=True)

    def _open_result(self):
        if hasattr(self.app, "open_result_dir"):
            self.app.open_result_dir()
