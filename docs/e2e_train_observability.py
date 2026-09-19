#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""train-observability 冒烟：指标整理 / CSV / epoch 解析 / Canvas 数据。"""
from __future__ import annotations

import csv
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# minimal results.csv like ultralytics
HEADER = "epoch,metrics/mAP50(B),metrics/mAP50-95(B)\n"


def make_run(tmp: Path, name: str, map50: float, map95: float) -> str:
    d = tmp / name
    (d / "weights").mkdir(parents=True)
    (d / "weights" / "best.pt").write_bytes(b"x")
    (d / "results.csv").write_text(
        HEADER + f"1,0.1,0.05\n2,{map50},{map95}\n", encoding="utf-8")
    return str(d)


def test_read_results_and_rows(tmp: Path):
    import tool_core as core
    sdir = make_run(tmp, "yolov8n", 0.812, 0.456)
    r = core.read_results_summary(sdir)
    assert r is not None
    assert abs(float(r["metrics/mAP50(B)"]) - 0.812) < 1e-6
    # mimic App._collect_batch_metrics logic without GUI
    batch = [
        {"model": "yolov8n", "save_dir": sdir, "elapsed": 12.5, "ok": True},
        {"model": "yolo11n", "save_dir": "", "elapsed": 0, "ok": False},
    ]
    rows = []
    for item in batch:
        ok = bool(item.get("ok")) and bool(item.get("save_dir"))
        row = {"model": item["model"], "ok": ok,
               "status": "ok" if ok else "fail",
               "map50": None, "map95": None,
               "elapsed": item.get("elapsed"), "save_dir": item.get("save_dir")}
        if ok:
            rr = core.read_results_summary(item["save_dir"]) or {}
            row["map50"] = rr.get("metrics/mAP50(B)")
            row["map95"] = rr.get("metrics/mAP50-95(B)")
        rows.append(row)
    assert rows[0]["ok"] and abs(rows[0]["map50"] - 0.812) < 1e-6
    assert not rows[1]["ok"] and rows[1]["map50"] is None
    # CSV write
    out = tmp / "compare_summary.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "status", "map50", "map50_95", "elapsed_sec", "save_dir"])
        for r in rows:
            w.writerow([r["model"], r["status"], r["map50"], r["map95"],
                        r["elapsed"], r["save_dir"]])
    assert out.is_file()
    text = out.read_text(encoding="utf-8-sig")
    assert "yolov8n" in text and "fail" in text
    return rows


EPOCH_RE = re.compile(r"^(\d+)/(\d+)")


def test_epoch_parse():
    assert EPOCH_RE.match("2/10     0.2G")
    m = EPOCH_RE.match("  3/3     0.1G      1.2".strip())
    assert m and m.group(1) == "3" and m.group(2) == "3"
    assert not EPOCH_RE.match("PROGRESS 1/2")
    assert not EPOCH_RE.match("Starting training for 3 epochs...".strip())
    # GUI parse logic
    for line, expect in [
        ("2/10     0.2G      1.0", True),
        ("  1/3     0.1G", True),
        ("train: Scanning ...", False),
    ]:
        s = line.strip()
        ok = False
        if "/" in s:
            head = s.split()[0]
            a, _, b = head.partition("/")
            ok = a.isdigit() and b.isdigit() and int(b) > 0
        assert ok is expect, line


def test_chart(tmp_rows):
    import tkinter as tk
    import ui_charts
    r = tk.Tk()
    r.withdraw()
    c = ui_charts.MetricBarChart(r, title="mAP50", height=100)
    c.pack()
    c.set_data(tmp_rows, "map50", "mAP50", {"background": "#0F172A",
                                            "foreground": "#F8FAFC",
                                            "accent": "#22C55E"})
    c.set_data([], "map50", "mAP50")
    c.set_data(tmp_rows, "elapsed", "elapsed")
    win = ui_charts.CompareWindow(r, tmp_rows, pal={"background": "#0F172A"})
    assert win.tree.get_children()
    win.destroy()
    r.destroy()


def main():
    tmp = Path(tempfile.mkdtemp(prefix="obs_"))
    rows = test_read_results_and_rows(tmp)
    test_epoch_parse()
    test_chart(rows)
    print("OBS_SMOKE_PASS", len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
