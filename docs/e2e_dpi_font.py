#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""dpi-font 冒烟：awareness 返回值、字号 token、App 构建。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ui_dpi  # noqa: E402
import ui_theme  # noqa: E402


def test_dpi():
    s = ui_dpi.enable_windows_dpi_awareness()
    assert isinstance(s, float) and 0.5 <= s <= 4.0, s
    geo = ui_dpi.scaled_geometry(1040, 800, 1.0)
    assert geo == "1040x800"
    geo2 = ui_dpi.scaled_geometry(1040, 800, 1.5)
    w, h = map(int, geo2.split("x"))
    assert w > 1040 and h > 800
    geo3 = ui_dpi.scaled_geometry(1040, 800, 0.5)
    assert geo3 == "1040x800"


def test_fonts():
    assert ui_theme.UI_FONT[0] == "Microsoft YaHei UI"
    assert ui_theme.UI_FONT[1] == 10
    assert ui_theme.UI_FONT_TITLE[1] == 13
    assert ui_theme.UI_FONT_BADGE[1] == 9
    assert ui_theme.MONO_FONT[1] == 10


def test_app():
    os.chdir(str(ROOT))
    import yolo_tool as yt
    ui_dpi.enable_windows_dpi_awareness()
    app = yt.App()
    assert hasattr(app, "_dpi_scale")
    assert 0.5 <= float(app._dpi_scale) <= 4.0
    assert hasattr(app, "_tk_scaling")
    app.destroy()


def main():
    test_dpi()
    test_fonts()
    test_app()
    print("DPI_FONT_SMOKE_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
