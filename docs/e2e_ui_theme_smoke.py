#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""无显示环境下的主题模块冒烟：palette + normalize + 必要 key。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ui_theme as ut  # noqa: E402


def main():
    assert ut.normalize_mode(None) == "dark"
    assert ut.normalize_mode("LIGHT") == "light"
    assert ut.normalize_mode("nope") == "dark"
    for mode in ("dark", "light"):
        pal = ut.get_palette(mode)
        for key in ("background", "foreground", "accent", "log_bg", "log_fg",
                    "log_err", "tab_selected_bg", "toggle_text", "label"):
            assert key in pal, f"missing {key} in {mode}"
        # contrast-ish sanity: fg and bg differ
        assert pal["background"] != pal["foreground"]
        assert pal["accent"] != pal["background"]
        assert ut.theme_toggle_text(mode) in ("切到浅色简洁", "切到深色专业",
                                             "切到午夜蓝", "切到纸感浅色",
                                             "切到高对比")
    # required style names via apply would need a display; document keys only
    needed = ["TButton", "Accent", "Danger", "TNotebook.Tab", "Status"]
    print("palette_ok", list(ut.THEMES.keys()), "toggle_dark", ut.theme_toggle_text("dark"))
    print("SMOKE_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
