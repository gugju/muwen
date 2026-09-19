#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ui-polish-v33 冒烟：多主题 token + 步骤推断。"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ui_theme as ut  # noqa: E402
import yolo_tool as yt  # noqa: E402


def test_themes():
    assert set(ut.THEME_ORDER) == set(ut.THEMES.keys())
    assert len(ut.THEME_ORDER) >= 5
    for mid in ut.THEME_ORDER:
        pal = ut.get_palette(mid)
        for k in ("background", "foreground", "accent", "tooltip_bg", "tooltip_fg",
                  "step_done_fg", "step_next_fg", "step_idle_fg", "label"):
            assert k in pal, (mid, k)
        assert ut.normalize_mode(mid) == mid
    assert ut.normalize_mode("nope") == "dark"
    assert ut.label_to_mode("午夜蓝") == "midnight"
    assert ut.label_to_mode("纸感浅色 (paper)") == "paper"
    assert ut.label_to_mode("contrast") == "contrast"
    names = ut.theme_display_names()
    assert len(names) == len(ut.THEME_ORDER)


def test_infer_steps(tmp: Path):
    # empty
    assert yt.infer_workflow_steps("") == [False] * 7
    assert yt.infer_workflow_steps(str(tmp / "no")) == [False] * 7
    p = tmp / "proj"
    # step1
    (p / "images_all").mkdir(parents=True)
    (p / "images_all" / "a.jpg").write_bytes(b"x")
    d = yt.infer_workflow_steps(str(p))
    assert d[0] and not d[1]
    # step2
    (p / "dataset" / "images" / "train").mkdir(parents=True)
    (p / "dataset" / "images" / "train" / "a.jpg").write_bytes(b"x")
    (p / "dataset" / "classes.txt").write_text("c\n", encoding="utf-8")
    d = yt.infer_workflow_steps(str(p))
    assert d[0] and d[1] and not d[2]
    # step3
    (p / "dataset" / "labels" / "train").mkdir(parents=True)
    (p / "dataset" / "labels" / "train" / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    d = yt.infer_workflow_steps(str(p))
    assert d[2] and not d[3]
    # step4 one best.pt
    run1 = p / "result" / "yolov8n" / "weights"
    run1.mkdir(parents=True)
    (run1 / "best.pt").write_bytes(b"x")
    d = yt.infer_workflow_steps(str(p))
    assert d[3] and not d[6]
    # step5
    (p / "rest_labels").mkdir(parents=True)
    (p / "rest_labels" / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    d = yt.infer_workflow_steps(str(p))
    assert d[4]
    # step6
    (p / "final_dataset" / "images" / "train").mkdir(parents=True)
    (p / "final_dataset" / "images" / "train" / "b.jpg").write_bytes(b"x")
    d = yt.infer_workflow_steps(str(p))
    assert d[5] and not d[6]
    # step7 second run
    run2 = p / "result" / "yolov8n-2" / "weights"
    run2.mkdir(parents=True)
    (run2 / "best.pt").write_bytes(b"x")
    d = yt.infer_workflow_steps(str(p))
    assert all(d), d


def test_app_build():
    os.chdir(str(ROOT))
    app = yt.App()
    assert hasattr(app, "step_frame")
    assert len(app._step_widgets) == 7
    assert hasattr(app, "cb_theme")
    assert app.pal["name"] in ut.THEME_ORDER
    # switch theme via combo
    app.var_theme.set("午夜蓝")
    app.on_theme_combo()
    assert app.theme_mode == "midnight"
    app.apply_theme("paper")
    assert app.theme_mode == "paper"
    # tooltip colors in CURRENT_PAL
    assert ut.CURRENT_PAL["tooltip_bg"]
    app.destroy()


def main():
    test_themes()
    tmp = Path(tempfile.mkdtemp(prefix="ui33_"))
    test_infer_steps(tmp)
    test_app_build()
    print("UI33_SMOKE_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
