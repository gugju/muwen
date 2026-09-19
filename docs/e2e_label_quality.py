#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""label-quality 冒烟：analyze_label_quality + 划分前阈值逻辑。"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tool_core as core  # noqa: E402


def touch(p: Path, text: str = ""):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def test_stats(tmp: Path):
    imgs = tmp / "images_all"
    lbls = tmp / "rest_labels"
    # 10 images
    for i in range(10):
        touch(imgs / f"img_{i}.jpg", "x")
    # 4 with boxes, 2 empty txt, 4 missing
    for i, nbox in enumerate([1, 2, 3, 1]):
        lines = "\n".join(f"0 0.5 0.5 0.2 0.2" for _ in range(nbox))
        touch(lbls / f"img_{i}.txt", lines + "\n")
    touch(lbls / "img_4.txt", "")
    touch(lbls / "img_5.txt", "# only comment\n\n")
    s = core.analyze_label_quality(str(imgs), str(lbls))
    assert s["n_images"] == 10, s
    assert s["n_with_box"] == 4, s
    assert s["n_empty_label"] == 2, s
    assert s["n_missing_label"] == 4, s
    assert s["n_boxes"] == 7, s
    assert abs(s["empty_ratio"] - 0.6) < 1e-9, s
    assert abs(s["avg_boxes"] - 7 / 4) < 1e-9, s
    return s


def test_empty_dir(tmp: Path):
    s = core.analyze_label_quality(str(tmp / "nope"), str(tmp / "nope2"))
    assert s["n_images"] == 0 and s["empty_ratio"] == 0.0


def test_warn_logic():
    # mirror GUI decision table
    def decide(stats, warn_ratio, empty_bg):
        if stats["n_images"] > 0 and stats["n_with_box"] == 0 and not empty_bg:
            return "reject"
        if stats["n_images"] > 0 and stats["empty_ratio"] >= warn_ratio:
            return "confirm"
        return "go"

    high = {"n_images": 10, "n_with_box": 4, "n_empty_label": 2,
            "n_missing_label": 4, "empty_ratio": 0.6}
    none_box = {"n_images": 5, "n_with_box": 0, "n_empty_label": 0,
                "n_missing_label": 5, "empty_ratio": 1.0}
    ok = {"n_images": 10, "n_with_box": 9, "n_empty_label": 0,
          "n_missing_label": 1, "empty_ratio": 0.1}
    assert decide(high, 0.3, False) == "confirm"
    assert decide(high, 0.7, False) == "go"
    assert decide(none_box, 0.3, False) == "reject"
    assert decide(none_box, 0.3, True) == "confirm"
    assert decide(ok, 0.3, False) == "go"


def test_config_default():
    import yolo_tool
    assert yolo_tool.DEFAULT_CONFIG["tab6"]["empty_warn_ratio"] == 0.3


def main():
    tmp = Path(tempfile.mkdtemp(prefix="lq_"))
    test_stats(tmp)
    test_empty_dir(tmp)
    test_warn_logic()
    test_config_default()
    print("LABEL_QUALITY_SMOKE_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
