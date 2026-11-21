"""外部标注工具定位与命令构造，不下载/安装客户环境。"""
from __future__ import annotations

import glob
import os
from pathlib import Path
import shutil
import sys

import tool_core as core
import environment_check

EDITOR_LABELS = {"labelimg": "labelImg", "labelme": "Labelme"}


def find_editor(editor, configured="", python_exe=""):
    if configured and os.path.isfile(configured):
        return configured
    if editor == "labelimg":
        found = core.find_labelimg_exe()
        if found:
            return found
        candidates = environment_check.discover_paths({"python": python_exe})[editor]
        return candidates[0]["path"] if candidates else None
    if editor != "labelme":
        return None
    roots = []
    for py in (python_exe, sys.executable):
        if py:
            base = Path(py).parent
            roots += [base, base.parent.parent]
    roots += [Path(os.environ.get("USERPROFILE", "C:/")) / "anaconda3",
              Path(os.environ.get("USERPROFILE", "C:/")) / "miniconda3",
              Path("D:/00software/anaconda"), Path("C:/ProgramData/anaconda3")]
    for root in dict.fromkeys(roots):
        for path in [str(root / "Scripts" / "labelme.exe")] + glob.glob(
                str(root / "envs" / "*" / "Scripts" / "labelme.exe")):
            if os.path.isfile(path):
                return path
    candidates = environment_check.discover_paths({"python": python_exe})[editor]
    return candidates[0]["path"] if candidates else shutil.which("labelme")


def editor_command(editor, executable, images_dir, labels_dir, classes_file):
    if editor == "labelimg":
        return [executable, images_dir, classes_file, labels_dir]
    if editor == "labelme":
        # 只用新旧 Labelme 共同支持的选项；新版已移除 --nodata/--autosave。
        return [executable, images_dir, "--output", labels_dir, "--labels", classes_file]
    raise ValueError(f"未知标注工具: {editor}")
