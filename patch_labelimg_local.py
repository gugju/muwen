#!/usr/bin/env python
"""显式修复当前 Python 中的 labelImg 1.8.6；默认只检查，不安装依赖。"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from importlib import metadata
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile


VERSION = "1.8.6"


def rule(before, after, *, count=1, compatible=()):
    return before + "\n", after + "\n", count, tuple(s + "\n" for s in compatible)


RULES = {
    "labelImg/labelImg.py": (
        rule("        bar.setValue(bar.value() + bar.singleStep() * units)",
             "        bar.setValue(int(bar.value() + bar.singleStep() * units))"),
        rule("        self.zoom_widget.setValue(value)", "        self.zoom_widget.setValue(int(value))"),
        rule("        h_bar.setValue(new_h_bar_value)", "        h_bar.setValue(int(new_h_bar_value))"),
        rule("        v_bar.setValue(new_v_bar_value)", "        v_bar.setValue(int(new_v_bar_value))"),
        rule("""        if self.file_path is None:
            filename = self.m_img_list[0]
            self.cur_img_idx = 0""",
             """        if self.file_path is None:
            if not self.m_img_list:
                return
            filename = self.m_img_list[0]
            self.cur_img_idx = 0"""),
    ),
    "libs/canvas.py": (
        rule("            p.drawRect(left_top.x(), left_top.y(), rect_width, rect_height)",
             "            p.drawRect(int(left_top.x()), int(left_top.y()), int(rect_width), int(rect_height))"),
        rule("            p.drawLine(self.prev_point.x(), 0, self.prev_point.x(), self.pixmap.height())",
             "            p.drawLine(int(self.prev_point.x()), 0, int(self.prev_point.x()), int(self.pixmap.height()))"),
        rule("            p.drawLine(0, self.prev_point.y(), self.pixmap.width(), self.prev_point.y())",
             "            p.drawLine(0, int(self.prev_point.y()), int(self.pixmap.width()), int(self.prev_point.y()))"),
    ),
    "libs/shape.py": (
        rule("                    painter.drawText(min_x, min_y, self.label)",
             "                    painter.drawText(int(min_x), int(min_y), self.label)"),
    ),
    "libs/yolo_io.py": (
        rule("            out_class_file = open(classes_file, 'w')",
             "            out_class_file = open(classes_file, 'w', encoding='utf-8')", count=2),
        rule(r"""        classes_file = open(self.class_list_path, 'r')
        self.classes = classes_file.read().strip('\n').split('\n')""",
             r"""        with open(self.class_list_path, 'rb') as classes_file:
            raw = classes_file.read()
        try:
            text = raw.decode('utf-8-sig')
        except UnicodeDecodeError:
            text = raw.decode('gb18030')
        text = text.replace('\r\n', '\n').replace('\r', '\n')
        self.classes = text.strip('\n').split('\n')""",
             compatible=(r"""        with open(self.class_list_path, 'rb') as classes_file:
            raw = classes_file.read()
        try:
            text = raw.decode('utf-8-sig')
        except UnicodeDecodeError:
            text = raw.decode('gb18030', errors='replace')
        self.classes = [c.rstrip('\r') for c in text.strip('\n').split('\n')]""",)),
    ),
}


class PatchError(Exception):
    pass


@dataclass(frozen=True)
class Change:
    name: str
    path: Path
    before: bytes
    after: bytes


def _with_line_endings(text, newline):
    return text.encode("ascii").replace(b"\n", newline)


def _line_pattern(text, newline):
    return re.compile(b"^" + re.escape(_with_line_endings(text, newline)), re.MULTILINE)


def patch_source(name, source):
    """只改可识别的原版点位，接受已打补丁的点位，保留其他内容和换行。"""
    for before, after, count, compatible in RULES[name]:
        matches = 0
        for newline in (b"\n", b"\r\n"):
            matches += sum(len(_line_pattern(s, newline).findall(source))
                           for s in (after, *compatible))
            replacement = _with_line_endings(after, newline)
            source, replaced = _line_pattern(before, newline).subn(lambda _: replacement, source)
            matches += replaced
        if matches != count:
            hint = before.strip().splitlines()[0]
            raise PatchError(f"{name} 中无法确认补丁点位：{hint}（预期 {count} 处，找到 {matches} 处）")
    compile(source, name, "exec", dont_inherit=True)
    return source


def plan_changes(dist):
    if dist.version != VERSION:
        raise PatchError(f"仅支持 labelImg {VERSION}；当前版本为 {dist.version}")
    root = Path(dist.locate_file("")).resolve(strict=True)
    installed = {file.as_posix() for file in dist.files or ()}
    changes = []
    for name in RULES:
        path = root / name
        if name not in installed or not path.is_file() or path.resolve(strict=True) != path:
            raise PatchError(f"{name} 不是该安装包清单中的普通文件")
        before = path.read_bytes()
        after = patch_source(name, before)
        if after != before:
            changes.append(Change(name, path, before, after))
    return root, changes


def _replace_source(path, data):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".labelimg-compat-",
                                         delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        shutil.copymode(path, temporary)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def apply_changes(root, changes):
    backup = Path(tempfile.mkdtemp(prefix="labelimg-compat-backup-", dir=root))
    for change in changes:
        copy = backup / change.name
        copy.parent.mkdir(exist_ok=True)
        copy.write_bytes(change.before)
    print(f"原文件备份：{backup}", flush=True)

    attempted = []
    try:
        for change in changes:
            if change.path.read_bytes() != change.before:
                raise PatchError(f"{change.name} 在检查后发生变化")
            attempted.append(change)
            _replace_source(change.path, change.after)
    except (OSError, PatchError, KeyboardInterrupt) as exc:
        unrestored = []
        for change in reversed(attempted):
            try:
                current = change.path.read_bytes()
                if current == change.before:
                    continue
                if current != change.after:
                    raise PatchError("文件在写入后发生变化")
                _replace_source(change.path, change.before)
            except (OSError, PatchError):
                unrestored.append(change.name)
        status = ("请从备份手动恢复：" + "、".join(unrestored)
                  if unrestored else "本次已写入的文件已恢复")
        raise PatchError(f"应用补丁失败：{exc}；{status}。备份位于 {backup}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="只检查（默认）")
    mode.add_argument("--apply", action="store_true", help="关闭 labelImg 后运行：备份并修复")
    args = parser.parse_args(argv)

    try:
        root, changes = plan_changes(metadata.distribution("labelImg"))
        print(f"labelImg {VERSION}：{root}")
        if not changes:
            print("已包含兼容补丁，无需修改。")
            return 0
        if not args.apply:
            print("待修复：" + "、".join(change.name for change in changes))
            print("未修改文件。关闭 labelImg 后用同一 Python 加 --apply 运行。")
            return 1
        apply_changes(root, changes)
        print("兼容补丁已应用。请重新打开 labelImg。")
        return 0
    except metadata.PackageNotFoundError:
        print("当前 Python 未安装 labelImg；请使用标注软件所在环境的 Python。", file=sys.stderr)
    except (OSError, PatchError, SyntaxError) as exc:
        print(f"labelImg 兼容性检查或修复失败：{exc}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
