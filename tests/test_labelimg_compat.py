"""Exercise the opt-in patch in a disposable labelImg installation."""
import builtins
from importlib import metadata
from io import StringIO
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


REPO = Path(__file__).resolve().parents[1]
PATCHER = REPO / "patch_labelimg_local.py"
sys.path.insert(0, str(REPO))

import patch_labelimg_local as compat

# Small fixtures at the 1.8.6 call sites; no Qt requirement for the ordinary suite.
SOURCES = {
    "labelImg/labelImg.py": """
class MainWindow:
    def scroll_request(self, bar, units):
        bar.setValue(bar.value() + bar.singleStep() * units)

    def set_zoom(self, value):
        self.zoom_widget.setValue(value)

    def move_bars(self, h_bar, v_bar, new_h_bar_value, new_v_bar_value):
        h_bar.setValue(new_h_bar_value)
        v_bar.setValue(new_v_bar_value)

    def open_next_image(self):
        if self.file_path is None:
            filename = self.m_img_list[0]
            self.cur_img_idx = 0
            return filename
""",
    "libs/canvas.py": """
class Canvas:
    def paint(self, p, left_top, rect_width, rect_height):
            p.drawRect(left_top.x(), left_top.y(), rect_width, rect_height)
            p.drawLine(self.prev_point.x(), 0, self.prev_point.x(), self.pixmap.height())
            p.drawLine(0, self.prev_point.y(), self.pixmap.width(), self.prev_point.y())
""",
    "libs/shape.py": """
class Shape:
    def paint(self, painter, min_x, min_y):
                    painter.drawText(min_x, min_y, self.label)
""",
    "libs/yolo_io.py": r"""
class YOLOWriter:
    def save(self, classes_file, names, target_file=None):
        if target_file is None:
            out_class_file = open(classes_file, 'w')
        else:
            out_class_file = open(classes_file, 'w')
        with out_class_file:
            for name in names:
                out_class_file.write(name + '\n')


class YoloReader:
    def __init__(self, class_list_path):
        self.class_list_path = class_list_path
        classes_file = open(self.class_list_path, 'r')
        self.classes = classes_file.read().strip('\n').split('\n')
        classes_file.close()
""",
}


class LabelImgCompatibilityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="labelimg_compat_tests_")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.site = self.root / "site-packages"
        self.metadata = self.site / "labelImg-1.8.6.dist-info"
        self.metadata.mkdir(parents=True)
        (self.metadata / "METADATA").write_text("Name: labelImg\nVersion: 1.8.6\n",
                                                encoding="ascii")
        (self.metadata / "RECORD").write_text("".join(f"{name},,\n" for name in SOURCES),
                                              encoding="ascii")
        for name, source in SOURCES.items():
            path = self.site / name
            path.parent.mkdir(exist_ok=True)
            # Exercise CRLF source files too, without normalizing unrelated lines.
            path.write_bytes(source.replace("\n", "\r\n").encode("ascii"))

    def cli(self, *args):
        env = dict(os.environ, PYTHONPATH=str(self.site), PYTHONIOENCODING="utf-8")
        # -S makes the temporary metadata the only labelImg installation in view.
        return subprocess.run([sys.executable, "-S", str(PATCHER), *args], cwd=self.root,
                              env=env, capture_output=True, encoding="utf-8", timeout=10)

    def snapshot(self):
        return {str(p.relative_to(self.site)): p.read_bytes()
                for p in self.site.rglob("*") if p.is_file()}

    def load(self, relative):
        source = self.site / relative

        def gbk_default_open(file, mode="r", **kwargs):
            if "b" not in mode:
                kwargs.setdefault("encoding", "gbk")
            stream = builtins.open(file, mode, **kwargs)
            self.addCleanup(stream.close)
            return stream

        namespace = {"open": gbk_default_open}
        exec(compile(source.read_bytes(), str(source), "exec"), namespace)
        return namespace

    def test_check_is_read_only(self):
        before = self.snapshot()
        result = self.cli()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("--apply", result.stdout)
        self.assertEqual(self.snapshot(), before)

    def test_apply_fixes_class_io_and_empty_list_and_makes_exact_backup(self):
        before = self.snapshot()
        classes = self.root / "classes.txt"
        names = ["正方体", "正四面体"]
        classes.write_bytes((names[0] + "\n").encode("utf-8"))
        with self.assertRaises(UnicodeDecodeError):
            self.load("libs/yolo_io.py")["YoloReader"](classes)

        result = self.cli("--apply")
        self.assertEqual(result.returncode, 0, result.stderr)
        backups = list(self.site.glob("labelimg-compat-backup-*"))
        self.assertEqual(len(backups), 1)
        for name in SOURCES:
            self.assertEqual((backups[0] / name).read_bytes(), before[str(Path(name))])
            self.assertIn(b"\r\n", (self.site / name).read_bytes())
        for name in (self.metadata / "METADATA", self.metadata / "RECORD"):
            self.assertEqual(name.read_bytes(), before[str(name.relative_to(self.site))])

        yolo = self.load("libs/yolo_io.py")
        for encoding in ("utf-8", "utf-8-sig", "gb18030"):
            with self.subTest(encoding=encoding):
                classes.write_bytes(("\r\n".join(names) + "\r\n").encode(encoding))
                self.assertEqual(yolo["YoloReader"](classes).classes, names)
        for target in (None, "explicit.txt"):
            with self.subTest(target=target):
                yolo["YOLOWriter"]().save(classes, names, target_file=target)
                self.assertEqual(classes.read_text(encoding="utf-8").splitlines(), names)
        window = self.load("labelImg/labelImg.py")["MainWindow"]()
        window.file_path, window.m_img_list = None, []
        self.assertIsNone(window.open_next_image())
        window.m_img_list = ["first.png"]
        self.assertEqual(window.open_next_image(), "first.png")

        patched = self.snapshot()
        self.assertEqual(self.cli("--check").returncode, 0)
        self.assertEqual(self.cli("--apply").returncode, 0)
        self.assertEqual(self.snapshot(), patched)

    def test_refuses_a_different_release(self):
        (self.metadata / "METADATA").write_text("Name: labelImg\nVersion: 1.8.5\n",
                                                encoding="ascii")
        before = self.snapshot()
        result = self.cli("--apply")
        self.assertEqual(result.returncode, 2)
        self.assertIn("1.8.5", result.stderr)
        self.assertEqual(self.snapshot(), before)

    def test_preflights_all_files_before_creating_backups_or_writing(self):
        (self.site / "libs/yolo_io.py").write_text("# unrecognized variant\n", encoding="ascii")
        before = self.snapshot()
        result = self.cli("--apply")
        self.assertEqual(result.returncode, 2)
        self.assertIn("libs/yolo_io.py", result.stderr)
        self.assertEqual(self.snapshot(), before)

    def test_completes_a_partially_patched_installation(self):
        yolo_io = self.site / "libs/yolo_io.py"
        partial = yolo_io.read_bytes().replace(b"open(classes_file, 'w')",
                                              b"open(classes_file, 'w', encoding='utf-8')", 1)
        yolo_io.write_bytes(partial)
        result = self.cli("--apply")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(yolo_io.read_bytes().count(b"open(classes_file, 'w', encoding='utf-8')"), 2)
        self.assertEqual(self.cli("--check").returncode, 0)

    def test_interruption_after_replacement_restores_originals(self):
        dist = next(metadata.distributions(path=[str(self.site)]))
        root, changes = compat.plan_changes(dist)
        before = self.snapshot()
        original_replace = compat._replace_source

        def interrupt(path, data):
            original_replace(path, data)
            if path == changes[1].path and data == changes[1].after:
                raise KeyboardInterrupt()

        with patch.object(compat, "_replace_source", side_effect=interrupt), \
             patch("sys.stdout", new_callable=StringIO), \
             self.assertRaises(compat.PatchError):
            compat.apply_changes(root, changes)
        backups = list(self.site.glob("labelimg-compat-backup-*"))
        self.assertEqual(len(backups), 1)
        for name in SOURCES:
            self.assertEqual((self.site / name).read_bytes(), before[str(Path(name))])
            self.assertEqual((backups[0] / name).read_bytes(), before[str(Path(name))])


if __name__ == "__main__":
    unittest.main()
