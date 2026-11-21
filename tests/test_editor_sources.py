import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import annotation_io as aio
import editor_sources


class EditorSourceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="external_editor_")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.images = self.root / "外部图片"
        self.labels = self.root / "单独标签"
        self.images.mkdir()
        self.labels.mkdir()
        self.image = self.images / "药片.png"
        Image.new("RGB", (100, 80)).save(self.image)
        self.txt = self.labels / "药片.txt"
        self.txt.write_text("0 0.5 0.5 0.4 0.5\n", encoding="utf-8")
        self.classes = self.root / "external.yaml"
        self.classes.write_text("names: {0: pill}\ndownload: https://example.invalid\n", encoding="utf-8")

    def source(self):
        return editor_sources.resolve(self.images, self.labels, self.classes)

    def test_separate_flat_directories_and_own_classes(self):
        source = self.source()
        self.assertEqual(source["names"], ["pill"])
        report = editor_sources.inspect(source, "labelimg")
        self.assertEqual(report["images"], 1)
        self.assertEqual(report["paired"], 1)
        self.assertEqual(report["boxes"], 1)
        self.assertFalse((self.labels / ".annotation_backups").exists())

    def test_labelme_preloads_box_and_backup_precedes_changes(self):
        original, picture, classes = self.txt.read_bytes(), self.image.read_bytes(), self.classes.read_bytes()
        (self.labels / "orphan.txt").write_text("unpaired-original\n", encoding="utf-8")
        prepared = editor_sources.prepare_edit(self.source(), "labelme")
        backup = Path(prepared["backup"])
        self.assertEqual((backup / "originals/药片.txt").read_bytes(), original)
        self.assertEqual((backup / "originals/orphan.txt").read_text(encoding="utf-8"), "unpaired-original\n")
        manifest = json.loads((backup / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["status"], "backup_complete")
        shapes, _ = aio.read_annotation(self.image, self.labels / "药片.json", ["pill"])
        self.assertEqual(aio.bounds(shapes[0]), (30, 20, 70, 60))
        self.assertEqual(self.classes.read_bytes(), classes)
        self.assertEqual(self.image.read_bytes(), picture)
        self.assertEqual(Path(prepared["editor_classes"]).read_text(encoding="utf-8"), "pill\n")

    def test_selected_classes_file_in_labels_preserved_exactly(self):
        self.classes = self.labels / "classes.txt"
        self.classes.write_text("  pill  \n", encoding="utf-8-sig")
        before = self.classes.read_bytes()
        prepared = editor_sources.prepare_edit(self.source(), "labelimg")
        self.assertEqual(self.classes.read_bytes(), before)
        self.assertEqual(prepared["editor_classes"], str(self.classes))

    def test_polygon_labelimg_refused_without_backup_or_mutation(self):
        self.txt.write_text("0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n", encoding="utf-8")
        before = self.txt.read_bytes()
        with self.assertRaisesRegex(aio.AnnotationError, "多边形"):
            editor_sources.prepare_edit(self.source(), "labelimg")
        self.assertEqual(self.txt.read_bytes(), before)
        self.assertFalse((self.labels / ".annotation_backups").exists())

    def test_backup_failure_does_not_seed_or_edit(self):
        with patch.object(editor_sources.shutil, "copy2", side_effect=OSError("no space")), \
             patch.object(aio, "seed_editor") as seed:
            with self.assertRaisesRegex(aio.AnnotationError, "备份失败"):
                editor_sources.prepare_edit(self.source(), "labelme")
            seed.assert_not_called()
        self.assertFalse((self.labels / "药片.json").exists())

    def test_invalid_labels_refused_before_backup(self):
        self.txt.write_text("3 0.5 0.5 0.4 0.5\n", encoding="utf-8")
        with self.assertRaises(aio.AnnotationError):
            editor_sources.prepare_edit(self.source(), "labelimg")
        self.assertFalse((self.labels / ".annotation_backups").exists())

    def test_unlabelled_images_are_allowed_for_manual_annotation(self):
        Image.new("RGB", (100, 80)).save(self.images / "待补标.png")
        report = editor_sources.inspect(self.source(), "labelimg")
        self.assertEqual(report["missing"], ["待补标.png"])
        self.assertEqual(report["paired"], 1)

    def test_sync_uses_external_classes_and_keeps_backup(self):
        original = self.txt.read_bytes()
        data = {"imageWidth": 100, "imageHeight": 80, "shapes": [
            {"label": "pill", "shape_type": "rectangle", "points": [[10, 10], [90, 70]]}]}
        native = self.labels / "药片.json"
        native.write_text(json.dumps(data), encoding="utf-8")
        import os
        os.utime(native, ns=(self.txt.stat().st_mtime_ns + 1000000,) * 2)
        count, snapshot = editor_sources.sync(self.source())
        self.assertEqual(count, 1)
        self.assertEqual(Path(snapshot).joinpath("originals/药片.txt").read_bytes(), original)
        shapes, _ = aio.read_annotation(self.image, self.txt, ["pill"])
        for actual, expected in zip(aio.bounds(shapes[0]), (10, 10, 90, 70)):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(json.loads(native.read_text(encoding="utf-8"))["shapes"][0]["label"], "pill")

    def test_directory_validation_and_no_project_fallback(self):
        for args in (("", self.labels, self.classes), (self.root, self.labels, self.classes),
                     (self.images, self.root / "missing", self.classes), (self.images, self.labels, self.root / "missing.yaml")):
            with self.subTest(args=args), self.assertRaises(aio.AnnotationError):
                editor_sources.resolve(*args)

    def test_classes_changed_after_confirmation_aborts_before_backup(self):
        source = self.source()
        self.classes.write_text("names: [changed]\n", encoding="utf-8")
        for action in (lambda: editor_sources.prepare_edit(source, "labelimg"), lambda: editor_sources.sync(source)):
            with self.assertRaisesRegex(aio.AnnotationError, "确认后发生变化"):
                action()
        self.assertFalse((self.labels / ".annotation_backups").exists())


if __name__ == "__main__":
    unittest.main()
