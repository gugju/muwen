import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import annotation_io as aio


class AnnotationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="yolo_annotations_")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.images = self.root / "中文图片"
        self.labels = self.root / "中文标注"
        self.images.mkdir()
        self.labels.mkdir()
        self.image = self.images / "目标.png"
        Image.new("RGB", (100, 80), "white").save(self.image)
        self.names = ["目标", "其他"]

    def box(self, filename="目标.txt"):
        path = self.labels / filename
        path.write_text("0 0.5 0.5 0.4 0.5\n", encoding="utf-8")
        return path

    def polygon(self):
        path = self.labels / "目标.json"
        path.write_text(json.dumps({"imageWidth": 100, "imageHeight": 80,
            "imagePath": "../中文图片/目标.png", "imageData": None,
            "shapes": [{"label": "目标", "shape_type": "polygon", "group_id": None,
                        "points": [[10, 10], [60, 10], [60, 30], [30, 30], [30, 60], [10, 60]]}]},
            ensure_ascii=False), encoding="utf-8")
        return path

    def convert(self, fmt, source="auto", name="output"):
        return aio.convert_dataset(self.images, self.labels, self.names, fmt,
                                   self.root / name, source)

    def test_detection_voc_labelme_roundtrip(self):
        original = self.box().read_bytes()
        self.convert("voc")
        xml = self.root / "output" / "目标.xml"
        shapes, size = aio.read_annotation(self.image, xml, self.names)
        self.assertEqual(aio.bounds(shapes[0]), (30, 20, 70, 60))
        text, _ = aio.annotation_text(self.image, shapes, size, self.names, "labelme", self.labels)
        data = json.loads(text)
        self.assertEqual(data["shapes"][0]["shape_type"], "rectangle")
        self.assertIsNone(data["imageData"])
        self.assertEqual(self.box().read_bytes(), original)

    def test_polygon_seg_roundtrip(self):
        source = self.polygon()
        original = source.read_bytes()
        report = self.convert("yolo_segment")
        self.assertEqual(report["polygons"], 1)
        txt = self.root / "output" / "目标.txt"
        self.assertEqual(len(txt.read_text().split()), 13)
        shapes, size = aio.read_annotation(self.image, txt, self.names, "yolo_segment")
        self.assertEqual(shapes[0].points, [(10, 10), (60, 10), (60, 30), (30, 30), (30, 60), (10, 60)])
        text, _ = aio.annotation_text(self.image, shapes, size, self.names, "labelme", self.labels)
        self.assertEqual(json.loads(text)["shapes"][0]["shape_type"], "polygon")
        self.assertEqual(source.read_bytes(), original)

    def test_polygon_to_detection_reports_loss(self):
        source = self.polygon()
        original = source.read_bytes()
        report = self.convert("yolo_detect")
        self.assertEqual(report["polygon_to_box"], 1)
        txt = self.root / "output" / "目标.txt"
        self.assertEqual(len(txt.read_text().split()), 5)
        shapes, _ = aio.read_annotation(self.image, txt, self.names)
        for actual, expected in zip(aio.bounds(shapes[0]), (10, 10, 60, 60)):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(source.read_bytes(), original)

    def test_box_to_seg_refused_without_output(self):
        self.box()
        with self.assertRaisesRegex(aio.AnnotationError, "真实多边形"):
            self.convert("yolo_segment")
        self.assertFalse((self.root / "output").exists())

    def test_missing_labels_not_background(self):
        self.box()
        Image.new("RGB", (100, 80)).save(self.images / "缺标注.png")
        report = self.convert("labelme")
        self.assertEqual(report["missing"], ["缺标注.png"])
        self.assertFalse((self.root / "output" / "缺标注.json").exists())

    def test_explicit_source_and_latest_file(self):
        txt = self.box()
        native = self.polygon()
        os.utime(native, ns=(txt.stat().st_mtime_ns + 1000000,) * 2)
        self.assertEqual(aio.source_for(self.image, self.labels), native)
        self.assertEqual(aio.source_for(self.image, self.labels, "yolo_detect"), txt)

    def test_invalid_labels(self):
        for text in ("5 0.5 0.5 0.2 0.2", "0 nan 0.5 0.2 0.2",
                     "0 1.1 0.5 0.2 0.2", "0 0.5 0.5 0 0.2",
                     "0 0.1 0.5 0.6 0.5",
                     "0 0.5 0.5 0.4", "0 0.1 0.1 0.2 0.2 0.3 0.3"):
            with self.subTest(text=text):
                self.box().write_text(text, encoding="utf-8")
                with self.assertRaises(aio.AnnotationError):
                    aio.read_annotation(self.image, self.labels / "目标.txt", self.names)

    def test_ultralytics_edge_box_rounding_is_tolerated(self):
        source = self.box()
        source.write_text("0 0.333333 0.5 0.666667 1", encoding="utf-8")
        shapes, _ = aio.read_annotation(self.image, source, self.names)
        self.assertEqual(aio.bounds(shapes[0])[0], 0)

    def test_unknown_class_and_wrong_dimensions(self):
        source = self.polygon()
        data = json.loads(source.read_text(encoding="utf-8"))
        data["shapes"][0]["label"] = "未定义"
        source.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(aio.AnnotationError, "未知类别"):
            self.convert("labelme")
        data["imageWidth"] = 99
        source.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(aio.AnnotationError, "尺寸"):
            self.convert("labelme")

    def test_grouped_contours_and_circle_refused(self):
        source = self.polygon()
        data = json.loads(source.read_text(encoding="utf-8"))
        data["shapes"][0]["group_id"] = 1
        data["shapes"].append(dict(data["shapes"][0]))
        source.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(aio.AnnotationError, "孔洞"):
            self.convert("yolo_segment")
        data["shapes"] = [data["shapes"][0]]
        data["shapes"][0]["shape_type"] = "circle"
        source.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(aio.AnnotationError, "circle"):
            self.convert("yolo_segment")

    def test_output_overwrite_refused(self):
        self.box()
        self.convert("labelme")
        with self.assertRaisesRegex(aio.AnnotationError, "非空"):
            self.convert("labelme")
        with self.assertRaisesRegex(aio.AnnotationError, "覆盖"):
            aio.convert_dataset(self.images, self.labels, self.names, "voc", self.labels)

    def test_duplicate_image_stems_refused(self):
        Image.new("RGB", (100, 80)).save(self.images / "目标.jpg")
        with self.assertRaisesRegex(aio.AnnotationError, "同名"):
            aio.images_in(self.images)

    def test_sync_keeps_native_and_backs_up_old_txt(self):
        txt = self.box()
        old = txt.read_bytes()
        native = self.polygon()
        os.utime(native, ns=(txt.stat().st_mtime_ns + 1000000,) * 2)
        self.assertEqual(aio.sync_yolo_labels(self.images, self.labels, self.names), 1)
        self.assertTrue(native.is_file())
        self.assertEqual(len(txt.read_text().split()), 13)
        backup = list((self.labels / ".annotation_backups").glob("*/目标.txt"))
        self.assertEqual(len(backup), 1)
        self.assertEqual(backup[0].read_bytes(), old)

    def test_labelimg_rejects_polygons_without_loss(self):
        source = self.polygon()
        old = source.read_bytes()
        with self.assertRaisesRegex(aio.AnnotationError, "labelImg"):
            aio.seed_editor(self.images, self.labels, self.names, "labelimg")
        self.assertEqual(source.read_bytes(), old)
        self.assertFalse((self.labels / "目标.txt").exists())

    def test_labelme_seed_from_box(self):
        self.box()
        self.assertEqual(aio.seed_editor(self.images, self.labels, self.names, "labelme"), 1)
        data = json.loads((self.labels / "目标.json").read_text(encoding="utf-8"))
        self.assertEqual(data["shapes"][0]["shape_type"], "rectangle")
        self.assertEqual((self.labels / "classes.txt").read_text(encoding="utf-8"), "目标\n其他\n")

    def test_reopening_labelme_keeps_native_metadata(self):
        source = self.polygon()
        data = json.loads(source.read_text(encoding="utf-8"))
        data["flags"] = {"reviewed": True}
        data["shapes"][0]["description"] = "原始说明"
        source.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        original = source.read_bytes()
        aio.sync_yolo_labels(self.images, self.labels, self.names)
        self.assertEqual(aio.seed_editor(self.images, self.labels, self.names, "labelme"), 0)
        self.assertEqual(source.read_bytes(), original)

    def test_training_copies_are_task_specific(self):
        native = self.polygon()
        source_bytes = native.read_bytes()
        dataset = self.root / "final_dataset"
        for split in ("train", "val"):
            images, labels = dataset / "images" / split, dataset / "labels" / split
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            Image.new("RGB", (100, 80)).save(images / "目标.png")
            (labels / "目标.json").write_bytes(source_bytes)
        detect_yaml, report = aio.prepare_training_dataset(dataset, self.root, self.names, "detect")
        seg_yaml, _ = aio.prepare_training_dataset(dataset, self.root, self.names, "segment")
        self.assertNotEqual(detect_yaml, seg_yaml)
        self.assertEqual(report["polygon_to_box"], 2)
        self.assertEqual(len((Path(detect_yaml).parent / "labels/train/目标.txt").read_text().split()), 5)
        self.assertEqual(len((Path(seg_yaml).parent / "labels/train/目标.txt").read_text().split()), 13)
        self.assertEqual((dataset / "labels/train/目标.json").read_bytes(), source_bytes)
        self.assertIn("final_dataset", seg_yaml)

    def test_prediction_import_archives_old_labels_and_removes_stale_pairs(self):
        old = self.box().read_bytes()
        self.polygon()
        Image.new("RGB", (100, 80)).save(self.images / "漏检.png")
        (self.labels / "漏检.txt").write_text("0 0.5 0.5 0.2 0.2", encoding="utf-8")
        predictions = self.root / "new_predictions"
        predictions.mkdir()
        (predictions / "目标.txt").write_text("0 0.2 0.2 0.2 0.2", encoding="utf-8")
        report = aio.import_predictions(self.images, predictions, self.labels, self.names)
        self.assertEqual(report["copied"], 1)
        self.assertEqual(report["archived"], 3)
        self.assertEqual((Path(report["archive"]) / "目标.txt").read_bytes(), old)
        self.assertFalse((self.labels / "漏检.txt").exists())
        self.assertFalse((self.labels / "目标.json").exists())


if __name__ == "__main__":
    unittest.main()
