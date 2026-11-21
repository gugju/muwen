from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import classic_ml as ml
from classic_fixtures import classification, detection
from opencv_annotations import Box, ManualSession, validate_options


class ClassicTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="cv_classic_tests_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.stop = threading.Event()
        self.messages = []

    def publish(self, kind, **data):
        self.messages.append(dict(type=kind, **data))

    def classify_options(self):
        return dict(task="classify", data_dir=str(classification(self.root / "类别数据")), output_dir=str(self.root / "模型输出"))

    def detect_options(self):
        images, labels = detection(self.root / "框数据")
        return dict(task="detect", data_dir=str(images), labels_dir=str(labels), output_dir=str(self.root / "模型输出"))

    def test_classification_split_disjoint_and_reproducible(self):
        data = ml.scan_dataset(self.classify_options())
        train, val = ml.split_records(data)
        self.assertFalse({r["image"] for r in train} & {r["image"] for r in val})
        self.assertEqual([len(train), len(val)], [10, 2])
        self.assertEqual((train, val), ml.split_records(data))

    def test_classification_needs_multiple_classes_and_enough_images(self):
        options = self.classify_options()
        options["data_dir"] = str(Path(options["data_dir"]) / "红圆")
        with self.assertRaisesRegex(ValueError, "2–50"):
            ml.scan_dataset(options)

    def test_duplicates_are_not_split_across_train_validation(self):
        options = self.classify_options()
        p = Path(options["data_dir"]) / "红圆" / "样本0.png"
        p.with_name("重复.png").write_bytes(p.read_bytes())
        with self.assertRaisesRegex(ValueError, "重复"):
            ml.scan_dataset(options)

    def test_detection_missing_xml_not_background(self):
        options = self.detect_options()
        (Path(options["labels_dir"]) / "图0.xml").unlink()
        with self.assertRaisesRegex(ValueError, "缺少"):
            ml.scan_dataset(options)

    def test_detector_split_at_original_image_level(self):
        data = ml.scan_dataset(self.detect_options())
        train, val = ml.split_records(data)
        self.assertFalse({r["image"] for r in train} & {r["image"] for r in val})
        self.assertTrue(any(r["shapes"] for r in val))
        self.assertGreaterEqual(sum(bool(r["shapes"]) for r in train), 2)

    def test_output_must_not_pollute_source(self):
        source = self.root / "source"
        source.mkdir()
        for path in (source, source / "results"):
            with self.assertRaises(ValueError):
                ml.output_dir(str(path), [source])

    def test_real_classification_train_load_predict_and_original_unchanged(self):
        options = self.classify_options()
        sources = {p: p.read_bytes() for p in Path(options["data_dir"]).rglob("*.png")}
        bundle = ml.train(options, self.stop, self.publish)
        manifest, models = ml.load_bundle(str(bundle))
        self.assertEqual(manifest["task"], "classify")
        self.assertEqual(models[0].getVarCount(), ml.FEATURE_SIZE)
        report = __import__("json").loads((bundle / "report.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(report["metrics"]["accuracy"], .99)
        for name in ("红圆", "蓝块"):
            self.messages.clear()
            output = ml.predict(dict(model_dir=str(bundle), predict_source=str(Path(options["data_dir"]) / name / "样本0.png"),
                                     output_dir=str(self.root / "预测输出")), self.stop, self.publish)
            record = next(m["record"] for m in self.messages if m["type"] == "prediction")
            self.assertEqual(record["label"], name)
            self.assertTrue((output / "predictions.csv").is_file())
        self.assertTrue(all(p.read_bytes() == content for p, content in sources.items()))

    def test_real_detection_train_load_predict_and_standard_voc(self):
        options = self.detect_options()
        sources = {p: p.read_bytes() for p in (self.root / "框数据").rglob("*") if p.is_file()}
        bundle = ml.train(options, self.stop, self.publish)
        manifest, models = ml.load_bundle(str(bundle))
        self.assertEqual(manifest["task"], "detect")
        self.assertEqual(len(models), 1)
        self.messages.clear()
        output = ml.predict(dict(model_dir=str(bundle), predict_source=str(Path(options["data_dir"]) / "图0.png"),
                                 output_dir=str(self.root / "预测输出")), self.stop, self.publish)
        record = next(m["record"] for m in self.messages if m["type"] == "prediction")
        self.assertEqual(record["status"], "predicted")
        self.assertTrue(record["detections"])
        self.assertTrue(any(ml.iou(d["box"], [16, 20, 40, 44]) >= .5 for d in record["detections"]))
        xml = ET.parse(output / "Annotations" / "图0.xml")
        self.assertEqual(xml.findtext("object/name"), "红目标")
        self.assertTrue(all(p.read_bytes() == content for p, content in sources.items()))

    def test_nms_preserves_different_classes(self):
        d = [dict(class_id=0, box=[0, 0, 10, 10], score=1), dict(class_id=0, box=[1, 1, 11, 11], score=.8),
             dict(class_id=1, box=[0, 0, 10, 10], score=.7)]
        self.assertEqual([r["class_id"] for r in ml.nms(d)], [0, 1])

    def test_background_sampling_not_through_target(self):
        import random
        target = [20, 20, 60, 60]
        boxes = ml.background_boxes(100, 100, [target], random.Random(42))
        self.assertEqual(len(boxes), 8)
        self.assertTrue(all(ml.intersection(b, target) <= .02 * min(ml.area(b), ml.area(target)) for b in boxes))

    def test_sliding_window_bound_includes_edges(self):
        boxes, factor = ml.sliding_windows(900, 600, [[.08, .1], [.15, .12]], 300)
        self.assertLessEqual(len(boxes), 300)
        self.assertGreater(factor, 1)
        self.assertTrue(any(b[2] == 900 and b[3] == 600 for b in boxes))

    def test_metrics_match_one_to_one(self):
        from annotation_io import Shape
        r = [dict(shapes=[Shape("a", [(0, 0), (10, 10)], "box")])]
        d = [[dict(class_id=0, box=[0, 0, 10, 10], score=1), dict(class_id=0, box=[0, 0, 10, 10], score=.9)]]
        m = ml.detection_metrics(r, d, ["a"])["overall"]
        self.assertEqual((m["tp"], m["fp"], m["fn"]), (1, 1, 0))

    def test_pre_stopped_training_has_no_complete_model(self):
        options = self.classify_options()
        self.stop.set()
        with self.assertRaises(ml.Stopped):
            ml.train(options, self.stop, self.publish)
        self.assertFalse(list(self.root.rglob("model.json")))

    def test_stop_after_session_keeps_report_not_model(self):
        options = self.classify_options()
        def stop_at_session(kind, **data):
            if kind == "session":
                self.stop.set()
        with self.assertRaises(ml.Stopped):
            ml.train(options, self.stop, stop_at_session)
        self.assertFalse(list(self.root.rglob("model.json")))
        report = list(self.root.rglob("report.json"))[0]
        self.assertIn('"status": "stopped"', report.read_text(encoding="utf-8"))

    def test_failed_training_is_not_loadable(self):
        options = self.classify_options()
        with patch("classic_ml.fit_svm", side_effect=ValueError("test failure")):
            with self.assertRaisesRegex(ValueError, "test failure"):
                ml.train(options, self.stop, self.publish)
        self.assertFalse(list(self.root.rglob("model.json")))

    def test_corrupt_prediction_is_failed_record_not_success(self):
        options = self.classify_options()
        bundle = ml.train(options, self.stop, self.publish)
        broken = self.root / "损坏.jpg"
        broken.write_bytes(b"broken")
        self.messages.clear()
        ml.predict(dict(model_dir=str(bundle), predict_source=str(broken), output_dir=str(self.root / "预测输出")), self.stop, self.publish)
        r = next(m["record"] for m in self.messages if m["type"] == "prediction")
        self.assertEqual(r["status"], "failed")
        self.assertNotIn("preview", r)

    def test_failed_preview_does_not_leave_success_xml(self):
        options = self.detect_options()
        bundle = ml.train(options, self.stop, self.publish)
        with patch("classic_ml.preview", side_effect=OSError("preview failed")):
            output = ml.predict(dict(model_dir=str(bundle), predict_source=str(Path(options["data_dir"]) / "图0.png"),
                                     output_dir=str(self.root / "预测输出")), self.stop, self.publish)
        self.assertFalse(list((output / "Annotations").glob("*.xml")))
        self.assertFalse(list((output / "previews").glob("*.jpg")))

    def test_prediction_cannot_silently_mix_task_and_model(self):
        options = self.classify_options()
        bundle = ml.train(options, self.stop, self.publish)
        with self.assertRaisesRegex(ValueError, "任务与 SVM 模型不一致"):
            ml.predict(dict(task="detect", model_dir=str(bundle), predict_source=str(Path(options["data_dir"]) / "红圆" / "样本0.png"),
                            output_dir=str(self.root / "预测输出")), self.stop, self.publish)
        self.assertFalse((self.root / "预测输出").exists())


class VocTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="cv_voc_tests_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.images, self.labels = detection(self.root / "data")
        self.options = dict(source_kind="manual_folder", image_source=str(self.images), manual_classes="红目标",
                            manual_labels=str(self.labels), manual_label_format="voc", manual_save_dir=str(self.root / "输出XML"))

    def session(self):
        return ManualSession(*validate_options(self.options), label_format="voc", save_dir=self.options["manual_save_dir"])

    def test_load_voc_save_valid_xml_no_yolo_and_no_original_changes(self):
        before = {p: p.read_bytes() for p in self.labels.iterdir()}
        session = self.session()
        session.load(0)
        self.assertTrue(session.editor.boxes)
        session.editor.boxes = [Box(0, 10, 10, 30, 30)]
        target = session.save()
        xml = ET.parse(target)
        self.assertEqual(xml.findtext("object/bndbox/xmin"), "10")
        self.assertEqual(xml.findtext("object/name"), "红目标")
        self.assertFalse(list(target.parent.glob("*.txt")))
        self.assertTrue(all(p.read_bytes() == text for p, text in before.items()))
        self.assertEqual(session.unsaved_count, 0)

    def test_empty_xml_is_explicit_background(self):
        session = self.session()
        session.load(0)
        session.editor.boxes = []
        xml = ET.parse(session.save())
        self.assertEqual(xml.findall("object"), [])
        self.assertEqual(xml.findtext("size/width"), "96")

    def test_overwrite_backs_up_old_xml(self):
        session = self.session()
        session.load(0)
        target = session.save()
        original = target.read_bytes()
        session.editor.boxes = []
        session.save()
        backups = list(target.parent.glob(target.name + ".bak-*"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_bytes(), original)

    def test_backup_failure_does_not_overwrite(self):
        session = self.session()
        session.load(0)
        target = session.save()
        original = target.read_bytes()
        session.editor.boxes = []
        with patch("shutil.copy2", side_effect=OSError("backup failed")):
            with self.assertRaises(OSError):
                session.save()
        self.assertEqual(target.read_bytes(), original)
        self.assertFalse(list(target.parent.glob(".pending-*")))


if __name__ == "__main__":
    unittest.main()
