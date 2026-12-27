from pathlib import Path
import hashlib
import json
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import annotation_io as aio
import image_annotations as ia
from live_worker import model_signature


class Values:
    def __init__(self, data):
        self.data = data

    def cpu(self):
        return self

    def tolist(self):
        return self.data

    def __len__(self):
        return len(self.data)


def result(classes=(1,), segment=False, empty=False):
    ids = [] if empty else list(classes)
    boxes = types.SimpleNamespace(xyxy=Values([[2, 3, 35, 29] for _ in ids]), cls=Values(ids),
                                  conf=Values([0.9 for _ in ids]))
    masks = types.SimpleNamespace(xy=[np.array([[2, 3], [35, 3], [35, 29], [2, 29]]) for _ in ids]) if segment else None
    return types.SimpleNamespace(boxes=boxes, masks=masks)


class AnnotationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="auto_label_test_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.images = self.root / "中文图片"
        self.images.mkdir()
        self.image = self.images / "药片.png"
        Image.new("RGB", (48, 32), "white").save(self.image)
        self.model_file = self.root / "模型.pt"
        self.model_file.write_bytes(b"local placeholder")
        self.options = dict(model=str(self.model_file), source_kind="image_folder", image_source=str(self.images),
                            annotation_output=str(self.root / "标注"), annotation_classes=[1], conf=0.25, imgsz=64, device="cpu")
        self.metadata = dict(task="detect", signature=model_signature(self.model_file), names={"0": "行人", "1": "药片"})
        self.messages = []
        self.stop = threading.Event()

    def run_batch(self, returned=None, predict=None):
        def publish(kind, **data):
            self.messages.append(dict(type=kind, **data))
        model = types.SimpleNamespace(predict=predict or (lambda *a, **k: [returned or result()]))
        return ia.run_annotation(model, self.options, self.metadata, self.stop, publish=publish)

    def report(self, session):
        return json.loads((session / "report.json").read_text(encoding="utf-8"))

    def test_detect_preserves_full_class_table_and_selected_id(self):
        session = self.run_batch(returned=result(classes=(0, 1)))
        self.assertEqual((session / "classes.txt").read_text(encoding="utf-8"), "行人\n药片\n")
        label = session / "labels/药片.txt"
        self.assertTrue(label.read_text().startswith("1 "))
        shapes, _ = aio.read_annotation(session / "images/药片.png", label, ["行人", "药片"])
        self.assertEqual([s.label for s in shapes], ["药片"])
        self.assertEqual(self.report(session)["saved"], 1)
        import dataset_library
        self.assertAlmostEqual(dataset_library.inspect(session).samples[0].score, .9)

    def test_predict_receives_filtered_classes_and_options(self):
        calls = []
        def predict(frame, **kwargs):
            calls.append(kwargs)
            return [result()]
        self.run_batch(predict=predict)
        self.assertEqual(calls[0]["classes"], [1])
        self.assertEqual(calls[0]["device"], "cpu")
        self.assertFalse(calls[0]["save"])

    def test_segment_round_trip_real_polygon(self):
        self.metadata["task"] = "segment"
        session = self.run_batch(returned=result(segment=True))
        label = session / "labels/药片.txt"
        self.assertEqual(len(label.read_text().split()), 9)
        shapes, _ = aio.read_annotation(session / "images/药片.png", label, ["行人", "药片"], "yolo_segment")
        self.assertEqual(shapes[0].kind, "polygon")

    def test_segment_missing_mask_is_failure_without_output_pair(self):
        self.metadata["task"] = "segment"
        session = self.run_batch()
        self.assertEqual(self.report(session)["failed"], 1)
        self.assertFalse(list((session / "labels").iterdir()))
        self.assertFalse(list((session / "images").iterdir()))

    def test_empty_is_explicit_review_record_not_background_claim(self):
        session = self.run_batch(returned=result(empty=True))
        self.assertEqual((session / "labels/药片.txt").read_text(), "")
        report = self.report(session)
        self.assertEqual(report["empty"], 1)
        self.assertEqual(report["records"][0]["status"], "empty")

    def test_damaged_image_does_not_prevent_later_good_image(self):
        (self.images / "a坏图.jpg").write_bytes(b"invalid")
        session = self.run_batch()
        report = self.report(session)
        self.assertEqual((report["saved"], report["failed"], report["processed"]), (1, 1, 2))
        self.assertEqual(report["status"], "completed_with_errors")
        self.assertEqual(len(list((session / "images").iterdir())), 1)

    def test_rerun_does_not_touch_sources_or_previous_output(self):
        original_label = self.images / "药片.txt"
        original_label.write_text("user label")
        before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.images.iterdir()}
        first = self.run_batch()
        old_label = (first / "labels/药片.txt").read_bytes()
        second = self.run_batch(returned=result(empty=True))
        self.assertNotEqual(first, second)
        self.assertEqual(old_label, (first / "labels/药片.txt").read_bytes())
        self.assertEqual(before, {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.images.iterdir()})

    def test_pre_stopped_batch_does_not_predict(self):
        self.stop.set()
        def predict(*a, **k):
            self.fail("predict after stop")
        session = self.run_batch(predict=predict)
        self.assertEqual(self.report(session)["status"], "stopped")
        self.assertEqual(self.report(session)["saved"], 0)

    def test_stop_during_predict_does_not_commit_current_image(self):
        def predict(*a, **k):
            self.stop.set()
            return [result()]
        session = self.run_batch(predict=predict)
        self.assertEqual(self.report(session)["processed"], 0)
        self.assertFalse(list((session / "images").iterdir()))

    def test_stop_between_images_preserves_complete_pairs(self):
        Image.new("RGB", (48, 32)).save(self.images / "后续.png")
        def publish(kind, **data):
            if kind == "image_result":
                self.stop.set()
        session = ia.run_annotation(types.SimpleNamespace(predict=lambda *a, **k: [result()]), self.options,
                                    self.metadata, self.stop, publish=publish)
        self.assertEqual((self.report(session)["saved"], self.report(session)["status"]), (1, "stopped"))

    def test_file_commit_failure_rolls_back_image(self):
        original = Path.replace
        def replace(path, target):
            if Path(target).parent.name == "labels":
                raise OSError("simulated full disk")
            return original(path, target)
        with patch.object(Path, "replace", replace):
            session = self.run_batch()
        self.assertFalse(list((session / "images").iterdir()))
        self.assertFalse(list((session / "labels").iterdir()))
        self.assertEqual(self.report(session)["failed"], 1)

    def test_invalid_geometry_is_not_saved(self):
        returned = result()
        returned.boxes.xyxy = Values([[0, 0, 999, 999]])
        session = self.run_batch(returned=returned)
        self.assertEqual(self.report(session)["failed"], 1)

    def test_duplicate_stems_rejected(self):
        Image.new("RGB", (48, 32)).save(self.images / "药片.jpg")
        with self.assertRaisesRegex(ValueError, "同名"):
            ia.validate_options(self.options)

    def test_empty_folder_and_empty_class_selection_rejected(self):
        self.options["annotation_classes"] = []
        with self.assertRaisesRegex(ValueError, "勾选"):
            ia.validate_options(self.options)
        self.options["annotation_classes"] = [1]
        empty = self.root / "empty"
        empty.mkdir()
        self.options["image_source"] = str(empty)
        with self.assertRaisesRegex(ValueError, "没有"):
            ia.validate_options(self.options)

    def test_single_image_and_changed_model_signature(self):
        self.options.update(source_kind="image", image_source=str(self.image))
        signature, images, _ = ia.validate_options(self.options)
        self.assertEqual(images, [self.image])
        self.options["expected_signature"] = signature
        self.model_file.write_bytes(b"changed checkpoint")
        with self.assertRaisesRegex(ValueError, "改变"):
            ia.validate_options(self.options)

    def test_sparse_or_duplicate_model_names_rejected(self):
        for names in ({"0": "a", "2": "b"}, {"0": "a", "1": "a"}):
            self.metadata["names"] = names
            with self.assertRaises(ValueError):
                self.run_batch()


if __name__ == "__main__":
    unittest.main()
