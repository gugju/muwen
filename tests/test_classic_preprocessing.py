from pathlib import Path
import json
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import classic_ml as ml
from classic_preprocessing import DEFAULTS, Preprocessor, feature_size, validate_preprocessing
from classic_fixtures import classification, detection


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.random.default_rng(42).integers(0, 256, (80, 100, 3), dtype=np.uint8)

    def test_defaults_bit_exactly_match_v40_features(self):
        pic = cv2.resize(self.frame, (64, 64), interpolation=cv2.INTER_AREA)
        hog = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9).compute(cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY)).ravel()
        hist = cv2.calcHist([cv2.cvtColor(pic, cv2.COLOR_BGR2HSV)], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
        hog /= np.linalg.norm(hog)
        hist /= np.linalg.norm(hist)
        expected = np.concatenate((hog, hist)).astype(np.float32)
        expected /= np.linalg.norm(expected)
        np.testing.assert_array_equal(ml.Features().extract(self.frame), expected)

    def test_feature_dimensions_and_input_not_modified(self):
        before = self.frame.copy()
        for w, h in ((32, 32), (48, 64), (128, 128), (64, 96)):
            extractor = ml.Features(dict(width=w, height=h))
            f = extractor.extract(self.frame)
            self.assertEqual(len(f), feature_size(extractor.config))
            self.assertTrue(np.isfinite(f).all())
        np.testing.assert_array_equal(before, self.frame)

    def test_all_methods_generate_valid_shapes_and_finite_features(self):
        for blur in ("none", "gaussian", "median"):
            for threshold in ("none", "fixed", "otsu", "adaptive_mean", "adaptive_gaussian"):
                for morph in ("none", "open", "close", "erode", "dilate"):
                    p = dict(blur=blur, threshold=threshold, morph=morph, clahe=True, canny=True, contrast=1.2, brightness=-20)
                    f = ml.Features(p).extract(self.frame)
                    self.assertEqual(len(f), 1892)
                    self.assertTrue(np.isfinite(f).all())

    def test_threshold_inverse_and_color_branch_preserved(self):
        color, gray, _ = Preprocessor(dict(threshold="fixed")).process(self.frame)
        _, inverse, _ = Preprocessor(dict(threshold="fixed", inverse=True)).process(self.frame)
        np.testing.assert_array_equal(gray + inverse, np.full(gray.shape, 255, dtype=np.uint8))
        np.testing.assert_array_equal(color, Preprocessor().process(self.frame)[0])
        np.testing.assert_array_equal(ml.Features(dict(use_color=False)).extract(self.frame)[-128:], np.zeros(128))

    def test_brightness_clips_without_absolute_value(self):
        dark = np.zeros((64, 64, 3), dtype=np.uint8)
        color, _, _ = Preprocessor(dict(brightness=-50)).process(dark)
        self.assertFalse(color.any())

    def test_hsv_wraparound_red_and_outside_mask(self):
        hsv = np.zeros((64, 64, 3), dtype=np.uint8)
        hsv[:, :, 1:] = 255
        hsv[:, :20, 0] = 175
        hsv[:, 20:40, 0] = 5
        hsv[:, 40:, 0] = 90
        frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        _, gray, mask = Preprocessor(dict(hsv_enabled=True, h_min=170, h_max=10, s_min=100)).process(frame)
        self.assertTrue((mask[:, :40] == 255).all())
        self.assertFalse(mask[:, 40:].any())
        self.assertFalse(gray[:, 40:].any())
        self.assertFalse(ml.Features(dict(hsv_enabled=True, h_min=40, h_max=60)).extract(frame).any())

    def test_morph_open_removes_isolated_pixel(self):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        frame[10, 10] = 255
        frame[25:45, 25:45] = 255
        _, gray, _ = Preprocessor(dict(threshold="fixed", morph="open", morph_shape="rect")).process(frame)
        self.assertEqual(gray[10, 10], 0)
        self.assertEqual(gray[30, 30], 255)

    def test_contour_filter_maps_area_and_aspect_to_original_pixels(self):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        frame[16:48, 16:48] = 255
        p = Preprocessor(dict(threshold="fixed", filter_enabled=True, min_area=2000, aspect_min=1.8, aspect_max=2.2))
        self.assertTrue(p.accepts(frame, (4, 2)))
        self.assertFalse(p.accepts(frame))
        self.assertFalse(Preprocessor(dict(threshold="fixed", filter_enabled=True, min_area=10000)).accepts(frame, (4, 2)))
        self.assertFalse(p.accepts(np.zeros_like(frame), (4, 2)))

    def test_invalid_parameters_rejected(self):
        bad = [[], {"unknown": 1}, {"blur_kernel": 4}, {"width": 63}, {"height": 16}, {"clahe": 1},
               {"contrast": float("nan")}, {"brightness": True}, {"threshold": "bad"}, {"s_min": 200, "s_max": 100},
               {"v_min": 255, "v_max": 0}, {"adaptive_block": 10}, {"morph_kernel": 2},
               {"canny_low": 200, "canny_high": 100}, {"aspect_min": 11}, {"filter_enabled": True}]
        for p in bad:
            with self.subTest(p=p), self.assertRaises(ValueError):
                validate_preprocessing(p)


class BundlePreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="classic_v41_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.stop = threading.Event()
        self.events = []
        self.publish = lambda kind, **data: self.events.append(dict(type=kind, **data))

    def train_classifier(self, preprocessing=None):
        classes = classification(self.root / "classes")
        return ml.train(dict(task="classify", data_dir=str(classes), output_dir=str(self.root / "models"), preprocessing=preprocessing), self.stop, self.publish)

    def predict(self, bundle, preprocessing=None):
        return ml.predict(dict(task="classify", model_dir=str(bundle), predict_source=str(self.root / "classes" / "红圆" / "样本0.png"),
                               output_dir=str(self.root / "results"), preprocessing=preprocessing), self.stop, self.publish)

    def test_nondefault_training_reload_and_prediction_only_use_model_config(self):
        p = validate_preprocessing(dict(width=48, height=64, blur="gaussian", contrast=1.1, brightness=5, threshold="otsu"))
        bundle = self.train_classifier(p)
        manifest, models = ml.load_bundle(str(bundle))
        self.assertEqual(manifest["format"], ml.FORMAT_V2)
        self.assertEqual(manifest["preprocessing"], p)
        self.assertEqual(models[0].getVarCount(), feature_size(p))
        self.assertEqual(json.loads((bundle / "report.json").read_text(encoding="utf-8"))["preprocessing"], p)
        # Malformed current training parameters deliberately cannot override trained features.
        output = self.predict(bundle, dict(width="invalid"))
        report = json.loads((output / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["preprocessing"], p)
        self.assertEqual(report["records"][0]["label"], "红圆")

    def test_legacy_v40_model_loads_with_bit_exact_defaults(self):
        bundle = self.train_classifier()
        data = json.loads((bundle / "model.json").read_text(encoding="utf-8"))
        data.update(format=ml.FORMAT, feature=ml.FEATURE)
        data.pop("preprocessing")
        data.pop("feature_size")
        ml.write_json(bundle / "model.json", data)
        manifest, models = ml.load_bundle(str(bundle))
        self.assertEqual(manifest["preprocessing"], DEFAULTS)
        self.assertEqual(models[0].getVarCount(), 1892)
        self.assertEqual(json.loads((self.predict(bundle) / "report.json").read_text(encoding="utf-8"))["records"][0]["label"], "红圆")

    def test_tampered_v2_manifest_rejected_before_svm_read(self):
        bundle = self.train_classifier()
        data = json.loads((bundle / "model.json").read_text(encoding="utf-8"))
        for mutation in ({"feature_size": 100}, {"preprocessing": {}}, {"preprocessing": dict(DEFAULTS, width=63)}, {"feature": "unsupported"}):
            ml.write_json(bundle / "model.json", dict(data, **mutation))
            with patch("classic_ml.load_svm") as load, self.assertRaises(ValueError):
                ml.load_bundle(str(bundle))
            load.assert_not_called()
        # Dimension metadata can be internally consistent but mismatch the actual trained SVM.
        p = dict(DEFAULTS, width=48)
        ml.write_json(bundle / "model.json", dict(data, preprocessing=p, feature_size=feature_size(p)))
        with self.assertRaisesRegex(ValueError, "不兼容"):
            ml.load_bundle(str(bundle))

    def test_invalid_training_config_creates_no_output(self):
        with self.assertRaises(ValueError):
            self.train_classifier(dict(blur_kernel=4))
        self.assertFalse((self.root / "models").exists())

    def test_oversize_svm_training_fails_without_complete_manifest(self):
        with patch("classic_ml.MAX_SVM_BYTES", 50), self.assertRaisesRegex(ValueError, "64 MB"):
            self.train_classifier(dict(width=128, height=128))
        self.assertFalse(list(self.root.rglob("model.json")))
        self.assertEqual(json.loads(next(self.root.rglob("report.json")).read_text(encoding="utf-8"))["status"], "failed")

    def test_nondefault_detection_validation_and_prediction_filter(self):
        images, labels = detection(self.root / "detect")
        p = validate_preprocessing(dict(width=48, blur="gaussian", threshold="otsu", filter_enabled=True, min_area=5))
        bundle = ml.train(dict(task="detect", data_dir=str(images), labels_dir=str(labels), output_dir=str(self.root / "models"), preprocessing=p), self.stop, self.publish)
        output = ml.predict(dict(task="detect", model_dir=str(bundle), predict_source=str(images / "图0.png"), output_dir=str(self.root / "results")), self.stop, self.publish)
        report = json.loads((output / "report.json").read_text(encoding="utf-8"))
        self.assertTrue(report["records"][0]["detections"])
        self.assertTrue((output / "Annotations" / "图0.xml").is_file())
        manifest, models = ml.load_bundle(str(bundle))
        strict = ml.Features(dict(p, min_area=10000000))
        detections, _ = ml.detect(ml.decode_image(images / "图0.png"), models, manifest["signs"], manifest["templates"], strict, self.stop)
        self.assertEqual(detections, [])


if __name__ == "__main__":
    unittest.main()
