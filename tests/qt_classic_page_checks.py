"""与 cv2 / torch 隔离的传统工作台 Qt 回归。"""
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PySide6.QtWidgets import QApplication, QLineEdit, QWidget, QMessageBox
from classic_page import ClassicPage
from classic_preprocessing import DEFAULTS


class Host(QWidget):
    def __init__(self):
        super().__init__()
        self.ed_python = QLineEdit(sys.executable)
        self.runner = types.SimpleNamespace(is_running=False)
        self._light_busy = False

    def on_check_environment(self):
        pass

    def set_busy(self, busy):
        self._light_busy = busy

    def save_config_from_widgets(self):
        pass


class PageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.host = Host()
        self.page = ClassicPage(self.host)
        self.addCleanup(self.host.deleteLater)

    def test_task_switch_has_distinct_label_conventions(self):
        self.assertTrue(self.page.labels_row.isHidden())
        self.assertTrue(self.page.annotate_button.isHidden())
        self.page.cb_task.setCurrentIndex(1)
        self.assertFalse(self.page.labels_row.isHidden())
        self.assertFalse(self.page.annotate_button.isHidden())
        self.assertIn("VOC", self.page.data_hint.text())

    def test_settings_roundtrip(self):
        self.page.cb_task.setCurrentIndex(1)
        self.page.ed_data.setText("图片")
        self.page.ed_labels.setText("Annotations")
        self.page.manual_classes.setText("苹果,杯子")
        other = ClassicPage(self.host)
        other.load_config(self.page.get_config())
        self.assertEqual(other.cb_task.currentData(), "detect")
        self.assertEqual(other.ed_labels.text(), "Annotations")
        self.assertEqual(other.manual_classes.text(), "苹果,杯子")

    def test_other_jobs_block_all_launches(self):
        self.host._light_busy = True
        with patch.object(self.page, "_launch") as launch:
            for action in ("inspect", "train", "predict", "preprocess"):
                self.page.start(action)
            self.page.start_annotation()
        launch.assert_not_called()

    def test_no_data_or_output_does_not_launch(self):
        with patch.object(self.page, "_launch") as launch:
            self.page.start("train")
        launch.assert_not_called()
        self.assertTrue(self.page.had_error)

    def test_annotation_launches_voc_only_after_confirmation(self):
        with tempfile.TemporaryDirectory(prefix="qt_voc_page_") as temp:
            root = Path(temp)
            images = root / "images"
            images.mkdir()
            (images / "a.png").write_bytes(b"worker decodes")
            self.page.cb_task.setCurrentIndex(1)
            self.page.ed_data.setText(str(images))
            self.page.ed_labels.setText(str(root / "Annotations"))
            self.page.manual_classes.setText("苹果")
            with patch.object(self.page, "_launch") as launch, patch.object(QMessageBox, "question", return_value=QMessageBox.No):
                self.page.start_annotation()
                launch.assert_not_called()
            with patch.object(self.page, "_launch") as launch, patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
                self.page.start_annotation()
            action, options = launch.call_args.args
            self.assertEqual(action, "annotate")
            self.assertEqual(options["manual_label_format"], "voc")
            self.assertIn("manual_save_dir", options)

    def test_bad_preview_is_rejected(self):
        with self.assertRaises(ValueError):
            self.page.handle(dict(type="preview", jpeg="invalid!"))

    def test_trained_classification_metrics_not_probability(self):
        self.page.handle(dict(type="trained", path="model", report=dict(task="classify", metrics=dict(accuracy=.75, validation_images=8))))
        self.assertIn("75.0%", self.page.summary.text())
        self.assertEqual(self.page.ed_model.text(), "model")

    def test_trained_detector_is_precision_recall_not_map(self):
        self.page.handle(dict(type="trained", path="model", report=dict(task="detect", metrics=dict(overall=dict(precision=.5, recall=.8)))))
        self.assertIn("不是 mAP", self.page.summary.text())

    def test_record_table_is_bounded(self):
        for index in range(210):
            self.page.handle(dict(type="prediction", current=index, total=210,
                                  record=dict(image_name=f"{index}.png", result="a", status="predicted")))
        self.assertEqual(self.page.results.rowCount(), 200)

    def test_external_busy_disables_controls(self):
        self.page.set_external_busy(True)
        self.assertFalse(self.page.train_button.isEnabled())
        self.assertFalse(self.page.predict_button.isEnabled())
        self.assertFalse(self.page.preprocess_button.isEnabled())
        self.assertFalse(self.page.model_parameters_button.isEnabled())
        self.page.set_external_busy(False)
        self.assertTrue(self.page.inspect_button.isEnabled())

    def test_preprocessing_roundtrip_and_reset(self):
        self.page.preprocess_widgets["width"].setValue(48)
        self.page.preprocess_widgets["threshold"].setCurrentIndex(2)
        self.page.preprocess_widgets["blur"].setCurrentIndex(1)
        self.page.ed_preview.setText("样图.png")
        other = ClassicPage(self.host)
        other.load_config(self.page.get_config())
        self.assertEqual(other.get_config(), self.page.get_config())
        other.reset_preprocessing_button.click()
        self.assertEqual(other.get_config()["preprocessing"], DEFAULTS)

    def test_old_configuration_uses_defaults_invalid_config_warns(self):
        self.page.load_config({})
        self.assertEqual(self.page.get_config()["preprocessing"], DEFAULTS)
        self.page.load_config(dict(preprocessing=dict(width=63)))
        self.assertEqual(self.page.get_config()["preprocessing"], DEFAULTS)
        self.assertTrue(self.page.had_error)
        self.assertIn("保存的预处理配置无效", self.page.error.text())

    def test_mode_dependent_controls(self):
        self.assertFalse(self.page.preprocess_widgets["threshold_value"].isEnabled())
        self.assertFalse(self.page.preprocess_tabs.isTabEnabled(3))
        self.page.preprocess_widgets["threshold"].setCurrentIndex(1)
        self.assertTrue(self.page.preprocess_widgets["threshold_value"].isEnabled())
        self.page.preprocess_widgets["threshold"].setCurrentIndex(3)
        self.assertTrue(self.page.preprocess_widgets["adaptive_c"].isEnabled())
        self.assertFalse(self.page.preprocess_widgets["threshold_value"].isEnabled())
        self.page.cb_task.setCurrentIndex(1)
        self.assertTrue(self.page.preprocess_tabs.isTabEnabled(3))

    def test_preview_only_needs_image_and_current_config(self):
        with tempfile.TemporaryDirectory() as temp:
            image = Path(temp) / "a.png"
            image.write_bytes(b"child decodes")
            self.page.ed_preview.setText(str(image))
            with patch.object(self.page, "_launch") as launch:
                self.page.start("preprocess")
            action, options = launch.call_args.args
            self.assertEqual(action, "preprocess")
            self.assertEqual(options["preprocessing"], DEFAULTS)
        self.page.preprocess_widgets["width"].setValue(63)
        with patch.object(self.page, "_launch") as launch:
            self.page.start("preprocess")
        launch.assert_not_called()

    def test_prediction_does_not_validate_current_training_parameters(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image = root / "a.png"
            image.write_bytes(b"child decodes")
            self.page.ed_model.setText(str(root))
            self.page.ed_source.setText(str(image))
            self.page.ed_predict_output.setText(str(root / "out"))
            self.page.preprocess_widgets["width"].setValue(63)
            with patch.object(self.page, "_launch") as launch:
                self.page.start("predict")
            self.assertEqual(launch.call_args.args[0], "predict")

    def test_read_model_parameters_is_readonly_and_does_not_import_cv2(self):
        import json
        import classic_ml as ml
        from classic_preprocessing import feature_size
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            p = dict(DEFAULTS, width=48)
            text = json.dumps(dict(format=ml.FORMAT_V2, feature=ml.FEATURE_V2, feature_size=feature_size(p),
                                   preprocessing=p, task="classify", names=["a", "b"]))
            (root / "model.json").write_text(text, encoding="utf-8")
            self.page.ed_model.setText(str(root))
            self.page._read_model_parameters()
            self.assertEqual(self.page.get_config()["preprocessing"], p)
            self.assertEqual((root / "model.json").read_text(encoding="utf-8"), text)
        self.assertNotIn("cv2", sys.modules)
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main()
