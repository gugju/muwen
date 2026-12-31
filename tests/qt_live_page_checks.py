"""独立运行的 Qt 单测；与 torch 作业单测隔离，避免 Windows DLL 导入顺序冲突。"""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QLineEdit, QWidget

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from live_page import LivePage
from task_manager import TaskManager


class Host(QWidget):
    def __init__(self):
        super().__init__()
        self.ed_python = QLineEdit(sys.executable)
        self.tasks = TaskManager()

    def on_check_environment(self):
        pass

    def save_config_from_widgets(self):
        pass


class PageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.host = Host()
        self.page = LivePage(self.host)
        self.addCleanup(self.host.deleteLater)
        self.model = str(Path(__file__).resolve().parents[1] / "yolo11n.pt")
        self.page.mode = "inspect"
        self.page.loaded_python = sys.executable
        self.metadata = dict(type="model", task="detect", names={"0": "行人", "1": "汽车"},
                             signature=dict(path=self.model, size=1, mtime_ns=1))
        self.page._handle(self.metadata)

    def test_onnx_choices_and_pt_device_are_independent(self):
        p = self.page
        p.ed_device.setText("1")
        signature = dict(path="model.onnx", manifest="abc", imgsz=640)
        hw = dict(gpus=[dict(id=0, name="RTX")], cuda=True, tensorrt=101601)
        p._handle(dict(self.metadata, signature=signature, hardware=hw))
        self.assertEqual([p.cb_engine.itemData(i) for i in range(p.cb_engine.count())],
                         ["auto", "tensorrt:0", "cuda:0", "cpu"])
        p.cb_engine.setCurrentIndex(1)
        self.assertEqual(p.get_config()["device"], "tensorrt:0")
        p._handle(dict(type="started", session_dir="test", engine="tensorrt:0", cache="hit"))
        self.assertIn("复用缓存", p.engine_info.text())
        p._invalidate_model()
        self.assertEqual(p.get_config()["device"], "1")
        p._show_engines(dict(gpus=[], issues=["unavailable"]))
        self.assertFalse(p.cb_engine.model().item(p.cb_engine.currentIndex()).isEnabled())
        p.cb_engine.setCurrentIndex(p.cb_engine.findData("cpu"))
        self.assertEqual(p.get_config()["device"], "cpu")

    def test_legacy_onnx_gpu_choice_and_no_tensorrt(self):
        p = self.page
        p.load_config(dict(model="model.onnx", device="0"))
        p._show_engines(dict(gpus=[dict(id=0, name="NVIDIA")], cuda=True))
        self.assertEqual(p.cb_engine.currentData(), "cuda:0")
        self.assertEqual(p.cb_engine.findData("tensorrt:0"), -1)
        p.load_config(dict(model="model.onnx", device=""))
        p._show_engines(dict(gpus=[]))
        self.assertEqual(p.cb_engine.currentData(), "cpu")

    def test_reinspect_same_model_preserves_current_class_selection(self):
        self.page.class_list.item(1).setCheckState(Qt.Checked)
        self.page._invalidate_model()
        self.page._handle(self.metadata)
        self.assertEqual(self.page._selected_classes(), [1])

    def test_changed_model_does_not_apply_previous_class_ids(self):
        self.page.class_list.item(1).setCheckState(Qt.Checked)
        self.page._invalidate_model()
        other = dict(self.metadata, signature=dict(path="another.pt", size=1, mtime_ns=1))
        self.page._handle(other)
        self.assertEqual(self.page._selected_classes(), [])

    def test_invalid_preview_is_bounded_error_and_requests_stop(self):
        self.page.mode = "run"
        self.page.latest_frame = dict(jpeg="not-a-jpeg!", counts={"0": 1, "1": 0},
                                     frame_index=1, source_seconds=0, fps=1)
        with patch.object(self.page, "stop") as stop:
            self.page._render_frame()
        self.assertTrue(self.page.had_error)
        stop.assert_called_once()

    def test_auxiliary_open_error_does_not_mark_running_detection_failed(self):
        self.page.mode = "run"
        self.page.state.setText("检测中")
        self.page.open_output()
        self.assertFalse(self.page.had_error)
        self.assertEqual(self.page.state.text(), "检测中")
        self.assertIn("尚未创建", self.page.error.text())

    def test_frame_counts_are_replaced(self):
        import base64
        from PySide6.QtCore import QBuffer, QIODevice
        from PySide6.QtGui import QImage
        pic = QImage(16, 16, QImage.Format_RGB32)
        pic.fill(Qt.black)
        buffer = QBuffer()
        buffer.open(QIODevice.WriteOnly)
        pic.save(buffer, "JPG")
        jpeg = base64.b64encode(bytes(buffer.data())).decode("ascii")
        for counts in ({"0": 3, "1": 1}, {"0": 0, "1": 0}):
            self.page._handle(dict(type="frame", jpeg=jpeg, counts=counts,
                                   frame_index=1, source_seconds=0, fps=2))
            self.page._render_frame()
            self.assertEqual(self.page.total.text(), f"{sum(counts.values())} 个")
            self.assertEqual(self.page.counts.item(0, 1).text(), str(counts["0"]))

    def test_protocol_rejects_bad_counts_before_rendering(self):
        with self.assertRaises((ValueError, TypeError)):
            self.page._handle(dict(type="frame", jpeg="", counts={"0": -1},
                                   frame_index=1, source_seconds=0, fps=2))

    def test_event_table_bounded_without_losing_record_link(self):
        record = dict(timestamp="2026-11-19T10:00:00+08:00", triggered_names=["行人"],
                      counts={"0": 1}, triggered_classes=[0], screenshot="missing.jpg")
        for i in range(205):
            self.page._handle(dict(type="event", record=dict(record, event_id=str(i))))
        self.assertEqual(self.page.events.rowCount(), 200)
        self.assertEqual(self.page.events.item(0, 0).data(Qt.UserRole)["event_id"], "204")

    def test_training_job_blocks_detection(self):
        self.host.tasks.begin("runner")
        with patch.object(self.page, "_launch") as launch:
            self.page.inspect_model()
        launch.assert_not_called()
        self.assertIn("任务仍在运行", self.page.error.text())

    def test_manual_mode_hides_model_and_output_controls(self):
        self.page.cb_source.setCurrentIndex(self.page.cb_source.findData("manual_folder"))
        self.assertTrue(self.page.model_group.isHidden())
        self.assertTrue(self.page.image_group.isHidden())
        self.assertTrue(self.page.event_group.isHidden())
        self.assertFalse(self.page.manual_group.isHidden())
        self.assertTrue(self.page.open_button.isHidden())
        self.assertEqual(self.page.start_button.text(), "打开人工画框窗口")
        self.assertTrue(all(not b.isEnabled() for b in self.page.review_buttons))

    def test_manual_launch_without_model_or_output(self):
        with tempfile.TemporaryDirectory() as temp:
            image = Path(temp) / "example.png"
            image.write_bytes(b"decoding happens in worker")
            self.page.cb_source.setCurrentIndex(self.page.cb_source.findData("manual_image"))
            self.page.ed_image.setText(str(image))
            self.page.ed_manual_classes.setText("pill,package")
            self.page.metadata = None
            with patch.object(self.page, "_launch") as launch:
                self.page.start_detection()
            launch.assert_called_once()
            mode, options = launch.call_args.args
            self.assertEqual(mode, "manual")
            self.assertEqual(set(options), {"source_kind", "image_source", "manual_classes", "manual_labels"})
            self.assertFalse(self.page.had_error)

    def test_manual_settings_roundtrip(self):
        self.page.cb_source.setCurrentIndex(self.page.cb_source.findData("manual_folder"))
        self.page.ed_manual_classes.setText("药片,包装")
        self.page.ed_manual_labels.setText("existing-labels")
        saved = self.page.get_config()
        other = LivePage(self.host)
        other.load_config(saved)
        self.assertEqual(other.cb_source.currentData(), "manual_folder")
        self.assertEqual(other.ed_manual_classes.text(), "药片,包装")
        self.assertEqual(other.ed_manual_labels.text(), "existing-labels")

    def test_manual_status_and_invalid_progress(self):
        self.page.mode = "manual"
        self.page._handle(dict(type="manual_started", total=2))
        self.page._handle(dict(type="manual_status", index=1, total=2, objects=4, image_name="药片.png"))
        self.assertIn("4 个框（未保存）", self.page.telemetry.text())
        self.page._handle(dict(type="ended", reason="人工画框已结束 · 未保存标签"))
        self.assertTrue(self.page._received_end)
        with self.assertRaises(ValueError):
            self.page._handle(dict(type="manual_status", index=3, total=2, objects=4, image_name="药片.png"))

    def image_mode(self):
        self.page.cb_source.setCurrentIndex(self.page.cb_source.findData("image_folder"))

    def test_image_mode_controls_and_independent_classes(self):
        self.image_mode()
        self.assertTrue(self.page.event_group.isHidden())
        self.assertFalse(self.page.image_group.isHidden())
        self.assertTrue(self.page.sp_camera.isHidden())
        self.assertEqual(self.page.start_button.text(), "开始图片标注")
        self.assertEqual(self.page._selected_image_classes(), [0, 1])
        self.page.class_list.item(1).setCheckState(Qt.Checked)
        self.page._select_image_classes(False)
        self.assertEqual(self.page._selected_classes(), [1])
        self.page._invalidate_model()
        self.page._handle(self.metadata)
        self.assertEqual(self.page._selected_image_classes(), [])
        self.assertEqual(self.page._selected_classes(), [1])

    def test_image_choices_survive_other_mode_worker_model_message(self):
        self.page.class_list.item(1).setCheckState(Qt.Checked)
        self.page.image_classes.item(0).setCheckState(Qt.Unchecked)
        self.page._run_options = self.page.get_config()
        for mode in ("run", "annotate"):
            self.page.mode = mode
            self.page._handle(self.metadata)
            self.assertEqual(self.page._selected_classes(), [1])
            self.assertEqual(self.page._selected_image_classes(), [1])

    def test_image_paths_persist_separately_from_event_paths(self):
        self.image_mode()
        self.page.ed_image.setText("images/train")
        self.page.ed_annotation_output.setText("new-labels")
        self.page.ed_output.setText("live-events")
        saved = self.page.get_config()
        other = LivePage(self.host)
        other.load_config(saved)
        self.assertEqual(other.ed_image.text(), "images/train")
        self.assertEqual(other.ed_annotation_output.text(), "new-labels")
        self.assertEqual(other.ed_output.text(), "live-events")
        self.assertEqual(other.cb_source.currentData(), "image_folder")

    def test_no_selected_image_classes_blocks_launch(self):
        self.image_mode()
        self.page._select_image_classes(False)
        self.page.ed_image.setText(str(Path(__file__).resolve().parents[1]))
        self.page.ed_model.setText(self.model)
        self.page._handle(self.metadata)
        self.page._select_image_classes(False)
        with patch.object(self.page, "_launch") as launch, patch("image_annotations.validate_options", side_effect=ValueError("请至少勾选一个类别")):
            self.page.start_detection()
        launch.assert_not_called()
        self.assertIn("勾选", self.page.error.text())

    def test_image_progress_and_failed_record_table_bounded(self):
        self.image_mode()
        self.page.mode = "annotate"
        self.page._handle(dict(type="annotation_started", session_dir="new-session", total=205, task="detect"))
        for i in range(1, 206):
            record = dict(image_name=f"{i}.png", index=i, objects=0, status="empty", preview="a.jpg")
            self.page._handle(dict(type="image_result", record=record, total=205, processed=i, saved=i, empty=i, failed=0))
        self.assertEqual(self.page.image_results.rowCount(), 200)
        self.assertIn("未检出，待复核", self.page.image_results.item(0, 1).text())
        self.assertEqual(self.page._image_saved, 205)
        self.assertEqual(self.page.image_session_dir, "new-session")
        self.assertEqual(self.page.session_dir, "")

    def test_bad_image_progress_rejected(self):
        with self.assertRaises(ValueError):
            self.page._handle(dict(type="image_result", total=1, processed=1, saved=2, empty=0, failed=0))
        with self.assertRaises(ValueError):
            self.page._handle(dict(type="annotation_started", total=True, session_dir="bad"))

    def test_review_passes_image_output_not_event_directory(self):
        self.image_mode()
        self.page.image_session_dir = "image-results"
        self.page.session_dir = "event-results"
        self.page._image_saved = 1
        self.host.review_image_annotations = unittest.mock.Mock()
        self.page._update_review_buttons()
        self.page.review_buttons[0].click()
        self.host.review_image_annotations.assert_called_once_with("image-results", "tab3")

    def test_annotation_stop_uses_cooperative_command(self):
        self.page.mode = "annotate"
        proc = unittest.mock.Mock()
        self.page.proc = proc
        with patch("live_page.QTimer.singleShot"):
            self.page.stop()
        proc.write.assert_called_once_with(b"stop\n")
        proc.terminate.assert_not_called()
        self.page.proc = None

    def test_annotation_busy_disables_review(self):
        self.page._image_saved = 1
        self.page.proc = unittest.mock.Mock()
        self.page._set_busy(True)
        self.assertFalse(self.page.review_buttons[0].isEnabled())
        self.assertFalse(self.page.image_group.isEnabled())
        self.page.proc = None
        self.page._set_busy(False)
        self.assertTrue(self.page.review_buttons[0].isEnabled())


if __name__ == "__main__":
    unittest.main()
