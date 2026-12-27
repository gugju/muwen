"""Exercise the ④/⑤/⑦ controls in Qt without loading a real model or customer data."""
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from PIL import Image
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QDialog, QPushButton, QScrollArea, QSpinBox, QTextBrowser

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yolo_tool


class TrainingWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setQuitOnLastWindowClosed(False)

    def setUp(self):
        stage = tempfile.TemporaryDirectory(prefix="qt_training_workflow_")
        self.addCleanup(stage.cleanup)
        self.root = Path(stage.name)
        self.project = self.root / "训练 项目"
        self.project.mkdir()
        self.config = self.root / "config.json"
        self.enterContext(patch.object(yolo_tool, "CONFIG_PATH", str(self.config)))
        self.errors = self.enterContext(patch.object(yolo_tool, "msg_error"))
        self.win = self.new_window()

    def new_window(self):
        win = yolo_tool.App()
        self.addCleanup(win.close)
        win.cb_root.setCurrentText(str(self.project))
        return win

    def until(self, condition):
        deadline = time.monotonic() + 6
        while not condition():
            self.assertLess(time.monotonic(), deadline, f"Qt timeout; errors: {self.errors.call_args_list}")
            self.app.processEvents()
            time.sleep(0.01)
        self.errors.assert_not_called()

    def source(self, key, *, missing=False):
        source = self.root / "外部 原数据"
        for folder in ("images", "labels"):
            (source / folder).mkdir(parents=True)
        for i in range(10):
            Image.new("RGB", (32, 32), (10 * i, 45, 85)).save(source / "images" / f"sample-{i}.png")
            if not missing or i != 9:
                (source / "labels" / f"sample-{i}.txt").write_text("0 .5 .5 .4 .4\n", encoding="utf-8")
        (source / "classes.txt").write_text("物品\n", encoding="utf-8")
        v = self.win._train_vars[key]
        v["data_source"].setCurrentIndex(v["data_source"].findData("external"))
        v["source_paths"]["dataset_root"].setText(str(source))
        self.win._discover_training_source(key)
        return v, source

    @staticmethod
    def button(widget, label):
        return next(button for button in widget.findChildren(QPushButton) if button.text() == label)

    def weight(self):
        path = self.root / "共享 模型 (2026)" / "YOLO, 基础.pt"
        path.parent.mkdir()
        path.write_bytes(b"isolated mock weight")
        return path

    def test_project_changes_discard_stale_scan_and_previews_reuse_inventory(self):
        w = self.win
        release = threading.Event()
        self.addCleanup(release.set)
        calls = []

        def scan(root):
            calls.append((root, threading.get_ident()))
            if root == str(self.project):
                release.wait(4)
                return yolo_tool.WorkflowStatus(remaining=99)
            return yolo_tool.WorkflowStatus(sampled=100, annotated=1, remaining=10, paired=8)

        with patch.object(yolo_tool, "scan_project", side_effect=scan):
            self.until(lambda: len(calls) == 1)
            w.cb_root.setCurrentText("intermediate")
            w.cb_root.setCurrentText(str(self.root))
            self.until(lambda: w._scan_pending)
            release.set()
            self.until(lambda: w._inventory.remaining == 10)
            w._goto_tab(2)
            self.assertEqual(w.page_badge.text(), "已配对 1/100")
            w._goto_tab(5)
            w.sp_rtrain.setValue(.6)
            w.ck_empty_bg.setChecked(True)
            self.assertIn("train 6 / val 2 / test 2", w.lb_preview6.text())
            self.assertFalse(w._scan_timer.isActive())
            self.assertEqual([c[0] for c in calls], [str(self.project), str(self.root)])
            self.assertTrue(all(tid != threading.get_ident() for _, tid in calls))

    def test_final_split_preview_confirmation_cancel_and_copy(self):
        w = self.win
        w._goto_tab(5)
        images, labels = self.project / "images_all", self.project / "rest_labels"
        images.mkdir()
        labels.mkdir()
        (self.project / "dataset").mkdir()
        (self.project / "dataset/classes.txt").write_text("item\n")
        for i in range(10):
            Image.new("RGB", (20, 20)).save(images / f"{i}.png")
            if i < 8:
                (labels / f"{i}.txt").write_text("0 .5 .5 .3 .3\n")
        w.refresh_workflow_steps()
        self.until(lambda: w._inventory.remaining == 10)
        self.assertIn("跳过 2 张", w.lb_preview6.text())
        w.ck_empty_bg.setChecked(True)
        self.assertIn("新增背景 2 张", w.lb_preview6.text())
        self.assertIn("train 7 / val 2 / test 1", w.lb_preview6.text())
        for accepted in (False, True):
            with patch.object(yolo_tool, "msg_yesno", return_value=accepted) as confirm:
                w.btn_split.click()
                self.until(lambda: not w._light_busy)
                self.assertIn(w.lb_preview6.text().removeprefix("预计划分 · "), confirm.call_args.args[2])
            self.assertEqual((self.project / "final_dataset").exists(), accepted)
            self.assertEqual(len(list(labels.glob("*.txt"))), 8)
        self.assertEqual(len(list(self.project.glob("final_dataset/labels/*/*.txt"))), 10)

    def test_training_actions_stay_visible_and_log_opens_on_error(self):
        w = self.win
        w.resize(1366, 768)
        w.show()
        self.assertTrue(w.logbox.isHidden())
        for index in (3, 6):
            w._goto_tab(index)
            v = w._train_vars[f"tab{index + 1}"]
            v["data_source"].setCurrentIndex(v["data_source"].findData("external"))
            v["adv_show"].setChecked(True)
            self.app.processEvents()
            page = w.nb.currentWidget()
            button = self.button(page, "开始训练 ▶")
            scroll = page.findChild(QScrollArea)
            self.assertFalse(scroll.isAncestorOf(button))
            self.assertTrue(button.isVisible())
            self.assertTrue(page.rect().contains(button.geometry()))
            self.assertGreater(scroll.height(), 350)
            self.assertEqual(w.page_badge.text(), "外部数据集")
        w.log("测试错误", error=True)
        self.app.processEvents()
        self.assertTrue(w.logbox.isVisible())
        w.log_toggle.click()
        self.assertTrue(w.logbox.isHidden())

    def test_split_auto_selects_copy_and_training_submits_external_weight(self):
        key = "tab4"
        v, source = self.source(key)
        with patch.object(self.win, "_ask_external_split", return_value={"train": 70, "val": 20, "seed": 0}):
            v["split_button"].click()
            self.until(lambda: not self.win._light_busy)
        self.assertIn("train 7 张 / val 2 张 / test 1 张", v["source_status"].text())
        target = Path(v["source_paths"]["dataset_root"].text())
        self.assertTrue(target.is_relative_to(self.project / "external_splits"))
        self.assertTrue((target / "split_report.json").is_file())
        self.assertEqual(len(list((source / "images").glob("*.png"))), 10)
        self.assertEqual(self.win._external_training_source(key)["names"], ["物品"])

        self.win._goto_tab(3)
        self.win.resize(1000, 820)
        self.win.show()
        self.app.processEvents()
        capture = os.environ.get("TOOLKIT_CHECK_SCREENSHOTS")
        if capture:
            self.assertTrue(self.win.grab().save(str(Path(capture) / "training_split.png")))

        for _, ck in v["model_cbs"]:
            ck.setChecked(False)
        model = self.weight()
        with patch.object(yolo_tool.QFileDialog, "getOpenFileNames", return_value=([str(model)], "")):
            self.button(self.win.nb.widget(3), "添加权重…").click()
        self.assertEqual(self.win._collect_models(v), [str(model)])
        self.win.save_config_from_widgets()
        restored = self.new_window()
        self.assertEqual(restored._collect_models(restored._train_vars[key]), [str(model)])
        with patch.object(self.win, "validate_python_exe", return_value=True), \
             patch.object(yolo_tool, "msg_yesno", return_value=True), \
             patch.object(self.win.runner, "start") as start:
            self.win.on_train(key)
        self.errors.assert_not_called()
        cmd = start.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--model") + 1], str(model))
        self.assertEqual(cmd[cmd.index("--dataset_root") + 1], str(target))
        self.win.runner.desc = start.call_args.kwargs["desc"]
        self.win._on_job_line(f"SAVE_DIR: {target}")
        self.assertEqual(self.win._train_batch.current["save_dir"], str(target))

    def test_split_can_cancel_with_missing_labels_in_second_training(self):
        v, source = self.source("tab7", missing=True)
        with patch.object(self.win, "_ask_external_split", return_value={"train": 70, "val": 20, "seed": 0}), \
             patch.object(yolo_tool, "msg_yesno", return_value=False) as prompt:
            v["split_button"].click()
            self.until(lambda: not self.win._light_busy)
        self.assertIn("跳过", prompt.call_args.args[2])
        self.assertEqual(v["source_paths"]["dataset_root"].text(), str(source))
        self.assertFalse((self.project / "external_splits").exists())

    def test_ratio_dialog_counts_remaining_test_and_blocks_invalid_sum(self):
        enabled = []

        def inspect():
            dialog = self.app.activeModalWidget()
            train, val, seed = dialog.findChildren(QSpinBox)
            start = self.button(dialog, "划分并使用")
            train.setValue(90)
            enabled.append(start.isEnabled())
            val.setValue(10)
            seed.setValue(42)
            enabled.append(start.isEnabled())
            start.click()

        QTimer.singleShot(100, inspect)
        options = self.win._ask_external_split()
        self.assertEqual(options, {"train": 90, "val": 10, "seed": 42})
        self.assertEqual(enabled, [False, True])

    def test_prediction_can_choose_and_keep_a_model_outside_the_project(self):
        tab = self.win.nb.widget(4)
        model = self.weight()
        with patch.object(yolo_tool.QFileDialog, "getOpenFileName", return_value=(str(model), "")) as picker:
            self.button(tab, "选择权重…").click()
        picker.assert_called_once()
        self.assertEqual(self.win.cb_weights.currentText(), str(model))
        other = self.project / "result" / "run" / "weights" / "best.pt"
        other.parent.mkdir(parents=True)
        other.write_bytes(b"another mock model")
        self.button(tab, "搜索项目").click()
        self.assertEqual(self.win.cb_weights.currentText(), str(model))
        self.assertEqual(self.win.cb_weights.itemText(0), str(other))
        self.win.cb_weights.setCurrentIndex(0)
        self.assertEqual(self.win.cb_weights.currentText(), str(other))
        self.win.cb_weights.setCurrentIndex(-1)
        self.win.cb_weights.setEditText(str(model))
        self.win.save_config_from_widgets()
        self.assertEqual(json.loads(self.config.read_text(encoding="utf-8"))["tab5"]["weight_path"], str(model))
        self.assertEqual(self.new_window().cb_weights.currentText(), str(model))
        (self.project / "images_all").mkdir()
        Image.new("RGB", (16, 16)).save(self.project / "images_all" / "image.png")
        with patch.object(self.win, "validate_python_exe", return_value=True), \
             patch.object(self.win.runner, "start") as start:
            self.win.on_predict()
        self.errors.assert_not_called()
        cmd = start.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--weights") + 1], str(model))

    def test_analysis_dialog_reads_old_results_without_writing(self):
        history = self.root / "results.csv"
        history.write_text("epoch,metrics/mAP50-95(M),metrics/mAP50(M)\n1,.2,.5\n2,.3,.6\n3,.4,.7\n",
                           encoding="utf-8")
        checked = []

        def inspect():
            dialog = self.app.activeModalWidget()
            if isinstance(dialog, QDialog):
                browser = dialog.findChild(QTextBrowser)
                if browser:
                    checked.append(browser.toPlainText())
                    capture = os.environ.get("TOOLKIT_CHECK_SCREENSHOTS")
                    if capture:
                        dialog.grab().save(str(Path(capture) / "training_advice.png"))
                    dialog.accept()

        with patch.object(yolo_tool.QFileDialog, "getOpenFileName", return_value=(str(history), "")):
            QTimer.singleShot(100, inspect)
            self.button(self.win.nb.widget(6), "分析训练结果…").click()
        self.errors.assert_not_called()
        self.assertTrue(checked)
        self.assertIn("轮廓 (M)", checked[0])
        self.assertIn("imgsz", checked[0])
        self.assertNotIn("**建议", checked[0])
        self.assertFalse((self.root / "training_analysis.md").exists())


if __name__ == "__main__":
    unittest.main()
