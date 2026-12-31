import sys
import time
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QFileDialog, QInputDialog, QLabel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yolo_tool


class StudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setQuitOnLastWindowClosed(False)

    def setUp(self):
        stage = tempfile.TemporaryDirectory()
        self.addCleanup(stage.cleanup)
        self.root = Path(stage.name)
        self.enterContext(patch.object(yolo_tool, "CONFIG_PATH", str(self.root / "config.json")))
        self.w = yolo_tool.App()
        self.w.setAttribute(Qt.WA_DontShowOnScreen)
        self.w.show()
        self.addCleanup(self.w.close)

    def wait(self, condition):
        deadline = time.monotonic() + 8
        while not condition():
            self.app.processEvents()
            time.sleep(.01)
            self.assertLess(time.monotonic(), deadline)

    def test_identity_and_about(self):
        from product_info import APP_DISPLAY_NAME, APP_TITLE, APP_VERSION
        self.assertEqual(self.w.windowTitle(), APP_DISPLAY_NAME)
        self.assertEqual(self.w.title_label.text(), APP_TITLE)
        self.assertEqual(self.w.badge_label.text(), APP_VERSION)
        for width in (720, 1000, 1360, 800):
            self.w.resize(width, 760)
            self.w._apply_win_scale()
            self.app.processEvents()
            self.assertTrue(self.w.badge_label.isVisible())
            self.assertGreaterEqual(self.w.title_label.width(), self.w.title_label.sizeHint().width())
            self.assertLess(self.w.cb_theme.geometry().right(), self.w.width())
        with patch.object(yolo_tool.AboutDialog, "open", autospec=True) as opened:
            self.w.about_button.click()
            opened.assert_called_once()
        about = self.w.findChild(yolo_tool.AboutDialog)
        self.assertIn(APP_DISPLAY_NAME, about.windowTitle())
        labels = [label.text() for label in about.findChildren(QLabel)]
        self.assertIn(APP_TITLE, labels)
        self.assertIn(APP_VERSION, labels)
        with patch.object(yolo_tool.QApplication, "clipboard") as clipboard:
            about.copy_identity()
            clipboard.return_value.setText.assert_called_once_with(APP_DISPLAY_NAME)
        about.close()

    def test_data_browser_and_version(self):
        from PIL import Image
        src = self.root / "raw"
        src.mkdir()
        (src / "classes.txt").write_text("part")
        for i in range(3):
            Image.new("RGB", (64, 64), "blue").save(src / f"sample{i}.jpg")
        (src / "sample0.txt").write_text("0 .5 .5 .6 .3")
        (src / "sample1.txt").write_text("5 .5 .5 .6 .3")
        self.w.studio.choose(str(self.root))
        page = self.w.library
        page.show_library()
        page.populate(src)
        self.wait(lambda: page.data and page.grid.count() == 3)
        self.assertEqual(page.data.distribution["part"], 1)
        self.assertTrue(all(r.duplicate for r in page.data.samples))
        self.assertEqual(page.data.samples[1].state, "异常")
        page.category.setCurrentIndex(1)
        self.assertEqual(page.grid.count(), 1)
        self.wait(lambda: not page.grid.item(0).icon().isNull())
        (src / "sample1.txt").write_text("")
        page.reload()
        self.wait(lambda: page.data and page.grid.count() == 3)
        page.copy(self.root / "versions", snapshot=True, note="检查")
        self.wait(lambda: page.data and page.data.readonly)
        self.assertEqual(len(page.data.samples), 3)
        self.assertEqual((src / "sample0.txt").read_text(), "0 .5 .5 .6 .3")
        page.train()
        self.assertEqual(self.w.nb.currentIndex(), 3)

    def test_deployment_handoff(self):
        page = self.w.deployment
        live = self.w.live_page
        page.fmt.setCurrentText("TorchScript")
        self.assertFalse(page.gpu_runtime.isEnabled())
        self.assertIn("TorchScript", page.output.text())
        page.fmt.setCurrentText("ONNX")
        page.folder = str(self.root)
        model = self.root / "model.onnx"
        model.touch()
        live.cb_source.setCurrentIndex(live.cb_source.findData("image"))
        with patch.object(live, "inspect_model") as inspect:
            page.use_exported_model()
            inspect.assert_called_once()
        self.assertEqual(live.ed_model.text(), str(model))
        self.assertEqual(live.cb_source.currentData(), "video")
        live._handle(dict(type="model", signature=dict(path=str(model), manifest="x", imgsz=320),
                          task="detect", names={"0": "part"}))
        self.assertTrue(live.sp_size.isReadOnly())
        self.assertEqual(live.sp_size.value(), 320)
        live.ed_model.clear()
        self.assertFalse(live.sp_size.isReadOnly())

    def test_responsive_gallery(self):
        from PIL import Image
        src = self.root / "parts"
        src.mkdir()
        for i in range(16):
            Image.new("RGB", (200, 290 if i % 4 == 0 else 90), "gray").save(src / f"{i:02}.png")
        page = self.w.library
        page.show_library()
        page.populate(src)
        grid = page.grid
        self.wait(lambda: grid.count() == 16 and not grid.item(15).icon().isNull()
                  and not grid.reflow.isActive())
        bounds = [grid.visualItemRect(grid.item(i)) for i in range(16)]
        self.assertFalse(any(a.intersects(b) for i,a in enumerate(bounds) for b in bounds[i+1:]))
        self.assertGreater(grid.verticalScrollBar().maximum(), 0)
        grid.setCurrentRow(3)
        grid.selectAll()
        self.assertIn("16 张", page.selected.text())
        self.assertEqual(page.filename.text(), "03.png")

    def test_native_review(self):
        import json
        from PIL import Image
        from PySide6.QtTest import QTest
        import dataset_library as lib
        from native_editor import Editor
        src = self.root / "source"
        src.mkdir()
        (src / "classes.txt").write_text("bolt")
        records = []
        for name, score in (("a.jpg", .91), ("b.jpg", .23)):
            Image.new("RGB", (128, 128), "blue").save(src / name)
            records.append(dict(image=str(src/name), min_confidence=score))
        (src / "report.json").write_text(json.dumps(dict(records=records)))
        self.w.studio.choose(str(self.root))
        path = lib.copy_set(lib.inspect(src), self.root / "library")
        page = self.w.library
        page.show_library()
        page.state.setCurrentText("待复核")
        page.populate(path)
        self.wait(lambda: page.data and page.grid.count() == 2)
        self.assertEqual(page.filtered[0].score, .23)
        ed = Editor(page, page.data, page.filtered)
        ed.setAttribute(Qt.WA_DontShowOnScreen)
        ed.show()
        self.app.processEvents()
        view = ed.canvas
        ed.mode.setCurrentIndex(1)
        QTest.mousePress(view, Qt.LeftButton, pos=view.screen(15, 20).toPoint())
        QTest.mouseRelease(view, Qt.LeftButton, pos=view.screen(65, 70).toPoint())
        self.assertEqual(ed.shapes[0].kind, "box")
        ed.undo()
        self.assertFalse(ed.shapes)
        ed.redo()
        self.assertTrue(ed.save())
        ed.objects.setCurrentRow(0)
        self.assertEqual(ed.selected, 0)
        self.assertIn("\n尺寸", ed.bounds_text.text())
        ed.hide_marks.setChecked(True)
        ed.remove()
        self.assertTrue(ed.shapes)
        ed.hide_marks.setChecked(False)
        ed.toggle_full()
        self.assertTrue(ed.isFullScreen())
        ed.toggle_full()
        ed.remove()
        self.assertFalse(ed.shapes)
        ed.mode.setCurrentIndex(2)
        for x, y in [(8, 4), (65, 74), (11, 105)]:
            QTest.mouseClick(view, Qt.LeftButton, pos=view.screen(x, y).toPoint())
        QTest.mouseClick(view, Qt.RightButton)
        self.assertEqual(ed.shapes[-1].kind, "polygon")
        self.assertTrue(ed.save())
        ed.close()
        row = lib.inspect(path).samples[1]
        self.assertTrue(row.reviewed)
        self.assertTrue(list((path/"labels/.annotation_backups").glob("*/b.txt")))
        self.assertFalse((src / "b.txt").exists())
        row.target.write_text("")
        self.assertFalse(lib.inspect(path).samples[1].reviewed)
        with self.assertRaises(ValueError):
            lib.save_review(page.data, row, [])

    def test_epoch_plot_and_presets(self):
        import epoch_metrics
        point = epoch_metrics.parse_row({"epoch": "2", "metrics/mAP50-95(M)": "0.61",
                                         "metrics/mAP50-95(B)": "0.88"}, "segment")
        self.assertEqual(point["map95"], .61)
        w = self.w
        w.monitor.start({"model": "test.pt", "parameters": {}})
        w.monitor.consume('{"epoch":2,"map95":0.61,"total":10,"seconds":4}')
        self.assertEqual(w.monitor.plot.lines[0], [(2, .61)])
        self.assertIn("16 秒", w.monitor.status.text())
        self.assertEqual(w.monitor.cards["map95"].text(), "0.6100")
        w.deployment.size.setValue(320)
        self.assertIn("320 × 320", w.deployment.summary[1].text())
        v = w._train_vars["tab4"]
        v["preset"].activated.emit(1)
        self.assertEqual(v["epochs"].value(), 3)

    def test_focus_preview(self):
        for index, page, panel in [(1, self.w.live_page, self.w.live_page.settings_scroll),
                                   (2, self.w.classic_page, self.w.classic_page.controls_scroll)]:
            self.w._switch_workspace(index)
            page.focus_preview.click()
            self.assertTrue(panel.isHidden())
            self.assertTrue(page.preview.isVisible())
            page.focus_preview.click()
            self.assertFalse(panel.isHidden())

    def test_shared_log(self):
        w = self.w
        w.log("training record 42")
        w.log("error record 42", error=True)
        self.assertTrue(w.logbox.isVisible())
        w.log_search.setText("record 42")
        self.assertIn("training record", w.logbox.toPlainText())
        w.errors_only.setChecked(True)
        self.assertNotIn("training record", w.logbox.toPlainText())
        w.monitor.show_monitor()
        self.assertTrue(w.logbox.isVisible())
        self.assertIn("error record", w.logbox.toPlainText())

    def test_compact_workspaces_and_open_chart(self):
        import qt_charts
        w = self.w
        w.resize(720, 520)
        w._apply_win_scale()
        for link, *_ in w.studio.links.values():
            link.click()
            self.app.processEvents()
            self.assertLessEqual(w.width(), 720)
        chart = qt_charts.CompareWindow(w, [], pal=w.pal)
        self.addCleanup(chart.close)
        w.apply_theme("light")
        self.assertEqual(chart.c95.pal["background"], w.pal["background"])
        w._set_progress("epoch", 3, 4)
        self.assertEqual(w.percent.text(), "75%")

    def test_theme_switch(self):
        import qt_theme
        for mode in qt_theme.THEME_ORDER:
            self.w.cb_theme.setCurrentText(qt_theme.THEMES[mode]["label"])
            self.assertEqual(self.w.theme_mode, mode)
            pal = self.w.pal
            self.assertNotEqual(pal["accent"], pal["success"])
            self.assertNotEqual(pal["tab_selected_bg"], pal["accent"])
            self.assertEqual(self.w.get_ui_cfg()["theme"], mode)
        target = "dark" if self.w.pal["resolved"] == "light" else "light"
        with patch.object(qt_theme, "system_mode", return_value=target):
            self.w._system_theme_changed()
            self.assertEqual(self.w.pal["resolved"], target)
        self.app.processEvents()
        self.assertEqual(qt_theme.label_to_mode("午夜蓝 (midnight)"), "midnight")

    def test_project_creation_and_navigation(self):
        h = self.w.studio
        self.assertEqual(h.active, "home")
        with patch.object(QFileDialog, "getExistingDirectory", return_value=str(self.root)), \
                patch.object(QInputDialog, "getText", return_value=("新项目", True)):
            h.new_project()
        p = self.root / "新项目"
        self.assertEqual(Path(self.w.p_root()), p)
        (p / "images_all").mkdir()
        (p / "images_all/0.jpg").touch()
        self.wait(lambda: h.next_step == 1)
        h.continue_project()
        self.assertEqual((h.active, self.w.nb.currentIndex()), ("flow", 1))
        h.external()
        self.assertEqual(self.w._train_vars["tab4"]["data_source"].currentData(), "external")
        for key in ("live", "classic", "home"):
            h.links[key][0].click()
            self.assertEqual(h.active, key)
        h.collapse()
        self.assertTrue(h.narrow())


if __name__ == "__main__":
    unittest.main()
