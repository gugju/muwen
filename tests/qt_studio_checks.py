import sys
import time
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QFileDialog, QInputDialog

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
        v = w._train_vars["tab4"]
        v["preset"].activated.emit(1)
        self.assertEqual(v["epochs"].value(), 3)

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
