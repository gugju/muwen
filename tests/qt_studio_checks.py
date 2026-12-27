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
