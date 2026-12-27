"""Offline Qt -> two serial YOLO jobs -> SQLite -> reopen and select best.pt."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

from PIL import Image, ImageDraw
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import yolo_tool
from history_dialog import HistoryDialog


def main():
    app = QApplication([])
    app.setStyle("Fusion")
    app.setQuitOnLastWindowClosed(False)
    with tempfile.TemporaryDirectory(prefix="history_") as temp:
        root = Path(temp)
        yolo_tool.CONFIG_PATH = str(root / "config.json")
        project = root / "sample"
        dataset = project / "dataset"
        for split, size in (("train", 4), ("val", 2)):
            images = dataset / "images" / split
            labels = dataset / "labels" / split
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            for i in range(size):
                image = Image.new("RGB", (96, 96), (25, i * 20, 30))
                ImageDraw.Draw(image).rectangle((24, 24, 72, 72), fill=(210, 50, 30))
                image.save(images / f"{split}{i}.png")
                (labels / f"{split}{i}.txt").write_text("0 .5 .5 .5 .5\n")
        (dataset / "classes.txt").write_text("item\n")
        # Create test weights in a separate interpreter, with no downloaded assets.
        paths = [str(root / f"trial{i}.pt") for i in (1, 2)]
        subprocess.run([sys.executable, "-c", """
import sys, torch, ultralytics
from pathlib import Path
torch.set_num_threads(2)
cfg = Path(ultralytics.__file__).parent / "cfg/models/11/yolo11.yaml"
for path in sys.argv[1:]:
    ultralytics.YOLO(str(cfg)).save(path)
""", *paths], cwd=root, timeout=90, check=True,
                       env={**os.environ, "YOLO_OFFLINE": "true", "YOLO_AUTOINSTALL": "false"})
        w = yolo_tool.App()
        w.cb_root.setCurrentText(str(project))
        w.ed_python.setText(sys.executable)
        v = w._train_vars["tab4"]
        for _, checkbox in v["model_cbs"]:
            checkbox.setChecked(False)
        v["custom"].setText(w._format_custom_models(paths))
        for name, value in dict(epochs=1, workers=0, imgsz=64, batch=2).items():
            v[name].setValue(value)
        v["adv"]["device"].setText("cpu")
        w._show_compare_window = lambda rows: None
        with patch.object(yolo_tool, "msg_error") as error, \
             patch.object(yolo_tool.annotation_dialogs, "show_environment_help") as help_dialog:
            w.on_train("tab4")
            error.assert_not_called()
            help_dialog.assert_not_called()
        assert w.runner.queue_len == 2
        assert [r["status"] for r in w.store.history(project)] == ["queued", "running"]
        deadline = time.monotonic() + 240
        while w.tasks.busy:
            app.processEvents()
            time.sleep(.015)
            if time.monotonic() > deadline:
                w.tasks.stop()
                raise TimeoutError(w._log_entries[-15:])
        rows = w.store.history(project)
        assert len(rows) == 2 and all(r["status"] == "success" for r in rows), w._log_entries[-20:]
        assert all(r["map50"] is not None and r["map95"] is not None for r in rows)
        assert w.monitor.live and w.monitor.live[-1]["epoch"] == 1, w._log_entries[-20:]
        assert rows[0]["batch"] == rows[1]["batch"] and rows[0]["id"] != rows[1]["id"]
        assert (project / "result/compare_summary.csv").is_file()
        w.close()
        new = yolo_tool.App()
        new.apply_theme("dark")
        dlg = HistoryDialog(new)
        dlg.setAttribute(Qt.WA_DontShowOnScreen)
        dlg.show()
        app.processEvents()
        assert dlg.table.rowCount() == 2 and dlg.analysis.isEnabled() and dlg.predict.isEnabled()
        capture = os.environ.get("TOOLKIT_CHECK_SCREENSHOTS")
        if capture:
            assert dlg.grab().scaledToWidth(dlg.width(), Qt.SmoothTransformation).save(
                str(Path(capture) / "training-history.png"))
        dlg.predict.click()
        assert new.nb.currentIndex() == 4
        assert Path(new.cb_weights.currentText()) == Path(rows[0]["save_dir"]) / "weights/best.pt"
        assert not new.tasks.busy and "torch" not in sys.modules
        new.close()
        print("PASS real Qt queue, two CPU training runs, CSV, SQLite, restart and best.pt selection")


if __name__ == "__main__":
    main()
