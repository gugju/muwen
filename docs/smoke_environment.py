"""环境 UI 冒烟：真实扫描/体检、隔离配置、取消/应用/错误状态及五主题截图。"""
from pathlib import Path
import hashlib
import json
import sys
import tempfile
import time
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from PySide6.QtWidgets import QApplication
import environment_check as checks
import environment_dialog
import yolo_tool


def pump(app):
    app.processEvents()
    time.sleep(0.01)


def until(app, condition, timeout=90):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "UI timeout"
        pump(app)


def choose(combo, path):
    index = next((i for i in range(combo.count())
                  if combo.itemData(i) and checks.path_key(combo.itemData(i)) == checks.path_key(path)), -1)
    assert index >= 0, f"not discovered: {path}"
    combo.setCurrentIndex(index)


def main():
    config = REPO / "config.json"
    before = hashlib.sha256(config.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory(prefix="environment_ui_smoke_") as temp:
        yolo_tool.CONFIG_PATH = str(Path(temp) / "isolated-config.json")
        app = QApplication(sys.argv)
        app.setStyle("Fusion")
        win = yolo_tool.App()
        win.ed_python.setText(sys.executable)
        win.ed_labelme.clear()
        win.ed_labelimg.clear()
        win.save_config_from_widgets()
        saved = Path(yolo_tool.CONFIG_PATH).read_bytes()
        win.show()
        win._goto_tab(2)
        dialog = environment_dialog.EnvironmentDialog(win, auto_scan=False)
        dialog.show()
        dialog.scan()
        until(app, lambda: not dialog._busy)
        assert Path(yolo_tool.CONFIG_PATH).read_bytes() == saved, "scan changed config"
        assert dialog.combos["labelme"].currentData() == "", "scan silently selected editor"
        assert not win._light_busy
        print("PASS real discovery / no silent selection or config writes")
        labelme = r"E:\labelme-env\Scripts\labelme.exe"
        labelimg = r"D:\00software\anaconda\envs\labelimg\Scripts\labelImg.exe"
        choose(dialog.combos["labelme"], labelme)
        choose(dialog.combos["labelimg"], labelimg)
        assert "torch:" in dialog.inventory.toPlainText()
        for key in ("tab4", "tab7"):
            v = win._train_vars[key]
            for _, checkbox in v["model_cbs"]:
                checkbox.setChecked(False)
            v["custom"].setText(str(REPO / "yolo11n.pt"))
        win._train_vars["tab7"]["task"].setCurrentIndex(1)
        for _, checkbox in win._train_vars["tab7"]["model_cbs"]:
            checkbox.setChecked(False)
        win._train_vars["tab7"]["custom"].setText(str(REPO / "not-installed-seg.pt"))
        dialog.check()
        assert not dialog.apply_btn.isEnabled()
        until(app, lambda: not dialog._busy)
        report = dialog.report
        assert report["runtime"]["training_ok"], report
        assert next(r for r in report["rows"] if r["component"] == "labelme")["status"] == "通过"
        assert next(r for r in report["rows"] if r["component"] == "labelimg")["status"] == "通过"
        assert any(r["status"] == "缺失" and "seg.pt" in r["component"] for r in report["rows"])
        assert Path(yolo_tool.CONFIG_PATH).read_bytes() == saved, "health changed config"
        dialog.copy_report()
        assert "YOLO 环境体检" in app.clipboard().text()
        print("PASS real dependency / GPU computation / editor CLI / missing weights checks")
        shots = REPO.parent / "qt_shots_environment" / time.strftime("%Y%m%d-%H%M%S")
        shots.mkdir(parents=True)
        for theme in ("light", "dark", "midnight", "paper", "contrast"):
            win.apply_theme(theme)
            for _ in range(20):
                pump(app)
            assert dialog.grab().save(str(shots / f"health_{theme}.png"))
        dialog.resize(790, 610)
        for _ in range(20):
            pump(app)
        assert dialog.grab().save(str(shots / "health_small.png"))
        win.apply_theme("light")
        dialog.apply_paths()
        saved_config = json.loads(Path(yolo_tool.CONFIG_PATH).read_text(encoding="utf-8"))
        assert saved_config["labelme_exe"] == labelme
        assert saved_config["labelimg_exe"] == labelimg
        assert win._py_checked is None
        print("PASS explicit apply / saved paths / cache invalidation / five themes")
        previous_labelme = win.ed_labelme.text()
        dialog.combos["labelme"].setCurrentIndex(0)
        assert dialog.report is None and dialog.table.topLevelItemCount() == 0
        dialog.apply_paths()
        assert win.ed_labelme.text() == previous_labelme, "unselected path was cleared"
        print("PASS stale report invalidated / unselected paths unchanged")
        with patch.object(checks, "probe_python", return_value={"ok": False, "error": "simulated missing deps"}):
            dialog.check()
            until(app, lambda: not dialog._busy)
        assert dialog.report["rows"][0]["status"] == "失败"
        print("PASS failed Python reported without blocking GUI")
        dialog.scan()
        dialog.cancel()
        until(app, lambda: not dialog._busy)
        assert "取消" in dialog.status.text(), dialog.status.text()
        assert not win._light_busy and win.btn_environment.isEnabled()
        print("PASS cancellation / busy state restored")
        dialog.close()
        win.close()
        app.processEvents()
    assert hashlib.sha256(config.read_bytes()).hexdigest() == before, "customer config changed"
    print("CUSTOMER CONFIG UNCHANGED")
    print("SCREENSHOTS:", shots)
    print("ENVIRONMENT SMOKE OK")


if __name__ == "__main__":
    main()
