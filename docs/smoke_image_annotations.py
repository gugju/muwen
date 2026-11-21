"""图片标注真实 CPU/Qt 闭环、SEG、微调入口与五主题；客户配置和原数据隔离。"""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from PIL import Image
from PySide6.QtCore import QProcess, Qt
from PySide6.QtWidgets import QApplication
import annotation_io as aio
import yolo_tool


def until(app, condition, timeout=90):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "image annotation smoke timeout"
        app.processEvents()
        time.sleep(.01)
    app.processEvents()


def settle(app):
    deadline = time.monotonic() + .3
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)


def idle(win):
    assert not win.live_page.is_running and not win._light_busy
    assert win.live_page.start_button.isEnabled() and not win.live_page.stop_button.isEnabled()
    disabled = [b.text() for b in win.start_buttons if not b.isEnabled() and b is not win.btn_split]
    assert not disabled, f"Unexpected disabled actions: {disabled}"
    assert win.btn_split.isEnabled() == (not win._annotation_is_external("tab6"))
    assert "torch" not in sys.modules


def report(page):
    return json.loads((Path(page.image_session_dir) / "report.json").read_text(encoding="utf-8"))


def fake_launch(page, options, scenario):
    original = QProcess.start
    def start(proc, program, arguments):
        args = list(arguments)
        args[1] = str(REPO / "tests/image_process_fixture.py")
        args.extend(["--scenario", scenario])
        return original(proc, program, args)
    with patch.object(QProcess, "start", start):
        page._launch("annotate", options)


def main():
    config = REPO / "config.json"
    before = config.read_bytes() if config.exists() else None
    shots = REPO.parent / "qt_shots_image_annotations" / time.strftime("%Y%m%d-%H%M%S")
    shots.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="qt_image_annotations_") as temp:
        root = Path(temp)
        yolo_tool.CONFIG_PATH = str(root / "isolated.json")
        app = QApplication([])
        app.setStyle("Fusion")
        app.setQuitOnLastWindowClosed(False)
        win = yolo_tool.App()
        page = win.live_page
        win.ed_python.setText(sys.executable)
        win.show_live_detection(str(REPO / "yolo11n.pt"))
        win.show()
        page.cb_source.setCurrentIndex(page.cb_source.findData("image"))
        page.ed_device.setText("cpu")
        page.sp_size.setValue(320)
        page.ed_annotation_output.setText(str(root / "中文标注输出"))
        page.ed_output.setText(str(root / "separate-live-output"))
        page.inspect_model()
        until(app, lambda: not page.is_running)
        assert not page.had_error, page.error.text()
        names = page.metadata["names"]
        bus_id = next(int(k) for k, v in names.items() if v == "bus")
        page._select_image_classes(False)
        for i in range(page.image_classes.count()):
            if page.image_classes.item(i).data(Qt.UserRole) == bus_id:
                page.image_classes.item(i).setCheckState(Qt.Checked)
        page.class_list.item(0).setCheckState(Qt.Checked)
        package = importlib.util.find_spec("ultralytics")
        bus = Path(package.origin).parent / "assets/bus.jpg"
        images = root / "中文图片"
        images.mkdir()
        shutil.copyfile(bus, images / "公交车.jpg")
        Image.new("RGB", (320, 240)).save(images / "空图.png")
        (images / "损坏.jpg").write_bytes(b"not an image")
        page.ed_image.setText(str(images / "公交车.jpg"))
        page.start_detection()
        assert page.is_running
        until(app, lambda: not page.is_running)
        assert not page.had_error, page.error.text()
        single = Path(page.image_session_dir)
        assert report(page)["saved"] == 1 and report(page)["empty"] == 0
        text = (single / "labels/公交车.txt").read_text()
        assert text.startswith(f"{bus_id} ")
        assert page._selected_classes() == [0]
        assert page._selected_image_classes() == [bus_id]
        assert not page.preview.image.isNull()
        assert not page.session_dir
        idle(win)
        win.resize(1040, 800)
        page.settings_scroll.verticalScrollBar().setValue(page.settings_scroll.verticalScrollBar().maximum())
        settle(app)
        assert win.grab().save(str(shots / "image_single_controls.png"))
        page.settings_scroll.verticalScrollBar().setValue(0)
        print("PASS real CPU single-image YOLO detection / selected IDs / preview / idle", flush=True)

        page.cb_source.setCurrentIndex(page.cb_source.findData("image_folder"))
        page.ed_image.setText(str(images))
        page.start_detection()
        until(app, lambda: not page.is_running)
        assert not page.had_error, page.error.text()
        batch = Path(page.image_session_dir)
        info = report(page)
        assert (info["saved"], info["empty"], info["failed"], info["processed"]) == (2, 1, 1, 3), info
        assert batch != single and (single / "labels/公交车.txt").read_text() == text
        assert (batch / "labels/空图.txt").read_text() == ""
        assert not (batch / "images/损坏.jpg").exists()
        for image in aio.images_in(batch / "images"):
            aio.read_annotation(image, batch / "labels" / (image.stem + ".txt"), list(names.values()))
        assert page.image_results.rowCount() == 3
        assert page.review_buttons[0].isEnabled()
        idle(win)
        print("PASS folder / damaged image isolated / empty needs review / independent output", flush=True)

        for theme in ("paper", "light", "dark", "midnight", "contrast"):
            win.apply_theme(theme)
            win.resize(1040, 800)
            settle(app)
            assert win.grab().save(str(shots / f"image_{theme}.png"))
        win.apply_theme("paper")
        for width, height in ((720, 520), (900, 650), (1400, 900)):
            win.resize(width, height)
            settle(app)
            assert page.telemetry.geometry().top() > page.preview.geometry().bottom()
            assert win.grab().save(str(shots / f"image_{width}.png"))
        print("PASS five themes / small-medium-large screenshots", flush=True)

        for index, key in enumerate(("tab3", "tab6")):
            page.review_buttons[index].click()
            v = win._annotation_vars[key]
            assert v["mode"].currentData() == "external"
            assert v["paths"]["images_dir"].text() == str(batch / "images")
            assert v["paths"]["labels_dir"].text() == str(batch / "labels")
            assert v["paths"]["classes_file"].text() == str(batch / "classes.txt")
            assert win.nb.currentIndex() == (2 if key == "tab3" else 5)
            assert not v["paths"]["dataset_root"].text()
            win.show_live_detection()
        assert not list((batch / "labels").glob(".annotation_backups/*")), "No editor launched automatically"
        print("PASS ③/⑥ external review source / no automatic edits", flush=True)

        # 实际 SEG 数据结构及随机模型在独立进程；主 Qt 不 import torch。
        subprocess.run([sys.executable, str(REPO / "docs/smoke_image_worker.py"), str(root)], check=True, timeout=90)
        polygon_session = next((root / "seg-structure").iterdir())
        win.review_image_annotations(str(polygon_session), "tab3")
        assert win.cb_editor.currentData() == "labelme"
        print("PASS SEG review selects Labelme", flush=True)
        win.show_live_detection(str(root / "random-seg.pt"))
        page.inspect_model()
        until(app, lambda: not page.is_running)
        assert not page.had_error and page.metadata["task"] == "segment", page.error.text()
        page.cb_source.setCurrentIndex(page.cb_source.findData("image"))
        page.ed_image.setText(str(images / "空图.png"))
        page.start_detection()
        until(app, lambda: not page.is_running)
        assert not page.had_error and report(page)["saved"] == 1, page.error.text()
        idle(win)
        print("PASS real local random SEG model image inference (format only, not accuracy)", flush=True)

        options = dict(page.get_config(), expected_signature=page.metadata["signature"])
        for scenario in ("empty", "bad_progress"):
            fake_launch(page, options, scenario)
            until(app, lambda: not page.is_running, timeout=10)
            assert page.had_error, scenario
            idle(win)
        fake_launch(page, options, "stop")
        until(app, lambda: page._run_started, timeout=10)
        page.stop()
        until(app, lambda: not page.is_running, timeout=10)
        assert not page.had_error
        idle(win)
        fake_launch(page, options, "hang")
        until(app, lambda: page._run_started, timeout=10)
        page.stop()
        until(app, lambda: not page.is_running, timeout=8)
        assert "强制结束" in page.notice.text()
        idle(win)
        print("PASS missing end / invalid progress / cooperative and forced stop", flush=True)

        # 真实模型加载/处理停止应保留不完整报告，不能继续标当前图片。
        page.start_detection()
        until(app, lambda: page._run_started or not page.is_running)
        page.stop()
        until(app, lambda: not page.is_running, timeout=10)
        idle(win)
        saved_config = page.get_config()
        win.save_config_from_widgets()
        win.close()
        app.processEvents()
        restored = yolo_tool.App()
        assert restored.live_page.ed_image.text() == saved_config["image_source"]
        assert restored.live_page.ed_annotation_output.text() == saved_config["annotation_output"]
        restored.close()
        print("PASS real worker stop / configuration restart", flush=True)
    assert (config.read_bytes() if config.exists() else None) == before
    print("CUSTOMER CONFIG UNCHANGED", flush=True)
    print("SCREENSHOTS:", shots, flush=True)
    print("IMAGE ANNOTATION SMOKE OK", flush=True)


if __name__ == "__main__":
    main()
