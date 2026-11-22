"""真实 Qt → 子进程 SVM 训练/预测 + HighGUI 保存 VOC；全程隔离合成数据。"""
from pathlib import Path
import json
import sys
import tempfile
import time
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
from PIL import Image, ImageDraw
from PySide6.QtCore import QProcess
from PySide6.QtWidgets import QApplication, QMessageBox
import yolo_tool
from annotation_io import Shape, annotation_text
from classic_fixtures import classification, detection


def until(app, condition, timeout=45):
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "classic smoke timed out"
        app.processEvents()
        time.sleep(.01)
    app.processEvents()


def main():
    config = REPO / "config.json"
    original_config = config.read_bytes() if config.exists() else None
    shots = REPO.parent / "qt_shots_classic_ml" / time.strftime("%Y%m%d-%H%M%S")
    shots.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="qt_classic_ml_") as temp:
        root = Path(temp)
        classes = classification(root / "类别数据")
        images, labels = detection(root / "定位数据")
        originals = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
        yolo_tool.CONFIG_PATH = str(root / "isolated.json")
        app = QApplication([])
        win = yolo_tool.App()
        assert win.workspace_stack.count() == 3
        assert win.badge_label.text() == yolo_tool.APP_VERSION, "GUI version badge is stale"
        win.ed_python.setText(sys.executable)
        win._switch_workspace(2)
        win.show()
        win.resize(1200, 900)
        page = win.classic_page
        page.ed_data.setText(str(classes))
        page.ed_train_output.setText(str(root / "模型输出"))
        page.ed_predict_output.setText(str(root / "预测输出"))
        page.start("inspect")
        until(app, lambda: not page.is_running)
        assert not page.had_error, page.error.text()
        assert "12 张" in page.summary.text()
        page.start("train")
        assert page.is_running and win._light_busy
        until(app, lambda: not page.is_running)
        assert not page.had_error, page.error.text()
        classifier = Path(page.ed_model.text())
        assert (classifier / "classifier.xml").is_file() and (classifier / "model.json").is_file()
        page.ed_source.setText(str(classes / "红圆" / "样本0.png"))
        page.start("predict")
        until(app, lambda: not page.is_running)
        assert not page.had_error, page.error.text()
        assert page.results.item(0, 1).text() == "红圆"
        assert not page.preview.image.isNull()
        assert (Path(page.session_dir) / "predictions.csv").is_file()
        win.grab().save(str(shots / "classify.png"))
        page.cb_task.setCurrentIndex(1)
        page.ed_data.setText(str(images))
        page.ed_labels.setText(str(labels))
        page.start("inspect")
        until(app, lambda: not page.is_running)
        assert not page.had_error, page.error.text()
        page.start("train")
        until(app, lambda: not page.is_running)
        assert not page.had_error, page.error.text()
        detector = Path(page.ed_model.text())
        assert (detector / "detector-0.xml").is_file()
        page.ed_source.setText(str(images / "图0.png"))
        page.start("predict")
        until(app, lambda: not page.is_running)
        assert not page.had_error, page.error.text()
        prediction = Path(page.session_dir)
        report = json.loads((prediction / "report.json").read_text(encoding="utf-8"))
        assert report["records"][0]["detections"]
        assert (prediction / "Annotations" / "图0.xml").is_file()
        assert not page.preview.image.isNull()
        # 五主题与小/大窗口。
        for theme in ("paper", "dark", "light", "midnight", "contrast"):
            win.apply_theme(theme)
            for width, height in ((900, 700), (1400, 900)):
                win.resize(width, height)
                end = time.monotonic() + .15
                while time.monotonic() < end:
                    app.processEvents()
                    time.sleep(.01)
                win.grab().save(str(shots / f"detect_{theme}_{width}.png"))
        # 用户关闭任务时保护；停止只结束本页持有的真实子进程。
        page.cb_task.setCurrentIndex(0)
        page.ed_data.setText(str(classes))
        page.start("train")
        until(app, lambda: page.proc is None or page.proc.state() == QProcess.Running)
        assert page.is_running
        with patch.object(yolo_tool, "msg_okcancel", return_value=False):
            win.close()
        assert win.isVisible() and page.is_running
        page.stop()
        until(app, lambda: not page.is_running)
        assert not page.had_error and not win._light_busy
        # Native VOC：复用真实 HighGUI 生产循环，注入鼠标与按 S 保存。
        manual_images = root / "人工画框图片"
        manual_labels = root / "人工VOC"
        manual_images.mkdir()
        manual_labels.mkdir()
        pic = Image.new("RGB", (900, 540), "#ABBEC7")
        draw = ImageDraw.Draw(pic)
        for x in (180, 430, 680):
            draw.rounded_rectangle((x - 60, 96, x + 60, 144), 22, fill="#D46D48")
        pic.save(manual_images / "01_对象.png")
        Image.new("RGB", (900, 540), "#BED0D6").save(manual_images / "02_空图.png")
        source = manual_images / "01_对象.png"
        text, _ = annotation_text(source, [Shape("红目标", [(620, 96), (740, 144)], "box")], (900, 540), ["红目标", "包装"], "voc", manual_labels)
        target = manual_labels / "01_对象.xml"
        target.write_text(text, encoding="utf-8")
        original_xml = target.read_bytes()
        page.cb_task.setCurrentIndex(1)
        page.ed_data.setText(str(manual_images))
        page.ed_labels.setText(str(manual_labels))
        page.manual_classes.setText("红目标,包装")
        original_start = QProcess.start
        def native_start(proc, program, arguments):
            args = list(arguments)
            args[1] = str(REPO / "tests/opencv_process_fixture.py")
            args.extend(["--shot", str(shots / "voc_editor.png"), "--scenario", "voc"])
            return original_start(proc, program, args)
        with patch.object(QProcess, "start", native_start), patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            page.start_annotation()
        until(app, lambda: not page.is_running)
        assert not page.had_error, page.error.text()
        assert (manual_labels / "02_空图.xml").is_file()
        assert list(manual_labels.glob("01_对象.xml.bak-*"))[0].read_bytes() == original_xml
        assert not list(manual_labels.glob("*.txt"))
        assert not win._light_busy and page.train_button.isEnabled()
        assert all(p.read_bytes() == content for p, content in originals.items()), "original training data changed"
        assert "cv2" not in sys.modules and "torch" not in sys.modules and "ultralytics" not in sys.modules
        win.close()
        app.processEvents()
    assert (config.read_bytes() if config.exists() else None) == original_config, "customer config changed"
    print("CLASSIC ML SMOKE OK", shots, flush=True)


if __name__ == "__main__":
    main()
