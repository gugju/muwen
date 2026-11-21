"""Qt 入口 + 真实 OpenCV 子进程闭环；隔离配置/合成数据，原图标签零改写。"""
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from PIL import Image, ImageDraw
from PySide6.QtCore import QProcess
from PySide6.QtWidgets import QApplication
import yolo_tool


def until(app, condition, timeout=30):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "manual smoke timeout"
        app.processEvents()
        time.sleep(.01)
    app.processEvents()


def main():
    config = REPO / "config.json"
    before_config = config.read_bytes() if config.exists() else None
    shots = REPO.parent / "qt_shots_opencv" / time.strftime("%Y%m%d-%H%M%S")
    shots.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="opencv_qt_smoke_") as temp:
        root = Path(temp)
        images = root / "中文图片"
        images.mkdir()
        image = Image.new("RGB", (900, 540), "#BCC6C9")
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((60, 50, 840, 480), 30, fill="#DAE0DE", outline="#6B8790", width=4)
        for x, y in ((180, 120), (430, 120), (680, 120), (180, 330), (430, 330), (680, 330)):
            draw.rounded_rectangle((x-85, y-50, x+85, y+50), 34, fill="#A2B5BA", outline="#EDF1EE", width=6)
            draw.rounded_rectangle((x-60, y-23, x+60, y+23), 23, fill="#E0BF3C", outline="#A4821E", width=3)
        image.save(images / "01_药片.png")
        Image.new("RGB", (900, 540), "#B7C8D2").save(images / "02_空图.png")
        labels = root / "已有标签"
        labels.mkdir()
        (labels / "01_药片.txt").write_text("0 0.75555556 0.22222222 0.14 0.1\n", encoding="utf-8")
        original_files = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
        yolo_tool.CONFIG_PATH = str(root / "isolated.json")
        app = QApplication([])
        win = yolo_tool.App()
        win.ed_python.setText(sys.executable)
        win.show_live_detection()
        page = win.live_page
        page.cb_source.setCurrentIndex(page.cb_source.findData("manual_folder"))
        page.ed_image.setText(str(images))
        page.ed_manual_classes.setText("药片,包装")
        page.ed_manual_labels.setText(str(labels))
        win.resize(1150, 880)
        win.show()
        app.processEvents()
        original_start = QProcess.start
        def scripted_start(proc, program, arguments):
            args = list(arguments)
            args[1] = str(REPO / "tests/opencv_process_fixture.py")
            args.extend(["--shot", str(shots / "opencv_editor.png")])
            return original_start(proc, program, args)
        with patch.object(QProcess, "start", scripted_start):
            page.start_detection()
        assert page.is_running and win._light_busy
        until(app, lambda: not page.is_running)
        assert not page.had_error, page.error.text()
        assert page._received_end and not win._light_busy
        assert "未保存" in page.notice.text()
        assert (shots / "opencv_editor.png").is_file()
        assert "torch" not in sys.modules and "cv2" not in sys.modules
        # 生产脚本：打开后长期空闲心跳，停止仍正常结束。
        page.start_detection()
        until(app, lambda: page._run_started or not page.is_running)
        assert page.is_running and not page.had_error, page.error.text()
        page.stop()
        until(app, lambda: not page.is_running)
        assert not page.had_error and page._received_end
        assert not win._light_busy and page.start_button.isEnabled()
        # 销毁真实 HighGUI 窗口（对应标题栏 X）必须是正常结束，不误报失败。
        def close_start(proc, program, arguments):
            args = list(arguments)
            args[1] = str(REPO / "tests/opencv_process_fixture.py")
            args.extend(["--shot", str(shots / "unused.png"), "--scenario", "close"])
            return original_start(proc, program, args)
        with patch.object(QProcess, "start", close_start):
            page.start_detection()
        until(app, lambda: not page.is_running)
        assert not page.had_error and page._received_end, page.error.text()
        # 无类别不启动任何进程。
        page.ed_manual_classes.clear()
        page.start_detection()
        assert not page.is_running and "类别" in page.error.text()
        page.ed_manual_classes.setText("药片,包装")
        page.error.hide()
        page.had_error = False
        page.state.setText("已结束 · 未保存")
        for theme in ("paper", "dark", "light", "midnight", "contrast"):
            win.apply_theme(theme)
            for width in (900, 1400):
                win.resize(width, 880)
                deadline = time.monotonic() + .15
                while time.monotonic() < deadline:
                    app.processEvents()
                    time.sleep(.01)
                win.grab().save(str(shots / f"{theme}_{width}.png"))
        # 只允许隔离的 GUI 配置出现；没有输出目录、标签、预览或类别文件。
        after_files = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file() and p.name != "isolated.json"}
        assert after_files == original_files, "source data changed / unexpected export"
        win.close()
        app.processEvents()
    assert (config.read_bytes() if config.exists() else None) == before_config, "customer config modified"
    print("OPENCV SMOKE OK", shots, flush=True)


if __name__ == "__main__":
    main()
