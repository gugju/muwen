"""实时检测闭环：本地检测/SEG、Qt子进程、事件文件、停止/错误及五主题。

只使用安装包本地示例和临时视频，不访问摄像头，不改变客户配置。
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

os.environ.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true", DO_NOT_TRACK="1")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import cv2
import numpy as np
from PySide6.QtCore import QProcess, Qt
from PySide6.QtWidgets import QApplication, QMessageBox
import yolo_tool


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def until(app, condition, timeout=90):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() >= deadline:
            raise AssertionError("Qt live smoke timeout")
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()


def settle(app, seconds=0.35):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)


def assert_idle(win):
    page = win.live_page
    assert not page.is_running and not win._light_busy
    assert page.start_button.isEnabled() and not page.stop_button.isEnabled()
    assert all(b.isEnabled() for b in win.start_buttons)


def fake_launch(page, mode, options, scenario):
    original_start = QProcess.start
    def start(proc, program, arguments):
        arguments = list(arguments)
        arguments[1] = str(REPO / "tests/live_process_fixture.py")
        arguments.extend(["--scenario", scenario])
        return original_start(proc, program, arguments)
    with patch.object(QProcess, "start", start):
        page._launch(mode, options)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=REPO / "yolo11n.pt")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    assert args.model.is_file(), "Supply a trusted local checkpoint with --model"
    config = REPO / "config.json"
    before = digest(config)
    shots = REPO.parent / "qt_shots_live" / time.strftime("%Y%m%d-%H%M%S")
    shots.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="yolo_live_smoke_") as temp:
        root = Path(temp)
        yolo_tool.CONFIG_PATH = str(root / "config.json")
        app = QApplication.instance() or QApplication([])
        app.setStyle("Fusion")
        app.setQuitOnLastWindowClosed(False)
        win = yolo_tool.App()
        page = win.live_page
        win.ed_python.setText(sys.executable)
        win.show_live_detection(str(args.model.resolve()))
        win.show()
        page.sp_size.setValue(320)
        page.ed_device.setText(args.device)
        page.ed_output.setText(str(root / "中文事件"))
        page.inspect_model()
        until(app, lambda: not page.is_running)
        assert not page.had_error, page.error.text()
        assert page.metadata and page.metadata["task"] in ("detect", "segment")
        assert_idle(win)
        print("PASS real local model inspection / busy state restored", flush=True)

        names = page.metadata["names"]
        # 默认 COCO 本地模型：bus类别；自定义模型选首类，仍可检查无事件闭环。
        selected = next((int(k) for k, name in names.items() if name == "bus"), int(next(iter(names))))
        item = next(page.class_list.item(i) for i in range(page.class_list.count())
                    if page.class_list.item(i).data(Qt.UserRole) == selected)
        item.setCheckState(Qt.Checked)
        page.inspect_model()
        until(app, lambda: not page.is_running)
        assert page._selected_classes() == [selected]
        print("PASS reinspection preserves class selection", flush=True)

        # GUI 进程不导入 torch；某些 Windows Qt/torch DLL 组合会冲突。
        package = importlib.util.find_spec("ultralytics")
        assert package is not None, "Local ultralytics install required"
        image_path = Path(package.origin).parent / "assets/bus.jpg"
        assert image_path.is_file(), "Local ultralytics/assets/bus.jpg required; nothing is downloaded"
        image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        image = cv2.resize(image, (360, 480))
        blank = np.zeros_like(image)
        video = root / "中文测试视频.avi"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5, (360, 480))
        assert writer.isOpened(), "Local MJPG video encoder unavailable"
        try:
            for frame in [image] * 3 + [blank] * 8 + [image] * 3:
                writer.write(frame)
        finally:
            writer.release()
        page.cb_source.setCurrentIndex(page.cb_source.findData("video"))
        page.ed_video.setText(str(video))
        page.sp_cooldown.setValue(0)
        page.start_detection()
        assert page.is_running and win._light_busy
        assert not page.start_button.isEnabled() and page.stop_button.isEnabled()
        until(app, lambda: not page.is_running)
        assert not page.had_error, page.error.text()
        assert page.state.text() == "视频播放结束", page.state.text()
        assert "第 14 帧" in page.telemetry.text(), page.telemetry.text()
        assert "非实时" in page.count_group.title()
        assert not page.preview.image.isNull()
        assert_idle(win)
        session = Path(page.session_dir)
        info = json.loads((session / "session.json").read_text(encoding="utf-8"))
        assert info["source"] == str(video.resolve()) and info["device"] == args.device
        records = [json.loads(p.read_text(encoding="utf-8")) for p in session.glob("*/event.json")]
        if names[str(selected)] == "bus":
            assert len(records) == 2, f"Expected two bus appearance events, got {len(records)}"
            assert len((session / "events.jsonl").read_text(encoding="utf-8").splitlines()) == 2
            assert page.events.rowCount() == 2
            assert int(page.counts.item(page.count_keys.index(str(selected)), 1).text()) >= 1
        for record in records:
            assert record["triggered_classes"] == [selected]
            assert Path(record["screenshot"]).is_file()
            assert cv2.imdecode(np.fromfile(record["screenshot"], dtype=np.uint8), cv2.IMREAD_COLOR) is not None
        print(f"PASS real video {args.device} / 14 frames / {len(records)} complete events / final frame", flush=True)

        for theme in ("paper", "light", "dark", "midnight", "contrast"):
            win.apply_theme(theme)
            win.resize(1040, 800)
            settle(app)
            assert win.grab().save(str(shots / f"live_{theme}.png"))
        win.apply_theme("paper")
        for width, height in ((720, 520), (900, 650), (1400, 900)):
            win.resize(width, height)
            settle(app)
            assert page.telemetry.geometry().top() > page.preview.geometry().bottom(), "Preview/telemetry overlap"
            assert win.grab().save(str(shots / f"live_{width}.png"))
        win.resize(1040, 800)
        print("PASS five themes / 720–1400 window screenshots", flush=True)

        # 真正的 QProcess + 模拟无依赖子进程：覆盖损坏协议、无结束状态、卡死与损坏图像。
        fake_options = dict(page.get_config(), expected_signature=page.metadata["signature"])
        for scenario, mode in (("empty", "inspect"), ("bad_protocol", "run"), ("bad_image", "run")):
            page._invalidate_model()
            if mode == "run":
                page._handle(dict(type="model", signature=fake_options["expected_signature"],
                                  task="detect", names={"0": "test"}))
            fake_launch(page, mode, fake_options, scenario)
            until(app, lambda: not page.is_running, timeout=10)
            assert page.had_error, scenario
            assert_idle(win)
        print("PASS empty protocol / malformed JSON / invalid JPEG cleanup", flush=True)

        fake_launch(page, "run", fake_options, "hang")
        until(app, lambda: page._run_started, timeout=10)
        win.grab().save(str(shots / "live_running.png"))
        started = time.monotonic()
        page.stop()
        until(app, lambda: not page.is_running, timeout=8)
        assert time.monotonic() - started < 8
        assert page.state.text() == "已停止", page.state.text()
        assert_idle(win)
        print("PASS unresponsive process killed within bound / controls restored", flush=True)

        # 实际推理运行中停止，以及父窗口关闭时的退出保护。
        page.ed_model.setText(str(args.model.resolve()))
        page.inspect_model()
        until(app, lambda: not page.is_running)
        assert not page.had_error, page.error.text()
        page.class_list.item(0).setCheckState(Qt.Checked)
        page.start_detection()
        until(app, lambda: page._run_started, timeout=90)
        with patch.object(yolo_tool, "msg_okcancel", return_value=True):
            win.close()
            until(app, lambda: not win.isVisible(), timeout=10)
        assert_idle(win)
        print("PASS real worker stop / close guard / no orphan inference process", flush=True)
        restored = yolo_tool.App()
        assert restored.live_page.ed_model.text() == str(args.model.resolve())
        assert restored.live_page.ed_video.text() == str(video)
        assert restored.live_page.ed_output.text() == str(root / "中文事件")
        restored.close()
        app.processEvents()
        print("PASS restart restores paths / parameters", flush=True)
    assert digest(config) == before, "Customer config changed"
    print("CUSTOMER CONFIG UNCHANGED", flush=True)
    print("SCREENSHOTS:", shots, flush=True)
    print("LIVE SMOKE OK", flush=True)


if __name__ == "__main__":
    main()
