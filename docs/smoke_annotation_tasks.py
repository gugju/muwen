"""新标注与训练 UI 冒烟。使用隔离配置和合成数据，不改客户项目。"""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

# 默认使用本机 Qt 平台以验证中文字体；需要 headless 时由调用者显式设平台。
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from PIL import Image
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
import annotation_dialogs
import annotation_io
import annotation_tools
import qt_charts
import yolo_tool


def pump(app, seconds=0.3):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)


def until(app, condition, timeout=15):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("timed out")
        pump(app, 0.05)


def main():
    customer_config = REPO / "config.json"
    config_hash = hashlib.sha256(customer_config.read_bytes()).hexdigest() if customer_config.exists() else None
    with tempfile.TemporaryDirectory(prefix="qt_annotation_smoke_") as temp:
        root = Path(temp)
        yolo_tool.CONFIG_PATH = str(root / "isolated-config.json")
        images = root / "dataset/images/train"
        labels = root / "dataset/labels/train"
        for split in ("train", "val"):
            im = root / "dataset/images" / split
            lb = root / "dataset/labels" / split
            im.mkdir(parents=True)
            lb.mkdir(parents=True)
            Image.new("RGB", (100, 80), "white").save(im / "目标.png")
            shape = annotation_io.Shape("目标", [(10, 10), (80, 10), (80, 60), (10, 60)], "polygon")
            text, _ = annotation_io.annotation_text(im / "目标.png", [shape], (100, 80), ["目标"], "labelme", lb)
            (lb / "目标.json").write_text(text, encoding="utf-8")
        (root / "dataset/classes.txt").write_text("目标\n", encoding="utf-8")
        fake_detect, fake_seg = root / "custom.pt", root / "custom-seg.pt"
        fake_detect.write_bytes(b"not-real-model")
        fake_seg.write_bytes(b"not-real-model")

        app = QApplication(sys.argv)
        app.setStyle("Fusion")
        win = yolo_tool.App()
        win.cb_root.setCurrentText(str(root))
        win.txt_classes.setPlainText("目标")
        win.show()
        pump(app, 0.6)
        assert win.nb.count() == 7
        assert win.cb_editor.count() == 2
        assert win._train_vars["tab4"]["task"].currentData() == "detect"
        shots = REPO.parent / "qt_shots_tasks" / time.strftime("%Y%m%d-%H%M%S")
        shots.mkdir(parents=True)

        def shot(name, widget=win):
            assert widget.grab().save(str(shots / (name + ".png")))

        for mode in ("dark", "light", "midnight", "paper", "contrast"):
            win.apply_theme(mode)
            win._goto_tab(2)
            pump(app)
            shot("annotation_" + mode)
        print("PASS five themes / external editor selector")
        win.apply_theme("paper")
        v = win._train_vars["tab4"]
        for _, checkbox in v["model_cbs"]:
            checkbox.setChecked(False)
        v["custom"].setText(str(fake_detect))
        v["task"].setCurrentIndex(v["task"].findData("segment"))
        assert all("-seg" in model for model, _ in v["model_cbs"])
        for _, checkbox in v["model_cbs"]:
            checkbox.setChecked(False)
        v["custom"].setText(str(fake_seg))
        v["task"].setCurrentIndex(v["task"].findData("detect"))
        assert win._collect_models(v) == [str(fake_detect)]
        v["task"].setCurrentIndex(v["task"].findData("segment"))
        assert win._collect_models(v) == [str(fake_seg)]
        win._goto_tab(3)
        pump(app)
        shot("train_segment")
        print("PASS detect / segment task switching and separate model memories")

        commands = []
        with patch.object(win, "validate_python_exe", return_value=True), \
             patch.object(yolo_tool, "msg_yesno", return_value=True), \
             patch.object(win.runner, "start", side_effect=lambda cmd, **kw: commands.append(cmd)):
            win.on_train("tab4")
        assert len(commands) == 1
        assert commands[0][commands[0].index("--task") + 1] == "segment"
        assert commands[0][commands[0].index("--dataset_root") + 1] == str(root / "dataset")
        assert commands[0][1].endswith("task_jobs.py")
        win._train_batch = None
        win.tasks.finish("runner")
        print("PASS training command / isolated task entry")

        with patch.object(annotation_tools, "find_editor", return_value=None), \
             patch.object(annotation_dialogs, "show_environment_help") as help_dialog:
            assert win._resolve_editor("labelme") is None
            assert help_dialog.call_args.args[1] == "labelme"
        print("PASS missing environment prompts; no installation")

        def capture_help():
            help_window = app.activeModalWidget()
            assert help_window is not None
            shot("environment_help", help_window)
            help_window.accept()

        QTimer.singleShot(250, capture_help)
        annotation_dialogs.show_environment_help(
            win, "labelme", "本机未找到 Labelme，请自行安装后选择可执行文件。", sys.executable)
        print("PASS environment guide rendering")

        win.cb_editor.setCurrentIndex(win.cb_editor.findData("labelme"))
        command = [sys.executable, str(REPO / "tests/fake_editor.py"), "--labels", str(labels)]
        with patch.object(win, "_resolve_editor", return_value=sys.executable), \
             patch.object(annotation_tools, "editor_command", return_value=command):
            win._launch_labelimg(str(images), str(labels), str(root / "dataset/classes.txt"), "train")
            until(app, lambda: not win._light_busy)
        assert win._editor_proc is None
        assert (labels / "目标.txt").is_file()
        assert len((labels / "目标.txt").read_text().split()) == 9
        assert win.status_label.text() == "空闲"
        print("PASS real subprocess lifecycle / simulated Labelme save / polygon sync")

        dialog = annotation_dialogs.ConversionDialog(win, str(images), str(labels), ["目标"])
        dialog.target.setCurrentIndex(dialog.target.findData("yolo_segment"))
        dialog.output.setText(str(root / "converted"))
        dialog.show()
        dialog.convert()
        until(app, lambda: not dialog._busy)
        assert "转换完成" in dialog.result.toPlainText(), dialog.result.toPlainText()
        assert len((root / "converted/目标.txt").read_text().split()) == 9
        pump(app)
        shot("conversion_segment", dialog)
        dialog.close()
        print("PASS asynchronous conversion dialog")

        win._train_batch = yolo_tool.TrainingBatch(str(root), "segment", [(str(fake_seg), str(fake_seg))], {})
        win._train_batch.current.update(ok=True, save_dir=str(root), elapsed=3)
        with patch.object(yolo_tool.core, "read_results_summary", return_value={
                "metrics/mAP50(B)": 0.99, "metrics/mAP50-95(B)": 0.98,
                "metrics/mAP50(M)": 0.62, "metrics/mAP50-95(M)": 0.42}):
            rows = win._collect_batch_metrics()
        assert rows[0]["map50"] == 0.62
        assert rows[0]["map95"] == 0.42
        compare = qt_charts.CompareWindow(win, rows, pal=win.pal)
        compare.resize(1000, 750)
        compare.show()
        pump(app)
        assert "轮廓" in compare.c50.title
        shot("compare_mask_metrics", compare)
        compare.close()
        win._train_batch = None
        print("PASS SEG compares mask metrics, not box metrics")

        for width, tier in ((900, "s"), (1400, "l"), (1040, "m")):
            win.resize(width, 800)
            win._goto_tab(3)
            pump(app, 0.6)
            assert win._tier == tier
            shot("train_" + tier)
        win._goto_tab(5)
        pump(app)
        shot("rest_editor")
        win.close()
        pump(app)
        saved = json.loads(Path(yolo_tool.CONFIG_PATH).read_text(encoding="utf-8"))
        assert saved["annotation_editor"] == "labelme"
        assert saved["tab4"]["task"] == "segment"
        assert saved["tab4"]["models"] == [str(fake_seg)]
        assert "detect" in saved["tab4"]["models_by_task"]
        again = yolo_tool.App()
        assert again._train_vars["tab4"]["task"].currentData() == "segment"
        assert again._collect_models(again._train_vars["tab4"]) == [str(fake_seg)]
        again.close()
        pump(app)
        print("PASS sizes / config persistence / reload")

    assert config_hash == (hashlib.sha256(customer_config.read_bytes()).hexdigest() if customer_config.exists() else None)
    print("CUSTOMER CONFIG UNCHANGED")
    print("SCREENSHOTS:", shots)
    print("ANNOTATION TASK SMOKE OK")


if __name__ == "__main__":
    main()
