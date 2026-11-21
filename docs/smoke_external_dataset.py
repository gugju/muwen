"""外部数据集 Qt 冒烟：真实来源只读，训练命令拦截，配置/输出完全隔离。"""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from PySide6.QtWidgets import QApplication, QPushButton
import annotation_io
import dataset_sources
import yolo_tool


def pump(app, seconds=0.2):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)


def digest(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


def main():
    dataset = Path(sys.argv[1] if len(sys.argv) > 1 else "D:/medical-pills").resolve()
    original = digest(dataset)
    customer_config = REPO / "config.json"
    config_bytes = customer_config.read_bytes() if customer_config.exists() else None
    with tempfile.TemporaryDirectory(prefix="qt_external_smoke_") as temp:
        root = Path(temp)
        output = root / "训练输出"
        (output / "dataset").mkdir(parents=True)
        (output / "dataset/classes.txt").write_text("unrelated-old-project-class\n", encoding="utf-8")
        moved_labels = root / "单独的标签"
        shutil.copytree(dataset / "labels", moved_labels)
        fake_model = root / "custom.pt"
        fake_model.write_bytes(b"test-placeholder-no-training")
        yolo_tool.CONFIG_PATH = str(root / "config.json")
        app = QApplication(sys.argv)
        app.setStyle("Fusion")
        win = yolo_tool.App()
        assert "torch" not in sys.modules, "GUI must not import torch"
        win.cb_root.setCurrentText(str(output))
        win.show()
        pump(app)
        for key in ("tab4", "tab7"):
            v = win._train_vars[key]
            v["data_source"].setCurrentIndex(v["data_source"].findData("external"))
            v["source_paths"]["dataset_root"].setText(str(dataset))
            win._discover_training_source(key)
            source = win._external_training_source(key)
            assert source["names"] == ["pill"]
            assert source["labels_root"] == str(dataset / "labels")
            win._check_training_source(key)
            assert "train 92 张 / val 23 张" in v["source_status"].text()
            assert "pill" in v["source_status"].text()
            for _, checkbox in v["model_cbs"]:
                checkbox.setChecked(False)
            v["custom"].setText(str(fake_model))
        print("PASS both tabs discover / 92 train + 23 val / own pill classes", flush=True)

        v7 = win._train_vars["tab7"]
        # 真正点击标签浏览按钮，验证 clicked(bool) 不会覆盖页签 key。
        buttons = [b for b in v7["external_frame"].findChildren(QPushButton) if b.text() == "浏览…"]
        with patch.object(yolo_tool.QFileDialog, "getExistingDirectory", return_value=str(moved_labels)):
            buttons[2].click()
        assert v7["source_paths"]["labels_root"].text() == str(moved_labels)
        win._check_training_source("tab7")
        assert "train 92 张 / val 23 张" in v7["source_status"].text()
        print("PASS labels selected in a separate directory", flush=True)

        commands = []
        with patch.object(win, "validate_python_exe", return_value=True), \
             patch.object(yolo_tool, "msg_yesno", return_value=True) as confirmation, \
             patch.object(win.runner, "start", side_effect=lambda cmd, **kw: commands.append(cmd)):
            for key in ("tab4", "tab7"):
                win.on_train(key)
                win._train_batch = None
                win._batch_running = False
                win.set_busy(False)
            assert "pill" in confirmation.call_args.args[2]
            assert "unrelated-old-project-class" not in confirmation.call_args.args[2]
        assert len(commands) == 2
        for i, cmd in enumerate(commands):
            def arg(name):
                return cmd[cmd.index("--" + name) + 1]
            assert arg("dataset_root") == str(dataset)
            assert arg("images_root") == str(dataset / "images")
            assert arg("labels_root") == str(dataset / "labels" if i == 0 else moved_labels)
            assert arg("classes_file") == str(dataset / "medical-pills.yaml")
            assert arg("project_root") == str(output)
            assert arg("task") == "detect"
        with patch.object(win, "validate_python_exe", return_value=True), \
             patch.object(yolo_tool, "msg_yesno", return_value=False), \
             patch.object(win.runner, "start") as start:
            win.on_train("tab4")
            start.assert_not_called()
        print("PASS external paths in child commands / separate output / cancel; NO TRAINING", flush=True)

        v4 = win._train_vars["tab4"]
        v4["source_paths"]["classes_file"].clear()
        with patch.object(yolo_tool, "msg_error") as error:
            win._check_training_source("tab4")
            assert "类别文件" in error.call_args.args[2]
        win._discover_training_source("tab4")
        v4["task"].setCurrentIndex(v4["task"].findData("segment"))
        with patch.object(yolo_tool, "msg_error") as error:
            win._check_training_source("tab4")
            assert "真实多边形" in error.call_args.args[2]
        v4["task"].setCurrentIndex(v4["task"].findData("detect"))
        win._check_training_source("tab4")
        print("PASS missing own classes / box-to-SEG rejected", flush=True)
        win.status_label.setText("空闲")

        shots = REPO.parent / "qt_shots_external" / time.strftime("%Y%m%d-%H%M%S")
        shots.mkdir(parents=True)
        for theme in ("dark", "light", "midnight", "paper", "contrast"):
            win.apply_theme(theme)
            win._goto_tab(3)
            win.resize(1040, 900)
            pump(app, 0.4)
            assert win.grab().save(str(shots / ("external_" + theme + ".png")))
        win.apply_theme("paper")
        for width, tier in ((900, "s"), (1400, "l"), (1040, "m")):
            win.resize(width, 800)
            pump(app, 0.5)
            assert win._tier == tier
            assert win.grab().save(str(shots / ("external_" + tier + ".png")))
        win._goto_tab(6)
        pump(app)
        assert win.grab().save(str(shots / "external_tab7.png"))
        scroll = win.nb.currentWidget()
        scroll.verticalScrollBar().setValue(scroll.verticalScrollBar().maximum())
        pump(app)
        start_button = next(b for b in scroll.findChildren(QPushButton) if b.text() == "开始训练 ▶")
        assert start_button.isVisibleTo(scroll.viewport())
        assert scroll.viewport().rect().intersects(start_button.rect().translated(start_button.mapTo(scroll.viewport(), start_button.rect().topLeft())))
        assert win.grab().save(str(shots / "external_bottom.png"))
        # 切回旧工作流时保留外部路径，但不会拿来训练旧项目。
        v4["data_source"].setCurrentIndex(v4["data_source"].findData("project"))
        assert str(output / "dataset") in v4["yaml"].text()
        assert v4["source_paths"]["dataset_root"].text() == str(dataset)
        win.close()
        pump(app)
        saved = json.loads(Path(yolo_tool.CONFIG_PATH).read_text(encoding="utf-8"))
        assert saved["tab4"]["data_source"] == "project"
        assert saved["tab7"]["data_source"] == "external"
        assert saved["tab7"]["external_dataset"]["labels_root"] == str(moved_labels)
        again = yolo_tool.App()
        assert again._train_vars["tab4"]["data_source"].currentData() == "project"
        assert again._train_vars["tab7"]["data_source"].currentData() == "external"
        assert again._train_vars["tab7"]["source_paths"]["labels_root"].text() == str(moved_labels)
        again.close()
        pump(app)
        print("PASS five themes / three window sizes / independent config persistence", flush=True)

        source = dataset_sources.resolve_external(dataset)
        data, report = annotation_io.prepare_training_dataset(dataset, output, source["names"], "detect",
            images_root=source["images_root"], labels_root=source["labels_root"])
        assert report["counts"] == {"train": 92, "val": 23}
        assert Path(data).parent.joinpath("classes.txt").read_text(encoding="utf-8") == "pill\n"
        assert "download:" not in Path(data).read_text(encoding="utf-8")
        print("PASS actual 115-image isolated training copy; NO MODEL LOADED", flush=True)
    assert digest(dataset) == original
    assert (customer_config.read_bytes() if customer_config.exists() else None) == config_bytes
    print("SOURCE DATASET AND CUSTOMER CONFIG UNCHANGED", flush=True)
    print("SCREENSHOTS:", shots, flush=True)
    print("EXTERNAL DATASET SMOKE OK", flush=True)


if __name__ == "__main__":
    main()
