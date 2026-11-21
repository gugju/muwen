"""③/⑥外部微调：隔离配置、合成保存进程、真实数据只读检查与截图。"""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from PIL import Image
from PySide6.QtWidgets import QApplication, QPushButton
import annotation_io as aio
import annotation_tools
import editor_sources
import yolo_tool


def pump(app, seconds=0.2):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)


def until(app, condition, timeout=15):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        pump(app, 0.05)


def digest(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


def main():
    medical = Path("D:/medical-pills")
    real_before = digest(medical)
    config = REPO / "config.json"
    config_before = config.read_bytes() if config.exists() else None
    with tempfile.TemporaryDirectory(prefix="qt_external_annotation_") as temp:
        root = Path(temp)
        yolo_tool.CONFIG_PATH = str(root / "isolated.json")
        app = QApplication(sys.argv)
        app.setStyle("Fusion")
        win = yolo_tool.App()
        win.cb_root.setCurrentText("")  # 外部微调不依赖当前项目，也不会误写项目。
        win.txt_classes.setPlainText("unrelated-project-class")
        win.show()
        pump(app)
        assert "torch" not in sys.modules
        for key, split, count in (("tab3", "train", 92), ("tab6", "val", 23)):
            v = win._annotation_vars[key]
            v["mode"].setCurrentIndex(v["mode"].findData("external"))
            v["split"].setCurrentIndex(v["split"].findData(split))
            # 实际点击根目录浏览，验证自动识别与按钮 bool 参数。
            button = [b for b in v["external_frame"].findChildren(QPushButton) if b.text() == "浏览…"][0]
            with patch.object(yolo_tool.QFileDialog, "getExistingDirectory", return_value=str(medical)):
                button.click()
            assert v["paths"]["images_dir"].text() == str(medical / "images" / split)
            assert v["paths"]["labels_dir"].text() == str(medical / "labels" / split)
            v["check"].click()
            assert f"图片 {count} 张 / 已配对 {count} 张" in v["status"].text()
            assert "pill" in v["status"].text()
        print("PASS real medical-pills train/val / both tabs / own classes / browse", flush=True)
        assert not win.btn_split.isEnabled()
        win.set_busy(True)
        win.set_busy(False)
        assert not win.btn_split.isEnabled()
        with patch.object(yolo_tool, "msg_error") as error, patch.object(aio, "sync_yolo_labels") as sync:
            win.on_final_split()
            sync.assert_not_called()
            assert "外部" in error.call_args.args[1]
        print("PASS external editing cannot accidentally enter project final split", flush=True)

        shots = REPO.parent / "qt_shots_external_annotation" / time.strftime("%Y%m%d-%H%M%S")
        shots.mkdir(parents=True)
        for theme in ("dark", "light", "midnight", "paper", "contrast"):
            win.apply_theme(theme)
            win.resize(1040, 900)
            for tab in (2, 5):
                win._goto_tab(tab)
                pump(app, 0.3)
                assert win.grab().save(str(shots / f"tab{tab+1}_{theme}.png"))
        win.apply_theme("paper")
        for width, tier in ((900, "s"), (1400, "l"), (1040, "m")):
            win.resize(width, 800)
            for key, tab in (("tab3", 2), ("tab6", 5)):
                win._goto_tab(tab)
                scroll = win.nb.currentWidget()
                scroll.verticalScrollBar().setValue(0)
                pump(app, 0.5)
                assert win._tier == tier
                assert win.grab().save(str(shots / (key + "_" + tier + ".png")))
                button = win._annotation_vars[key]["open"]
                scroll.ensureWidgetVisible(button)
                pump(app)
                rect = button.rect().translated(button.mapTo(scroll.viewport(), button.rect().topLeft()))
                # 换档后 Qt 的焦点自动滚动只保证焦点区域；按可见边界继续滚动，验证整按钮可达。
                if rect.bottom() > scroll.viewport().rect().bottom():
                    bar = scroll.verticalScrollBar()
                    bar.setValue(bar.value() + rect.bottom() - scroll.viewport().rect().bottom() + 12)
                    pump(app)
                    rect = button.rect().translated(button.mapTo(scroll.viewport(), button.rect().topLeft()))
                assert win.grab().save(str(shots / (key + "_" + tier + "_actions.png")))
                assert scroll.viewport().rect().contains(rect), f"微调按钮必须能够完整滚动显示: {key}/{tier}, viewport={scroll.viewport().rect()}, button={rect}, scroll={scroll.verticalScrollBar().value()}/{scroll.verticalScrollBar().maximum()}, screenshots={shots}"
        print("PASS five themes / three window sizes", flush=True)

        original_commands = annotation_tools.editor_command
        commands = []

        def editor_command(editor, executable, images, labels, classes):
            cmd = original_commands(editor, executable, images, labels, classes)
            commands.append(cmd)
            assert Path(classes).suffix == ".txt"
            assert Path(classes).read_text(encoding="utf-8").strip() == "pill"
            return [sys.executable, str(REPO / "tests/fake_external_editor.py"),
                    "--images", images, "--labels", labels, "--classes", classes, "--editor", editor]

        for key, editor in (("tab3", "labelme"), ("tab6", "labelimg")):
            images = root / (editor + "图片")
            labels = root / (editor + "单独标签")
            images.mkdir()
            labels.mkdir()
            image = images / "药片.png"
            Image.new("RGB", (100, 80)).save(image)
            label = labels / "药片.txt"
            label.write_text("0 0.5 0.5 0.4 0.5\n", encoding="utf-8")
            old_class = labels / "classes.txt"
            old_class.write_text("old-stale-class\n", encoding="utf-8")
            classes = root / (editor + ".yaml")
            classes.write_text("names: {0: pill}\n", encoding="utf-8")
            before, image_before, classes_before = label.read_bytes(), image.read_bytes(), classes.read_bytes()
            v = win._annotation_vars[key]
            v["paths"]["dataset_root"].clear()  # 平铺目录无需根目录。
            v["paths"]["images_dir"].setText(str(images))
            v["paths"]["classes_file"].setText(str(classes))
            browse_labels = [b for b in v["external_frame"].findChildren(QPushButton) if b.text() == "浏览…"][2]
            with patch.object(yolo_tool.QFileDialog, "getExistingDirectory", return_value=str(labels)):
                browse_labels.click()
            win.cb_editor.setCurrentIndex(win.cb_editor.findData(editor))
            with patch.object(yolo_tool, "msg_yesno", return_value=False), patch.object(win, "_launch_labelimg") as launch:
                win.on_external_annotation(key)
                launch.assert_not_called()
            assert not (labels / ".annotation_backups").exists()

            with patch.object(win, "_resolve_editor", return_value=sys.executable), \
                 patch.object(yolo_tool, "msg_yesno", return_value=True) as confirm, \
                 patch.object(annotation_tools, "editor_command", side_effect=editor_command):
                v["open"].click()
                until(app, lambda: not win._light_busy)
                assert "pill" in confirm.call_args.args[2]
                assert "unrelated-project-class" not in confirm.call_args.args[2]
            assert win._editor_proc is None
            assert win.status_label.text() == "空闲"
            assert label.read_bytes() != before, win._log_entries
            snapshots = list((labels / ".annotation_backups").glob("external-*"))
            assert len(snapshots) == 1
            assert (snapshots[0] / "originals/药片.txt").read_bytes() == before
            assert (snapshots[0] / "originals/classes.txt").read_text(encoding="utf-8") == "old-stale-class\n"
            assert image.read_bytes() == image_before
            assert classes.read_bytes() == classes_before
            shapes, _ = aio.read_annotation(image, label, ["pill"])
            bounds = (10, 10, 90, 70) if editor == "labelme" else (10, 20, 50, 60)
            for actual, expected in zip(aio.bounds(shapes[0]), bounds):
                assert abs(actual - expected) < 1e-5
            print(f"PASS {key} {editor}: real subprocess / preloaded box / modified save / full backup / separate directories", flush=True)

        assert len(commands) == 2
        assert "--output" in commands[0] and "--labels" in commands[0]
        assert len(commands[1]) == 4

        # 手动读取和格式转换必须使用③的外部来源，不读项目旧类别。
        v3 = win._annotation_vars["tab3"]
        with patch.object(yolo_tool, "msg_yesno", return_value=True):
            win.on_sync_annotations()
            until(app, lambda: not win._light_busy)
        with patch.object(yolo_tool.annotation_dialogs, "ConversionDialog") as conversion:
            win.open_annotation_conversion()
            assert conversion.call_args.args[1] == v3["paths"]["images_dir"].text()
            assert conversion.call_args.args[2] == v3["paths"]["labels_dir"].text()
            assert conversion.call_args.args[3] == ["pill"]
        print("PASS manual sync / conversion use selected external source", flush=True)

        # 缺类别、非法框或备份失败均不启动编辑器。
        saved_class = v3["paths"]["classes_file"].text()
        v3["paths"]["classes_file"].clear()
        with patch.object(yolo_tool, "msg_error") as error, patch.object(win, "_launch_labelimg") as launch:
            win.on_external_annotation("tab3")
            launch.assert_not_called()
            assert "类别" in error.call_args.args[2]
        v3["paths"]["classes_file"].setText(saved_class)
        with patch.object(win, "_resolve_editor", return_value=sys.executable), \
             patch.object(yolo_tool, "msg_yesno", return_value=True), \
             patch.object(editor_sources, "backup", side_effect=aio.AnnotationError("test backup failed")), \
             patch.object(win, "_start_annotation_editor") as start:
            win.on_external_annotation("tab3")
            until(app, lambda: not win._light_busy)
            start.assert_not_called()
        print("PASS cancel / missing classes / backup failure prevent editor launch", flush=True)

        v6 = win._annotation_vars["tab6"]
        v6["mode"].setCurrentIndex(v6["mode"].findData("project"))
        assert win.btn_split.isEnabled()
        assert v6["paths"]["labels_dir"].text().endswith("单独标签")
        win.close()
        pump(app)
        saved = json.loads(Path(yolo_tool.CONFIG_PATH).read_text(encoding="utf-8"))
        assert saved["tab3"]["annotation_source"] == "external"
        assert saved["tab6"]["annotation_source"] == "project"
        assert saved["tab6"]["external_annotation"]["labels_dir"] == v6["paths"]["labels_dir"].text()
        again = yolo_tool.App()
        assert again._annotation_is_external("tab3")
        assert not again._annotation_is_external("tab6")
        assert again._annotation_vars["tab3"]["paths"]["labels_dir"].text() == v3["paths"]["labels_dir"].text()
        assert again.btn_split.isEnabled()
        again.close()
        pump(app)
        print("PASS independent source/path memories / restart / original workflow restored", flush=True)
    assert digest(medical) == real_before
    assert (config.read_bytes() if config.exists() else None) == config_before
    print("REAL DATASET AND CUSTOMER CONFIG UNCHANGED", flush=True)
    print("SCREENSHOTS:", shots, flush=True)
    print("EXTERNAL ANNOTATION SMOKE OK", flush=True)


if __name__ == "__main__":
    main()
