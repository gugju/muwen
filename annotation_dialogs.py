"""Qt 标注格式转换与客户自备环境指引。"""
from __future__ import annotations

import os
import threading
import time

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QDialog, QFileDialog, QGroupBox,
                               QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                               QPlainTextEdit, QProgressBar, QPushButton,
                               QVBoxLayout)

import annotation_io


def show_environment_help(parent, component="training", detail="", python_exe=""):
    dialog = QDialog(parent)
    dialog.setWindowTitle("环境缺失 · 安装指引")
    dialog.resize(650, 440)
    layout = QVBoxLayout(dialog)
    title = QLabel("环境由你自行安装，工具不会自动下载或安装")
    title.setProperty("kind", "info")
    title.setWordWrap(True)
    layout.addWidget(title)
    explanation = QLabel(detail or "请安装所需环境，再回到工具选择对应路径。")
    explanation.setWordWrap(True)
    explanation.setTextInteractionFlags(Qt.TextSelectableByMouse)
    layout.addWidget(explanation)
    links = QLabel(
        '<a href="https://www.python.org/downloads/">Python 下载</a> · '
        '<a href="https://docs.conda.io/projects/miniconda/en/latest/">Miniconda 下载</a><br>'
        '<a href="https://pytorch.org/get-started/locally/">PyTorch / GPU 安装指引</a> · '
        '<a href="https://docs.ultralytics.com/quickstart/">Ultralytics 安装指引</a><br>'
        '<a href="https://github.com/HumanSignal/labelImg">labelImg 安装说明</a> · '
        '<a href="https://github.com/wkentaro/labelme">Labelme 安装说明</a><br>'
        '<a href="https://github.com/ultralytics/assets/releases">模型权重下载</a>')
    links.setOpenExternalLinks(True)
    links.setWordWrap(True)
    layout.addWidget(links)
    executable = "python" if component in ("labelimg", "labelme") else (python_exe or "python")
    package = {"labelimg": "labelImg", "labelme": "labelme",
               "training": "ultralytics Pillow", "gui": "PySide6 Pillow"}.get(component, "ultralytics Pillow")
    command = QPlainTextEdit()
    command.setReadOnly(True)
    command.setPlainText(
        ("先进入独立标注环境，再运行（示例，不会自动执行）：\n"
         if component in ("labelimg", "labelme") else "在所选环境运行（示例，不会自动执行）：\n") +
        f'"{executable}" -m pip install {package}\n\n'
        "GPU 训练：先按 PyTorch 官网选择与显卡/驱动匹配的版本。\n"
        "标注工具建议独立环境安装，避免 Qt 依赖冲突。\n"
        "离线机器：请提前准备兼容的安装包与模型权重，再手动安装。")
    layout.addWidget(command, 1)
    close = QPushButton("关闭指引")
    close.clicked.connect(dialog.accept)
    layout.addWidget(close, 0, Qt.AlignRight)
    dialog.exec()


class ConversionDialog(QDialog):
    def __init__(self, app, images_dir="", labels_dir="", names=()):
        super().__init__(app)
        self.app = app
        self._busy = False
        self.setWindowTitle("标注格式转换 · 原标注保留")
        self.resize(760, 670)
        layout = QVBoxLayout(self)
        group = QGroupBox("输入与输出")
        self.input_group = group
        form = QVBoxLayout(group)
        self.images = self._path_row(form, "图片目录", images_dir)
        self.labels = self._path_row(form, "源标注目录", labels_dir)
        self.output = self._path_row(form, "新输出目录", "")
        row = QHBoxLayout()
        row.addWidget(QLabel("源格式"))
        self.source = QComboBox()
        for key, label in annotation_io.FORMATS.items():
            self.source.addItem(label, key)
        row.addWidget(self.source, 1)
        row.addWidget(QLabel("转换为"))
        self.target = QComboBox()
        for key, label in annotation_io.FORMATS.items():
            if key != "auto":
                self.target.addItem(label, key)
        row.addWidget(self.target, 1)
        form.addLayout(row)
        layout.addWidget(group)
        layout.addWidget(QLabel("统一类别表（每行一个，顺序决定 YOLO 类别编号）"))
        self.classes = QPlainTextEdit("\n".join(names))
        self.classes.setMaximumHeight(90)
        layout.addWidget(self.classes)
        tip = QLabel(
            "多边形 → 检测/VOC：另存外接矩形，无法恢复原轮廓。\n"
            "检测框 → SEG：拒绝转换，请用 Labelme 补画真实多边形。\n"
            "自动识别按每张图片的最新 TXT/XML/JSON 读取；可指定源格式避免歧义。")
        tip.setProperty("kind", "warn")
        tip.setWordWrap(True)
        layout.addWidget(tip)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        layout.addWidget(self.progress)
        self.result = QPlainTextEdit()
        self.result.setReadOnly(True)
        self.result.setPlainText("选择图片和标注目录。转换前完整检查；输出目录必须为空。")
        layout.addWidget(self.result, 1)
        buttons = QHBoxLayout()
        self.start = QPushButton("转换并另存")
        self.start.setProperty("kind", "primary")
        self.start.clicked.connect(self.convert)
        buttons.addWidget(self.start)
        buttons.addStretch(1)
        close = QPushButton("关闭")
        close.clicked.connect(self.reject)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        self.target.currentIndexChanged.connect(self._suggest_output)
        self._suggest_output()

    def _path_row(self, layout, label, value):
        row = QHBoxLayout()
        row.addWidget(QLabel(label))
        edit = QLineEdit(value)
        row.addWidget(edit, 1)
        button = QPushButton("浏览…")
        button.clicked.connect(lambda: self._browse(edit))
        row.addWidget(button)
        layout.addLayout(row)
        return edit

    def _browse(self, edit):
        path = QFileDialog.getExistingDirectory(self, "选择目录", edit.text())
        if path:
            edit.setText(os.path.normpath(path))

    def _suggest_output(self):
        root = self.app.p_root()
        if root:
            self.output.setText(os.path.join(root, "annotation_exports",
                                            self.target.currentData() + "_" + time.strftime("%Y%m%d-%H%M%S")))

    def convert(self):
        if self._busy or self.app.runner.is_running or getattr(self.app, "_light_busy", False):
            return
        if any(not edit.text().strip() for edit in (self.images, self.labels, self.output)):
            QMessageBox.warning(self, "目录未填写", "请填写图片、源标注和新输出目录")
            return
        values = (self.images.text().strip(), self.labels.text().strip(),
                  self.classes.toPlainText().splitlines(), self.target.currentData(),
                  self.output.text().strip(), self.source.currentData())
        if values[3] in ("yolo_detect", "voc"):
            answer = QMessageBox.question(
                self, "确认另存检测框",
                "如果源标注有多边形，输出只保留外接矩形，轮廓无法从输出恢复。\n"
                "源标注不修改。继续转换？", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                return
        self._busy = True
        self._output_path = values[4]
        self.input_group.setEnabled(False)
        self.classes.setEnabled(False)
        self.start.setEnabled(False)
        self.progress.setRange(0, 0)
        self.app._light_busy = True
        self.app.set_busy(True)
        self.app.status_label.setText("正在转换标注…")

        def work():
            try:
                report = annotation_io.convert_dataset(*values[:5], source_format=values[5])
                self.app._call_ui(self._finish, report, None)
            except Exception as exc:
                self.app._call_ui(self._finish, None, str(exc))

        threading.Thread(target=work, daemon=True).start()

    def _finish(self, report, error):
        self._busy = False
        self.input_group.setEnabled(True)
        self.classes.setEnabled(True)
        self.app._light_busy = False
        self.app.set_busy(False)
        self.app.status_label.setText("空闲")
        self.start.setEnabled(True)
        self.progress.setRange(0, 100)
        self.progress.setValue(0 if error else 100)
        if error:
            text = "转换失败：" + error
        else:
            text = (f"转换完成：{report['converted']} 张 / {report['objects']} 个目标\n"
                    f"缺少源标签：{len(report['missing'])} 张（未当作背景）\n"
                    f"多边形转外接框：{report['polygon_to_box']} 个\n"
                    f"输出：{self._output_path}\n完整清单见 conversion_report.json")
        self.result.setPlainText(text)
        self.app.log(text, error=bool(error))

    def reject(self):
        if not self._busy:
            super().reject()

    def closeEvent(self, event):
        if self._busy:
            event.ignore()
        else:
            super().closeEvent(event)
