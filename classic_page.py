"""传统机器学习工作台，数据约定与 YOLO 流程独立，重型任务全部走子进程。"""
from __future__ import annotations

import base64
import json
from pathlib import Path
import time

from PySide6.QtCore import QProcess, QProcessEnvironment, QTimer, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QImage
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                              QGroupBox, QHBoxLayout, QHeaderView, QLineEdit, QMessageBox,
                              QPlainTextEdit, QPushButton, QScrollArea, QSpinBox, QSplitter,
                              QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)
from classic_preprocessing import DEFAULTS, PARAMETERS, feature_size, validate_preprocessing
from live_page import VideoPreview, label


class ClassicPage(QWidget):
    def __init__(self, host):
        super().__init__(host)
        self.host = host
        self.proc = None
        self.action = ""
        self.buffer = b""
        self.stderr = ""
        self.had_error = False
        self.received_end = False
        self.stopping = False
        self.session_dir = ""
        self.last_activity = 0.
        self._build()
        self.watchdog = QTimer(self)
        self.watchdog.setInterval(1000)
        self.watchdog.timeout.connect(self._timeout)
        self.watchdog.start()

    @property
    def is_running(self):
        return self.proc is not None

    def path_row(self, form, title, key, placeholder, file=False):
        ed = QLineEdit()
        ed.setPlaceholderText(placeholder)
        setattr(self, "ed_" + key, ed)
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(ed, 1)
        button = QPushButton("选择")
        def browse():
            if file:
                path, _ = QFileDialog.getOpenFileName(self, title, ed.text(), "图片 (*.jpg *.jpeg *.png)")
            else:
                path = QFileDialog.getExistingDirectory(self, title, ed.text())
            if path:
                ed.setText(path)
        button.clicked.connect(browse)
        layout.addWidget(button)
        form.addRow(title, row)
        return row

    def _build(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 10)
        head = QHBoxLayout()
        head.addWidget(label("OpenCV 传统机器学习", "pagetitle"))
        head.addStretch()
        self.state = label("尚未训练", "badge")
        head.addWidget(self.state)
        self.focus_preview = QPushButton("专注预览")
        self.focus_preview.setCheckable(True)
        head.addWidget(self.focus_preview)
        layout.addLayout(head)
        layout.addWidget(label("类别文件夹 / VOC XML → 可调预处理 → HOG＋颜色特征 → SVM → 类别 / 目标框", "muted"))
        split = QSplitter(Qt.Horizontal)
        layout.addWidget(split, 1)
        controls = QWidget()
        controls.setMinimumWidth(300)
        controls.setMaximumWidth(385)
        settings = QVBoxLayout(controls)
        task_group = QGroupBox("任务与数据约定")
        form = QFormLayout(task_group)
        self.cb_task = QComboBox()
        self.cb_task.addItem("整图分类 · 类别文件夹", "classify")
        self.cb_task.addItem("目标定位＋分类 · VOC XML", "detect")
        form.addRow(self.cb_task)
        self.data_hint = label("", "muted")
        form.addRow(self.data_hint)
        self.path_row(form, "训练图片", "data", "分类：类别文件夹的父目录；定位：平铺图片目录")
        self.labels_row = self.path_row(form, "VOC 标签", "labels", "定位：每张图片同名 XML；标注也保存到这里")
        self.manual_classes = QLineEdit()
        self.manual_classes.setPlaceholderText("画框时填写，例如：苹果,杯子；训练从 XML 读取")
        self.classes_label = label("画框类别")
        form.addRow(self.classes_label, self.manual_classes)
        self.annotate_button = QPushButton("画框 / 保存 VOC XML…")
        self.annotate_button.clicked.connect(self.start_annotation)
        form.addRow(self.annotate_button)
        self.inspect_button = QPushButton("检查数据与验证划分")
        self.inspect_button.clicked.connect(lambda: self.start("inspect"))
        form.addRow(self.inspect_button)
        settings.addWidget(task_group)
        preprocess_group = self._build_preprocessing()
        settings.addWidget(preprocess_group)
        train_group = QGroupBox("训练 · CPU，不使用 YOLO 权重")
        train_form = QFormLayout(train_group)
        self.path_row(train_form, "模型输出", "train_output", "独立目录，每次训练新建模型会话")
        train_form.addRow(label("默认 HOG＋HSV / 线性 SVM。分类至少每类 3 图；定位至少 4 图、每类出现在 3 图中。样本少仅能试流程。", "muted"))
        self.environment_button = QPushButton("设置 / 体检 Python 环境…")
        self.environment_button.clicked.connect(self.host.on_check_environment)
        train_form.addRow(self.environment_button)
        settings.addWidget(train_group)
        predict_group = QGroupBox("预测 · 使用本工具训练的 SVM")
        predict_form = QFormLayout(predict_group)
        self.path_row(predict_form, "模型目录", "model", "选择含 model.json 的已完成模型目录")
        self.model_parameters_button = QPushButton("读取模型参数到训练控件")
        self.model_parameters_button.clicked.connect(self._read_model_parameters)
        predict_form.addRow(self.model_parameters_button)
        predict_form.addRow(label("预测自动使用模型中保存的预处理；上面的调节仅用于新训练与参数预览。改参数后需重新训练。", "info"))
        self.path_row(predict_form, "预测图片", "source", "单张图片或平铺图片目录")
        source_file = QPushButton("选择单张图片…")
        source_file.clicked.connect(self._choose_image)
        predict_form.addRow(source_file)
        self.path_row(predict_form, "结果输出", "predict_output", "独立目录；不覆盖原图和原标签")
        self.sp_margin = QDoubleSpinBox()
        self.sp_margin.setRange(-10, 10)
        self.sp_margin.setSingleStep(.1)
        self.sp_margin.setToolTip("SVM 有符号间隔，不是置信概率。增大阈值可减少框，也可能漏检。")
        predict_form.addRow("定位分数阈值", self.sp_margin)
        self.sp_windows = QSpinBox()
        self.sp_windows.setRange(200, 20000)
        self.sp_windows.setValue(3000)
        predict_form.addRow("候选框上限", self.sp_windows)
        predict_form.addRow(label("分类另存 CSV；定位另存 VOC XML 和预览，仍需人工复核。定位是多尺度滑窗，不是实时 YOLO。", "muted"))
        settings.addWidget(predict_group)
        settings.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(controls)
        self.controls_scroll = scroll
        scroll.setMinimumWidth(320)
        scroll.setMaximumWidth(405)
        split.addWidget(scroll)
        stage = QWidget()
        right = QVBoxLayout(stage)
        self.preview = VideoPreview()
        self.preview.message = "先整理样本并检查数据，再训练 SVM\n分类：一张图一个类别；定位：所有目标都需要 VOC 框"
        right.addWidget(self.preview, 3)
        self.summary = label("分类与定位分别训练模型；尚无数据检查结果。", "info")
        right.addWidget(self.summary)
        right.addWidget(label("传统特征对复杂背景、尺度变化和遮挡较敏感。验证按原图划分，但连续帧仍可能过于相似，请另拍独立场景验证。", "warn"))
        self.results = QTableWidget(0, 2)
        self.results.setHorizontalHeaderLabels(["图片", "结果 / 状态"])
        self.results.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.results.verticalHeader().hide()
        self.results.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.results.setMinimumHeight(100)
        self.results.setAlternatingRowColors(True)
        self.results.cellDoubleClicked.connect(self._open_result)
        right.addWidget(self.results, 1)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(200)
        self.log.setMaximumHeight(100)
        right.addWidget(self.log)
        self.log.setObjectName("logbox")
        self.log.setPlaceholderText("任务日志")
        def focus(on):
            self.focus_preview.setText("恢复面板" if on else "专注预览")
            for item in (scroll, self.log, self.results):
                item.setVisible(not on)
        self.focus_preview.toggled.connect(focus)
        split.addWidget(stage)
        split.setStretchFactor(1, 1)
        split.setSizes([355, 800])
        actions = QHBoxLayout()
        self.train_button = QPushButton("训练 SVM")
        self.train_button.setProperty("kind", "primary")
        self.train_button.clicked.connect(lambda: self.start("train"))
        self.predict_button = QPushButton("预测图片")
        self.predict_button.clicked.connect(lambda: self.start("predict"))
        self.stop_button = QPushButton("停止任务")
        self.stop_button.setProperty("kind", "danger")
        self.stop_button.clicked.connect(self.stop)
        self.stop_button.setEnabled(False)
        self.open_button = QPushButton("打开本次结果")
        self.open_button.clicked.connect(self.open_output)
        for button in (self.train_button, self.predict_button, self.stop_button):
            actions.addWidget(button)
        actions.addStretch()
        actions.addWidget(self.open_button)
        layout.addLayout(actions)
        self.error = label("", "error")
        self.error.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.error.hide()
        layout.addWidget(self.error)
        self.groups = [task_group, preprocess_group, train_group, predict_group]
        self.cb_task.currentIndexChanged.connect(self._task_changed)
        self._task_changed()

    def _build_preprocessing(self):
        group = QGroupBox("预处理 · 新训练参数")
        layout = QVBoxLayout(group)
        layout.addWidget(label("颜色与灰度分支分别处理；默认与 4.0 相同。先看预览，再训练。", "muted"))
        self.preprocess_tabs = QTabWidget()
        self.preprocess_tabs.tabBar().setObjectName("classicPreprocessTabs")
        self.preprocess_widgets = {}
        for title, parameters in PARAMETERS.items():
            tab = QWidget()
            form = QFormLayout(tab)
            form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
            form.setRowWrapPolicy(QFormLayout.WrapLongRows)
            for key, name, default, bounds, tooltip in parameters:
                if type(default) is bool:
                    widget = QCheckBox(name)
                    widget.toggled.connect(self._preprocess_changed)
                    form.addRow(widget)
                elif type(default) is str:
                    widget = QComboBox()
                    for text, data in bounds:
                        widget.addItem(text, data)
                    widget.currentIndexChanged.connect(self._preprocess_changed)
                    form.addRow(label(name), widget)
                else:
                    widget = QSpinBox() if type(default) is int else QDoubleSpinBox()
                    widget.setRange(bounds[0], bounds[1])
                    widget.setSingleStep(bounds[2])
                    if isinstance(widget, QDoubleSpinBox):
                        widget.setDecimals(2)
                    widget.valueChanged.connect(self._preprocess_changed)
                    form.addRow(label(name), widget)
                widget.setToolTip(tooltip)
                widget.setProperty("classicParameter", True)
                widget.setObjectName("classic_preprocess_" + key)
                self.preprocess_widgets[key] = widget
            short_title = {"灰度 / 掩膜": "灰度/HSV", "形态 / 边缘": "形态/边缘"}.get(title, title)
            self.preprocess_tabs.addTab(tab, short_title)
        layout.addWidget(self.preprocess_tabs)
        self.feature_hint = label("", "info")
        layout.addWidget(self.feature_hint)
        self.reset_preprocessing_button = QPushButton("恢复 4.0 默认预处理")
        self.reset_preprocessing_button.clicked.connect(lambda: self._load_preprocessing(DEFAULTS))
        layout.addWidget(self.reset_preprocessing_button)
        preview_form = QFormLayout()
        self.path_row(preview_form, "预览样图", "preview", "选择一张代表图片；只读，不保存", file=True)
        layout.addLayout(preview_form)
        self.preprocess_button = QPushButton("预览当前训练参数")
        self.preprocess_button.clicked.connect(lambda: self.start("preprocess"))
        layout.addWidget(self.preprocess_button)
        self._load_preprocessing(DEFAULTS)
        return group

    def _preprocessing(self):
        values = {}
        for key, widget in self.preprocess_widgets.items():
            values[key] = widget.isChecked() if isinstance(widget, QCheckBox) else widget.currentData() if isinstance(widget, QComboBox) else widget.value()
        return values

    def _load_preprocessing(self, value):
        config = validate_preprocessing(value)
        for key, val in config.items():
            widget = self.preprocess_widgets[key]
            widget.blockSignals(True)
            if isinstance(widget, QCheckBox):
                widget.setChecked(val)
            elif isinstance(widget, QComboBox):
                widget.setCurrentIndex(widget.findData(val))
            else:
                widget.setValue(val)
            widget.blockSignals(False)
        self._preprocess_changed()

    def _preprocess_changed(self, *_args):
        if not hasattr(self, "feature_hint"):
            return
        p = self._preprocessing()
        active = {
            "blur_kernel": p["blur"] != "none", "blur_sigma": p["blur"] == "gaussian",
            "clahe_clip": p["clahe"], "clahe_grid": p["clahe"],
            "threshold_value": p["threshold"] == "fixed", "inverse": p["threshold"] != "none",
            "adaptive_block": p["threshold"].startswith("adaptive_"), "adaptive_c": p["threshold"].startswith("adaptive_"),
            **{key: p["hsv_enabled"] for key in ("h_min", "h_max", "s_min", "s_max", "v_min", "v_max")},
            **{key: p["morph"] != "none" for key in ("morph_shape", "morph_kernel", "morph_iterations")},
            "canny_low": p["canny"], "canny_high": p["canny"],
            **{key: p["filter_enabled"] for key in ("min_area", "aspect_min", "aspect_max", "min_circularity", "min_fill")},
        }
        for key, enabled in active.items():
            self.preprocess_widgets[key].setEnabled(enabled)
        try:
            validate_preprocessing(p)
            self.feature_hint.setText(f'{p["width"]}×{p["height"]} · {feature_size(p)} 维特征 · ' + ("HOG＋HSV" if p["use_color"] else "HOG 灰度，颜色支路置零"))
        except ValueError as exc:
            self.feature_hint.setText(str(exc))

    def _read_model_parameters(self):
        if not self._can_start():
            return
        try:
            from classic_ml import read_manifest
            manifest = read_manifest(self.ed_model.text().strip())
            self._load_preprocessing(manifest["preprocessing"])
            self.cb_task.setCurrentIndex(self.cb_task.findData(manifest["task"]))
            self.error.hide()
            self.summary.setText("已读取模型的预处理参数与任务到训练控件；模型文件未改动。")
        except (ValueError, OSError, TypeError) as exc:
            self._error(str(exc))

    def _task_changed(self):
        detect = self.cb_task.currentData() == "detect"
        self.labels_row.setVisible(detect)
        # QFormLayout 不会自动隐藏行标签。
        self.labels_row.parentWidget().layout().labelForField(self.labels_row).setVisible(detect)
        self.manual_classes.setVisible(detect)
        self.classes_label.setVisible(detect)
        self.annotate_button.setVisible(detect)
        self.preprocess_tabs.setTabEnabled(3, detect)
        if not detect and self.preprocess_tabs.currentIndex() == 3:
            self.preprocess_tabs.setCurrentIndex(0)
        self.data_hint.setText("平铺图片＋同名 VOC XML。先画框，按 S 保存；空 XML 表示已确认背景。" if detect else "父目录下每个文件夹名是一个类别；图片放在类别文件夹内，不再套 train / val。")

    def _choose_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择预测图片", self.ed_source.text(), "图片 (*.jpg *.jpeg *.png)")
        if path:
            self.ed_source.setText(path)

    def get_config(self):
        return dict(task=self.cb_task.currentData(), data_dir=self.ed_data.text().strip(), labels_dir=self.ed_labels.text().strip(),
                    manual_classes=self.manual_classes.text().strip(), train_output=self.ed_train_output.text().strip(),
                    model_dir=self.ed_model.text().strip(), predict_source=self.ed_source.text().strip(),
                    predict_output=self.ed_predict_output.text().strip(), margin=self.sp_margin.value(), max_windows=self.sp_windows.value(),
                    preprocessing=self._preprocessing(), preview_source=self.ed_preview.text().strip())

    def load_config(self, config):
        self.cb_task.setCurrentIndex(max(0, self.cb_task.findData(config.get("task", "classify"))))
        for ed, key in ((self.ed_data, "data_dir"), (self.ed_labels, "labels_dir"), (self.manual_classes, "manual_classes"),
                        (self.ed_train_output, "train_output"), (self.ed_model, "model_dir"), (self.ed_source, "predict_source"),
                        (self.ed_predict_output, "predict_output"), (self.ed_preview, "preview_source")):
            ed.setText(config.get(key, ""))
        self.sp_margin.setValue(float(config.get("margin", 0)))
        self.sp_windows.setValue(int(config.get("max_windows", 3000)))
        try:
            self._load_preprocessing(config.get("preprocessing"))
        except ValueError as exc:
            self._load_preprocessing(DEFAULTS)
            self._error("保存的预处理配置无效，已恢复默认：" + str(exc))

    def _python(self):
        path = Path(self.host.ed_python.text().strip())
        if path.name.lower() == "pythonw.exe":
            path = path.with_name("python.exe")
        if not path.is_file():
            raise ValueError("请先设置可用 Python；传统模式需要 opencv-python / numpy / Pillow")
        return str(path)

    def _can_start(self):
        if self.is_running:
            return False
        if self.host.tasks.busy:
            self._error("训练、标注或推理任务仍在运行，请先完成或停止。")
            return False
        return True

    def start(self, action):
        if not self._can_start():
            return
        try:
            options = self.get_config()
            options["action"] = action
            options["output_dir"] = options["predict_output"] if action == "predict" else options["train_output"]
            from classic_ml import output_dir, required_dir
            if action != "predict":
                validate_preprocessing(options["preprocessing"])
            if action in ("inspect", "train"):
                sources = [required_dir(options["data_dir"], "训练图片目录")]
                if options["task"] == "detect":
                    sources.append(required_dir(options["labels_dir"], "VOC XML 目录"))
                if action == "train":
                    output_dir(options["output_dir"], sources)
            elif action == "preprocess":
                source = Path(options["preview_source"])
                if not options["preview_source"] or not source.is_file() or source.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                    raise ValueError("请选择一张 JPG/JPEG/PNG 预览样图")
            else:
                required_dir(options["model_dir"], "SVM 模型目录")
                if not options["predict_source"] or not Path(options["predict_source"]).exists():
                    raise ValueError("请选择存在的待预测图片或目录")
                output_dir(options["output_dir"])
            self._launch(action, options)
        except (ValueError, OSError) as exc:
            self._error(str(exc))

    def start_annotation(self):
        if not self._can_start():
            return
        try:
            if not self.ed_labels.text().strip():
                raise ValueError("请选择 VOC 标签保存目录")
            options = dict(source_kind="manual_folder", image_source=self.ed_data.text().strip(),
                           manual_classes=self.manual_classes.text().strip(), manual_label_format="voc",
                           manual_labels=self.ed_labels.text().strip() if Path(self.ed_labels.text()).is_dir() else "",
                           manual_save_dir=self.ed_labels.text().strip())
            from opencv_annotations import validate_options
            validate_options(options)
            self._python()
            if QMessageBox.question(self, "VOC 标注保存位置", "按 S 才保存当前图（空框也可保存为背景）。\n保存目录：" + options["manual_save_dir"] +
                                    "\n已有同名 XML 会先备份；原图片不改动。继续？", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
            self._launch("annotate", options)
        except (ValueError, OSError) as exc:
            self._error(str(exc))

    def _launch(self, action, options):
        python = self._python()
        self.host.save_config_from_widgets()
        self.action = action
        self.buffer, self.stderr = b"", ""
        self.had_error = self.received_end = self.stopping = False
        self.session_dir = options.get("manual_save_dir", "") if action == "annotate" else ""
        self.error.hide()
        self.last_activity = time.monotonic()
        self.results.setRowCount(0)
        self.log.clear()
        proc = QProcess(self)
        self.proc = proc
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("PYTHONDONTWRITEBYTECODE", "1")
        proc.setProcessEnvironment(env)
        proc.setWorkingDirectory(str(Path(__file__).parent))
        proc.started.connect(lambda: proc.write((json.dumps(options, ensure_ascii=False) + "\n").encode("utf-8")))
        proc.readyReadStandardOutput.connect(self._read)
        proc.readyReadStandardError.connect(self._stderr)
        proc.finished.connect(lambda code, _status: self._finished(proc, code))
        proc.errorOccurred.connect(lambda code: self._process_error(proc, code))
        if not self.host.tasks.begin("classic", self.stop):
            self.proc = None
            proc.deleteLater()
            return
        for group in self.groups:
            group.setEnabled(False)
        self.train_button.setEnabled(False)
        self.predict_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.state.setText("正在启动…")
        script = "opencv_annotations.py" if action == "annotate" else "classic_worker.py"
        proc.start(python, ["-u", str(Path(__file__).with_name(script))])

    def set_external_busy(self, busy):
        if not self.is_running:
            self.train_button.setEnabled(not busy)
            self.predict_button.setEnabled(not busy)
            self.inspect_button.setEnabled(not busy)
            self.annotate_button.setEnabled(not busy)
            self.preprocess_button.setEnabled(not busy)
            self.reset_preprocessing_button.setEnabled(not busy)
            self.model_parameters_button.setEnabled(not busy)

    def _error(self, message):
        self.had_error = True
        self.error.setText(str(message)[:2500])
        self.error.show()
        self.state.setText("任务失败")

    def _read(self):
        if not self.proc:
            return
        self.buffer += bytes(self.proc.readAllStandardOutput())
        while b"\n" in self.buffer:
            line, self.buffer = self.buffer.split(b"\n", 1)
            marker = b"YOLO_LIVE:" if self.action == "annotate" else b"CV_ML:"
            if not line.startswith(marker):
                continue
            try:
                if len(line) > 8 * 1024 * 1024:
                    raise ValueError("消息超过上限")
                self.handle(json.loads(line[len(marker):]))
                self.last_activity = time.monotonic()
            except (ValueError, KeyError, TypeError) as exc:
                self._error("进程返回无效状态：" + str(exc))
                self.stop()
        if len(self.buffer) > 8 * 1024 * 1024:
            self._error("进程输出超过缓冲上限")
            self.stop()

    def handle(self, data):
        if not isinstance(data, dict):
            raise ValueError("消息必须是对象")
        kind = data["type"]
        if kind == "heartbeat":
            return
        if kind == "session":
            self.session_dir = data["path"]
        elif kind == "progress":
            self.state.setText("任务运行中")
            self.log.appendPlainText(data["message"])
        elif kind == "inspected":
            self.summary.setText(f'{data["total"]} 张 · 训练 {data["train"]} / 验证 {data["validation"]}\n类别：' + "、".join(data["names"]))
            self.log.appendPlainText("数据检查通过；未写入数据或启动训练。")
        elif kind == "preprocessed":
            self.summary.setText(f'当前参数预览 · {data["width"]}×{data["height"]} / {data["feature_size"]} 维\n左原图、中颜色支路、右 HOG 输入；定位实际按候选裁剪处理。预览不评估识别准确率。')
        elif kind == "trained":
            self.ed_model.setText(data["path"])
            report = data["report"]
            metric = report["metrics"]
            if report["task"] == "classify":
                text = f'整图分类验证准确率 {metric["accuracy"]:.1%} · {metric["validation_images"]} 张验证图'
            else:
                overall = metric["overall"]
                text = f'定位验证 P {overall["precision"]:.1%} / R {overall["recall"]:.1%}（IoU≥0.5，不是 mAP）'
            self.summary.setText(text + "\n模型另存：" + data["path"])
        elif kind == "prediction":
            r = data["record"]
            self.results.insertRow(0)
            for col, text in enumerate((r["image_name"], r.get("result", r.get("error", "失败")))):
                item = QTableWidgetItem(text)
                item.setData(Qt.UserRole, r)
                self.results.setItem(0, col, item)
            if self.results.rowCount() > 200:
                self.results.setRowCount(200)
            self.state.setText(f'预测 {data["current"]}/{data["total"]}')
        elif kind == "predicted":
            self.session_dir = data["path"]
            records = data["report"]["records"]
            self.summary.setText(f'预测结束 · 成功 {sum(r["status"] == "predicted" for r in records)} / {len(records)} 张\n结果另存：{data["path"]}')
        elif kind == "preview":
            if not isinstance(data["jpeg"], str) or len(data["jpeg"]) > 6 * 1024 * 1024:
                raise ValueError("预览过大或格式无效")
            image = QImage.fromData(base64.b64decode(data["jpeg"], validate=True), "JPG")
            if image.isNull():
                raise ValueError("预览不是 JPEG")
            self.preview.image = image
            self.preview.update()
        elif kind == "manual_started":
            self.state.setText("VOC 标注窗口已打开")
        elif kind == "manual_status":
            self.summary.setText(f'{data["image_name"]} · {data["index"]}/{data["total"]} · {data["objects"]} 个框\n已保存 {data.get("saved", 0)} 张 / 未保存 {data.get("unsaved", 0)} 张；S 保存 VOC XML')
        elif kind == "error":
            self._error(data["message"])
        elif kind == "ended":
            self.received_end = True
            if not self.had_error:
                self.state.setText(data["reason"])
        else:
            raise ValueError("未知消息类型")

    def _stderr(self):
        if self.proc:
            self.stderr = (self.stderr + bytes(self.proc.readAllStandardError()).decode("utf-8", errors="replace"))[-4000:]

    def _process_error(self, proc, error):
        if self.proc is proc and error == QProcess.FailedToStart:
            self._error("Python 无法启动：" + proc.errorString())
            self._finished(proc, -1)

    def _finished(self, proc, code):
        if self.proc is not proc:
            return
        self._read()
        self._stderr()
        if not self.had_error and not self.stopping and (code != 0 or not self.received_end):
            self._error("进程异常结束：" + (self.stderr or str(code)))
        elif self.stopping and not self.had_error:
            self.state.setText("已停止；已保存结果保留")
        self.proc = None
        proc.deleteLater()
        self.host.tasks.finish("classic")
        for group in self.groups:
            group.setEnabled(True)
        self.set_external_busy(False)
        self.stop_button.setEnabled(False)

    def stop(self):
        proc = self.proc
        if proc is None or self.stopping:
            return
        self.stopping = True
        proc.write(b"stop\n")
        self.stop_button.setEnabled(False)
        self.state.setText("正在停止…")
        QTimer.singleShot(5000, lambda: proc.kill() if self.proc is proc and proc.state() != QProcess.NotRunning else None)

    def _timeout(self):
        if self.proc and not self.stopping and time.monotonic() - self.last_activity > 90:
            self._error("任务长时间没有状态消息，已请求停止。")
            self.stop()

    def open_output(self):
        if self.session_dir and Path(self.session_dir).is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self.session_dir).resolve())))

    def _open_result(self, row, _col):
        item = self.results.item(row, 0)
        if item and Path(item.data(Qt.UserRole).get("preview", "")).is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(item.data(Qt.UserRole)["preview"]))
