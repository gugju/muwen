"""模型应用工作区；Qt 只负责显示/控制，模型与采集在独立 Python 中运行。"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path

from PySide6.QtCore import QProcess, QProcessEnvironment, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QFrame, QGroupBox, QHBoxLayout, QHeaderView,
                               QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
                               QPushButton, QScrollArea, QSizePolicy, QSpinBox, QSplitter,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

import realtime_core as rt
from realtime_job import MARKER

DEFAULTS = {"model": "", "kind": "video", "camera": 0, "video": "", "output": "",
            "conf": 0.25, "imgsz": 640, "device": "", "cooldown": 10,
            "trigger_classes": [], "trigger_model": ""}


class Preview(QLabel):
    def __init__(self):
        super().__init__("加载本地模型，选择输入源，再开始检测\n\n画面不会自动录制；仅指定类别事件保存截图")
        self.setObjectName("livePreview")
        self.setAlignment(Qt.AlignCenter)
        self.setWordWrap(True)
        self.setMinimumSize(260, 220)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.original = QPixmap()

    def sizeHint(self):
        return QSize(560, 320)

    def show_frame(self, jpeg):
        picture = QPixmap()
        if not picture.loadFromData(base64.b64decode(jpeg), "JPG"):
            raise ValueError("检测预览图像无法解码")
        self.original = picture
        self._fit()

    def _fit(self):
        if not self.original.isNull():
            self.setPixmap(self.original.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()

    def reset(self):
        self.original = QPixmap()
        self.clear()
        self.setText("加载本地模型，选择输入源，再开始检测\n\n画面不会自动录制；仅指定类别事件保存截图")


def button(text, callback, kind=None):
    widget = QPushButton(text)
    if kind:
        widget.setProperty("kind", kind)
    widget.clicked.connect(callback)
    return widget


def table(headers):
    widget = QTableWidget(0, len(headers))
    widget.setHorizontalHeaderLabels(headers)
    widget.verticalHeader().hide()
    widget.setSelectionBehavior(QAbstractItemView.SelectRows)
    widget.setEditTriggers(QAbstractItemView.NoEditTriggers)
    widget.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    widget.horizontalHeader().setStretchLastSection(True)
    widget.setMinimumHeight(140)
    return widget


class RealtimePanel(QWidget):
    activeChanged = Signal(bool)

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.process = None
        self.state = "idle"
        self.names = {}
        self.loaded_model = ""
        self.session_directory = ""
        self.records = []
        self.event_count = 0
        self._buffer = b""
        self._stderr = ""
        self._error_seen = False
        self._last_frame = None
        self._saved_selection = {}
        self._build_ui()
        self._preview_timer = QTimer(self)
        self._preview_timer.setInterval(100)
        self._preview_timer.timeout.connect(self._display_latest)
        self._preview_timer.start()
        self._kill_timer = QTimer(self)
        self._kill_timer.setSingleShot(True)
        self._kill_timer.timeout.connect(self._force_stop)
        self._load_timer = QTimer(self)
        self._load_timer.setSingleShot(True)
        self._load_timer.timeout.connect(self._load_timeout)
        self._set_state("idle", "未加载模型")

    @property
    def is_active(self):
        return self.process is not None

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 6, 12, 8)
        heading = QHBoxLayout()
        title = QLabel("实时检测")
        title.setProperty("kind", "pagetitle")
        heading.addWidget(title)
        self.status = QLabel("未加载模型")
        self.status.setProperty("kind", "badge")
        heading.addWidget(self.status)
        heading.addStretch()
        self.toggle_btn = button("隐藏设置", self.toggle_settings)
        heading.addWidget(self.toggle_btn)
        layout.addLayout(heading)
        hint = QLabel("只统计当前画面，不累计、不跟踪、不越线计数。事件记录间隔可调，避免同一目标每帧重复留档。")
        hint.setWordWrap(True)
        hint.setProperty("kind", "muted")
        layout.addWidget(hint)

        actions = QHBoxLayout()
        self.load_btn = button("加载模型", self.load_model)
        self.start_btn = button("开始检测", self.start_detection, "primary")
        self.stop_btn = button("停止 / 释放模型", self.stop, "danger")
        self.folder_btn = button("打开事件目录", self.open_directory)
        for item in (self.load_btn, self.start_btn, self.stop_btn, self.folder_btn):
            actions.addWidget(item)
        actions.addStretch()
        layout.addLayout(actions)

        splitter = QSplitter(Qt.Horizontal)
        self.settings_scroll = QScrollArea()
        self.settings_scroll.setWidgetResizable(True)
        self.settings_scroll.setFrameShape(QFrame.NoFrame)
        self.settings_scroll.setMinimumWidth(260)
        self.settings = QWidget()
        controls = QVBoxLayout(self.settings)
        controls.setContentsMargins(0, 0, 6, 0)
        model_group = QGroupBox("模型与输入")
        form = QFormLayout(model_group)
        form.setRowWrapPolicy(QFormLayout.WrapAllRows)
        self.model_edit = QLineEdit()
        self.model_edit.setPlaceholderText("可信来源的本地 .pt 权重")
        self.model_browse = button("选择…", self.browse_model)
        form.addRow("指定模型", self._path_row(self.model_edit, self.model_browse))
        self.model_info = QLabel("类别从模型读取，不使用训练项目类别表")
        self.model_info.setWordWrap(True)
        self.model_info.setProperty("kind", "muted")
        form.addRow(self.model_info)
        self.source_combo = QComboBox()
        self.source_combo.addItem("本地视频", "video")
        self.source_combo.addItem("USB 摄像头", "camera")
        self.source_combo.currentIndexChanged.connect(self._source_changed)
        form.addRow("输入源", self.source_combo)
        self.video_edit = QLineEdit()
        self.video_edit.setPlaceholderText("选择本地视频文件")
        self.video_browse = button("选择…", self.browse_video)
        self.video_row = self._path_row(self.video_edit, self.video_browse)
        form.addRow(self.video_row)
        self.camera_index = QSpinBox()
        self.camera_index.setRange(0, 99)
        self.camera_index.setPrefix("摄像头编号 ")
        self.camera_index.setToolTip("从 0 开始；打不开时检查 Windows 权限、编号及是否被其他程序占用。")
        form.addRow(self.camera_index)
        self.conf = QDoubleSpinBox()
        self.conf.setRange(0.01, 1)
        self.conf.setSingleStep(0.05)
        self.conf.setValue(0.25)
        form.addRow("置信度阈值", self.conf)
        self.imgsz = QSpinBox()
        self.imgsz.setRange(32, 2048)
        self.imgsz.setSingleStep(32)
        self.imgsz.setValue(640)
        form.addRow("推理尺寸", self.imgsz)
        self.device_edit = QLineEdit()
        self.device_edit.setPlaceholderText("留空自动；cpu 或 GPU 编号 0")
        form.addRow("推理设备", self.device_edit)
        controls.addWidget(model_group)

        self.rule_group = QGroupBox("指定类别出现 → 保存事件")
        rule = QVBoxLayout(self.rule_group)
        note = QLabel("加载模型后勾选类别；不勾选则只检测和计数，不保存事件。")
        note.setWordWrap(True)
        note.setProperty("kind", "muted")
        rule.addWidget(note)
        self.classes = QListWidget()
        self.classes.setMinimumHeight(120)
        self.classes.setMaximumHeight(200)
        rule.addWidget(self.classes)
        self.cooldown = QSpinBox()
        self.cooldown.setRange(1, 3600)
        self.cooldown.setValue(10)
        self.cooldown.setSuffix(" 秒")
        rule.addWidget(QLabel("同类别重复记录间隔"))
        rule.addWidget(self.cooldown)
        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("已有文件夹；每次运行新建 session 目录")
        self.output_browse = button("选择…", self.browse_output)
        rule.addWidget(QLabel("截图与事件记录保存位置"))
        rule.addWidget(self._path_row(self.output_edit, self.output_browse))
        controls.addWidget(self.rule_group)
        self.environment_btn = button("环境设置与体检…", self.app.on_check_environment)
        controls.addWidget(self.environment_btn)
        controls.addStretch()
        self.settings_scroll.setWidget(self.settings)
        splitter.addWidget(self.settings_scroll)

        monitor = QWidget()
        monitor_layout = QVBoxLayout(monitor)
        monitor_layout.setContentsMargins(4, 0, 0, 0)
        self.preview = Preview()
        monitor_layout.addWidget(self.preview, 3)
        self.frame_info = QLabel("等待输入 · 预览不超过 10 FPS；视频按原帧率顺序处理，推理较慢时播放会变慢")
        self.frame_info.setWordWrap(True)
        self.frame_info.setProperty("kind", "muted")
        monitor_layout.addWidget(self.frame_info)
        self.alert = QLabel("事件待命 · 尚未运行")
        self.alert.setWordWrap(True)
        self.alert.setObjectName("liveAlert")
        monitor_layout.addWidget(self.alert)
        lower = QSplitter(Qt.Horizontal)
        count_group = QGroupBox("当前画面数量")
        count_layout = QVBoxLayout(count_group)
        self.total = QLabel("—")
        self.total.setObjectName("liveTotal")
        self.total.setToolTip("每帧重新计算；停止后清空，避免将旧画面数量当作实时值")
        count_layout.addWidget(self.total)
        self.count_table = table(["检测类别", "数量"])
        count_layout.addWidget(self.count_table)
        lower.addWidget(count_group)
        events_group = QGroupBox("本次事件 · 双击查看截图")
        event_layout = QVBoxLayout(events_group)
        self.events_label = QLabel("已保存 0 条")
        event_layout.addWidget(self.events_label)
        self.events_table = table(["时间 / 视频位置", "触发类别", "数量"])
        self.events_table.cellDoubleClicked.connect(self.open_event)
        event_layout.addWidget(self.events_table)
        lower.addWidget(events_group)
        lower.setSizes([200, 350])
        monitor_layout.addWidget(lower, 2)
        splitter.addWidget(monitor)
        splitter.setCollapsible(0, False)
        splitter.setCollapsible(1, False)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([290, 700])
        layout.addWidget(splitter, 1)
        self._source_changed()

    @staticmethod
    def _path_row(edit, browse):
        widget = QWidget()
        row = QHBoxLayout(widget)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(edit, 1)
        row.addWidget(browse)
        return widget

    def toggle_settings(self):
        visible = not self.settings_scroll.isVisible()
        self.settings_scroll.setVisible(visible)
        self.toggle_btn.setText("隐藏设置" if visible else "显示设置")

    def _source_changed(self):
        camera = self.source_combo.currentData() == "camera"
        self.camera_index.setVisible(camera)
        self.video_row.setVisible(not camera)

    def browse_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择可信来源的检测/SEG 权重", "", "PyTorch 权重 (*.pt)")
        if path:
            self.model_edit.setText(path)

    def browse_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择本地视频", "", "视频 (*.mp4 *.avi *.mov *.mkv *.wmv *.m4v);;所有文件 (*)")
        if path:
            self.video_edit.setText(path)

    def browse_output(self):
        path = QFileDialog.getExistingDirectory(self, "选择事件保存文件夹")
        if path:
            self.output_edit.setText(path)

    def load_settings(self, config):
        values = dict(DEFAULTS, **(config if isinstance(config, dict) else {}))
        self.model_edit.setText(values["model"])
        self.video_edit.setText(values["video"])
        self.output_edit.setText(values["output"])
        self.device_edit.setText(values["device"])
        self.source_combo.setCurrentIndex(max(0, self.source_combo.findData(values["kind"])))
        for widget, key in ((self.camera_index, "camera"), (self.imgsz, "imgsz"),
                            (self.cooldown, "cooldown"), (self.conf, "conf")):
            try:
                widget.setValue(float(values[key]) if key == "conf" else int(values[key]))
            except (ValueError, TypeError):
                widget.setValue(DEFAULTS[key])
        self._saved_selection = values

    def selected_classes(self):
        return [self.classes.item(i).data(Qt.UserRole) for i in range(self.classes.count())
                if self.classes.item(i).checkState() == Qt.Checked]

    def settings_config(self):
        classes = self.selected_classes() if self.names else self._saved_selection.get("trigger_classes", [])
        trigger_model = self.loaded_model if self.names else self._saved_selection.get("trigger_model", "")
        return dict(model=self.model_edit.text().strip(), video=self.video_edit.text().strip(),
                    camera=self.camera_index.value(), kind=self.source_combo.currentData(),
                    output=self.output_edit.text().strip(), conf=self.conf.value(),
                    imgsz=self.imgsz.value(), device=self.device_edit.text().strip(),
                    cooldown=self.cooldown.value(), trigger_classes=classes, trigger_model=trigger_model)

    def _set_state(self, state, message):
        self.state = state
        self.status.setText(message)
        self.status.setToolTip(message)
        self.status.setProperty("tone", "error" if state == "error" else "normal")
        self.load_btn.setEnabled(state in ("idle", "error"))
        self.start_btn.setEnabled(state == "ready")
        self.stop_btn.setEnabled(self.is_active and state != "stopping")
        for widget in (self.model_edit, self.model_browse):
            widget.setEnabled(not self.is_active)
        self.environment_btn.setEnabled(not self.is_active)
        for widget in (self.source_combo, self.video_row, self.camera_index, self.conf,
                       self.imgsz, self.device_edit, self.rule_group):
            widget.setEnabled(state not in ("running", "starting", "stopping", "loading"))

    def load_model(self):
        if self.is_active:
            return
        if self.app.runner.is_running or self.app._light_busy:
            QMessageBox.information(self, "请先完成当前任务", "训练、标注或划分结束后再加载实时检测模型。")
            return
        python = self.app.ed_python.text().strip()
        if python.lower().endswith("pythonw.exe"):
            python = str(Path(python).with_name("python.exe"))
        model = Path(self.model_edit.text().strip())
        if not model.is_file() or model.suffix.lower() != ".pt":
            self._set_state("error", "请选择已有的本地 .pt 模型")
            return
        if not Path(python).is_file():
            self._set_state("error", "未找到推理 Python；请在环境设置中配置")
            return
        self._saved_selection = self.settings_config()
        self.names = {}
        self.classes.clear()
        self.preview.reset()
        self._clear_counts()
        self._last_frame = None
        self.model_info.setText("正在加载本地模型…")
        self._buffer = b""
        self._stderr = ""
        self._error_seen = False
        proc = QProcess(self)
        self.process = proc
        proc.setWorkingDirectory(str(Path(__file__).parent))
        env = QProcessEnvironment.systemEnvironment()
        for key, value in {"PYTHONIOENCODING": "utf-8", "YOLO_AUTOINSTALL": "false",
                           "YOLO_OFFLINE": "true", "DO_NOT_TRACK": "1",
                           "KMP_DUPLICATE_LIB_OK": "TRUE"}.items():
            env.insert(key, value)
        proc.setProcessEnvironment(env)
        proc.readyReadStandardOutput.connect(self._read_stdout)
        proc.readyReadStandardError.connect(self._read_stderr)
        proc.finished.connect(self._finished)
        proc.errorOccurred.connect(self._process_error)
        self.activeChanged.emit(True)
        self._set_state("loading", "正在加载模型…")
        self._load_timer.start(90000)
        proc.start(python, ["-u", str(Path(__file__).with_name("realtime_job.py")),
                            "--model", str(model.resolve())])

    def _read_stdout(self):
        if not self.process:
            return
        self._buffer += bytes(self.process.readAllStandardOutput())
        lines = self._buffer.split(b"\n")
        self._buffer = lines.pop()
        if len(self._buffer) > 4 * 1024**2:
            self._fail("推理进程输出异常，已停止")
            return
        for line in lines:
            text = line.decode("utf-8", errors="replace").strip()
            if not text.startswith(MARKER):
                continue
            try:
                self._handle(json.loads(text[len(MARKER):]))
            except (ValueError, KeyError, TypeError) as exc:
                self._fail(f"检测结果读取失败：{exc}")

    def _read_stderr(self):
        if self.process:
            self._stderr = (self._stderr + bytes(self.process.readAllStandardError()).decode("utf-8", errors="replace"))[-5000:]

    def _handle(self, message):
        kind = message["type"]
        if kind == "ready":
            if self.state == "stopping":
                return
            self._load_timer.stop()
            self.names = rt.normalize_names(message["names"])
            self.loaded_model = message["model"]
            saved = self._saved_selection
            same = saved.get("trigger_model") and os.path.normcase(os.path.abspath(saved["trigger_model"])) == os.path.normcase(os.path.abspath(self.loaded_model))
            selected = set(saved.get("trigger_classes", [])) if same else set()
            for key, name in self.names.items():
                item = QListWidgetItem(f"{key} · {name}")
                item.setData(Qt.UserRole, key)
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked if key in selected else Qt.Unchecked)
                self.classes.addItem(item)
            self.model_info.setText(f"{message['task']} · {len(self.names)} 个类别\n类别来自已加载权重")
            self._set_state("ready", "模型已加载 · 可以开始")
        elif kind == "started":
            self.session_directory = message["directory"]
            if self.state != "stopping":
                self._set_state("running", "检测中")
            self.alert.setText("事件待命 · 指定类别出现即记录" if self.selected_classes() else "仅检测和计数 · 未选择事件类别")
        elif kind == "frame":
            if self.state not in ("stopping", "error"):
                self._last_frame = message
        elif kind == "event":
            record = message["record"]
            self.event_count += 1
            self.records.insert(0, record)
            self.records = self.records[:200]
            self._render_events()
            self.events_label.setText(f"已保存 {self.event_count} 条 · 列表显示最近 200 条")
            names = "、".join(self.names[int(key)] for key in record["trigger_classes"])
            self.alert.setText(f"事件已保存 · {names} · {record['time'][11:19]}")
        elif kind == "ended":
            self._display_latest()
            self.frame_info.setText(f"本次处理 {message['frames']} 帧 · " +
                                   ("已请求停止" if message["reason"] == "stopped" else "视频结束或读取到末尾"))
        elif kind == "error":
            self._fail(message["message"])

    def start_detection(self):
        if not self.process or self.state != "ready":
            return
        config = self.settings_config()
        try:
            source = self.camera_index.value() if config["kind"] == "camera" else config["video"]
            source = rt.validate_source(config["kind"], source)
            output = config["output"] or self.app.p_root()
            if not output or not Path(output).is_dir():
                raise ValueError("请选择已有事件保存目录；也可使用顶部已有项目目录")
            if config["device"] and config["device"] != "cpu" and not config["device"].isdigit():
                raise ValueError("设备请填 cpu、单个 GPU 编号，或留空自动")
        except ValueError as exc:
            self.status.setText(str(exc))
            self.status.setToolTip(str(exc))
            return
        self.records.clear()
        self.events_table.setRowCount(0)
        self.event_count = 0
        self.events_label.setText("已保存 0 条")
        self.session_directory = ""
        self._last_frame = None
        self._clear_counts()
        self.output_edit.setText(output)
        config.update(source=source, output=output, model=self.loaded_model)
        self.app.save_config_from_widgets()
        self._set_state("starting", "正在打开输入源…")
        self.process.write((json.dumps({"command": "start", "config": config}, ensure_ascii=False) + "\n").encode("utf-8"))

    def _display_latest(self):
        message, self._last_frame = self._last_frame, None
        if not message:
            return
        try:
            self.preview.show_frame(message["jpeg"])
            counts = message["counts"]
            self.total.setText(str(sum(counts.values())))
            present = [(key, value) for key, value in counts.items() if value]
            self.count_table.setRowCount(len(present))
            for row, (key, value) in enumerate(present):
                self.count_table.setItem(row, 0, QTableWidgetItem(self.names[int(key)]))
                self.count_table.setItem(row, 1, QTableWidgetItem(str(value)))
            self.frame_info.setText(f"第 {message['frame_index']} 帧 · 输入位置 {message['source_seconds']:.1f}s · 推理 {message['fps']:.1f} FPS")
            self.alert.setProperty("active", bool(message["trigger_active"]))
            self.alert.style().unpolish(self.alert)
            self.alert.style().polish(self.alert)
        except (ValueError, KeyError, TypeError) as exc:
            self._fail(f"预览显示失败：{exc}")

    def _render_events(self):
        self.events_table.setRowCount(len(self.records))
        for row, record in enumerate(self.records):
            position = f"{record['time'][11:19]} / {record['source_seconds']:.1f}s"
            names = "、".join(self.names[int(key)] for key in record["trigger_classes"])
            count = sum(record["counts"][str(key)] for key in record["trigger_classes"])
            for col, text in enumerate((position, names, str(count))):
                item = QTableWidgetItem(text)
                item.setToolTip(record["screenshot"])
                self.events_table.setItem(row, col, item)

    def _clear_counts(self):
        self.total.setText("—")
        self.count_table.setRowCount(0)

    def _fail(self, message):
        self._error_seen = True
        self._load_timer.stop()
        self.status.setText("检测失败 · 查看下方原因")
        self.alert.setText("检测失败：" + message)
        self.alert.setProperty("active", True)
        self.alert.style().unpolish(self.alert)
        self.alert.style().polish(self.alert)
        self.app.log("实时检测失败：" + message, error=True)
        self.stop()

    def _process_error(self, error):
        if error == QProcess.FailedToStart:
            self._fail("推理进程无法启动，请检查 Python 路径与权限")
            self._finished(-1, QProcess.CrashExit)

    def _finished(self, code, exit_status):
        self._kill_timer.stop()
        self._load_timer.stop()
        if not self.process:
            return
        stopping = self.state == "stopping"
        self._read_stdout()
        self._read_stderr()
        self._display_latest()
        process, self.process = self.process, None
        process.deleteLater()
        self._last_frame = None
        self._clear_counts()
        self.model_info.setText("模型资源已释放；再次检测请重新加载")
        if not self._error_seen and code != 0 and not stopping:
            self._error_seen = True
            self.alert.setText("推理进程异常退出：" + (self._stderr[-1200:] or str(code)))
        self._set_state("error" if self._error_seen else "idle",
                        "检测失败 · 模型已释放" if self._error_seen else "已停止 · 模型已释放")
        if not self._error_seen:
            self.alert.setText("检测已结束 · 最后一帧仅供查看，当前数量已清空")
        self.activeChanged.emit(False)

    def stop(self):
        if not self.process:
            return
        self._load_timer.stop()
        self._last_frame = None
        self._clear_counts()
        self._set_state("stopping", "正在停止并释放资源…")
        self.process.write(b'{"command":"stop"}\n')
        self._kill_timer.start(3000)

    def _force_stop(self):
        if self.process:
            self.process.kill()

    def _load_timeout(self):
        self._fail("模型加载超过 90 秒，请检查依赖与权重；未自动安装或下载")

    def shutdown(self):
        if self.process:
            self.stop()
            proc = self.process
            if not proc.waitForFinished(1500):
                proc.kill()
                proc.waitForFinished(1500)

    def open_directory(self):
        path = self.session_directory or self.output_edit.text().strip() or self.app.p_root()
        if path and Path(path).is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(path).resolve())))

    def open_event(self, row, _column=0):
        if not 0 <= row < len(self.records):
            return
        path = self.records[row]["screenshot"]
        if Path(path).is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))
        else:
            QMessageBox.information(self, "截图不存在", "事件截图已被移动或删除，请检查保存目录。")
