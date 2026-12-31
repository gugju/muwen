"""模型应用工作台：Qt 只处理预览/交互，推理由指定 Python 子进程执行。"""
from __future__ import annotations

import base64
import json
import math
import os
from pathlib import Path
import time

from PySide6.QtCore import QProcess, QProcessEnvironment, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QImage, QPainter
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QFrame, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLayout, QLineEdit, QListWidget,
    QListWidgetItem, QMessageBox, QPushButton, QScrollArea, QSizePolicy,
    QSpinBox, QStackedWidget, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)


class VideoPreview(QWidget):
    """按原始比例绘制，不让帧的尺寸撑大布局。"""

    def __init__(self):
        super().__init__()
        self.toolbar = None
        self.image = QImage()
        self.message = "选择模型和输入源，再开始检测\n画面中的数字是模型类别编号"
        self.setMinimumSize(300, 170)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#17191C"))
        area = self.rect().adjusted(0, 0, 0, -58 if self.toolbar else 0)
        if self.image.isNull():
            painter.setPen(QColor("#BBC9D3"))
            painter.drawText(area.adjusted(15, 15, -15, -15), Qt.AlignCenter | Qt.TextWordWrap, self.message)
        else:
            size = self.image.size().scaled(area.size(), Qt.KeepAspectRatio)
            target = area.adjusted(0, 0, 0, 0)
            target.setSize(size)
            target.moveCenter(area.center())
            painter.drawImage(target, self.image)


def label(text, kind=None):
    widget = QLabel(text)
    widget.setTextFormat(Qt.PlainText)
    widget.setWordWrap(True)
    if kind:
        widget.setProperty("kind", kind)
    return widget


class LivePage(QWidget):
    def __init__(self, host):
        super().__init__(host)
        self.host = host
        self.proc = None
        self.mode = ""
        self.metadata = None
        self.count_keys = []
        self.loaded_python = ""
        self.buffer = b""
        self.stderr = ""
        self.latest_frame = None
        self.had_error = False
        self.session_dir = ""
        self.image_session_dir = ""
        self._image_saved = 0
        self._loaded_image_classes = None
        self._saved_image_model = ""
        self._loaded_event_classes = []
        self._saved_event_model = ""
        self._stopping = False
        self._last_activity = 0.0
        self._run_options = {}
        self._received_end = False
        self._run_started = False
        self._build()
        self.render_timer = QTimer(self)
        self.render_timer.setInterval(80)
        self.render_timer.timeout.connect(self._render_frame)
        self.render_timer.start()
        self.watchdog = QTimer(self)
        self.watchdog.setInterval(1000)
        self.watchdog.timeout.connect(self._check_timeout)
        self.watchdog.start()
        # 改变推理环境必须重新读取类别，不能用旧环境的检查结果。
        host.ed_python.textChanged.connect(self._invalidate_model)

    @property
    def is_running(self):
        return self.proc is not None

    def _build(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 4, 10, 8)
        heading = QHBoxLayout()
        self.heading = label("实时检测", "pagetitle")
        heading.addWidget(self.heading)
        heading.addStretch()
        self.state = label("尚未连接", "badge")
        heading.addWidget(self.state)
        self.focus_preview = QPushButton("专注预览")
        self.focus_preview.setCheckable(True)
        heading.addWidget(self.focus_preview)
        layout.addLayout(heading)
        self.subtitle = label("本地模型 → USB / 视频 → 当前数量 → 出现事件留档", "muted")
        layout.addWidget(self.subtitle)
        split = QSplitter(Qt.Horizontal)
        layout.addWidget(split, 1)
        controls = QWidget()
        controls.setMinimumWidth(260)
        controls.setMaximumWidth(340)
        settings = QVBoxLayout(controls)
        settings.setContentsMargins(4, 4, 10, 4)
        model_group = QGroupBox("模型与推理")
        self.model_group = model_group
        form = QFormLayout(model_group)
        self.ed_model = QLineEdit()
        self.ed_model.setPlaceholderText("本地 .pt / model.onnx")
        self.ed_model.textChanged.connect(self._invalidate_model)
        model_row = QWidget()
        row = QHBoxLayout(model_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.ed_model, 1)
        self.browse_model = QPushButton("选择")
        self.browse_model.clicked.connect(self._choose_model)
        row.addWidget(self.browse_model)
        form.addRow(model_row)
        self.inspect_button = QPushButton("读取模型类别")
        self.inspect_button.setProperty("kind", "primary")
        self.inspect_button.clicked.connect(self.inspect_model)
        form.addRow(self.inspect_button)
        self.model_info = label("只加载可信来源权重；不会自动下载。", "muted")
        form.addRow(self.model_info)
        self.sp_conf = QDoubleSpinBox()
        self.sp_conf.setRange(0.01, 1.0)
        self.sp_conf.setSingleStep(0.05)
        self.sp_conf.setValue(0.25)
        form.addRow("置信度", self.sp_conf)
        self.sp_size = QSpinBox()
        self.sp_size.setRange(32, 2048)
        self.sp_size.setSingleStep(32)
        self.sp_size.setValue(640)
        form.addRow("推理尺寸", self.sp_size)
        self.ed_device = QLineEdit()
        self.ed_device.setPlaceholderText("自动 / cpu / 0")
        self.device_stack = QStackedWidget()
        self.cb_engine = QComboBox()
        self.cb_engine.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cb_engine.setMinimumContentsLength(8)
        self._onnx_choice = "auto"
        self.cb_engine.currentIndexChanged.connect(self._engine_changed)
        self.device_stack.addWidget(self.ed_device)
        self.device_stack.addWidget(self.cb_engine)
        form.addRow("设备", self.device_stack)
        self.engine_info = label("", "muted")
        self.engine_info.setWordWrap(True)
        self.engine_info.hide()
        form.addRow(self.engine_info)
        self.environment_button = QPushButton("设置 / 体检推理环境…")
        self.environment_button.clicked.connect(self.host.on_check_environment)
        form.addRow(self.environment_button)
        settings.addWidget(model_group)

        source_group = QGroupBox("输入源")
        source_form = QFormLayout(source_group)
        self.cb_source = QComboBox()
        self.cb_source.addItem("USB 摄像头", "camera")
        self.cb_source.addItem("本地视频", "video")
        self.cb_source.addItem("单张图片标注", "image")
        self.cb_source.addItem("图片文件夹标注", "image_folder")
        self.cb_source.addItem("OpenCV 人工画框 · 单张图片", "manual_image")
        self.cb_source.addItem("OpenCV 人工画框 · 图片文件夹", "manual_folder")
        self.cb_source.currentIndexChanged.connect(self._source_changed)
        source_form.addRow(self.cb_source)
        self.sp_camera = QSpinBox()
        self.sp_camera.setRange(0, 99)
        self.sp_camera.setToolTip("通常从 0 开始；仅点击开始检测时打开摄像头")
        source_form.addRow("摄像头编号", self.sp_camera)
        self.camera_label = source_form.labelForField(self.sp_camera)
        self.ed_video = QLineEdit()
        self.ed_video.setPlaceholderText("选择本地视频文件")
        self.video_row = QWidget()
        video_layout = QHBoxLayout(self.video_row)
        video_layout.setContentsMargins(0, 0, 0, 0)
        video_layout.addWidget(self.ed_video, 1)
        self.browse_video = QPushButton("选择")
        self.browse_video.clicked.connect(self._choose_video)
        video_layout.addWidget(self.browse_video)
        source_form.addRow(self.video_row)
        self.ed_image = QLineEdit()
        self.ed_image.setPlaceholderText("本地 JPG / JPEG / PNG 图片或具体图片目录")
        self.image_row = QWidget()
        image_layout = QHBoxLayout(self.image_row)
        image_layout.setContentsMargins(0, 0, 0, 0)
        image_layout.addWidget(self.ed_image, 1)
        self.browse_image = QPushButton("选择")
        self.browse_image.clicked.connect(self._choose_image)
        image_layout.addWidget(self.browse_image)
        source_form.addRow(self.image_row)
        self.image_hint = label("文件夹只处理当前层图片；train / val 请分别选择。", "muted")
        source_form.addRow(self.image_hint)
        settings.addWidget(source_group)

        event_group = QGroupBox("出现事件")
        self.event_group = event_group
        event_layout = QVBoxLayout(event_group)
        event_layout.addWidget(label("勾选需要留档的类别（来自模型）", "muted"))
        self.class_list = QListWidget()
        self.class_list.setMinimumHeight(85)
        self.class_list.setMaximumHeight(140)
        event_layout.addWidget(self.class_list)
        rule_form = QFormLayout()
        self.sp_cooldown = QDoubleSpinBox()
        self.sp_cooldown.setRange(0, 3600)
        self.sp_cooldown.setValue(10)
        self.sp_cooldown.setSuffix(" 秒")
        rule_form.addRow("重新触发间隔", self.sp_cooldown)
        event_layout.addLayout(rule_form)
        event_layout.addWidget(label("首次出现保存；持续出现不重复。消失至少 1 秒后重新布防，并遵守每类间隔。", "muted"))
        self.ed_output = QLineEdit()
        self.ed_output.setPlaceholderText("事件保存目录")
        output_row = QHBoxLayout()
        output_row.addWidget(self.ed_output, 1)
        self.browse_output = QPushButton("目录")
        self.browse_output.clicked.connect(self._choose_output)
        output_row.addWidget(self.browse_output)
        event_layout.addLayout(output_row)
        event_layout.addWidget(label("仅界面提示＋截图/JSON；不发外部通知。", "muted"))
        settings.addWidget(event_group)
        self.image_group = QGroupBox("图片自动标注")
        image_settings = QVBoxLayout(self.image_group)
        image_settings.addWidget(label("勾选要写入标签的类别（默认全部）", "muted"))
        self.image_classes = QListWidget()
        self.image_classes.setMinimumHeight(85)
        self.image_classes.setMaximumHeight(140)
        image_settings.addWidget(self.image_classes)
        selection_row = QHBoxLayout()
        for text, checked in (("全选", True), ("清空", False)):
            button = QPushButton(text)
            button.clicked.connect(lambda _c=False, value=checked: self._select_image_classes(value))
            selection_row.addWidget(button)
        image_settings.addLayout(selection_row)
        self.ed_annotation_output = QLineEdit()
        self.ed_annotation_output.setPlaceholderText("图片标注输出目录（独立新建会话）")
        image_settings.addWidget(label("标注输出目录", "muted"))
        annotation_row = QHBoxLayout()
        annotation_row.addWidget(self.ed_annotation_output, 1)
        self.browse_annotation_output = QPushButton("目录")
        self.browse_annotation_output.clicked.connect(self._choose_annotation_output)
        annotation_row.addWidget(self.browse_annotation_output)
        image_settings.addLayout(annotation_row)
        image_settings.addWidget(label("另存原图副本、YOLO 标签、类别表和预览；不覆盖已有数据。未检出写空标签，仍需人工复核。", "muted"))
        review_row = QHBoxLayout()
        self.review_buttons = []
        for text, key in (("转到③微调", "tab3"), ("转到⑥微调", "tab6")):
            button = QPushButton(text)
            button.clicked.connect(lambda _c=False, target=key: self._review_images(target))
            button.setEnabled(False)
            self.review_buttons.append(button)
            review_row.addWidget(button)
        image_settings.addLayout(review_row)
        settings.addWidget(self.image_group)
        self.manual_group = QGroupBox("OpenCV 人工画框 · 试验版")
        manual_form = QFormLayout(self.manual_group)
        manual_form.addRow(label("不加载模型。打开独立 OpenCV 窗口，人工画框、移动、调整大小、删除及切换类别。", "muted"))
        self.ed_manual_classes = QLineEdit()
        self.ed_manual_classes.setPlaceholderText("例如：药片,包装（请自行填写）")
        manual_form.addRow("类别（逗号分隔）", self.ed_manual_classes)
        self.ed_manual_labels = QLineEdit()
        self.ed_manual_labels.setPlaceholderText("可选；已有 YOLO 检测 TXT 所在目录")
        labels_row = QWidget()
        labels_layout = QHBoxLayout(labels_row)
        labels_layout.setContentsMargins(0, 0, 0, 0)
        labels_layout.addWidget(self.ed_manual_labels, 1)
        self.browse_manual_labels = QPushButton("目录")
        self.browse_manual_labels.clicked.connect(self._choose_manual_labels)
        labels_layout.addWidget(self.browse_manual_labels)
        manual_form.addRow("已有框（仅读取）", labels_row)
        manual_form.addRow(label("读取旧标签时，类别顺序必须与原类别编号一致。文件夹只读当前层；不改原标签。", "muted"))
        manual_form.addRow(label("暂不保存 YOLO 标签或预览。切换图片可继续编辑；退出、关闭或停止后本次框全部丢弃，也不转到③/⑥。", "warn"))
        manual_form.addRow(label("B 画框 / V 选择 / Z 撤销 / A、D 切图；滚轮放大，中键平移。", "muted"))
        self.manual_environment_button = QPushButton("设置 / 体检 Python 环境…")
        self.manual_environment_button.clicked.connect(self.host.on_check_environment)
        manual_form.addRow(self.manual_environment_button)
        settings.addWidget(self.manual_group)
        settings.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(controls)
        self.settings_scroll = scroll
        scroll.setMinimumWidth(275)
        scroll.setMaximumWidth(355)
        split.addWidget(scroll)

        stage = QWidget()
        stage_layout = QVBoxLayout(stage)
        stage_layout.setSizeConstraint(QLayout.SetMinimumSize)
        stage_layout.setContentsMargins(8, 0, 0, 0)
        self.preview = VideoPreview()
        stage_layout.addWidget(self.preview, 5)
        self.telemetry = label("等待开始 · 数量不是累计值", "muted")
        stage_layout.addWidget(self.telemetry)
        self.notice = label("未保存事件", "info")
        stage_layout.addWidget(self.notice)
        detail_split = QSplitter(Qt.Horizontal)
        detail_split.setChildrenCollapsible(False)
        count_group = QGroupBox("当前画面数量")
        self.count_group = count_group
        count_layout = QVBoxLayout(count_group)
        self.total = label("—", "number")
        count_layout.addWidget(self.total)
        self.counts = self._table(["类别", "数量"])
        count_layout.addWidget(self.counts)
        detail_split.addWidget(count_group)
        events_group = QGroupBox("本次会话事件 · 最近 200 条")
        self.events_group = events_group
        event_table_layout = QVBoxLayout(events_group)
        self.events = self._table(["时间", "触发类别", "数量"])
        self.events.cellDoubleClicked.connect(self._open_event)
        event_table_layout.addWidget(self.events)
        event_table_layout.addWidget(label("双击查看截图；完整记录在事件目录。", "muted"))
        detail_split.addWidget(events_group)
        self.image_results_group = QGroupBox("图片标注结果 · 最近 200 张")
        result_layout = QVBoxLayout(self.image_results_group)
        self.image_results = self._table(["图片", "结果", "目标数"])
        self.image_results.cellDoubleClicked.connect(self._open_image_result)
        result_layout.addWidget(self.image_results)
        result_layout.addWidget(label("双击查看预览；完整结果及失败原因见 report.json。", "muted"))
        review = QPushButton("到数据集复核 · 低置信优先")
        review.clicked.connect(self.open_review)
        result_layout.addWidget(review)
        detail_split.addWidget(self.image_results_group)
        detail_split.setSizes([190, 390])
        detail_split.setMinimumHeight(165)
        stage_layout.addWidget(detail_split, 2)
        self.stage_scroll = QScrollArea()
        self.stage_scroll.setFrameShape(QFrame.NoFrame)
        self.stage_scroll.setWidgetResizable(True)
        self.stage_scroll.setMinimumWidth(320)
        self.stage_scroll.setWidget(stage)
        split.addWidget(self.stage_scroll)
        split.setStretchFactor(1, 1)
        split.setSizes([290, 690])
        toolbar = QFrame(self.preview)
        toolbar.setObjectName("panel")
        self.preview.toolbar = toolbar
        overlay = QVBoxLayout(self.preview)
        overlay.setContentsMargins(4, 0, 4, 6)
        overlay.addStretch()
        overlay.addWidget(toolbar, 0, Qt.AlignHCenter)
        actions = QHBoxLayout(toolbar)
        actions.setContentsMargins(8, 6, 8, 6)
        self.start_button = QPushButton("开始检测")
        self.start_button.setProperty("kind", "primary")
        self.start_button.clicked.connect(self.start_detection)
        self.stop_button = QPushButton("停止检测")
        self.stop_button.setProperty("kind", "danger")
        self.stop_button.clicked.connect(self.stop)
        self.stop_button.setEnabled(False)
        self.open_button = QPushButton("打开事件目录")
        self.open_button.clicked.connect(self.open_output)
        actions.addWidget(self.start_button)
        actions.addWidget(self.stop_button)
        heading.insertWidget(2, self.open_button)

        def focus(on):
            scroll.setVisible(not on)
            detail_split.setVisible(not on)
            self.focus_preview.setText("恢复面板" if on else "专注预览")
        self.focus_preview.toggled.connect(focus)
        self.error = label("", "error")
        self.error.setTextFormat(Qt.PlainText)
        self.error.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.error.setVisible(False)
        layout.addWidget(self.error)
        self.inputs = [model_group, source_group, event_group, self.image_group, self.manual_group]
        self._source_changed()

    @staticmethod
    def _table(headers):
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.verticalHeader().hide()
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.setMinimumHeight(65)
        table.setAlternatingRowColors(True)
        return table

    def _source_changed(self):
        source = self.cb_source.currentData()
        video = source == "video"
        image = self._image_mode()
        manual = self._manual_mode()
        pictures = image or manual
        self.model_group.setVisible(not manual)
        self.manual_group.setVisible(manual)
        self.video_row.setVisible(video)
        self.camera_label.setVisible(source == "camera")
        self.sp_camera.setVisible(source == "camera")
        self.sp_camera.setEnabled(source == "camera")
        self.image_row.setVisible(pictures)
        self.image_hint.setVisible(pictures)
        self.event_group.setVisible(not pictures)
        self.image_group.setVisible(image)
        self.events_group.setVisible(not pictures)
        self.image_results_group.setVisible(image)
        self.count_group.setVisible(not manual)
        self.heading.setText("图片自动标注" if image else "实时检测")
        self.subtitle.setText("本地模型 → 图片 → YOLO 标签 → ③ / ⑥人工微调" if image else "本地模型 → USB / 视频 → 当前数量 → 出现事件留档")
        self.start_button.setText("开始图片标注" if image else "开始检测")
        self.stop_button.setText("停止标注" if image else "停止检测")
        self.open_button.setText("打开标注目录" if image else "打开事件目录")
        self.open_button.setVisible(not manual)
        display_mode = "manual" if manual else "image" if image else "video"
        if getattr(self, "_display_mode", display_mode) != display_mode:
            self.latest_frame = None
            self.preview.image = QImage()
            self.preview.message = "选择图片和输出目录，再开始标注" if image else "选择输入源，再开始检测"
            self.preview.update()
            self.total.setText("—")
            for row in range(self.counts.rowCount()):
                self.counts.item(row, 1).setText("—")
            self.count_group.setTitle("图片目标数量" if image else "当前画面数量")
            self.telemetry.setText("等待开始图片标注" if image else "等待开始 · 数量不是累计值")
            self.notice.setText("自动标签均需复核；可打开标注目录查看已有结果" if image else "可打开事件目录查看已有记录")
        if manual:
            self.heading.setText("OpenCV 人工画框")
            self.subtitle.setText("图片 → 人工画框 → 内存编辑 · 不加载模型，不保存标签")
            self.start_button.setText("打开人工画框窗口")
            self.stop_button.setText("结束画框（不保存）")
            self.preview.message = "在左侧选择图片、填写类别，再打开 OpenCV 窗口\n此处不运行模型；标签暂不保存"
            self.preview.update()
            self.notice.setText("本次框仅在 OpenCV 窗口内保留，结束后丢弃。")
            if not self.is_running:
                self.telemetry.setText("等待打开人工画框窗口 · 暂不写入标签")
        self._display_image_mode = image
        self._display_mode = display_mode
        self._update_review_buttons()

    def _image_mode(self):
        return self.cb_source.currentData() in ("image", "image_folder")

    def _manual_mode(self):
        return self.cb_source.currentData() in ("manual_image", "manual_folder")

    def _choose_manual_labels(self):
        path = QFileDialog.getExistingDirectory(self, "选择已有检测标签目录（仅读取）", self.ed_manual_labels.text())
        if path:
            self.ed_manual_labels.setText(path)

    def _choose_image(self):
        if self.cb_source.currentData() in ("image_folder", "manual_folder"):
            path = QFileDialog.getExistingDirectory(self, "选择具体图片文件夹", self.ed_image.text())
        else:
            path, _ = QFileDialog.getOpenFileName(self, "选择图片", self.ed_image.text(), "图片 (*.jpg *.jpeg *.png)")
        if path:
            self.ed_image.setText(path)

    def open_review(self):
        if not self.image_session_dir or self.host.tasks.busy:
            self.notice.setText("请先等待自动标注完成。")
            return
        page = self.host.library
        page.show_library()
        page.search.clear()
        page.split.setCurrentIndex(0)
        page.state.setCurrentText("待复核")
        page.populate(self.image_session_dir)

    def _choose_annotation_output(self):
        path = QFileDialog.getExistingDirectory(self, "图片标注输出目录", self.ed_annotation_output.text())
        if path:
            self.ed_annotation_output.setText(path)

    def _select_image_classes(self, checked):
        for i in range(self.image_classes.count()):
            self.image_classes.item(i).setCheckState(Qt.Checked if checked else Qt.Unchecked)

    def _selected_image_classes(self):
        return [self.image_classes.item(i).data(Qt.UserRole) for i in range(self.image_classes.count())
                if self.image_classes.item(i).checkState() == Qt.Checked]

    def _update_review_buttons(self):
        for button in self.review_buttons:
            button.setEnabled(not self.is_running and not self._manual_mode() and self._image_saved > 0)

    def _review_images(self, key):
        if not self._can_start() or not self.image_session_dir or not self._image_saved:
            return
        try:
            self.host.review_image_annotations(self.image_session_dir, key)
        except (ValueError, OSError) as exc:
            self._show_error(str(exc), auxiliary=True)

    def _choose_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择可信模型", self.ed_model.text(), "YOLO 权重 (*.pt *.onnx)")
        if path:
            self.ed_model.setText(path)

    def _choose_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择本地视频", self.ed_video.text(), "视频 (*.mp4 *.avi *.mov *.mkv *.wmv);;所有文件 (*)")
        if path:
            self.ed_video.setText(path)

    def _choose_output(self):
        path = QFileDialog.getExistingDirectory(self, "事件保存目录", self.ed_output.text())
        if path:
            self.ed_output.setText(path)

    def _engine_changed(self):
        choice = self.cb_engine.currentData()
        if not choice:
            return
        self._onnx_choice = choice
        self.engine_info.setText(self.cb_engine.currentData(Qt.ToolTipRole) or "")

    def _show_engines(self, hardware):
        self.device_stack.setCurrentWidget(self.cb_engine)
        self.engine_info.show()
        self.cb_engine.blockSignals(True)
        self.cb_engine.clear()
        reasons = "\n".join(hardware.get("issues", []))
        choices = []
        for gpu in hardware.get("gpus", []):
            idx, name = gpu["id"], gpu["name"]
            if hardware.get("tensorrt"):
                choices.append((f"TensorRT · {idx}", f"tensorrt:{idx}", name + "\n首次构建较慢，之后复用缓存"))
            if hardware.get("cuda"):
                choices.append((f"CUDA · {idx}", f"cuda:{idx}", name))
        choices.append(("CPU", "cpu", "使用处理器推理"))
        automatic = ("自动", "auto", "优先使用 " + choices[0][0] + "\n" + choices[0][2])
        for text, key, hint in [automatic, *choices]:
            self.cb_engine.addItem(text, key)
            self.cb_engine.setItemData(self.cb_engine.count()-1, hint, Qt.ToolTipRole)
        index = self.cb_engine.findData(self._onnx_choice)
        if index < 0:
            self.cb_engine.addItem("原设备不可用", self._onnx_choice)
            index = self.cb_engine.count()-1
            self.cb_engine.setItemData(index, "请重新选择设备", Qt.ToolTipRole)
            self.cb_engine.model().item(index).setEnabled(False)
        self.cb_engine.setCurrentIndex(index)
        self.cb_engine.blockSignals(False)
        self.cb_engine.setToolTip(reasons or "读取模型类别时重新检测硬件")
        self.engine_info.setToolTip(reasons)
        self._engine_changed()

    def _invalidate_model(self, *_args):
        if self.is_running:
            return
        if self.metadata:
            self._loaded_event_classes = self._selected_classes()
            self._saved_event_model = self.metadata["signature"]["path"]
            self._loaded_image_classes = self._selected_image_classes()
            self._saved_image_model = self.metadata["signature"]["path"]
        self.metadata = None
        self.sp_size.setReadOnly(False)
        self.device_stack.setCurrentWidget(self.ed_device)
        self.engine_info.hide()
        self.count_keys = []
        self.class_list.clear()
        self.image_classes.clear()
        self.counts.setRowCount(0)
        self.total.setText("—")
        self.model_info.setText("模型/环境已改变，请重新读取类别。只加载可信权重。")
        self.state.setText("请读取模型")

    def get_config(self):
        pt = self.ed_device.text().strip()
        onnx = self.device_stack.currentWidget() is self.cb_engine
        return dict(model=self.ed_model.text().strip(), source_kind=self.cb_source.currentData(),
                    camera=self.sp_camera.value(), video=self.ed_video.text().strip(),
                    conf=self.sp_conf.value(), imgsz=self.sp_size.value(), device=self._onnx_choice if onnx else pt,
                    pt_device=pt, onnx_device=self._onnx_choice,
                    cooldown=self.sp_cooldown.value(), output=self.ed_output.text().strip(),
                    image_source=self.ed_image.text().strip(), annotation_output=self.ed_annotation_output.text().strip(),
                    manual_classes=self.ed_manual_classes.text().strip(), manual_labels=self.ed_manual_labels.text().strip(),
                    annotation_classes=self._selected_image_classes() if self.metadata else self._loaded_image_classes,
                    annotation_model=self.metadata["signature"]["path"] if self.metadata else self._saved_image_model,
                    event_classes=self._selected_classes() if self.metadata else self._loaded_event_classes,
                    event_model=self.metadata["signature"]["path"] if self.metadata else self._saved_event_model)

    def load_config(self, config):
        self.ed_model.setText(config.get("model", ""))
        self.cb_source.setCurrentIndex(max(0, self.cb_source.findData(config.get("source_kind", "camera"))))
        self.sp_camera.setValue(int(config.get("camera", 0)))
        self.ed_video.setText(config.get("video", ""))
        self.sp_conf.setValue(float(config.get("conf", 0.25)))
        self.sp_size.setValue(int(config.get("imgsz", 640)))
        legacy = config.get("device", "").strip()
        self.ed_device.setText(config.get("pt_device", legacy if legacy.isdecimal() or legacy == "cpu" else ""))
        prior = "auto"
        if config.get("model", "").lower().endswith(".onnx"):
            prior = "cuda:" + legacy if legacy.isdecimal() else legacy or "cpu"
        self._onnx_choice = config.get("onnx_device", prior) or "auto"
        self.sp_cooldown.setValue(float(config.get("cooldown", 10)))
        self.ed_output.setText(config.get("output", ""))
        self._loaded_event_classes = config.get("event_classes", [])
        self._saved_event_model = config.get("event_model", "")
        self.ed_image.setText(config.get("image_source", ""))
        self.ed_manual_classes.setText(config.get("manual_classes", ""))
        self.ed_manual_labels.setText(config.get("manual_labels", ""))
        self.ed_annotation_output.setText(config.get("annotation_output", ""))
        self._loaded_image_classes = config.get("annotation_classes")
        self._saved_image_model = config.get("annotation_model", "")

    def _selected_classes(self):
        return [self.class_list.item(i).data(Qt.UserRole) for i in range(self.class_list.count())
                if self.class_list.item(i).checkState() == Qt.Checked]

    def _show_error(self, message, *, auxiliary=False):
        self.error.setText(str(message)[:2500])
        self.error.show()
        if not auxiliary:
            self.had_error = True
            self.state.setText({"run": "检测失败", "annotate": "图片标注失败", "manual": "人工画框失败"}.get(self.mode, "模型读取失败"))

    def _python(self):
        python = self.host.ed_python.text().strip()
        if python.lower().endswith("pythonw.exe"):
            python = str(Path(python).with_name("python.exe"))
        if not Path(python).is_file():
            raise ValueError("请先在环境设置中选择可用的训练/推理 Python")
        return python

    def _can_start(self):
        if self.is_running:
            return False
        if self.host.tasks.busy:
            self._show_error("训练/标注/转换任务仍在运行；请完成后再检测。")
            return False
        return True

    def inspect_model(self):
        if not self._can_start():
            return
        try:
            self.mode = "inspect"
            self._invalidate_model()
            model = self.ed_model.text().strip()
            if not Path(model).is_file() or Path(model).suffix.lower() not in (".pt", ".onnx"):
                raise ValueError("请选择 .pt 或部署包内的 model.onnx")
            self._launch("inspect", dict(model=model))
        except Exception as exc:
            self._show_error(str(exc))

    def start_detection(self):
        if self._manual_mode():
            self.start_manual_annotation()
            return
        if self._image_mode():
            self.start_annotation()
            return
        if not self._can_start():
            return
        try:
            self.mode = "run"
            if not self.metadata:
                raise ValueError("请先读取模型类别，再勾选需要记录的类别")
            if self._python() != self.loaded_python:
                self._invalidate_model()
                raise ValueError("推理 Python 已改变，请重新读取模型")
            options = self.get_config()
            if "manifest" in self.metadata["signature"] and not self.cb_engine.model().item(self.cb_engine.currentIndex()).isEnabled():
                raise ValueError("之前使用的推理设备不可用，请重新选择设备")
            if not options["output"]:
                raise ValueError("请选择事件保存目录")
            if options["source_kind"] == "video" and not Path(options["video"]).is_file():
                raise ValueError("请选择存在的本地视频")
            options["expected_signature"] = self.metadata["signature"]
            # 先做轻量本地校验，不因错误输入重载模型/打开摄像头。
            from live_worker import validate_options
            validate_options(options)
            if not options["event_classes"] and QMessageBox.question(
                    self, "未选择事件类别", "将只检测和显示数量，不保存出现事件。继续吗？") != QMessageBox.Yes:
                return
            self.host.save_config_from_widgets()
            self.events.setRowCount(0)
            self.notice.setText("本次会话尚未保存事件")
            self.session_dir = ""
            self.preview.image = QImage()
            self.preview.message = "正在加载模型和连接输入源…"
            self.preview.update()
            self.count_group.setTitle("当前画面数量")
            self.total.setText("—")
            self.telemetry.setText("等待第一帧 · 数量不是累计值")
            for row in range(self.counts.rowCount()):
                self.counts.item(row, 1).setText("—")
            self._run_options = options
            self._launch("run", options)
        except Exception as exc:
            self._show_error(str(exc))

    def start_annotation(self):
        if not self._can_start():
            return
        try:
            self.mode = "annotate"
            if not self.metadata:
                raise ValueError("请先读取模型类别，再选择要标注的类别")
            if self._python() != self.loaded_python:
                self._invalidate_model()
                raise ValueError("推理 Python 已改变，请重新读取模型")
            options = self.get_config()
            options["expected_signature"] = self.metadata["signature"]
            from image_annotations import validate_options
            validate_options(options)
            self.host.save_config_from_widgets()
            self.image_results.setRowCount(0)
            self.image_session_dir = ""
            self._image_saved = 0
            self.preview.image = QImage()
            self.preview.message = "正在加载模型，准备自动标注…"
            self.preview.update()
            self.notice.setText("另存 YOLO 标签；自动标注结果需要人工复核")
            self.telemetry.setText("等待第一张图片")
            self.count_group.setTitle("当前图片目标数量")
            self.total.setText("—")
            for row in range(self.counts.rowCount()):
                self.counts.item(row, 1).setText("—")
            self._run_options = options
            self._launch("annotate", options)
        except Exception as exc:
            self._show_error(str(exc))

    def start_manual_annotation(self):
        if not self._can_start():
            return
        try:
            self.mode = "manual"
            # 只发送人工框选输入，不发送模型、输出目录或自动标注参数。
            options = {key: self.get_config()[key] for key in
                       ("source_kind", "image_source", "manual_classes", "manual_labels")}
            from opencv_annotations import validate_options
            validate_options(options)
            self._python()
            self.host.save_config_from_widgets()
            self.telemetry.setText("正在打开 OpenCV 人工画框窗口…")
            self._run_options = options
            self._launch("manual", options)
        except Exception as exc:
            self._show_error(str(exc))

    def _launch(self, mode, options):
        python = self._python()
        self.mode = mode
        self.buffer = b""
        self.stderr = ""
        self.latest_frame = None
        self.had_error = False
        self._stopping = False
        self._received_end = False
        self._run_started = False
        self.error.hide()
        self._last_activity = time.monotonic()
        proc = QProcess(self)
        self.proc = proc
        env = QProcessEnvironment.systemEnvironment()
        for key, value in {"PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1",
                           "YOLO_AUTOINSTALL": "false", "YOLO_OFFLINE": "true"}.items():
            env.insert(key, value)
        proc.setProcessEnvironment(env)
        proc.setWorkingDirectory(str(Path(__file__).parent))
        proc.readyReadStandardOutput.connect(self._read_output)
        proc.readyReadStandardError.connect(self._read_error)
        proc.started.connect(lambda: proc.write((json.dumps(options, ensure_ascii=False) + "\n").encode("utf-8")))
        proc.finished.connect(lambda code, status: self._finished(code, status, proc))
        proc.errorOccurred.connect(lambda code: self._process_error(proc, code))
        self.loaded_python = python
        if not self.host.tasks.begin("live", self.stop):
            self.proc = None
            proc.deleteLater()
            return
        self._set_busy(True)
        self.state.setText("打开画框窗口中…" if mode == "manual" else "读取模型中…" if mode == "inspect" else "加载 / 连接中…")
        if mode == "manual":
            proc.start(python, ["-u", str(Path(__file__).with_name("opencv_annotations.py"))])
        else:
            proc.start(python, ["-u", str(Path(__file__).with_name("live_worker.py")), "--mode", mode])

    def _set_busy(self, busy):
        for widget in self.inputs:
            widget.setEnabled(not busy)
        self.start_button.setEnabled(not busy)
        self.stop_button.setEnabled(busy)
        self._update_review_buttons()

    def _read_output(self):
        if not self.proc:
            return
        self.buffer += bytes(self.proc.readAllStandardOutput())
        while b"\n" in self.buffer:
            line, self.buffer = self.buffer.split(b"\n", 1)
            if not line.startswith(b"YOLO_LIVE:"):
                continue
            try:
                if len(line) > 8 * 1024 * 1024:
                    raise ValueError("单条推理消息超过上限")
                data = json.loads(line[len(b"YOLO_LIVE:"):])
                self._last_activity = time.monotonic()
                self._handle(data)
            except (ValueError, KeyError, TypeError) as exc:
                self._show_error(f"推理进程返回无效数据：{exc}")
                self.stop()
        if len(self.buffer) > 8 * 1024 * 1024:
            self._show_error("推理输出超过缓冲上限")
            self.stop()

    def _read_error(self):
        if self.proc:
            self.stderr = (self.stderr + bytes(self.proc.readAllStandardError()).decode("utf-8", errors="replace"))[-4000:]

    def _handle(self, data):
        if not isinstance(data, dict):
            raise ValueError("消息必须是 JSON 对象")
        kind = data["type"]
        if kind == "manual_started":
            self._validate_image_numbers(data, ("total",))
            self._run_started = True
            self.state.setText("人工画框窗口已打开")
        elif kind == "manual_status":
            self._validate_image_numbers(data, ("index", "total", "objects"))
            if not isinstance(data["image_name"], str) or not 1 <= data["index"] <= data["total"]:
                raise ValueError("人工画框图片状态无效")
            self.telemetry.setText(f'{data["image_name"]} · {data["index"]}/{data["total"]} 张 · {data["objects"]} 个框（未保存）')
        elif kind == "model":
            metadata = {key: data[key] for key in ("signature", "task", "names")}
            names = metadata["names"]
            signature = metadata["signature"]
            if (metadata["task"] not in ("detect", "segment") or not isinstance(names, dict) or not names
                    or any(not isinstance(k, str) or not k.isdecimal() or not isinstance(v, str) for k, v in names.items())
                    or not isinstance(signature, dict) or not isinstance(signature.get("path"), str)):
                raise ValueError("模型类别/任务信息无效")
            self.metadata = metadata
            self.sp_size.setReadOnly("manifest" in signature)
            if "manifest" in signature:
                self.sp_size.setValue(signature["imgsz"])
                if "hardware" in data or self.device_stack.currentWidget() is not self.cb_engine:
                    self._show_engines(data.get("hardware", {}))
            engine = "Rust ONNX" if "manifest" in signature else Path(self.loaded_python).parent.name
            self.class_list.clear()
            self.image_classes.clear()
            names = self.metadata["names"]
            for key in sorted(names, key=int):
                item = QListWidgetItem(f"#{key}  {names[key]}")
                item.setData(Qt.UserRole, int(key))
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                same_model = os.path.normcase(self._saved_event_model) == os.path.normcase(self.metadata["signature"]["path"])
                selected = self._run_options.get("event_classes", []) if self.mode in ("run", "annotate") else (
                    self._loaded_event_classes if same_model else [])
                item.setCheckState(Qt.Checked if int(key) in selected else Qt.Unchecked)
                self.class_list.addItem(item)
                image_item = QListWidgetItem(f"#{key}  {names[key]}")
                image_item.setData(Qt.UserRole, int(key))
                image_item.setFlags(image_item.flags() | Qt.ItemIsUserCheckable)
                same_image_model = os.path.normcase(self._saved_image_model) == os.path.normcase(signature["path"])
                image_selection = self._run_options.get("annotation_classes") if self.mode in ("run", "annotate") else (
                    self._loaded_image_classes if same_image_model else None)
                image_item.setCheckState(Qt.Checked if image_selection is None or int(key) in image_selection else Qt.Unchecked)
                self.image_classes.addItem(image_item)
            self.model_info.setText(f'{"检测" if data["task"] == "detect" else "SEG（按目标框计数）"} · {len(names)} 类\n{engine}')
            self.counts.setRowCount(len(names))
            self.count_keys = sorted(names, key=int)
            for row, key in enumerate(self.count_keys):
                self.counts.setItem(row, 0, QTableWidgetItem(f"#{key} {names[key]}"))
                self.counts.setItem(row, 1, QTableWidgetItem("—"))
        elif kind == "warming":
            if not self._stopping:
                self.state.setText(f"加载引擎 · {data['seconds']} 秒")
                self.preview.message = "正在加载推理引擎…"
                if self._onnx_choice.startswith("tensorrt:") or (
                        self._onnx_choice == "auto" and self.cb_engine.findData("tensorrt:0") >= 0):
                    self.preview.message = "首次构建 TensorRT 可能需要几分钟，可随时停止。"
                self.preview.update()
        elif kind == "started":
            if data.get("engine"):
                engine = data["engine"].replace("tensorrt:", "TensorRT · ").replace("cuda:", "CUDA · ").replace("cpu", "CPU")
                cache = {"built": "已构建缓存", "hit": "复用缓存", "none": "未生成缓存"}.get(data.get("cache"))
                self.engine_info.setText(engine + ("  /  " + cache if cache else ""))

            self.session_dir = data["session_dir"]
            self._run_started = True
            self.state.setText("检测中")
        elif kind == "annotation_started":
            if not isinstance(data["session_dir"], str) or not data["session_dir"]:
                raise ValueError("标注输出目录无效")
            self._validate_image_numbers(data, ("total",))
            self.image_session_dir = data["session_dir"]
            self._run_started = True
            self.state.setText("图片标注中")
            self.notice.setText(f'共 {data["total"]} 张 · 输出：{self.image_session_dir}')
        elif kind == "image_result":
            self._validate_image_numbers(data, ("total", "processed", "saved", "empty", "failed"))
            if data["saved"] + data["failed"] != data["processed"] or data["empty"] > data["saved"] or data["processed"] > data["total"]:
                raise ValueError("标注进度无效")
            record = data["record"]
            if (not isinstance(record, dict) or record.get("status") not in ("saved", "empty", "failed")
                    or not isinstance(record.get("image_name"), str)):
                raise ValueError("图片结果无效")
            self._validate_image_numbers(record, ("objects", "index"))
            self._image_saved = data["saved"]
            self.image_results.insertRow(0)
            status = {"saved": "已标注，待复核", "empty": "未检出，待复核", "failed": "失败"}[record["status"]]
            for col, value in enumerate((record["image_name"], status, str(record["objects"]))):
                item = QTableWidgetItem(value)
                item.setData(Qt.UserRole, record)
                item.setToolTip(record.get("error", record.get("preview", "")))
                self.image_results.setItem(0, col, item)
            if self.image_results.rowCount() > 200:
                self.image_results.setRowCount(200)
            self.notice.setText(f'{data["processed"]}/{data["total"]} 张 · 已保存 {data["saved"]} · 未检出待复核 {data["empty"]} · 失败 {data["failed"]}')
        elif kind == "frame":
            self._validate_counts(data["counts"])
            if not isinstance(data["jpeg"], str) or len(data["jpeg"]) > 6 * 1024 * 1024:
                raise ValueError("预览图像无效/过大")
            index = data["frame_index"]
            if isinstance(index, bool) or not isinstance(index, int) or index < 1:
                raise ValueError("帧编号无效")
            if self.mode == "annotate":
                self._validate_image_numbers(data, ("image_total",))
                if not isinstance(data["image_name"], str):
                    raise ValueError("图片名称无效")
            for key in ("source_seconds", "fps"):
                value = data[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                    raise ValueError("预览时间/帧率无效")
            self.latest_frame = data  # 只保留最新帧，不积压视频画面。
        elif kind == "event":
            record = data["record"]
            self.events.insertRow(0)
            values = [record["timestamp"].split("T")[-1].split(".")[0],
                      "、".join(record["triggered_names"]),
                      str(sum(record["counts"].get(str(k), 0) for k in record["triggered_classes"]))]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.UserRole, record)
                item.setToolTip(record["screenshot"])
                self.events.setItem(0, col, item)
            if self.events.rowCount() > 200:
                self.events.setRowCount(200)
            self.notice.setText("已保存出现事件：" + "、".join(record["triggered_names"]))
        elif kind == "error":
            self._show_error(data["message"])
        elif kind == "ended":
            if self.mode == "annotate":
                self._validate_image_numbers(data, ("total", "processed", "saved", "empty", "failed"))
                self._image_saved = data["saved"]
            self._received_end = True
            if not self.had_error:
                self.state.setText(data["reason"])
        else:
            raise ValueError("未知推理消息类型")

    @staticmethod
    def _validate_image_numbers(data, keys):
        for key in keys:
            value = data[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("图片标注数量/进度必须是非负整数")

    def _validate_counts(self, counts):
        if (not self.metadata or not isinstance(counts, dict) or set(counts) != set(self.metadata["names"])
                or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in counts.values())):
            raise ValueError("当前帧类别数量无效")

    def _render_frame(self):
        data = self.latest_frame
        if not data:
            return
        self.latest_frame = None
        try:
            decoded = base64.b64decode(data["jpeg"], validate=True)
            image = QImage.fromData(decoded, "JPG")
            if image.isNull():
                raise ValueError("图像内容不是 JPEG")
        except (ValueError, TypeError) as exc:
            self._show_error("无法解码推理预览：" + str(exc))
            self.stop()
            return
        self.preview.image = image
        self.preview.update()
        self.total.setText(str(sum(data["counts"].values())) + " 个")
        for row, key in enumerate(self.count_keys):
            self.counts.item(row, 1).setText(str(data["counts"].get(key, 0)))
        if self.mode == "annotate":
            self.telemetry.setText(f'{data["image_name"]} · 第 {data["frame_index"]}/{data["image_total"]} 张 · 预览标注结果')
        else:
            self.telemetry.setText(f'第 {data["frame_index"]} 帧 · 源时间 {data["source_seconds"]:.1f}s · 处理 {data["fps"]:.1f} FPS')

    def _process_error(self, proc, code):
        if self.proc is not proc:
            return
        if code == QProcess.FailedToStart:
            self._show_error("无法启动所选 Python：" + proc.errorString())
            self._finished(-1, QProcess.CrashExit, proc)

    def _finished(self, code, _status, expected_proc=None):
        proc = self.proc
        if proc is None or (expected_proc is not None and proc is not expected_proc):
            return
        self._read_output()
        self._read_error()
        self._render_frame()
        if code != 0 and not self.had_error and not self._stopping:
            self._show_error("推理进程异常退出：" + (self.stderr or f"退出码 {code}"))
        elif not self.had_error and not self._stopping and (
                (self.mode == "inspect" and not self.metadata) or (self.mode in ("run", "annotate", "manual") and not self._received_end)):
            self._show_error("推理进程未返回完整的模型/结束状态，请检查所选 Python 和依赖")
        elif not self.had_error:
            if self._stopping:
                self.state.setText("已停止")
            elif self.mode == "inspect":
                self.state.setText("模型就绪")
        self.proc = None
        proc.deleteLater()
        self.host.tasks.finish("live")
        self._set_busy(False)
        self._source_changed()
        if self.mode == "run":
            self.count_group.setTitle("最后一帧数量（非实时）")
            self.telemetry.setText(self.telemetry.text() + " · 已结束，非实时画面")
        elif self.mode == "annotate":
            self.count_group.setTitle("最后预览图片目标数量")
            if self._stopping and not self._received_end:
                self.notice.setText(self.notice.text() + " · 进程已强制结束，请检查报告；未处理图片未标注")
        elif self.mode == "manual":
            self.notice.setText("人工画框已结束，本次编辑未保存；原图和已有标签未改动。")
        if self.loaded_python != self._python_unchecked():
            self._invalidate_model()

    def _python_unchecked(self):
        try:
            return self._python()
        except ValueError:
            return ""

    def _check_timeout(self):
        if self.proc and not self._stopping:
            limit = 60 if self.mode in ("run", "annotate", "manual") and self._run_started else 90
            if time.monotonic() - self._last_activity > limit:
                self._show_error("OpenCV 画框进程长时间未响应，已请求停止；本次框不会保存。" if self.mode == "manual" else "模型加载/采集/推理长时间未响应，已请求停止。请检查环境、设备或改用较小模型。")
                self.stop()

    def stop(self):
        proc = self.proc
        if not proc or self._stopping:
            return
        self._stopping = True
        if not self.had_error:
            self.state.setText("正在停止…")
        self.stop_button.setEnabled(False)
        if self.mode in ("run", "annotate", "manual"):
            proc.write(b"stop\n")
        else:
            proc.terminate()
        # 摄像头驱动/模型算子卡住时有界退出；仅结束本页持有的进程。
        QTimer.singleShot(5000, lambda: proc.kill() if self.proc is proc and proc.state() != QProcess.NotRunning else None)

    def open_output(self):
        path = (self.image_session_dir or self.ed_annotation_output.text().strip()) if self._image_mode() else (
            self.session_dir or self.ed_output.text().strip())
        if path and Path(path).is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(path).resolve())))
        else:
            self._show_error("标注目录尚未创建，请先选择输出目录并开始标注" if self._image_mode() else "事件目录尚未创建，请先选择目录并开始检测", auxiliary=True)

    def _open_image_result(self, row, _col):
        item = self.image_results.item(row, 0)
        if item is None:
            return
        record = item.data(Qt.UserRole)
        path = record.get("preview", "")
        if path and Path(path).is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))
        else:
            self._show_error(record.get("error", "预览不存在，请检查标注输出目录"), auxiliary=True)

    def _open_event(self, row, _col):
        item = self.events.item(row, 0)
        if item is None:
            return
        record = item.data(Qt.UserRole)
        if Path(record["screenshot"]).is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(record["screenshot"]))
        else:
            self._show_error("截图文件不存在，可能已被移动；请检查事件目录", auxiliary=True)
