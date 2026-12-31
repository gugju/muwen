"""Desktop controls for local export and a project-scoped remote training session."""
import json
from pathlib import Path
import queue
import secrets

from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog, QGroupBox, QHBoxLayout,
                               QLineEdit, QScrollArea, QSpinBox, QVBoxLayout, QWidget)

import native_runtime
from remote_server import Service
from studio import button, label, panel


class Session:
    """Only Qt calls tick(). HTTP threads see a replace-only snapshot and a command mailbox."""
    def __init__(self, host, row, port):
        self.host = host
        self.root = host.p_root()
        self.python = host.ed_python.text().strip()
        self.parameters = params = json.loads(row["parameters"])
        self.model = params["model"]
        self.task = params["task"]
        if (Path(params["project_root"]).resolve() != Path(self.root).resolve()
                or not Path(self.model).is_file() or not Path(params["dataset_root"]).is_dir()
                or not Path(self.python).is_file() or self.task not in ("detect", "segment")):
            raise ValueError("请检查原始权重、项目路径、数据集和训练解释器。")
        self.batch = None
        self.result = "ready"
        self.nonce = secrets.token_hex(12)
        self.history = []
        self.points = []
        self.reload()
        self.service = Service(port)
        self.tick()

    def reload(self):
        records = self.host._store_action(self.host.store.history, self.root, 10)
        self.history = [dict(model=Path(r["model"]).name, status=r["status"], task=r["task"],
                             time=r["queued"][:19], map50=r["map50"], map95=r["map95"])
                        for r in records or []]

    def training_done(self, batch, status):
        if self.batch is batch:
            self.result = status
            self.points = self.host.monitor.live[-500:]
            self.batch = None
            self.nonce = secrets.token_hex(12)
        self.reload()

    def tick(self):
        host = self.host
        service = self.service
        try:
            cmd = service.commands.get_nowait()
        except queue.Empty:
            cmd = None
        if cmd and cmd["nonce"] == self.nonce and self.root == host.p_root():
            self.nonce = secrets.token_hex(12)
            if "epochs" in cmd and not host.tasks.busy and not host._closing:
                params = dict(self.parameters, epochs=cmd["epochs"])
                host.submit_training("remote", self.root, self.task, [(Path(self.model).name, self.model)],
                                     params, self.python)
                self.batch = host._train_batch
                self.result = "running"
                self.reload()
            elif "epochs" not in cmd and self.batch and host._train_batch is self.batch:
                host.tasks.stop()
                self.result = "stopping"
        if self.batch:
            self.points = host.monitor.live[-500:]
        service.state = dict(project=Path(self.root).name, model=Path(self.model).name, task=self.task,
                             dataset=Path(self.parameters["dataset_root"]).name,
                             imgsz=self.parameters["imgsz"], batch=self.parameters["batch"],
                             epochs=self.parameters["epochs"], history=self.history, points=self.points,
                             status=self.result, canStart=not host.tasks.busy and not host._closing,
                             canStop=self.result == "running" and self.batch is host._train_batch,
                             nonce=self.nonce)


class Deployment(QScrollArea):
    def __init__(self, host):
        super().__init__()
        self.host = host
        self.session = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.setWidgetResizable(True)
        self.setFrameShape(QScrollArea.NoFrame)
        body = QWidget()
        self.setWidget(body)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(16)
        heading = QHBoxLayout()
        heading.addWidget(label("部署与远程", "pagetitle"))
        heading.addStretch()
        self.indicator = label("服务已关闭", "badge")
        heading.addWidget(self.indicator)
        layout.addLayout(heading)
        cards = QHBoxLayout()
        self.summary = []
        for title in ("输出格式", "模型输入", "验证设备"):
            tile, column = panel()
            column.addWidget(label(title))
            value = label("", "section")
            column.addWidget(value)
            self.summary.append(value)
            cards.addWidget(tile, 1)
        layout.addLayout(cards)
        export = QGroupBox("模型部署")
        form = QVBoxLayout(export)
        form.setSpacing(12)
        row = QHBoxLayout()
        self.weights = QLineEdit()
        self.weights.setPlaceholderText("选择可信的本地 .pt 权重")
        row.addWidget(self.weights, 1)
        row.addWidget(button("浏览", self.browse))
        row.addWidget(button("使用下方实验的 best.pt", self.use_best))
        form.addLayout(row)
        row = QHBoxLayout()
        self.fmt = QComboBox()
        self.fmt.addItems(["ONNX", "TorchScript"])
        self.size = QSpinBox()
        self.size.setRange(32, 2048)
        self.size.setSingleStep(32)
        self.size.setValue(640)
        self.size.valueChanged.connect(self.update_summary)
        self.fmt.currentTextChanged.connect(self.update_summary)
        self.update_summary()
        row.addWidget(label("格式"))
        row.addWidget(self.fmt)
        row.addWidget(label("输入边长"))
        row.addWidget(self.size)
        row.addStretch()
        self.open_bundle = button("打开部署包", self.open_output)
        self.open_bundle.setEnabled(False)
        self.use_onnx = button("用于实时检测", self.use_exported_model)
        self.use_onnx.setVisible(False)
        row.addWidget(self.use_onnx)
        row.addWidget(self.open_bundle)
        self.cancel = button("停止导出", self.cancel_export)
        self.build = button("导出并验证", self.start_export, True)
        row.addWidget(self.cancel)
        row.addWidget(self.build)
        form.addLayout(row)
        self.gpu_runtime = QCheckBox("附带 CUDA / TensorRT 接口（需 onnxruntime-gpu，目标机另装对应运行库）")
        self.gpu_runtime.setVisible(native_runtime.available())
        form.addWidget(self.gpu_runtime)
        self.output = label("")
        self.fmt.currentTextChanged.connect(self.format_changed)
        self.format_changed()
        self.output.setWordWrap(True)
        form.addWidget(self.output)
        layout.addWidget(export)
        remote = QGroupBox("远程训练 · Web 管理")
        form = QVBoxLayout(remote)
        form.setSpacing(12)
        row = QHBoxLayout()
        self.profile = QComboBox()
        self.profile.setMinimumContentsLength(14)
        self.profile.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.profile.currentIndexChanged.connect(self.describe)
        row.addWidget(label("成功实验"))
        row.addWidget(self.profile, 1)
        self.retry = button("刷新实验", self.reload)
        row.addWidget(self.retry)
        form.addLayout(row)
        self.detail = label("")
        self.detail.setWordWrap(True)
        form.addWidget(self.detail)
        hint = label("浏览器可按所选实验的原始权重与数据路径重新训练，仅允许修改轮数。仅监听本机，跨机器使用 SSH 端口转发。")
        hint.setWordWrap(True)
        form.addWidget(hint)
        row = QHBoxLayout()
        row.addWidget(label("本机端口"))
        self.port = QSpinBox()
        self.port.setRange(1024, 65535)
        self.port.setValue(8765)
        row.addWidget(self.port)
        row.addStretch()
        self.copy = button("复制令牌", self.copy_token)
        self.open = button("打开管理页", self.open_web)
        self.toggle = button("开启服务", self.toggle_service, True)
        for b in (self.copy, self.open, self.toggle):
            row.addWidget(b)
        form.addLayout(row)
        self.status = label("服务仅监听 127.0.0.1，关闭服务后本次令牌失效。")
        self.status.setWordWrap(True)
        form.addWidget(self.status)
        layout.addWidget(remote)
        layout.addStretch()
        self.refresh_buttons()
        host.cb_root.currentTextChanged.connect(self.root_changed)

    def format_changed(self):
        native = self.fmt.currentText() == "ONNX" and native_runtime.available()
        self.gpu_runtime.setEnabled(native)
        if self.fmt.currentText() == "TorchScript":
            self.output.setText("TorchScript 部署包包含模型、清单和 Python 推理脚本。")
        elif native:
            self.output.setText("ONNX 部署包包含独立 Windows 推理程序、模型、清单和 Python 脚本。")
        else:
            self.output.setText("输出模型、清单和 Python 脚本。启用 Rust 组件后可附带独立 ONNX 程序。")

    def update_summary(self):
        self.summary[0].setText(self.fmt.currentText())
        size = self.size.value()
        self.summary[1].setText(f"1 × 3 × {size} × {size}")
        self.summary[2].setText("CPU   /   FP32")

    def show_page(self):
        self.host.studio.select("deploy", self)
        self.reload()

    def root_changed(self):
        self.shutdown()
        self.weights.clear()
        self.use_onnx.hide()
        self.open_bundle.setEnabled(False)
        if self.host.studio.active == "deploy":
            self.reload()

    def reload(self):
        if self.session:
            return
        old = self.profile.currentData()
        self.profile.clear()
        root = self.host.p_root()
        if root:
            rows = self.host._store_action(self.host.store.history, root)
            for row in rows or []:
                if row["status"] == "success":
                    self.profile.addItem(f"{row['queued'][:19]}    {Path(row['model']).name}    {row['task']}", row)
                    if old and row["id"] == old["id"]:
                        self.profile.setCurrentIndex(self.profile.count()-1)
        self.describe()
        self.refresh_buttons()

    def describe(self):
        row = self.profile.currentData()
        if not row:
            self.detail.setText("先完成一次本地训练，再选择远程可用的配置。")
            return
        try:
            params = json.loads(row["parameters"])
            self.detail.setText(f"初始权重  {params['model']}\n数据集  {params['dataset_root']}    ·    "
                                f"边长 {params['imgsz']}    ·    批次 {params['batch']}    ·    {params['epochs']} 轮")
        except (KeyError, ValueError, TypeError):
            self.detail.setText("历史参数缺失，请重新训练。")

    def browse(self):
        path = QFileDialog.getOpenFileName(self, "选择本地权重", "", "YOLO (*.pt)")[0]
        if path:
            self.weights.setText(path)

    def use_best(self):
        row = self.profile.currentData()
        if row:
            self.weights.setText(str(Path(row["save_dir"]) / "weights/best.pt"))
        else:
            self.output.setText("请先选择一次成功实验。")

    def refresh_buttons(self):
        exporting = self.host.tasks.owner == "runner" and self.host._stop_name == "export"
        self.build.setEnabled(not self.host.tasks.busy)
        self.cancel.setEnabled(exporting)
        self.gpu_runtime.setEnabled(not exporting and self.fmt.currentText() == "ONNX" and native_runtime.available())
        self.use_onnx.setEnabled(not self.host.tasks.busy)
        for w in (self.fmt, self.weights, self.size):
            w.setEnabled(not exporting)
        for w in (self.profile, self.retry, self.port):
            w.setEnabled(not self.session)
        for w in (self.open, self.copy):
            w.setEnabled(bool(self.session))
        self.indicator.setText("●  Web 服务运行中" if self.session else "服务已关闭")
        self.toggle.setText("关闭服务" if self.session else "开启服务")
        self.toggle.setEnabled(bool(self.session or self.profile.currentData()))

    def start_export(self):
        root = self.host.require_root()
        if not root or self.host.tasks.busy:
            return
        path = Path(self.weights.text().strip())
        if not path.is_file() or path.suffix.lower() != ".pt" or self.size.value() % 32:
            self.output.setText("请检查本地 .pt 文件，输入边长需为 32 的倍数。")
            return
        if not self.host.validate_python_exe() or not self.host.set_busy(True, "export"):
            return
        self.open_bundle.setEnabled(False)
        self.use_onnx.hide()
        self.output.setText("正在导出并使用 CPU 验证模型，请查看日志。")
        self.host.runner.start([self.host.cfg["python_exe"], str(Path(__file__).with_name("deploy_worker.py")),
                                "--weights", str(path.resolve()), "--output", str(Path(root).resolve() / "deployments"),
                                "--format", self.fmt.currentText().lower(), "--imgsz", str(self.size.value()),
                                *(["--gpu-runtime"] if self.gpu_runtime.isChecked() and self.fmt.currentText() == "ONNX" else [])],
                               desc="导出模型")

    def cancel_export(self):
        if self.host.tasks.owner == "runner" and self.host._stop_name == "export":
            self.host.tasks.stop()

    def export_done(self, code, stopped):
        self.folder = self.host._last_save_dir
        if not code and not stopped and self.folder:
            self.output.setText("验证通过    " + self.folder)
            self.open_bundle.setEnabled(True)
            self.use_onnx.setVisible(native_runtime.available() and (Path(self.folder) / "model.onnx").is_file())
        else:
            self.output.setText("导出已停止" if stopped else "导出失败，请展开日志查看原因。")

    def use_exported_model(self):
        model = Path(self.folder) / "model.onnx"
        if not model.is_file():
            self.output.setText("导出的模型已移动，请重新选择。")
            self.use_onnx.hide()
            return
        self.host.show_live_detection(str(model))
        page = self.host.live_page
        if page.cb_source.currentData() not in ("camera", "video"):
            page.cb_source.setCurrentIndex(page.cb_source.findData("video"))
        page.inspect_model()

    def open_output(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(self.folder))

    def toggle_service(self):
        if self.session:
            self.shutdown()
            return
        if not self.profile.currentData() or not self.host.validate_python_exe():
            return
        try:
            self.session = Session(self.host, self.profile.currentData(), self.port.value())
        except (OSError, KeyError, TypeError, ValueError) as exc:
            self.status.setText(f"无法开启服务，{exc}")
            return
        self.status.setText(self.session.service.url + "    ·    请复制令牌登录。关闭服务会使令牌失效，已开始的训练继续运行。")
        self.timer.start(350)
        self.refresh_buttons()

    def poll(self):
        if self.session:
            self.session.tick()

    def copy_token(self):
        if self.session:
            QApplication.clipboard().setText(self.session.service.token)
            self.status.setText(self.session.service.url + "    ·    令牌已复制，请在浏览器中粘贴登录。")

    def open_web(self):
        if self.session:
            QDesktopServices.openUrl(QUrl(self.session.service.url))

    def training_done(self, batch, status):
        if self.session:
            self.session.training_done(batch, status)
        elif self.host.studio.active == "deploy":
            self.reload()

    def shutdown(self):
        if self.session:
            self.timer.stop()
            self.session.service.close()
            self.session = None
            self.status.setText("服务已关闭")
            self.refresh_buttons()
