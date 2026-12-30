"""Project picker and per-model training history for the Qt workspace."""
import json
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QHBoxLayout, QHeaderView, QLabel,
    QMessageBox, QPlainTextEdit, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout)

from PySide6.QtGui import QColor
from project_store import project_key

STATUS = {"queued": "排队中", "running": "训练中", "success": "已完成", "failed": "失败",
          "stopped": "已停止", "cancelled": "已取消", "unconfirmed": "其他会话 · 待核实"}


class HistoryDialog(QDialog):
    def __init__(self, host):
        super().__init__(host)
        self.host = host
        self.setWindowTitle("项目与训练历史")
        self.resize(990, 570)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(10)
        title = QHBoxLayout()
        heading = QLabel("训练历史")
        heading.setProperty("kind", "pagetitle")
        title.addWidget(heading)
        title.addStretch()
        self.counter = QLabel()
        self.counter.setProperty("kind", "muted")
        title.addWidget(self.counter)
        layout.addLayout(title)
        bar = QHBoxLayout()
        bar.addWidget(QLabel("项目"))
        self.projects = QComboBox()
        self.projects.setMinimumContentsLength(12)
        self.projects.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        bar.addWidget(self.projects, 1)
        self.switch = QPushButton("切换到此项目")
        self.switch.clicked.connect(self.use_project)
        bar.addWidget(self.switch)
        refresh = QPushButton("刷新")
        refresh.clicked.connect(self.reload)
        bar.addWidget(refresh)
        layout.addLayout(bar)
        self.note = QLabel()
        self.note.setProperty("kind", "muted")
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(
            ["提交时间", "阶段", "任务", "模型", "状态", "耗时", "mAP50", "mAP50-95"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(36)
        self.table.horizontalHeader().setMinimumSectionSize(72)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        layout.addWidget(self.table, 3)
        layout.addWidget(QLabel("训练详情"))
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        layout.addWidget(self.details, 2)
        actions = QHBoxLayout()
        self.open_dir = QPushButton("打开结果目录")
        self.analysis = QPushButton("分析训练结果")
        self.predict = QPushButton("用于⑤预测")
        self.predict.setProperty("kind", "primary")
        self.open_dir.clicked.connect(self.open_result)
        self.analysis.clicked.connect(self.analyze)
        self.predict.clicked.connect(self.use_model)
        for button in (self.open_dir, self.analysis, self.predict):
            actions.addWidget(button)
        actions.addStretch()
        close = QPushButton("关闭")
        close.clicked.connect(self.accept)
        actions.addWidget(close)
        layout.addLayout(actions)
        self.rows = []
        self.projects.currentIndexChanged.connect(self.load_rows)
        self.table.itemSelectionChanged.connect(self.selection_changed)
        self.reload()

    def reload(self):
        current = self.projects.currentText() or self.host.p_root()
        roots = self.host._store_action(self.host.store.projects)
        self.projects.blockSignals(True)
        self.projects.clear()
        seen = set()
        for path in [current, *(roots or []), *self.host.cfg.get("recent_projects", [])]:
            if path and project_key(path) not in seen:
                self.projects.addItem(path)
                seen.add(project_key(path))
        self.projects.blockSignals(False)
        if roots is None:
            self.display(None)
        else:
            self.load_rows()

    def load_rows(self):
        path = self.projects.currentText()
        self.display(self.host._store_action(self.host.store.history, path) if path else [])

    def display(self, records):
        self.table.clearSelection()
        self.rows = records or []
        self.counter.setText(f"显示 {len(self.rows)} 条 · 最多 200 条")
        self.table.setRowCount(len(self.rows))
        self.switch.setEnabled(bool(self.projects.currentText()) and not self.host.tasks.busy)
        if records is None:
            self.note.setText("项目库暂不可用，请查看日志。原始训练文件仍可单独打开。")
        elif not records:
            self.note.setText("暂无训练记录。这里收录从 v4.4 开始在本工具中提交的 YOLO 训练。旧记录可在训练页分析 results.csv。")
        else:
            self.note.setText("按提交时间倒序排列。末轮指标取自 results.csv，检测使用框指标，分割使用掩膜指标。")
        for i, run in enumerate(self.rows):
            metrics = ["—" if run[k] is None else f"{run[k]:.4f}" for k in ("map50", "map95")]
            values = [run["queued"][:19].replace("T", " "),
                      {"tab4": "④ 初训", "tab7": "⑦ 二训", "remote": "远程训练"}.get(run["stage"], run["stage"]),
                      "分割" if run["task"] == "segment" else "检测", Path(run["model"]).name,
                      STATUS.get(run["status"], run["status"]),
                      f"{run['elapsed']:.1f} s" if run["started"] and run["ended"] else "—", *metrics]
            for j, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignCenter)
                if j == 4:
                    tone = {"success": "success", "failed": "error", "running": "focus",
                            "unconfirmed": "warning"}.get(run["status"], "muted")
                    item.setForeground(QColor(self.host.pal[tone]))
                item.setToolTip(run["model"] if j == 3 else value)
                self.table.setItem(i, j, item)
        if self.rows:
            self.table.selectRow(0)
        self.selection_changed()

    def selection_changed(self):
        selection = self.table.selectionModel().selectedRows()
        run = self.rows[selection[0].row()] if selection else None
        self.folder = Path(run["save_dir"]) if run and run["save_dir"] else None
        exists = bool(self.folder and self.folder.is_dir())
        self.open_dir.setEnabled(exists)
        self.analysis.setEnabled(exists and (self.folder / "results.csv").is_file())
        self.predict.setEnabled(exists and run["status"] == "success" and not self.host.tasks.busy
                                and (self.folder / "weights/best.pt").is_file())
        if not run:
            self.details.clear()
            return
        try:
            params = json.loads(run["parameters"])
            args = "  ·  ".join(f"{key}={value}" for key, value in params.items()
                                if key not in ("project_root", "dataset_root", "task", "model"))
            model = params["model"]
        except (ValueError, KeyError, TypeError, AttributeError):
            args, model = "参数记录无法读取", run["model"]
        lines = [f"数据集  {run['dataset']}", f"初始权重  {model}", f"参数  {args}"]
        if self.folder:
            lines.append(f"输出  {self.folder}" + ("" if exists else "（目录已移动或不存在）"))
        if run["started"]:
            lines.append(f"开始  {run['started'][:19].replace('T', ' ')}"
                         + (f"    结束  {run['ended'][:19].replace('T', ' ')}" if run["ended"] else ""))
        if run["error"] or run["status"] == "failed":
            lines.append(f"退出码 {run['exit_code']}  ·  {run['error'] or '未返回错误详情'}")
        if run["status"] == "unconfirmed":
            lines.append("此记录来自另一会话，可能仍在训练或异常中断，请核对输出目录。")
        self.details.setPlainText("\n".join(lines))

    def open_result(self):
        if not self.folder.is_dir() or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.folder))):
            QMessageBox.warning(self, "结果不可用", "请确认结果目录仍然存在。")

    def analyze(self):
        self.host._analyze_csv(self.folder / "results.csv")

    def use_project(self):
        path = self.projects.currentText()
        if self.host.tasks.busy:
            return False
        if not Path(path).is_dir():
            QMessageBox.warning(self, "项目不可用", "项目目录已移动或不存在。")
            return False
        self.host.cb_root.setCurrentText(path)
        self.host._switch_workspace(0)
        self.accept()
        return True

    def use_model(self):
        model = self.folder / "weights/best.pt"
        if model.is_file() and self.use_project():
            self.host.cb_weights.setCurrentText(str(model))
            self.host._goto_tab(4)
