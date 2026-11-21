"""环境自动识别与体检窗口；后台检查，用户点击后才应用路径。"""
from __future__ import annotations

import os
import threading

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QApplication, QComboBox, QDialog, QFileDialog,
                               QGridLayout, QGroupBox, QHBoxLayout, QHeaderView,
                               QLabel, QPlainTextEdit, QProgressBar, QPushButton,
                               QTreeWidget, QTreeWidgetItem, QVBoxLayout)

import annotation_dialogs
import environment_check as checks


class EnvironmentDialog(QDialog):
    def __init__(self, app, auto_scan=True):
        super().__init__(app)
        self.app = app
        self._busy = False
        self._cancel = threading.Event()
        self._roots = []
        self.scan_result = None
        self.report = None
        self.setWindowTitle("环境自动识别与体检 · 不自动安装")
        self.resize(940, 760)
        layout = QVBoxLayout(self)
        title = QLabel("先发现环境，再检查能否运行")
        title.setProperty("kind", "title")
        layout.addWidget(title)
        tip = QLabel("扫描固定盘的常见 Python / Conda / venv 目录，不遍历整盘。"
                     "包版本仅供筛选；实际加载、GPU 运算与启动参数由体检确认。")
        tip.setWordWrap(True)
        tip.setProperty("kind", "muted")
        layout.addWidget(tip)
        actions = QHBoxLayout()
        self.scan_btn = QPushButton("扫描本机环境")
        self.scan_btn.clicked.connect(self.scan)
        actions.addWidget(self.scan_btn)
        self.add_btn = QPushButton("补充扫描目录…")
        self.add_btn.clicked.connect(self.add_root)
        actions.addWidget(self.add_btn)
        actions.addStretch(1)
        self.help_btn = QPushButton("安装指引")
        self.help_btn.clicked.connect(lambda: annotation_dialogs.show_environment_help(
            self, "training", python_exe=self.selected()["python"]))
        actions.addWidget(self.help_btn)
        layout.addLayout(actions)
        group = QGroupBox("候选路径 · 已配置路径保留，点击应用才修改")
        grid = QGridLayout(group)
        grid.setColumnStretch(0, 0)
        grid.setColumnStretch(1, 1)
        self.combos = {}
        self.configured = {"python": app.ed_python.text().strip(),
                           "labelme": app.ed_labelme.text().strip(),
                           "labelimg": app.ed_labelimg.text().strip()}
        for row, (key, label) in enumerate((("python", "训练 Python"), ("labelme", "Labelme"), ("labelimg", "labelImg"))):
            grid.addWidget(QLabel(label), row, 0)
            combo = QComboBox()
            combo.setMinimumContentsLength(35)
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.addItem("未选择（应用时不修改这一项）", "")
            if self.configured[key]:
                combo.addItem("已配置 · " + self.configured[key], self.configured[key])
                combo.setCurrentIndex(1)
                combo.setItemData(1, self.configured[key], Qt.ToolTipRole)
            combo.currentIndexChanged.connect(self._selection_changed)
            self.combos[key] = combo
            grid.addWidget(combo, row, 1)
        layout.addWidget(group)
        self.inventory = QPlainTextEdit()
        self.inventory.setReadOnly(True)
        self.inventory.setMaximumHeight(90)
        self.inventory.setPlainText("选择训练 Python 后显示包版本。未安装训练依赖的环境仍可用于外部标注。")
        layout.addWidget(self.inventory)
        self.summary = QLabel("尚未体检；体检不修改路径、安装依赖或下载模型。")
        self.summary.setWordWrap(True)
        self.summary.setProperty("kind", "info")
        layout.addWidget(self.summary)
        self.table = QTreeWidget()
        self.table.setColumnCount(3)
        self.table.setHeaderLabels(["检查项", "结果", "详情 / 下一步"])
        self.table.setRootIsDecorated(False)
        self.table.setWordWrap(True)
        self.table.header().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.header().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.header().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.setMinimumHeight(170)
        layout.addWidget(self.table, 1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        layout.addWidget(self.progress)
        self.status = QLabel("点击扫描，或补充自定义环境目录。")
        self.status.setWordWrap(True)
        self.status.setProperty("kind", "muted")
        layout.addWidget(self.status)
        buttons = QHBoxLayout()
        self.check_btn = QPushButton("体检所选环境与④/⑦权重")
        self.check_btn.setProperty("kind", "primary")
        self.check_btn.clicked.connect(self.check)
        buttons.addWidget(self.check_btn)
        self.apply_btn = QPushButton("应用所选路径")
        self.apply_btn.clicked.connect(self.apply_paths)
        buttons.addWidget(self.apply_btn)
        self.copy_btn = QPushButton("复制报告")
        self.copy_btn.setEnabled(False)
        self.copy_btn.clicked.connect(self.copy_report)
        buttons.addWidget(self.copy_btn)
        self.cancel_btn = QPushButton("取消检查")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel)
        buttons.addWidget(self.cancel_btn)
        close = QPushButton("关闭")
        close.clicked.connect(self.reject)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        if auto_scan:
            QTimer.singleShot(0, self.scan)

    def selected(self):
        return {key: combo.currentData() or "" for key, combo in self.combos.items()}

    def _selection_changed(self):
        if not hasattr(self, "inventory"):
            return
        selection = self.selected()
        path = selection["python"]
        row = next((r for r in (self.scan_result or {}).get("python", [])
                    if checks.path_key(r["path"]) == checks.path_key(path)), None) if path else None
        probe = (row or {}).get("probe", {})
        if probe.get("ok"):
            packages = probe["packages"]
            lines = [f'仅所选训练 Python {probe["version"]} · {"虚拟环境" if probe["prefix"] != probe["base_prefix"] else "基础 / Conda 环境"}',
                     "  |  ".join(f'{name}: {packages.get(name) or "未安装"}' for name in ("torch", "ultralytics", "Pillow")),
                     "  |  ".join(f'{name}: {packages.get(name) or "未安装"}' for name in ("labelme", "labelImg", "PySide6")) + "（允许另用标注环境）"]
        else:
            lines = [probe.get("error", "尚未取得该 Python 的包版本，请扫描或体检。")]
        self.inventory.setPlainText("\n".join(lines))
        self.report = None
        self.table.clear()
        self.copy_btn.setEnabled(False)
        self.summary.setText("选择已改变，请重新体检；之前结果不代表当前所选路径。")

    def add_root(self):
        root = QFileDialog.getExistingDirectory(self, "选择环境目录或其上级目录")
        if root:
            if root not in self._roots:
                self._roots.append(root)
            self.scan()

    def _start(self, text, work, finish):
        if self._busy or self.app.runner.is_running or self.app._light_busy:
            return
        self._busy = True
        self._cancel.clear()
        self.app._light_busy = True
        self.app.set_busy(True)
        self.app.status_label.setText(text)
        self.status.setText(text)
        self.progress.setRange(0, 0)
        self.cancel_btn.setEnabled(True)
        for button in (self.scan_btn, self.add_btn, self.check_btn, self.apply_btn, self.help_btn):
            button.setEnabled(False)
        for combo in self.combos.values():
            combo.setEnabled(False)

        def worker():
            try:
                result = work()
                self.app._call_ui(self._finish, finish, result, None)
            except checks.Cancelled:
                self.app._call_ui(self._finish, finish, None, "已取消检查。")
            except Exception as exc:
                self.app._call_ui(self._finish, finish, None, "检查失败：" + str(exc))
        threading.Thread(target=worker, daemon=True).start()

    def _finish(self, callback, result, error):
        self._busy = False
        self.app._light_busy = False
        self.app.set_busy(False)
        self.app.status_label.setText("空闲")
        self.progress.setRange(0, 100)
        self.progress.setValue(0 if error else 100)
        self.cancel_btn.setEnabled(False)
        for button in (self.scan_btn, self.add_btn, self.check_btn, self.apply_btn, self.help_btn):
            button.setEnabled(True)
        for combo in self.combos.values():
            combo.setEnabled(True)
        if error:
            self.status.setText(error)
        else:
            callback(result)

    def scan(self):
        configured = self.selected()
        roots = list(self._roots)
        def progress(done, total):
            self.app._call_ui(self.status.setText, f"读取 Python 包版本：{done}/{total}（可取消）")
        self._start("正在发现本机环境…",
                    lambda: checks.scan_environments(configured, roots, self._cancel, progress), self._scanned)

    def _scanned(self, result):
        previous = self.selected()
        self.scan_result = result
        for key, combo in self.combos.items():
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("未选择（应用时不修改这一项）", "")
            rows = list(result[key])
            if previous[key] and not any(checks.path_key(r["path"]) == checks.path_key(previous[key]) for r in rows):
                rows.insert(0, {"path": previous[key], "source": "已配置，未发现 / 无效"})
            for row in rows:
                probe = row.get("probe", {})
                version = f' · Python {probe["version"]}' if probe.get("ok") else ""
                text = f'{row["source"]}{version} · {row["path"]}'
                combo.addItem(text, row["path"])
                combo.setItemData(combo.count() - 1, text, Qt.ToolTipRole)
            match = next((i for i in range(1, combo.count())
                          if previous[key] and checks.path_key(combo.itemData(i)) == checks.path_key(previous[key])), 0)
            combo.setCurrentIndex(match)
            combo.blockSignals(False)
        self._selection_changed()
        self.status.setText(f'发现 Python {len(result["python"])} / Labelme {len(result["labelme"])} / labelImg {len(result["labelimg"])}。'
                            "选择候选后点击体检或应用。" + "\n".join(result["notes"]))

    def check(self):
        selected = self.selected()
        models = self.app.environment_model_requests()
        self.report = None
        self.table.clear()
        self.copy_btn.setEnabled(False)
        self._start("正在体检依赖、GPU 与权重…", lambda: checks.health_check(
            selected["python"], {key: selected[key] for key in ("labelme", "labelimg")}, models,
            self.app.environment_app_dir(), self._cancel,
            lambda text: self.app._call_ui(self.status.setText, text)), self._checked)

    def _checked(self, report):
        self.report = report
        for row in report["rows"]:
            item = QTreeWidgetItem([row["component"], row["status"], row["detail"]])
            item.setToolTip(2, row["detail"])
            self.table.addTopLevelItem(item)
        counts = {status: sum(r["status"] == status for r in report["rows"])
                  for status in ("通过", "失败", "缺失", "需确认", "提示")}
        self.summary.setText(" · ".join(f"{status} {count}" for status, count in counts.items()) +
                             "（可选标注工具也列出；无 GPU 可用 CPU）")
        self.status.setText(f'体检完成 {report["checked_at"]}；尚未修改环境路径。权重实际任务在训练时验证。')
        self.copy_btn.setEnabled(True)

    def apply_paths(self):
        selected = self.selected()
        paths = {key: path for key, path in selected.items() if path}
        if not paths:
            self.status.setText("请先选择至少一个环境路径。")
            return
        missing = [path for path in paths.values() if not os.path.isfile(path)]
        if missing:
            self.status.setText("未应用：文件不存在\n" + "\n".join(missing))
            return
        selected_python = paths.get("python")
        candidate = next((row for row in (self.scan_result or {}).get("python", [])
                          if selected_python and checks.path_key(row["path"]) == checks.path_key(selected_python)), None)
        if candidate and not candidate.get("probe", {}).get("ok"):
            self.status.setText("未应用：所选 Python 无法返回版本信息，请选择有效环境。")
            return
        for key, path in paths.items():
            edit = {"python": self.app.ed_python, "labelme": self.app.ed_labelme,
                    "labelimg": self.app.ed_labelimg}[key]
            edit.setText(path)
        self.app._py_checked = None
        self.app.save_config_from_widgets()
        self.configured.update(paths)
        self.app.log("已应用所选环境路径：" + "；".join(f"{key}={path}" for key, path in paths.items()))
        self.status.setText("已应用并保存所选路径；未选择项保持原值，不自动安装或下载。")

    def copy_report(self):
        if self.report:
            text = [f'YOLO 环境体检 {self.report["checked_at"]}',
                    "\n".join(f'{key}: {value}' for key, value in self.selected().items())]
            text.extend(f'[{r["status"]}] {r["component"]}\n{r["detail"]}' for r in self.report["rows"])
            QApplication.clipboard().setText("\n\n".join(text))
            self.status.setText("报告已复制；含本机路径和硬件信息，分享前请检查。")

    def cancel(self):
        self._cancel.set()
        self.status.setText("正在取消；等待检查进程退出…")

    def reject(self):
        if self._busy:
            self.cancel()
        else:
            super().reject()

    def closeEvent(self, event):
        if self._busy:
            self.cancel()
            event.ignore()
        else:
            super().closeEvent(event)
