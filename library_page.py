"""Dataset browser for project files, external folders and snapshots."""
from pathlib import Path
import threading
import time
from PySide6.QtCore import Qt, QSize, QPoint, QTimer
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QComboBox, QLineEdit, QListWidget,
    QListWidgetItem, QAbstractItemView, QFileDialog, QInputDialog, QMessageBox, QLabel)
import dataset_library as library
import vision_backend
from studio import button, label, panel


class Gallery(QListWidget):
    """Keep Qt keyboard and range selection, arrange variable-height tiles by shortest column."""
    def __init__(self):
        super().__init__()
        self.setViewMode(QListWidget.IconMode)
        self.setMovement(QListWidget.Free)
        self.setDragDropMode(QAbstractItemView.NoDragDrop)
        self.setDragEnabled(False)
        self.setAcceptDrops(False)
        self.setResizeMode(QListWidget.Fixed)
        self.setIconSize(QSize(178, 214))
        self.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        self.reflow = QTimer(self)
        self.reflow.setSingleShot(True)
        self.reflow.timeout.connect(self.arrange)
        self.itemChanged.connect(lambda _: self.reflow.start(20))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "reflow"):
            self.reflow.start(20)

    def arrange(self):
        width = self.viewport().width()
        count = max(1, width // 196)
        heights = [8] * count
        self.doItemsLayout()
        for i in range(self.count()):
            item = self.item(i)
            column = min(range(count), key=heights.__getitem__)
            left = int((column + .5)*width/count - item.sizeHint().width()/2)
            self.setPositionForIndex(QPoint(max(0, left), heights[column]), self.indexFromItem(item))
            heights[column] += item.sizeHint().height()+10
        self.verticalScrollBar().setRange(0, max(0, max(heights)-self.viewport().height()))
        self.viewport().update()



class LibraryPage(QWidget):
    PAGE = 24

    def __init__(self, host):
        super().__init__()
        self.host = host
        self.data = None
        self.revision = self.render_id = 0
        self._readers = []
        self.filtered = []
        self.page = 0
        self.setAcceptDrops(True)
        layout = QVBoxLayout(self)
        bar = QHBoxLayout()
        bar.addWidget(label("数据集", "pagetitle"))
        engine = label("Rust 并行扫描" if vision_backend.native else "Python 扫描", "muted")
        engine.setToolTip("文件校验和标注查找使用 Rust 并行处理。" if vision_backend.native else
                          "未加载原生扩展，使用 Python 扫描。")
        bar.addWidget(engine)
        self.sources = QComboBox()
        self.sources.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.sources.setMinimumContentsLength(10)
        bar.addWidget(self.sources, 1)
        bar.addWidget(button("打开目录", self.browse))
        bar.addWidget(button("刷新", self.reload))
        layout.addLayout(bar)
        self.summary = label("选择图片文件夹或数据集根目录，也可拖入目录。")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        filters = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索图片文件名")
        self.state = QComboBox()
        self.state.addItems(["全部状态", "未标注", "已标注", "背景", "异常", "重复", "待复核", "已复核"])
        self.category = QComboBox()
        self.category.setMinimumContentsLength(6)
        self.category.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.split = QComboBox()
        self.split.addItems(["全部划分", "train", "val", "test"])
        filters.addWidget(self.search, 1)
        for box in (self.state, self.category, self.split):
            filters.addWidget(box)
            box.currentIndexChanged.connect(self.refresh)
        self.search.textChanged.connect(self.refresh)
        layout.addLayout(filters)
        content = QHBoxLayout()
        self.grid = Gallery()
        self.grid.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.grid.itemDoubleClicked.connect(self.preview)
        self.grid.itemSelectionChanged.connect(self.describe)
        self.grid.currentItemChanged.connect(self.describe)
        content.addWidget(self.grid, 1)
        self.inspector, details = panel()
        self.inspector.setFixedWidth(214)
        details.addWidget(label("样本属性", "section"))
        self.filename = label("选择图片查看属性", "info")
        self.filename.setWordWrap(True)
        details.addWidget(self.filename)
        self.metadata = label("")
        self.metadata.setWordWrap(True)
        details.addWidget(self.metadata)
        details.addStretch()
        self.selected = label("")
        details.addWidget(self.selected)
        details.addWidget(button("全选本页", self.grid.selectAll))
        details.addWidget(button("取消选择", self.grid.clearSelection))
        content.addWidget(self.inspector)
        layout.addLayout(content, 1)
        nav = QHBoxLayout()
        self.status = label("")
        self.status.setWordWrap(True)
        nav.addWidget(self.status, 1)
        self.back = button("上一页", lambda: self.move(-1))
        self.next = button("下一页", lambda: self.move(1))
        nav.addWidget(self.back)
        nav.addWidget(self.next)
        layout.addLayout(nav)
        self.actions = QHBoxLayout()
        self.actions.addWidget(button("导入副本", self.import_copy))
        self.actions.addWidget(button("创建版本", self.snapshot))
        self.actions.addWidget(button("导出选中", self.export))
        self.actions.addWidget(button("标注与复核", self.review))
        self.actions.addStretch()
        self.actions.addWidget(button("送往训练", self.train, True))
        layout.addLayout(self.actions)
        self.sources.activated.connect(self.reload)
        host.cb_root.currentTextChanged.connect(self.invalidate)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.inspector.setVisible(self.width() >= 860)

    def describe(self):
        items = self.grid.selectedItems()
        self.selected.setText(f"已选 {len(items)} 张    ·    共 {sum(len(i.data(Qt.UserRole).shapes) for i in items)} 个目标")
        item = self.grid.currentItem()
        if not item:
            self.filename.setText("选择图片查看属性")
            self.metadata.clear()
            return
        row = item.data(Qt.UserRole)
        self.filename.setText(row.image.name)
        score = f"{row.score:.1%}" if row.score is not None else "无"
        state = "已复核" if row.reviewed else "待复核"
        names = "、".join(dict.fromkeys(s.label for s in row.shapes))
        self.metadata.setText(row.problem or
            f"{row.split or '未划分'}    ·    {row.state}\n\n{state}    ·    {len(row.shapes)} 个目标\n"
            f"最低置信度    {score}\n\n{names[:55]}" + ("\n\n发现重复图像" if row.duplicate else ""))

    def invalidate(self):
        self.revision += 1
        self.data = None
        self.sources.clear()
        self.summary.setText("选择项目或拖入图片文件夹。")
        self.refresh()

    def show_library(self):
        self.host.studio.select("library", self)
        if self.sources.count():
            return
        self.populate()

    def populate(self, selected=None):
        self.sources.clear()
        root = self.host.p_root()
        if selected:
            self.sources.addItem(Path(selected).name, (str(selected), False))
        if root and Path(root).is_dir():
            for folder in ("library", "versions"):
                parent = Path(root) / folder
                if parent.is_dir():
                    for p in sorted(parent.iterdir(), reverse=True):
                        if p.is_dir() and not p.name.startswith(".") and str(p) != str(selected):
                            self.sources.addItem(("版本 " if folder == "versions" else "导入 ") + p.name,
                                                 (str(p), False))
            for sub, title in [("dataset", "初始数据集"), ("final_dataset", "最终数据集"),
                               ("images_all", "剩余图片")]:
                p = Path(root) / sub
                if p.is_dir() and str(p) != str(selected):
                    self.sources.addItem(title, (root if sub == "images_all" else str(p), sub == "images_all"))
        self.reload()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and Path(event.mimeData().urls()[0].toLocalFile()).is_dir():
            event.acceptProposedAction()

    def dropEvent(self, event):
        path = event.mimeData().urls()[0].toLocalFile()
        if path:
            self.populate(path)
            event.acceptProposedAction()

    def browse(self):
        path = QFileDialog.getExistingDirectory(self, "打开数据集或单层图片文件夹")
        if path:
            self.populate(path)

    def _read_async(self, target):
        self._readers = [reader for reader in self._readers if reader.is_alive()]
        reader = threading.Thread(target=target, daemon=True)
        self._readers.append(reader)
        reader.start()

    def shutdown(self):
        # Both background loops observe their generation before opening the next file.
        self.revision += 1
        self.render_id += 1
        deadline = time.monotonic() + 2
        for reader in self._readers:
            reader.join(timeout=max(0, deadline - time.monotonic()))

    def reload(self):
        self.revision += 1
        token = self.revision
        source = self.sources.currentData()
        self.data = None
        self.refresh()
        if not source:
            self.summary.setText("可打开外部目录，或先在项目中抽帧。")
            return
        self.sources.setToolTip(source[0])
        self.summary.setText("正在检查标签、图像和重复文件…")

        def scan():
            try:
                data = library.inspect(*source, cancelled=lambda: self.revision != token)
                self.host._call_ui(self.loaded, token, data, "")
            except Exception as exc:
                self.host._call_ui(self.loaded, token, None, str(exc))

        self._read_async(scan)

    def loaded(self, token, data, error):
        if token != self.revision:
            return
        if error:
            self.summary.setText(error)
            return
        self.data = data
        self.category.blockSignals(True)
        self.category.clear()
        self.category.addItem("全部类别")
        counts = data.distribution
        for name in data.names:
            self.category.addItem(f"{name}  ·  {counts[name]}", name)
        self.category.blockSignals(False)
        rows = data.samples
        info = "   ·   ".join(f"{k} {sum(r.state == k for r in rows)}" for k in ("已标注", "未标注", "背景", "异常"))
        self.summary.setText(f"{'只读版本   ·   ' if data.readonly else ''}共 {len(rows)} 张   ·   {info}"
                             f"   ·   重复 {sum(r.duplicate for r in rows)}   ·   目标 {sum(counts.values())}")
        self.refresh()

    def refresh(self):
        text = self.search.text().casefold()
        category = self.category.currentData()
        self.filtered = [
            r for r in (self.data.samples if self.data else [])
            if text in r.image.name.casefold()
            and (not self.state.currentIndex() or r.state == self.state.currentText()
                 or (self.state.currentText() == "重复" and r.duplicate)
                 or (self.state.currentText() == "待复核" and not r.reviewed and not r.problem)
                 or (self.state.currentText() == "已复核" and r.reviewed))
            and (not self.split.currentIndex() or self.split.currentText() == r.split)
            and (not category or any(shape.label == category for shape in r.shapes))]
        if self.state.currentText() == "待复核":
            self.filtered.sort(key=lambda r: r.score if r.score is not None else 2)
        self.page = 0
        self.move(0)

    def move(self, delta):
        self.page += delta
        self.render_id += 1
        token = self.render_id
        self.grid.clear()
        self.describe()
        start = self.page * self.PAGE
        rows = self.filtered[start:start + self.PAGE]
        self.back.setEnabled(start > 0)
        self.next.setEnabled(start + self.PAGE < len(self.filtered))
        self.status.setText(f"匹配 {len(self.filtered)} 张  ·  第 {self.page+1} 页  ·  双击预览")
        for row in rows:
            item = QListWidgetItem(f"{row.image.name}\n{row.split}  {row.state}" + (" · 重复" if row.duplicate else ""))
            if row.score is not None:
                item.setText(item.text() + f" · {row.score:.0%}")
            item.setData(Qt.UserRole, row)
            item.setToolTip(row.problem or str(row.image))
            item.setSizeHint(QSize(190, 172))
            self.grid.addItem(item)
        self.grid.reflow.start(20)

        def thumbnails():
            for i, row in enumerate(rows):
                if token != self.render_id:
                    break
                try:
                    im = library.preview(row, (178, 214))
                    q = QImage(im.tobytes(), im.width, im.height, im.width*3, QImage.Format_RGB888).copy()
                    self.host._call_ui(self.show_thumb, token, i, q)
                except (OSError, ValueError):
                    continue

        if rows:
            self._read_async(thumbnails)

    def show_thumb(self, token, index, image):
        if token == self.render_id:
            item = self.grid.item(index)
            item.setSizeHint(QSize(190, image.height()+64))
            item.setIcon(QIcon(QPixmap.fromImage(image)))

    def preview(self, item):
        row = item.data(Qt.UserRole)
        if row.problem:
            QMessageBox.warning(self, "数据异常", row.problem)
            return
        im = library.preview(row, (880, 580))
        q = QImage(im.tobytes(), im.width, im.height, im.width*3, QImage.Format_RGB888).copy()
        view = QMessageBox(self)
        view.setWindowTitle(row.image.name)
        view.setTextFormat(Qt.PlainText)
        view.setText("、".join(s.label for s in row.shapes) or row.state)
        view.setIconPixmap(QPixmap.fromImage(q))
        view.exec()

    def review(self):
        from native_editor import Editor
        data = self.data
        if not data or not self.host.require_root():
            return
        parent = (Path(self.host.p_root()) / "library").resolve()
        if data.readonly or data.root.parent != parent or not (data.root / "import.json").is_file():
            self.status.setText("请先点击「导入副本」，在项目工作副本中标注。")
            return
        rows = [r for r in self.filtered if not r.problem]
        if not rows or not data.names:
            self.status.setText("请检查类别表及筛选结果。")
            return
        item = self.grid.currentItem()
        current = item.data(Qt.UserRole) if item else None
        if not self.host.tasks.begin("editor"):
            self.status.setText("请等待当前任务结束。")
            return
        try:
            Editor(self, data, rows, rows.index(current) if current in rows else 0).exec()
        finally:
            self.host.tasks.finish("editor")
            self.reload()

    def import_copy(self):
        if self.data and self.host.require_root():
            self.copy(Path(self.host.p_root()) / "library")

    def snapshot(self):
        if not self.data or not self.host.require_root():
            return
        note, ok = QInputDialog.getText(self, "完整数据集版本", "变更说明（包括所有分页与划分）")
        if ok:
            self.copy(Path(self.host.p_root()) / "versions", snapshot=True, note=note)

    def export(self):
        selected = [i.data(Qt.UserRole) for i in self.grid.selectedItems()]
        if not selected:
            self.status.setText("请在当前页选择要导出的图片。")
            return
        path = QFileDialog.getExistingDirectory(self, "选择导出父目录")
        if path:
            self.copy(Path(path), selected)

    def copy(self, destination, rows=None, snapshot=False, note=""):
        data = self.data
        names = data.names
        if not names:
            text, ok = QInputDialog.getText(self, "类别表", "按编号输入类别，以英文逗号分隔")
            if not ok:
                return
            names = [name.strip() for name in text.split(",")]
        if not self.host.tasks.begin("library"):
            self.status.setText("请等待当前任务结束。")
            return
        token = self.revision
        self.status.setText("正在复制并核对文件…")

        def finish(target, error):
            self.host.tasks.finish("library")
            if error:
                QMessageBox.warning(self, "复制失败", error)
            elif token == self.revision and rows is None:
                self.populate(target)
            elif target:
                self.status.setText(f"副本已保存到 {target}")

        def work():
            try:
                target = library.copy_set(data, destination, rows, snapshot, note, names)
                self.host._call_ui(finish, target, "")
            except Exception as exc:
                self.host._call_ui(finish, None, str(exc))

        threading.Thread(target=work, daemon=True).start()

    def train(self):
        if not self.data or not self.data.samples or self.host.tasks.busy:
            self.status.setText("请先打开非空数据集并等待当前任务完成。")
            return
        if self.sources.currentData()[1]:
            self.host._goto_tab(5)
            return
        self.host._goto_tab(3)
        v = self.host._train_vars["tab4"]
        v["data_source"].setCurrentIndex(v["data_source"].findData("external"))
        v["source_paths"]["dataset_root"].setText(str(self.data.root))
        self.host._discover_training_source("tab4")
