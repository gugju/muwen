"""Project home and navigation around the existing three Qt workspaces."""
from pathlib import Path
import threading
from PySide6.QtGui import QImageReader, QPixmap
from PySide6.QtCore import Qt, QSize
from PySide6.QtWidgets import (QFrame, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QWidget,
    QStackedWidget, QScrollArea, QInputDialog, QFileDialog, QMessageBox, QSizePolicy)
import qt_theme


def button(text, action, primary=False):
    b = QPushButton(text)
    b.setProperty("kind", "primary" if primary else "secondary")
    b.clicked.connect(lambda: action())
    b.setCursor(Qt.PointingHandCursor)
    return b


def label(text, kind="muted"):
    w = QLabel(text)
    w.setTextFormat(Qt.PlainText)
    w.setProperty("kind", kind)
    return w


def panel():
    frame = QFrame()
    frame.setObjectName("panel")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setSpacing(10)
    return frame, layout


class Studio(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host = host
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.rail = QFrame()
        self.menu = QVBoxLayout(self.rail)
        self.menu.setContentsMargins(8, 8, 8, 10)
        self.menu.setSpacing(5)
        outer.addWidget(self.rail)
        self.pages = QStackedWidget()
        outer.addWidget(self.pages, 1)
        self.pages.addWidget(host.workspace_stack)
        self.links = {}
        self.compact = None
        self.active = "home"
        self.home = self.build_home()
        self.pages.addWidget(self.home)
        self.sections = {}
        for title, keys in [("项目", ("home", "library")), ("训练", ("flow", "monitor")),
                            ("应用", ("live", "classic", "deploy"))]:
            heading = label(title)
            heading.setContentsMargins(12, 10, 0, 2)
            self.menu.addWidget(heading)
            group = QVBoxLayout()
            group.setSpacing(4)
            self.menu.addLayout(group)
            for key in keys:
                self.sections[key] = (heading, group)
        self.add("home", "项目概览", "home", self.show_home)
        self.add("flow", "训练工作流", "train", lambda: host._switch_workspace(0))
        self.add("live", "模型应用", "live", lambda: host._switch_workspace(1))
        self.add("classic", "传统学习", "classic", lambda: host._switch_workspace(2))
        self.menu.addStretch()
        self.toggle = button("收起导航", self.collapse)
        self.menu.addWidget(self.toggle)
        self.show_home()
        self.restyle()

    def add(self, key, name, icon, action):
        b = button(name, action)
        b.setToolTip(name)
        b.setAccessibleName(name)
        b.setIconSize(QSize(18, 18))
        self.sections[key][1].addWidget(b)
        self.links[key] = (b, name, icon)

    def collapse(self):
        self.compact = not self.narrow()
        self.restyle()

    def narrow(self):
        return self.compact if self.compact is not None else self.host.width() < 1050

    def restyle(self):
        p = self.host.pal
        small = self.narrow()
        self.host.logo.setPixmap(qt_theme.make_icon("logo", p["focus"], 26).pixmap(26, 26))
        self.host.badge_label.setVisible(not small)
        self.rail.setFixedWidth(58 if small else 164)
        for heading, group in self.sections.values():
            heading.setVisible(not small)
        self.rail.setStyleSheet(f"QFrame {{background:{p['surface']};}}")
        self.toggle.setText("" if small else " 收起导航")
        self.toggle.setIcon(qt_theme.make_icon("next" if small else "back", p["muted"]))
        self.toggle.setToolTip("展开导航" if small else "收起导航")
        for key, (b, name, icon) in self.links.items():
            chosen = self.active == key
            color = p["focus" if chosen else "foreground"]
            bg = p["tint"] if chosen else "transparent"
            b.setText("" if small else "  " + name)
            b.setIcon(qt_theme.make_icon(icon, color))
            b.setStyleSheet(f"QPushButton {{text-align:{'center' if small else 'left'};"
                            f"padding:9px {3 if small else 11}px;border:1px solid transparent;border-radius:6px;"
                            f"color:{color};background:{bg};}}"
                            f"QPushButton:focus {{border-color:{p['focus']};}}"
                            f"QPushButton:hover {{background:{p['elevated']};color:{p['foreground']};}}")
        self.home_content.setStyleSheet(
            f"QFrame#block {{background:{p['surface']};border-radius:10px;}}"
            f"QLabel#figure {{font:bold 19pt 'Consolas';color:{p['foreground']};}}"
            f"QPushButton#recent {{text-align:left;padding:9px 12px;border:none;}}"
            f"QPushButton[done=true] {{color:{p['success']};}}")
        if self.cover.property("empty"):
            self.placeholder()

    def placeholder(self):
        self.cover.setProperty("empty", True)
        self.cover.setPixmap(qt_theme.make_icon("logo", self.host.pal["focus"], 52).pixmap(52, 52))

    def load_cover(self, root):
        self.placeholder()
        self.cover_revision += 1
        revision = self.cover_revision
        if not root:
            return

        def read():
            for folder in ("dataset/images/train", "images_all", "final_dataset/images/train"):
                try:
                    for image in (Path(root) / folder).iterdir():
                        if revision != self.cover_revision:
                            return
                        if image.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
                            continue
                        reader = QImageReader(str(image))
                        reader.setAutoTransform(True)
                        reader.setScaledSize(reader.size().scaled(320, 200, Qt.KeepAspectRatio))
                        result = reader.read()
                        if not result.isNull():
                            self.host._call_ui(self.set_cover, revision, result)
                            return
                except OSError:
                    continue

        threading.Thread(target=read, daemon=True).start()

    def set_cover(self, revision, image):
        if revision == self.cover_revision:
            self.cover.setPixmap(QPixmap.fromImage(image).scaled(self.cover.size(), Qt.KeepAspectRatio,
                                                                Qt.SmoothTransformation))
            self.cover.setProperty("empty", False)

    def select(self, key, page):
        self.active = key
        self.pages.setCurrentWidget(page)
        if hasattr(self, "toggle"):
            self.restyle()

    def build_home(self):
        self.home_content = content = QWidget()
        lay = QVBoxLayout(content)
        lay.setContentsMargins(22, 14, 22, 16)
        lay.setSpacing(14)
        row = QHBoxLayout()
        self.title = label("项目概览", "pagetitle")
        self.title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        row.addWidget(self.title, 1)
        row.addWidget(button("打开项目", self.host.browse_root))
        row.addWidget(button("＋ 新建项目", self.new_project, True))
        lay.addLayout(row)
        self.cover_revision = 0
        hero, hero_layout = panel()
        line = QHBoxLayout()
        self.cover = QLabel()
        self.cover.setFixedSize(136, 82)
        self.cover.setAlignment(Qt.AlignCenter)
        self.cover.setStyleSheet("background:#17191C;border-radius:6px")
        line.addWidget(self.cover)
        line.addSpacing(10)
        details = QVBoxLayout()
        self.next_label = label("从项目开始", "section")
        details.addWidget(self.next_label)
        self.todo = label("")
        self.todo.setWordWrap(True)
        details.addWidget(self.todo)
        line.addLayout(details, 1)
        self.resume = button("继续项目", self.continue_project, True)
        line.addWidget(self.resume)
        hero_layout.addLayout(line)
        lay.addWidget(hero)
        metrics = QHBoxLayout()
        self.figures = []
        for name in ("剩余图片", "初始标注配对", "预标注配对", "已完成训练"):
            box = QFrame()
            box.setObjectName("block")
            col = QVBoxLayout(box)
            col.addWidget(label(name))
            number = label("—")
            number.setObjectName("figure")
            number.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            col.addWidget(number)
            self.figures.append(number)
            metrics.addWidget(box, 1)
        lay.addLayout(metrics)
        lay.addWidget(label("工作流程", "section"))
        steps = QHBoxLayout()
        self.steps = []
        for i, text in enumerate(("抽帧", "抽取", "标注", "初训", "预测", "划分", "二训")):
            b = button(text, lambda idx=i: self.host._goto_tab(idx))
            self.steps.append((b, text))
            steps.addWidget(b, 1)
        lay.addLayout(steps)
        lay.addWidget(label("快捷入口", "section"))
        row = QHBoxLayout()
        for name, fn in [("浏览数据集", lambda: self.host.library.show_library()),
                         ("外部数据训练", self.external),
                         ("模型检测", lambda: self.host._switch_workspace(1)),
                         ("训练监控", lambda: self.host.monitor.show_monitor())]:
            row.addWidget(button(name, fn))
        lay.addLayout(row)
        lay.addWidget(label("最近项目", "section"))
        self.recent = QVBoxLayout()
        lay.addLayout(self.recent)
        lay.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        scroll.setFrameShape(QFrame.NoFrame)
        return scroll

    def show_home(self):
        self.select("home", self.home)
        self.refresh()

    def refresh(self):
        h = self.host
        root = h.p_root()
        status = h._inventory
        self.title.setText(Path(root).name or root if root else "项目概览")
        valid = bool(root and Path(root).is_dir())
        runs = h._store_action(h.store.history, root) if valid else []
        self.load_cover(root if valid else None)
        completed = [r for r in runs or [] if r["status"] == "success"]
        for w, value in zip(self.figures, (status.remaining, f"{status.annotated}/{status.sampled}",
                                           status.paired, len(completed))):
            w.setText(str(value) if valid else "—")
            w.setToolTip(w.text() + ("（最近 200 条）" if w is self.figures[-1] else ""))
        for i, (b, name) in enumerate(self.steps):
            b.setProperty("done", status.done[i])
            b.style().unpolish(b)
            b.style().polish(b)
            b.setText(("✓ " if status.done[i] else str(i + 1) + "  ") + name)
        self.next_step = next((i for i, done in enumerate(status.done) if not done), None)
        self.next_label.setText(("项目流程已完成，可查看历史记录" if self.next_step is None
                                 else f"下一步    {h.nb.tabText(self.next_step)}") if valid
                                else "选择项目文件夹，或直接进入模型应用。")
        pending = max(0, status.sampled-status.annotated)
        self.todo.setText(f"已完成 {sum(status.done)} / 7 步    ·    初始待标注 {pending} 张    ·    "
                          f"剩余待配对 {max(0, status.remaining-status.paired)} 张" if valid
                          else "可从视频抽帧开始，也可以直接打开已有数据集。")
        self.resume.setText("继续项目" if valid else "选择目录")
        while self.recent.count():
            previous = self.recent.takeAt(0).widget()
            previous.hide()
            previous.deleteLater()
        recent = h.cfg.get("recent_projects", [])[:5]
        if not recent:
            self.recent.addWidget(label("打开或新建项目后，可在这里快速返回。"))
        for path in recent:
            b = button(Path(path).name or path, lambda p=path: self.choose(p))
            b.setToolTip(path)
            b.setObjectName("recent")
            b.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            b.setText(f"{Path(path).name or path}     ·     {Path(path).parent}")
            self.recent.addWidget(b)

    def choose(self, path):
        if not Path(path).is_dir():
            QMessageBox.warning(self, "项目不可用", "找不到原目录，请重新打开项目。")
            return
        self.host.cb_root.setCurrentText(path)
        self.host.save_config_from_widgets()
        self.host.refresh_workflow_steps()

    def new_project(self):
        base = QFileDialog.getExistingDirectory(self, "选择存放新项目的文件夹")
        if not base:
            return
        name, ok = QInputDialog.getText(self, "新建项目", "项目名称")
        if not ok:
            return
        name = name.strip()
        if not name or name in (".", "..") or Path(name).name != name or ":" in name:
            QMessageBox.warning(self, "名称无效", "请使用单个文件夹名。")
            return
        target = Path(base) / name
        try:
            target.mkdir()
        except OSError as exc:
            QMessageBox.warning(self, "无法创建项目", str(exc))
            return
        self.choose(str(target))

    def continue_project(self):
        if not self.host.p_root() or not Path(self.host.p_root()).is_dir():
            self.host.browse_root()
        elif self.next_step is None:
            self.host._show_history()
        else:
            self.host._goto_tab(self.next_step)

    def external(self):
        self.host._goto_tab(3)
        source = self.host._train_vars["tab4"]["data_source"]
        source.setCurrentIndex(source.findData("external"))
