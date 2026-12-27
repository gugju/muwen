"""Qt annotation and review of project working copies. Coordinates stay in image pixels."""
from dataclasses import replace
from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF, QShortcut
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QHBoxLayout, QMessageBox,
                               QVBoxLayout, QWidget)
import annotation_io as aio
from dataset_library import save_review
from studio import button, label


def vertices(shape):
    if shape.kind == "polygon":
        return shape.points
    a, b, c, d = aio.bounds(shape)
    return [(a, b), (c, b), (c, d), (a, d)]


class Canvas(QWidget):
    def __init__(self, editor):
        super().__init__()
        self.editor = editor
        self.setMinimumSize(380, 280)
        self.setCursor(Qt.CrossCursor)
        self.setMouseTracking(True)
        self.image = QImage()
        self.drag = self.pan = None
        self.pending = []
        self.hover = QPointF()
        self.fit()

    def fit(self):
        self.zoom, self.shift = 1, QPointF()
        self.update()

    def scale(self):
        return self.zoom * min((self.width()-32)/self.image.width(), (self.height()-32)/self.image.height())

    def screen(self, x, y):
        return (QPointF(self.width()/2, self.height()/2) + self.shift +
                QPointF(x-self.image.width()/2, y-self.image.height()/2) * self.scale())

    def point(self, pos):
        p = (pos - self.screen(0, 0)) / self.scale()
        return max(0., min(p.x(), self.image.width())), max(0., min(p.y(), self.image.height()))

    def wheelEvent(self, event):
        if self.image.isNull():
            return
        pos = event.position()
        old = self.zoom
        self.zoom = min(16., max(1., old * 1.2 ** (event.angleDelta().y()/120)))
        anchor = pos - QPointF(self.width()/2, self.height()/2)
        self.shift = anchor + (self.shift-anchor)*(self.zoom/old) if self.zoom > 1 else QPointF()
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#101725"))
        if self.image.isNull():
            p.drawText(self.rect(), Qt.AlignCenter, "无法打开图片")
            return
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.drawImage(QRectF(self.screen(0, 0), self.screen(self.image.width(), self.image.height())), self.image)
        p.setRenderHint(QPainter.Antialiasing)
        for i, shape in enumerate(self.editor.shapes):
            selected = i == self.editor.selected
            if selected and self.drag and self.drag[0] == "edit":
                shape = self.adjusted(self.hover)
            color = QColor("#ffce73" if selected else "#4ff2ce")
            poly = QPolygonF([self.screen(*v) for v in vertices(shape)])
            p.setPen(QPen(color, 2))
            p.setBrush(QColor(color.red(), color.green(), color.blue(), 22))
            p.drawPolygon(poly)
            if selected:
                p.setBrush(color)
                for q in poly:
                    p.drawEllipse(q, 4., 4.)
            r = poly.boundingRect()
            tag = QRectF(r.left(), max(0., r.top()-22), p.fontMetrics().horizontalAdvance(shape.label)+16, 22)
            p.fillRect(tag, color)
            p.setPen(QColor("#101725"))
            p.drawText(tag, Qt.AlignCenter, shape.label)
        p.setPen(QPen(QColor("#ffd27b"), 2, Qt.DashLine))
        p.setBrush(Qt.NoBrush)
        if self.pending:
            p.drawPolyline(QPolygonF([self.screen(*v) for v in self.pending]+[self.hover]))
        if self.drag and self.drag[0] == "box":
            p.drawRect(QRectF(self.screen(*self.drag[1]), self.hover).normalized())

    def mousePressEvent(self, e):
        if self.image.isNull():
            return
        pos = self.hover = e.position()
        point = self.point(pos)
        if e.button() == Qt.MiddleButton:
            self.pan = pos - self.shift
        elif e.button() == Qt.RightButton:
            if len(self.pending) >= 3:
                self.editor.add_shape(self.pending, "polygon")
            self.pending = []
        elif e.button() == Qt.LeftButton:
            if (self.screen(*point)-pos).manhattanLength() > 1:
                return
            mode = self.editor.mode.currentIndex()
            if mode == 2:
                self.pending.append(point)
            elif mode == 1:
                self.drag = ("box", point)
            else:
                self.editor.selected = -1
                for i in reversed(range(len(self.editor.shapes))):
                    shape = self.editor.shapes[i]
                    poly = QPolygonF([self.screen(*v) for v in vertices(shape)])
                    corner = next((k for k, q in enumerate(poly) if (q-pos).manhattanLength() < 12), None)
                    if corner is not None or poly.containsPoint(pos, Qt.OddEvenFill):
                        self.editor.selected = i
                        self.editor.category.setCurrentText(shape.label)
                        self.drag = ("edit", point, shape, corner)
                        break
        self.update()

    def mouseMoveEvent(self, e):
        if self.pan is not None:
            self.shift = e.position()-self.pan
        elif self.drag or self.pending:
            self.hover = self.screen(*self.point(e.position()))
        self.update()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.MiddleButton:
            self.pan = None
        if e.button() != Qt.LeftButton or not self.drag:
            return
        action, start = self.drag[:2]
        x, y = self.point(e.position())
        adjusted = self.adjusted(e.position()) if action == "edit" else None
        self.drag = None
        self.update()
        if action == "box":
            if abs(x-start[0]) >= 1 and abs(y-start[1]) >= 1:
                self.editor.add_shape([start, (x, y)], "box")
        elif (x, y) != start:
            self.editor.modify(adjusted)

    def adjusted(self, pos):
        _, start, shape, corner = self.drag
        x, y = self.point(pos)
        points = shape.points.copy()
        if corner is None:
            l, t, r, b = aio.bounds(shape)
            dx = min(max(x-start[0], -l), self.image.width()-r)
            dy = min(max(y-start[1], -t), self.image.height()-b)
            points = [(a+dx, b+dy) for a, b in points]
        elif shape.kind == "box":
            points = [vertices(shape)[(corner+2) % 4], (x, y)]
        else:
            points[corner] = (x, y)
        return replace(shape, points=points)


class Editor(QDialog):
    def __init__(self, parent, data, rows, index=0):
        super().__init__(parent)
        self.setWindowTitle("标注与复核")
        self.resize(1060, 720)
        self.data, self.rows = data, rows
        layout = QVBoxLayout(self)
        self.title = label("", "pagetitle")
        layout.addWidget(self.title)
        bar = QHBoxLayout()
        self.mode = QComboBox()
        self.mode.addItems(["选择 / 调整", "画矩形", "画多边形"])
        self.category = QComboBox()
        self.category.addItems(data.names)
        self.category.activated.connect(self.relabel)
        bar.addWidget(self.mode)
        bar.addWidget(self.category, 1)
        self.canvas = Canvas(self)
        self.mode.currentIndexChanged.connect(self.cancel_drawing)
        for title, action in [("撤销", self.undo), ("重做", self.redo), ("删除", self.remove),
                              ("适应窗口", self.canvas.fit)]:
            bar.addWidget(button(title, action))
        layout.addLayout(bar)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(label("拖动内部移动，拖动顶点调整   ·   多边形右键结束   ·   中键平移 / 滚轮缩放   ·   A / D 换图   ·   Ctrl+S 保存"))
        nav = QHBoxLayout()
        self.auto = QCheckBox("换图时自动保存修改")
        nav.addWidget(self.auto)
        nav.addStretch()
        nav.addWidget(button("上一张", lambda: self.move(-1)))
        nav.addWidget(button("下一张", lambda: self.move(1)))
        nav.addWidget(button("保存", self.save))
        nav.addWidget(button("确认并继续", self.approve, True))
        layout.addLayout(nav)
        for key, fn in [("Ctrl+Z", self.undo), ("Ctrl+Y", self.redo), ("Delete", self.remove),
                        ("A", lambda: self.move(-1)), ("D", lambda: self.move(1)), ("Ctrl+S", self.save)]:
            QShortcut(key, self, activated=fn)
        self.load(index)

    def load(self, index):
        self.index, self.row = index, self.rows[index]
        self.shapes = self.row.shapes.copy()
        self.selected, self.history, self.future = -1, [], []
        self.canvas.image = QImage(str(self.row.image))
        self.canvas.fit()
        self.cancel_drawing()
        self.refresh()

    def cancel_drawing(self):
        self.canvas.drag = None
        self.canvas.pending = []
        self.canvas.update()

    def refresh(self):
        score = f"最低置信度 {self.row.score:.0%}" if self.row.score is not None else ""
        state = "未保存" if self.shapes != self.row.shapes else ("已复核" if self.row.reviewed else "待复核")
        self.title.setText(f"{self.index+1} / {len(self.rows)}    {self.row.image.name}    {len(self.shapes)} 个目标    {score}    {state}")
        self.canvas.update()

    def change(self, shapes, index=-1):
        if shapes == self.shapes:
            return
        try:
            for shape in shapes:
                aio._check(shape, self.canvas.image.width(), self.canvas.image.height(), self.data.names)
        except ValueError as exc:
            QMessageBox.warning(self, "轮廓无效", str(exc))
            return
        if index >= 0:
            self.category.setCurrentText(shapes[index].label)
        self.history = self.history[-99:] + [self.shapes]
        self.shapes, self.selected, self.future = shapes, index, []
        self.refresh()

    def add_shape(self, points, kind):
        self.change(self.shapes + [aio.Shape(self.category.currentText(), points, kind)], len(self.shapes))

    def modify(self, shape):
        i = self.selected
        if i >= 0:
            self.change(self.shapes[:i] + [shape] + self.shapes[i+1:], i)

    def relabel(self):
        if self.selected >= 0 and self.mode.currentIndex() == 0:
            self.modify(replace(self.shapes[self.selected], label=self.category.currentText()))

    def remove(self):
        i = self.selected
        if i >= 0:
            self.change(self.shapes[:i] + self.shapes[i+1:])

    def undo(self):
        if self.canvas.pending:
            self.canvas.pending.pop()
        elif self.history:
            self.future.append(self.shapes)
            self.shapes, self.selected = self.history.pop(), -1
        self.refresh()

    def redo(self):
        if self.future:
            self.history.append(self.shapes)
            self.shapes, self.selected = self.future.pop(), -1
        self.refresh()

    def save(self):
        if self.canvas.pending or self.canvas.image.isNull():
            QMessageBox.warning(self, "暂不能保存", "请检查图片并完成多边形，按 Esc 可取消绘制。")
            return False
        try:
            save_review(self.data, self.row, self.shapes)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "保存失败", str(exc))
            return False
        self.shapes = self.row.shapes.copy()
        self.refresh()
        return True

    def confirm(self):
        if self.shapes == self.row.shapes and not self.canvas.pending:
            return True
        if self.auto.isChecked():
            return self.save()
        choice = QMessageBox.question(self, "未保存", "保存修改并标记为已复核？无目标将保存为背景。",
                                      QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
                                      QMessageBox.Cancel)
        return choice == QMessageBox.Discard or (choice == QMessageBox.Save and self.save())

    def move(self, step):
        if 0 <= self.index + step < len(self.rows) and self.confirm():
            self.load(self.index + step)

    def approve(self):
        if self.save():
            if self.index+1 == len(self.rows):
                self.accept()
            else:
                self.move(1)

    def reject(self):
        if self.canvas.pending:
            self.cancel_drawing()
        elif self.confirm():
            super().reject()
