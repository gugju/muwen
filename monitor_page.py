"""Live progress and project-local A/B comparisons. All inference remains in worker processes."""
import json
from pathlib import Path
from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import QPainter, QPen, QColor, QPolygonF
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QComboBox, QSizePolicy
from studio import label, button
import epoch_metrics as metrics


class Plot(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host = host
        self.lines = []
        self.setMinimumHeight(120)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        pal = self.host.pal
        p.fillRect(self.rect(), QColor(pal["surface"]))
        p.setPen(QColor(pal["muted"]))
        points = [pair for line in self.lines for pair in line]
        if not points:
            p.drawText(self.rect(), Qt.AlignCenter, "等待已完成轮次，或选择已有训练记录")
            return
        mx = max(x for x, _ in points)
        top = max(.01, max(y for _, y in points)) * 1.08
        width, height = self.width() - 90, self.height() - 55
        for i in range(5):
            y = 18 + height * i / 4
            p.setPen(QColor(pal["border"]))
            p.drawLine(QPointF(65, y), QPointF(width + 65, y))
            p.setPen(QColor(pal["muted"]))
            p.drawText(QRectF(0, y - 12, 56, 24), Qt.AlignRight | Qt.AlignVCenter,
                       f"{top*(4-i)/4:.3f}")
        for epoch in sorted({1, mx, max(1, mx//2)}):
            x = 65 + (epoch-1)*width/max(1, mx-1)
            p.drawText(QRectF(x-24, height+23, 48, 27), Qt.AlignCenter, str(epoch))
        for color, line in zip((pal["accent"], "#ee9240"), self.lines):
            if not line:
                continue
            path = QPolygonF([QPointF(65 + (x-1)*width/max(1, mx-1), 18 + (1-y/top)*height)
                              for x, y in line])
            p.setPen(QPen(QColor(color), 2.5))
            p.drawPolyline(path)
            p.setBrush(QColor(color))
            p.drawEllipse(path.last(), 3, 3)


def combo():
    box = QComboBox()
    box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    box.setMinimumContentsLength(5)
    return box


class Monitor(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host = host
        self.live = []
        self.run = None
        self.finished = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 10, 18, 12)
        bar = QHBoxLayout()
        bar.addWidget(label("训练控制台", "pagetitle"))
        bar.addStretch()
        bar.addWidget(button("刷新历史", self.reload))
        self.stop = button("停止队列", host.tasks.stop)
        self.stop.setProperty("kind", "danger")
        bar.addWidget(self.stop)
        layout.addLayout(bar)
        self.status = label("")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.pick = [combo(), combo()]
        row = QHBoxLayout()
        for i, box in enumerate(self.pick):
            name = label("A" if i == 0 else "B", "info")
            if i:
                name.setStyleSheet("color:#ee9240")
            row.addWidget(name)
            row.addWidget(box, 1)
            box.currentIndexChanged.connect(self.compare)
        layout.addLayout(row)
        self.options = combo()
        self.options.setMinimumContentsLength(12)
        for key, text in metrics.FIELDS.items():
            self.options.addItem(text, key)
        bar = QHBoxLayout()
        bar.addWidget(self.options)
        self.latest = label("")
        self.latest.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        bar.addWidget(self.latest, 1)
        layout.addLayout(bar)
        self.plot = Plot(host)
        layout.addWidget(self.plot, 1)
        self.diffs = label("")
        self.diffs.setWordWrap(True)
        layout.addWidget(self.diffs)
        self.series = [[], []]
        self.options.currentIndexChanged.connect(self.draw)
        self.reload()

    def show_monitor(self):
        self.host.studio.select("monitor", self)
        self.reload()

    def reload(self):
        root = self.host.p_root()
        rows = self.host._store_action(self.host.store.history, root) if root else []
        for i, box in enumerate(self.pick):
            box.blockSignals(True)
            box.clear()
            box.addItem("当前训练" if not i else "不对比")
            for row in rows or []:
                if row["status"] == "success":
                    title = f"{row['queued'][5:19].replace('T', ' ')}  ·  {Path(row['model']).name}  ·  {row['task']}"
                    box.addItem(title, row)
            box.blockSignals(False)
        self.compare()
        self.update_status()

    def compare(self):
        selected = [box.currentData() for box in self.pick]
        self.series = [self.live if not selected[0] else [], []]
        note = "横轴为训练轮次。请用相同任务和相同验证集比较指标。"
        try:
            for i, row in enumerate(selected):
                if row:
                    self.series[i] = metrics.load_series(row["save_dir"], row["task"])
            if selected[1]:
                a = json.loads(selected[0]["parameters"]) if selected[0] else self.run["parameters"] if self.run else {}
                b = json.loads(selected[1]["parameters"])
                if a:
                    changes = [f"{k}  {a.get(k, '默认')} → {b.get(k, '默认')}"
                               for k in sorted(a.keys() | b.keys()) if a.get(k) != b.get(k)]
                    note = "参数差异    " + ("   ·   ".join(changes) or "提交参数相同")
                    if any(a.get(k) != b.get(k) for k in ("task", "dataset_root", "images_root", "labels_root")):
                        note = "任务或数据来源不同，指标不可直接排名。  " + note
        except (OSError, ValueError) as exc:
            note = f"无法加载记录：{exc}"
        self.diffs.setToolTip(note)
        self.diffs.setText(note[:185] + ("…" if len(note) > 185 else ""))
        self.draw()

    def draw(self):
        key = self.options.currentData()
        lines = [[(r["epoch"], r[key]) for r in rows if key in r] for rows in self.series]
        self.plot.lines = lines
        self.plot.update()
        self.latest.setText("    ".join(f"{name}   第 {line[-1][0]} 轮   {line[-1][1]:.4f}"
                                        for name, line in zip("AB", lines) if line))

    def start(self, run):
        self.run, self.live, self.finished = run, [], False
        self.reload()

    def consume(self, raw):
        try:
            p = json.loads(raw)
            if not isinstance(p, dict) or not isinstance(p.get("epoch"), int) or p["epoch"] <= 0:
                return
            if self.live and p["epoch"] <= self.live[-1]["epoch"]:
                return
            self.live.append(p)
            self.update_status()
            self.draw()
        except (ValueError, TypeError, KeyError):
            self.host.log("无法解析本轮监控数据", error=True)

    def update_status(self):
        self.stop.setEnabled(bool(self.host._train_batch and not self.finished))
        if not self.run:
            self.status.setText("未启动训练。可在第④或⑦步开始训练，或选择历史记录查看曲线。")
            return
        text = ("已结束" if self.finished else "训练中") + "   ·   " + Path(self.run["model"]).name
        if self.live:
            p = self.live[-1]
            epoch, total = p["epoch"], p.get("total", 0)
            text += f"   ·   Epoch {epoch}/{total}   ·   {p.get('device', '')}"
            if not self.finished:
                text += f"   ·   预计剩余 {max(0, total-epoch)*p.get('seconds', 0)/epoch:.0f} 秒"
            if "memory" in p:
                text += f"   ·   预留显存 {p['memory']} GiB"
            if "gpu" in p:
                text += f"   ·   GPU {p['gpu']}%"
        self.status.setText(text)
