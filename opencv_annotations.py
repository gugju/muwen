"""OpenCV 人工框选试验版：原图坐标、内存编辑，不写入任何标注或图片。"""
from __future__ import annotations

from dataclasses import dataclass, replace
import re
from pathlib import Path

from annotation_io import IMAGE_EXTS, Shape, annotation_text, images_in, read_annotation


def validate_options(options):
    source_text = options.get("image_source", "").strip()
    if not source_text:
        raise ValueError("请选择图片或具体图片文件夹")
    source = Path(source_text).resolve()
    if options.get("source_kind") == "manual_image":
        if not source.is_file() or source.suffix.lower() not in IMAGE_EXTS:
            raise ValueError("请选择本地 JPG / JPEG / PNG 图片")
        images = [source]
    elif options.get("source_kind") == "manual_folder":
        images = images_in(source)
    else:
        raise ValueError("OpenCV 人工画框仅支持图片和图片文件夹")
    if not images:
        raise ValueError("当前目录没有图片；不递归 train / val 等子目录")
    names = [name.strip() for name in re.split(r"[,，;；\n]", options.get("manual_classes", ""))]
    if not names or any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("请填写不重复的类别，使用逗号分隔；不能有空类别")
    labels = options.get("manual_labels", "").strip()
    labels = Path(labels).resolve() if labels else None
    if labels is not None and not labels.is_dir():
        raise ValueError("已有标签目录不存在；不载入旧标签时请留空")
    if options.get("manual_label_format", "yolo_detect") not in ("yolo_detect", "voc"):
        raise ValueError("人工画框仅支持 YOLO 检测 TXT 或 Pascal VOC XML")
    save = options.get("manual_save_dir", "").strip()
    if save:
        if options.get("manual_label_format") != "voc":
            raise ValueError("本入口只保存 Pascal VOC XML，不保存 YOLO 标签")
        target = Path(save).resolve()
        if target.exists() and not target.is_dir():
            raise ValueError("VOC 保存位置不是目录")
        if target == (source if source.is_dir() else source.parent):
            raise ValueError("请使用独立的 VOC 标签目录，不与图片混放")
    return images, names, labels


@dataclass(frozen=True)
class Box:
    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float


class BoxEditor:
    """无 GUI 依赖的编辑状态，坐标始终在原图空间。"""

    def __init__(self, width, height, boxes=()):
        self.width, self.height = width, height
        self.boxes = list(boxes)
        self.selected = None
        self.class_id = 0
        self.mode = "draw"
        self.history = []
        self.gesture = None
        self.revision = 0

    def _remember(self, before):
        if self.boxes != before:
            self.history.append(before)
            self.history = self.history[-50:]
            self.revision += 1

    def clamp(self, x, y):
        return max(0, min(self.width, x)), max(0, min(self.height, y))

    def begin(self, x, y, tolerance=8):
        self.cancel()
        x, y = self.clamp(x, y)
        before = list(self.boxes)
        if self.mode == "draw":
            self.selected = None
            self.gesture = ("draw", x, y, before, None)
            return
        indices = list(range(len(self.boxes) - 1, -1, -1))
        if self.selected in indices:
            indices.remove(self.selected)
            indices.insert(0, self.selected)
        for index in indices:
            b = self.boxes[index]
            for corner, (cx, cy) in enumerate(((b.x1, b.y1), (b.x2, b.y1), (b.x2, b.y2), (b.x1, b.y2))):
                if abs(x - cx) <= tolerance and abs(y - cy) <= tolerance:
                    self.selected = index
                    self.gesture = ("resize", x, y, before, corner)
                    return
            if b.x1 <= x <= b.x2 and b.y1 <= y <= b.y2:
                self.selected = index
                self.gesture = ("move", x, y, before, None)
                return
        self.selected = None

    def drag(self, x, y):
        if not self.gesture:
            return
        kind, sx, sy, before, corner = self.gesture
        x, y = self.clamp(x, y)
        if kind == "draw":
            self.boxes = before + [Box(self.class_id, min(sx, x), min(sy, y), max(sx, x), max(sy, y))]
            self.selected = len(before)
        elif kind == "move":
            b = before[self.selected]
            dx = max(-b.x1, min(self.width - b.x2, x - sx))
            dy = max(-b.y1, min(self.height - b.y2, y - sy))
            self.boxes[self.selected] = replace(b, x1=b.x1 + dx, y1=b.y1 + dy, x2=b.x2 + dx, y2=b.y2 + dy)
        else:
            b = before[self.selected]
            min_x, min_y = min(1, b.x2 - b.x1), min(1, b.y2 - b.y1)
            x1 = min(x, b.x2 - min_x) if corner in (0, 3) else b.x1
            x2 = max(x, b.x1 + min_x) if corner in (1, 2) else b.x2
            y1 = min(y, b.y2 - min_y) if corner in (0, 1) else b.y1
            y2 = max(y, b.y1 + min_y) if corner in (2, 3) else b.y2
            self.boxes[self.selected] = replace(b, x1=x1, y1=y1, x2=x2, y2=y2)

    def end(self, x, y):
        if not self.gesture:
            return
        self.drag(x, y)
        kind, _sx, _sy, before, _corner = self.gesture
        if kind == "draw" and (self.boxes[-1].x2 - self.boxes[-1].x1 < 1 or self.boxes[-1].y2 - self.boxes[-1].y1 < 1):
            self.boxes = before
            self.selected = None
        self.gesture = None
        self._remember(before)

    def cancel(self):
        if self.gesture:
            self.boxes = self.gesture[3]
            self.selected = None
            self.gesture = None

    def delete(self):
        self.cancel()
        if self.selected is not None:
            before = list(self.boxes)
            del self.boxes[self.selected]
            self.selected = None
            self._remember(before)

    def choose_class(self, class_id):
        self.cancel()
        self.class_id = class_id
        if self.selected is not None:
            before = list(self.boxes)
            self.boxes[self.selected] = replace(self.boxes[self.selected], class_id=class_id)
            self._remember(before)

    def undo(self):
        self.cancel()
        if self.history:
            self.boxes = self.history.pop()
            self.selected = None
            self.revision += 1


class ManualSession:
    def __init__(self, images, names, labels=None, label_format="yolo_detect", save_dir=None):
        self.images, self.names, self.labels = images, names, labels
        self.label_format = label_format
        self.save_dir = Path(save_dir).resolve() if save_dir else None
        self.saved_boxes = {}
        self.index = 0
        self.editors = {}
        self.current_class = 0

    def load(self, index):
        import cv2
        import numpy as np
        image = self.images[index]
        frame = cv2.imdecode(np.frombuffer(image.read_bytes(), dtype=np.uint8),
                             cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if frame is None:
            raise ValueError(f"图片无法解码：{image.name}")
        height, width = frame.shape[:2]
        if index not in self.editors:
            boxes = []
            suffix = ".xml" if self.label_format == "voc" else ".txt"
            source = self.labels / (image.stem + suffix) if self.labels is not None else None
            target = self.save_dir / (image.stem + ".xml") if self.save_dir else None
            if target is not None and target.is_file():
                source = target
            if source is not None and source.is_file():
                shapes, size = read_annotation(image, source, self.names, self.label_format)
                if size != (width, height):
                    raise ValueError("标注与 OpenCV 解码尺寸不同")
                for shape in shapes:
                    (x1, y1), (x2, y2) = shape.points
                    boxes.append(Box(self.names.index(shape.label), min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))
            self.editors[index] = BoxEditor(width, height, boxes)
            if target is not None and target.is_file():
                self.saved_boxes[index] = list(boxes)
        self.index = index
        self.editor.class_id = self.current_class
        return frame

    @property
    def editor(self):
        return self.editors[self.index]

    @property
    def unsaved_count(self):
        return sum(index not in self.saved_boxes or e.boxes != self.saved_boxes[index]
                   for index, e in self.editors.items())

    def save(self):
        if self.save_dir is None:
            raise ValueError("当前试验入口不保存标签；请从传统机器学习页打开 VOC 标注")
        import shutil
        import time
        import uuid
        e = self.editor
        e.cancel()
        image = self.images[self.index]
        shapes = [Shape(self.names[b.class_id], [(b.x1, b.y1), (b.x2, b.y2)], "box") for b in e.boxes]
        text, _ = annotation_text(image, shapes, (e.width, e.height), self.names, "voc", self.save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        target = self.save_dir / (image.stem + ".xml")
        pending = self.save_dir / (".pending-" + uuid.uuid4().hex + ".xml")
        try:
            pending.write_text(text, encoding="utf-8")
            if target.exists():
                backup = target.with_name(target.name + ".bak-" + time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8])
                shutil.copy2(target, backup)  # 备份失败则不覆盖原 XML。
            pending.replace(target)
        finally:
            pending.unlink(missing_ok=True)
        self.saved_boxes[self.index] = list(e.boxes)
        return target


class OpenCVWindow:
    """HighGUI 鼠标框选；Pillow 仅负责中文文字，不使用 Qt 绘图。"""

    TITLE = "OpenCV Manual Boxes - MEMORY ONLY"
    BG, INK, ACCENT, SELECT = "#F5F0E6", "#263D49", "#1E8A5C", "#C05A2B"

    def __init__(self, session, width=1200, height=760):
        self.session = session
        self.width, self.height = max(800, width), max(540, height)
        self.frame = session.load(0)
        if session.save_dir:
            self.TITLE = "OpenCV Manual Boxes - Pascal VOC XML"
        self.zoom = 1.0
        self.pan = (0.0, 0.0)
        self.panning = None
        self.buttons = []
        self.note = "按 S 保存当前图片的 VOC XML；空框也可保存为已确认背景。未保存的修改在退出后丢弃。" if session.save_dir else "框仅保留在内存；关闭窗口或停止后全部丢弃，不写原图和标签。"
        self.dirty = True
        self.exit_requested = False
        self.exit_armed = False

    def transform(self):
        h, w = self.frame.shape[:2]
        left, top, right, bottom = 16, 104, self.width - 224, self.height - 102
        fit = min((right - left) / w, (bottom - top) / h)
        scale = fit * self.zoom
        px = max(0, (w * scale - (right - left)) / 2)
        py = max(0, (h * scale - (bottom - top)) / 2)
        self.pan = (max(-px, min(px, self.pan[0])), max(-py, min(py, self.pan[1])))
        ox = (left + right - w * scale) / 2 + self.pan[0]
        oy = (top + bottom - h * scale) / 2 + self.pan[1]
        return scale, ox, oy, (left, top, right, bottom)

    def change_image(self, step):
        self.session.editor.cancel()
        target = self.session.index + step
        if 0 <= target < len(self.session.images):
            try:
                frame = self.session.load(target)
            except (ValueError, OSError) as exc:
                self.note = str(exc)
            else:
                self.frame = frame
                self.zoom, self.pan = 1.0, (0.0, 0.0)
                self.note = "已切换图片；返回时可继续编辑本次会话画过的框。"
        self.dirty = True

    def action(self, action):
        e = self.session.editor
        e.cancel()
        if action in ("draw", "select"):
            e.mode = action
            if action == "draw":
                e.selected = None
        elif action == "delete":
            e.delete()
        elif action == "undo":
            e.undo()
        elif action in ("prev", "next"):
            self.change_image(-1 if action == "prev" else 1)
        elif action == "fit":
            self.zoom, self.pan = 1.0, (0.0, 0.0)
        elif action == "save":
            try:
                target = self.session.save()
            except (ValueError, OSError) as exc:
                self.note = "保存失败：" + str(exc)
            else:
                self.note = f"已保存 {target.name} · 尚有 {self.session.unsaved_count} 张未保存；原图片不改动。"
        elif action == "exit":
            if self.exit_armed:
                self.exit_requested = True
            else:
                self.exit_armed = True
                self.note = f"尚有 {self.session.unsaved_count} 张未保存；退出会丢弃这些修改。再按 Q / Esc 确认。" if self.session.save_dir else "关闭后不会保存任何框。确认退出请再按 Q / Esc，或再次点击退出。"
        elif isinstance(action, int):
            self.session.current_class = action
            e.choose_class(action)
        if action != "exit":
            self.exit_armed = False
        self.dirty = True

    def key(self, key):
        actions = {ord("b"): "draw", ord("v"): "select", ord("a"): "prev", ord("d"): "next",
                   ord("z"): "undo", 26: "undo", 8: "delete", 127: "delete", 3014656: "delete",
                   2424832: "prev", 2555904: "next", 65361: "prev", 65363: "next",
                   65535: "delete", ord("0"): "fit", 27: "exit", ord("q"): "exit"}
        if key in actions:
            self.action(actions[key])
        elif key in (ord("s"), 19) and self.session.save_dir:
            self.action("save")
        elif ord("1") <= key <= ord("9") and key - ord("1") < len(self.session.names):
            self.action(key - ord("1"))
        elif key in (ord("["), ord("]")):
            self.action((self.session.current_class + (-1 if key == ord("[") else 1)) % len(self.session.names))

    def mouse(self, event, x, y, flags, _param=None):
        import cv2
        e = self.session.editor
        scale, ox, oy, (left, top, right, bottom) = self.transform()
        inside = left <= x <= right and top <= y <= bottom
        if event == cv2.EVENT_LBUTTONDOWN:
            for rect, action in self.buttons:
                x1, y1, x2, y2 = rect
                if x1 <= x <= x2 and y1 <= y <= y2:
                    self.action(action)
                    return
            if inside and 0 <= (x - ox) / scale <= e.width and 0 <= (y - oy) / scale <= e.height:
                self.exit_armed = False
                e.begin((x - ox) / scale, (y - oy) / scale, 8 / scale)
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.panning:
                sx, sy, px, py = self.panning
                self.pan = (px + x - sx, py + y - sy)
            elif e.gesture:
                e.drag((x - ox) / scale, (y - oy) / scale)
        elif event == cv2.EVENT_LBUTTONUP:
            e.end((x - ox) / scale, (y - oy) / scale)
        elif event == cv2.EVENT_RBUTTONDOWN:
            e.cancel()
            e.mode = "select"
        elif event == cv2.EVENT_MBUTTONDOWN and inside and not e.gesture:
            self.panning = (x, y, *self.pan)
        elif event == cv2.EVENT_MBUTTONUP:
            self.panning = None
        elif event == cv2.EVENT_MOUSEWHEEL and inside and not e.gesture:
            delta = (flags >> 16) & 0xffff
            delta = delta - 65536 if delta >= 32768 else delta
            old_zoom = self.zoom
            self.zoom = max(1.0, min(8.0, self.zoom * (1.25 if delta > 0 else .8)))
            factor = self.zoom / old_zoom
            cx, cy = (left + right) / 2, (top + bottom) / 2
            self.pan = (factor * self.pan[0] + (1 - factor) * (x - cx),
                        factor * self.pan[1] + (1 - factor) * (y - cy))
        self.dirty = True

    def render(self):
        import cv2
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
        font_path = Path("C:/Windows/Fonts/msyh.ttc")
        # Linux/macOS 可通过环境变量提供中文字库；Windows 使用系统微软雅黑。
        import os
        font_path = os.environ.get("OPENCV_ANNOTATION_FONT", str(font_path))
        if not hasattr(self, "font"):
            self.font = ImageFont.truetype(font_path, 16) if Path(font_path).is_file() else ImageFont.load_default()
            self.title_font = ImageFont.truetype(font_path, 23) if Path(font_path).is_file() else self.font
        canvas = Image.new("RGB", (self.width, self.height), self.BG)
        draw = ImageDraw.Draw(canvas)
        e = self.session.editor
        draw.text((16, 10), "人工画框 / OpenCV", fill=self.INK, font=self.title_font)
        draw.text((self.width - 270, 16), f"VOC XML · {self.session.unsaved_count} 张未保存" if self.session.save_dir else "仅本次会话 · 不保存标签", fill=self.SELECT, font=self.font)
        self.buttons = []
        x = 16
        tools = [("画框 B", "draw"), ("选择 V", "select"), ("删除", "delete"), ("撤销 Z", "undo"),
                 ("上一张 A", "prev"), ("下一张 D", "next"), ("适应 0", "fit")]
        if self.session.save_dir:
            tools.append(("保存 S", "save"))
        tools.append(("退出 Q", "exit"))
        for title, action in tools:
            width = int(draw.textlength(title, font=self.font)) + 22
            rect = (x, 54, x + width, 90)
            active = action == e.mode
            draw.rounded_rectangle(rect, radius=4, fill=self.ACCENT if active else "#E4E6DB")
            draw.text((x + 11, 61), title, font=self.font, fill="white" if active else self.INK)
            self.buttons.append((rect, action))
            x += width + 8
        scale, ox, oy, (left, top, right, bottom) = self.transform()
        view = np.full((bottom - top, right - left, 3), (32, 24, 16), dtype=np.uint8)
        matrix = np.array([[scale, 0, ox - left], [0, scale, oy - top]], dtype=np.float64)
        cv2.warpAffine(self.frame, matrix, (right - left, bottom - top), dst=view,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=(32, 24, 16))
        for index, box in enumerate(e.boxes):
            p1 = (round(ox - left + box.x1 * scale), round(oy - top + box.y1 * scale))
            p2 = (round(ox - left + box.x2 * scale), round(oy - top + box.y2 * scale))
            color = (43, 90, 192) if index == e.selected else (100, 210, 70)
            cv2.rectangle(view, p1, p2, color, 2)
            if index == e.selected and e.mode == "select":
                for px, py in (p1, p2, (p1[0], p2[1]), (p2[0], p1[1])):
                    cv2.rectangle(view, (px - 4, py - 4), (px + 4, py + 4), color, -1)
        tile = Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB))
        tile_draw = ImageDraw.Draw(tile)
        for index, box in enumerate(e.boxes):
            tx, ty = ox - left + box.x1 * scale, oy - top + box.y1 * scale
            if -10 <= tx < tile.width and -30 <= ty < tile.height:
                text = f"{index + 1} · {self.session.names[box.class_id]}"
                tx, ty = max(0, int(tx)), max(0, int(ty) - 22)
                tw = int(tile_draw.textlength(text, font=self.font))
                tile_draw.rectangle((tx, ty, tx + tw + 8, ty + 24), fill=self.ACCENT)
                tile_draw.text((tx + 4, ty), text, fill="white", font=self.font)
        canvas.paste(tile, (left, top))
        sx = self.width - 208
        draw.text((sx, top), "类别 / 点击切换", fill=self.INK, font=self.font)
        slots = max(1, (bottom - top - 110) // 34)
        start = max(0, min(self.session.current_class - slots // 2, len(self.session.names) - slots))
        for row, index in enumerate(range(start, min(len(self.session.names), start + slots))):
            y = top + 34 + row * 34
            rect = (sx, y, self.width - 16, y + 30)
            active = index == self.session.current_class
            draw.rounded_rectangle(rect, radius=3, fill=self.ACCENT if active else "#E4E6DB")
            # 保留完整类别名在数据中；过长的显示名裁切到面板宽度。
            title = f"#{index} {self.session.names[index]}"
            while draw.textlength(title, font=self.font) > 170 and len(title) > 3:
                title = title[:-2] + "…"
            draw.text((sx + 8, y + 3), title, font=self.font, fill="white" if active else self.INK)
            self.buttons.append((rect, index))
        draw.text((sx, bottom - 68), f"当前图片：{len(e.boxes)} 个框", font=self.font, fill=self.INK)
        selected = str(e.selected + 1) if e.selected is not None else "无"
        draw.text((sx, bottom - 38), f"选中：{selected} / [ ] 切类别", font=self.font, fill=self.INK)
        name = self.session.images[self.session.index].name
        draw.text((16, self.height - 90), f"{self.session.index + 1}/{len(self.session.images)} · {name}"[:95], font=self.font, fill=self.INK)
        draw.text((16, self.height - 62), "画框：左键拖动 / 选择：拖框移动、拖四角缩放 / 滚轮放大、中键平移 / 右键取消并选择", font=self.font, fill=self.INK)
        draw.text((16, self.height - 34), self.note[:95], font=self.font, fill=self.SELECT)
        return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def run_window(options, stop, publish):
    import cv2
    import time
    images, names, labels = validate_options(options)
    width, height = 1200, 760
    try:
        import ctypes
        user32 = ctypes.windll.user32
        width = min(width, user32.GetSystemMetrics(0) - 80)
        height = min(height, user32.GetSystemMetrics(1) - 120)
    except (AttributeError, OSError):
        pass
    session = ManualSession(images, names, labels, options.get("manual_label_format", "yolo_detect"), options.get("manual_save_dir"))
    window = OpenCVWindow(session, width, height)
    last_publish = 0
    try:
        cv2.namedWindow(window.TITLE, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(window.TITLE, window.mouse)
        publish("manual_started", total=len(images))
        while not stop.is_set() and not window.exit_requested:
            if window.dirty:
                cv2.imshow(window.TITLE, window.render())
                window.dirty = False
            key = cv2.waitKeyEx(30)
            try:
                visible = cv2.getWindowProperty(window.TITLE, cv2.WND_PROP_VISIBLE)
            except cv2.error:
                # HighGUI 在标题栏 X 销毁窗口后，部分后端会抛 NULL window。
                break
            if visible < 1:
                break
            if key != -1:
                window.key(key)
            now = time.monotonic()
            if now - last_publish >= 1:
                publish("manual_status", image_name=images[window.session.index].name,
                        index=window.session.index + 1, total=len(images), objects=len(window.session.editor.boxes),
                        saved=len(session.saved_boxes), unsaved=session.unsaved_count, save_dir=str(session.save_dir or ""))
                last_publish = now
    finally:
        cv2.destroyAllWindows()  # 专用子进程，不会关闭其他程序的窗口。
    publish("ended", reason="VOC 标注已结束，已保存 XML 保留，未保存修改丢弃" if session.save_dir else "人工画框已结束 · 未保存标签")


def main():
    import sys
    import threading
    from live_worker import emit, listen_for_stop, read_options
    stop, done = threading.Event(), threading.Event()
    try:
        options = read_options(sys.stdin.fileno())
        thread = threading.Thread(target=listen_for_stop, args=(sys.stdin.fileno(), stop, done), daemon=True)
        thread.start()
        run_window(options, stop, emit)
        return 0
    except Exception as exc:
        emit("error", message=f"OpenCV 人工画框无法运行：{exc}。请检查所选 Python 的 opencv-python / numpy / Pillow（不能是 headless 版）。")
        return 1
    finally:
        done.set()


if __name__ == "__main__":
    raise SystemExit(main())
