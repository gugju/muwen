"""实时检测的规则与事件存储；不依赖 Qt、OpenCV 或模型环境。"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import uuid


def timestamp():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds")


def validate_source(kind, source):
    if kind == "camera":
        try:
            index = int(source)
        except (ValueError, TypeError):
            raise ValueError("USB 摄像头编号必须是非负整数") from None
        if str(index) != str(source).strip() or not 0 <= index <= 99:
            raise ValueError("USB 摄像头编号应在 0–99 之间")
        return index
    if kind == "video":
        path = Path(str(source)).expanduser()
        if not path.is_file():
            raise ValueError("本地视频不存在，请选择视频文件")
        return str(path.resolve())
    raise ValueError("首版只支持 USB 摄像头和本地视频，不接网络视频流")


def normalize_names(names):
    entries = names.items() if isinstance(names, dict) else enumerate(names)
    result = {int(key): str(value) for key, value in entries}
    if not result or any(key < 0 for key in result):
        raise ValueError("模型没有有效类别表")
    return result


def summarize_detections(detections, names):
    """每一帧重新计算，不保存跟踪 ID，不累加历史数量。"""
    counts = {str(key): 0 for key in names}
    for detection in detections:
        key = str(int(detection["class_id"]))
        if key not in counts:
            raise ValueError(f"检测结果包含未知类别 {key}")
        counts[key] += 1
    return counts


class EventGate:
    """指定类别出现即触发；同类别两条记录之间至少间隔 cooldown 秒。"""
    def __init__(self, classes, cooldown=10):
        self.classes = sorted(set(int(key) for key in classes))
        self.cooldown = float(cooldown)
        if not math.isfinite(self.cooldown) or self.cooldown < 1:
            raise ValueError("重复记录间隔至少为 1 秒")
        self.last_saved = {}

    def due(self, counts, now):
        return [key for key in self.classes if counts.get(str(key), 0) > 0
                and now - self.last_saved.get(key, -math.inf) >= self.cooldown]

    def commit(self, classes, now):
        for key in classes:
            self.last_saved[key] = now


class EventStore:
    """每次运行独立目录；截图+单事件 JSON 为主记录，JSONL 为索引。"""
    def __init__(self, output, metadata):
        base = Path(output).expanduser().resolve()
        if not base.is_dir():
            raise ValueError("事件输出目录不存在，请先选择已有目录")
        self.session_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
        self.directory = base / ("session-" + self.session_id)
        self.directory.mkdir()
        self.metadata = dict(metadata, session_id=self.session_id, started_at=timestamp())
        self._write_json(self.directory / "session.json", self.metadata)

    @staticmethod
    def _write_json(path, data):
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(path)

    def save(self, jpeg, *, classes, counts, detections, frame_index, source_seconds):
        if shutil.disk_usage(self.directory).free < 100 * 1024**2:
            raise OSError("剩余磁盘空间不足 100 MiB，已停止检测，避免事件留档失败")
        event_id = uuid.uuid4().hex
        image = self.directory / (event_id + ".jpg")
        record = dict(self.metadata, event_id=event_id, time=timestamp(),
                      trigger_classes=classes, counts=counts, detections=detections,
                      frame_index=frame_index, source_seconds=source_seconds,
                      screenshot=str(image), rule="specified_class_present")
        temp = image.with_suffix(".jpg.tmp")
        temp.write_bytes(jpeg)
        temp.replace(image)
        record_path = self.directory / (event_id + ".json")
        self._write_json(record_path, record)
        with (self.directory / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
        return record
