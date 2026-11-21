"""当前帧计数、出现事件规则和本地事件存储；不依赖 Qt/torch/cv2。"""
from __future__ import annotations

from collections import Counter
from datetime import datetime
import json
import math
import os
from pathlib import Path
import uuid


def frame_counts(detections, names):
    counts = Counter(int(item["class_id"]) for item in detections)
    return {str(key): counts.get(int(key), 0) for key in names}


class AppearanceRule:
    """首次出现触发；消失 release 秒后重新布防，且遵守每类 cooldown。"""

    def __init__(self, selected, cooldown=10.0, release=1.0):
        if not math.isfinite(cooldown) or cooldown < 0 or not math.isfinite(release) or release <= 0:
            raise ValueError("事件间隔必须非负，消失重置时间必须大于零")
        self.selected = set(map(int, selected))
        self.cooldown, self.release = cooldown, release
        self.absent_since = {}
        self.last_event = {}
        self.armed = set(self.selected)

    def update(self, counts, now):
        triggered = []
        for key in sorted(self.selected):
            if counts.get(str(key), 0) > 0:
                absent = self.absent_since.pop(key, None)
                if absent is not None and now - absent >= self.release:
                    self.armed.add(key)
                if key in self.armed and now - self.last_event.get(key, -math.inf) >= self.cooldown:
                    triggered.append(key)
                    self.last_event[key] = now
                    self.armed.discard(key)
            else:
                # 必须实际观测到缺席；相邻正检出帧隔得久不代表目标消失。
                absent = self.absent_since.setdefault(key, now)
                if now - absent >= self.release:
                    self.armed.add(key)
        return triggered


class EventStore:
    """一个检测会话一目录；完整事件目录提交后，才向调用者报告保存成功。"""

    def __init__(self, output, session):
        parent = Path(output).expanduser().resolve()
        parent.mkdir(parents=True, exist_ok=True)
        name = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:10]
        self.path = parent / name
        self.path.mkdir()
        self.session = dict(session)
        self._write_json(self.path / "session.json", self.session)

    @staticmethod
    def _write_json(path, data):
        with path.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())

    def save(self, jpeg, record):
        if not jpeg:
            raise ValueError("事件截图不能为空")
        token = uuid.uuid4().hex
        staged = self.path / (".pending-" + token)
        dest = self.path / token
        staged.mkdir()
        data = dict(record, event_id=token, session_dir=str(self.path),
                    screenshot=str(dest / "snapshot.jpg"), record_path=str(dest / "event.json"))
        # 写入失败时保留 .pending 供诊断，不把半成品宣称为已保存事件。
        with (staged / "snapshot.jpg").open("xb") as stream:
            stream.write(jpeg)
            stream.flush()
            os.fsync(stream.fileno())
        self._write_json(staged / "event.json", data)
        staged.rename(dest)
        # event.json 是完整记录；JSONL 是便于检索的会话索引。
        with (self.path / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        return data
