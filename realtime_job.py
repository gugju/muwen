"""独立模型进程：JSON 行控制，JPEG 预览，运行期间不自动下载/安装。"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
from pathlib import Path
import queue
import sys
import threading
import time

import realtime_core as rt
import task_jobs

MARKER = "YOLO_LIVE:"


def emit(data):
    print(MARKER + json.dumps(data, ensure_ascii=False), flush=True)


def read_commands(commands, stop):
    for line in sys.stdin:
        try:
            command = json.loads(line)
            if command.get("command") == "stop":
                stop.set()
            commands.put(command)
        except (ValueError, AttributeError):
            stop.set()
            commands.put({"command": "stop"})
    stop.set()
    commands.put({"command": "stop"})


def encode_jpeg(cv2, frame, preview=False):
    if preview:
        height, width = frame.shape[:2]
        scale = min(1, 960 / width, 540 / height)
        if scale < 1:
            frame = cv2.resize(frame, (max(1, int(width * scale)), max(1, int(height * scale))))
    ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85 if preview else 95])
    if not ok:
        raise OSError("检测截图编码失败")
    return buffer.tobytes()


def run_source(model, names, config, stop, send=emit, capture_factory=None):
    import cv2
    kind = config["kind"]
    source = rt.validate_source(kind, config["source"])
    classes = [int(key) for key in config.get("trigger_classes", [])]
    if any(key not in names for key in classes):
        raise ValueError("所选事件类别与已加载模型不匹配，请重新选择类别")
    gate = rt.EventGate(classes, config.get("cooldown", 10))
    conf = float(config.get("conf", 0.25))
    imgsz = int(config.get("imgsz", 640))
    if not math.isfinite(conf) or not 0.01 <= conf <= 1 or not 32 <= imgsz <= 2048:
        raise ValueError("置信度应在 0.01–1，推理尺寸应在 32–2048")
    device = str(config.get("device", "")).strip()
    if not Path(config["output"]).is_dir():
        raise ValueError("请先选择已有事件输出目录")
    if stop.is_set():
        return
    # Windows USB 使用 DirectShow；编号由用户指定，不静默遍历所有摄像头。
    if capture_factory:
        cap = capture_factory(source)
    elif kind == "camera" and os.name == "nt":
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(source)
    store = None
    frame_index = 0
    try:
        if not cap.isOpened():
            raise ValueError("无法打开摄像头/视频；请检查编号、系统摄像头权限、占用或视频编码")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or not 1 <= fps <= 240:
            fps = 25.0
        store = rt.EventStore(config["output"], dict(
            model=config["model"], task=model.task, names=names, kind=kind, source=source,
            conf=conf, imgsz=imgsz, device=device or "auto", source_fps=fps,
            trigger_classes=classes, cooldown_seconds=gate.cooldown,
            count_mode="current_frame"))
        send({"type": "started", "directory": str(store.directory), "source_fps": fps})
        started = time.monotonic()
        preview_at = -math.inf
        while not stop.is_set():
            tick = time.monotonic()
            ok, frame = cap.read()
            if stop.is_set():
                break
            if not ok:
                if kind == "camera" or frame_index == 0:
                    raise OSError("无法读取图像；摄像头可能已断开，或视频没有可解码帧")
                break
            frame_index += 1
            kwargs = dict(conf=conf, imgsz=imgsz, verbose=False, save=False)
            if device:
                kwargs["device"] = device
            results = model.predict(frame, **kwargs)
            if stop.is_set():
                break
            if not results:
                raise ValueError("模型未返回该帧检测结果")
            result = results[0]
            detections = []
            boxes = result.boxes
            if boxes is not None:
                for cls, confidence, xyxy in zip(boxes.cls.cpu().tolist(),
                                                boxes.conf.cpu().tolist(), boxes.xyxy.cpu().tolist()):
                    detections.append({"class_id": int(cls), "confidence": float(confidence),
                                       "xyxy": [float(coord) for coord in xyxy]})
            counts = rt.summarize_detections(detections, names)
            annotated = result.plot(pil=False)
            now = time.monotonic()
            source_seconds = (frame_index - 1) / fps if kind == "video" else now - started
            due = gate.due(counts, now)
            if due:
                record = store.save(encode_jpeg(cv2, annotated), classes=due, counts=counts,
                                    detections=detections, frame_index=frame_index,
                                    source_seconds=source_seconds)
                gate.commit(due, now)
                send({"type": "event", "record": record})
            # 预览有界 10 FPS，不为显示堆积所有检测帧。
            if now - preview_at >= 0.1:
                send({"type": "frame", "jpeg": base64.b64encode(
                    encode_jpeg(cv2, annotated, preview=True)).decode("ascii"),
                    "counts": counts, "frame_index": frame_index,
                    "source_seconds": source_seconds, "fps": 1 / max(0.001, now - tick),
                    "trigger_active": any(counts.get(str(key), 0) for key in classes)})
                preview_at = now
            if kind == "video":
                stop.wait(max(0, 1 / fps - (time.monotonic() - tick)))
        send({"type": "ended", "frames": frame_index,
              "reason": "stopped" if stop.is_set() else "video_end_or_read_end"})
    finally:
        cap.release()


@task_jobs.offline_job
def serve(model_path):
    import tool_core as core
    model_path = task_jobs.local_model_path(model_path)
    if Path(model_path).suffix.lower() != ".pt":
        raise ValueError("首版请使用可信来源的本地 .pt 检测/SEG 权重")
    model = core._load_yolo(model_path)
    if model.task not in ("detect", "segment"):
        raise ValueError(f"当前不支持 {model.task} 模型，请选择检测或 SEG 权重")
    names = rt.normalize_names(model.names)
    stop = threading.Event()
    commands = queue.Queue()
    threading.Thread(target=read_commands, args=(commands, stop), daemon=True).start()
    emit({"type": "ready", "names": names, "task": model.task, "model": model_path})
    command = commands.get()
    if command.get("command") != "start" or stop.is_set():
        return
    config = dict(command["config"], model=model_path)
    run_source(model, names, config, stop)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    try:
        serve(args.model)
        return 0
    except Exception as exc:
        emit({"type": "error", "message": str(exc)})
        return 2


if __name__ == "__main__":
    sys.exit(main())
