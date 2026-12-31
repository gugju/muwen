"""所选训练环境中的本地模型/USB/视频推理进程，JSON 行协议与 Qt 解耦。"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import json
import math
import os
import re
from pathlib import Path
import sys
import tempfile
import threading
import time

from live_events import AppearanceRule, EventStore, frame_counts

MARKER = "YOLO_LIVE:"


def emit(kind, **data):
    print(MARKER + json.dumps(dict(type=kind, **data), ensure_ascii=False, allow_nan=False), flush=True)


def read_options(fd):
    """只消费首行；不让 TextIOWrapper 预取随后同批发送的 stop 命令。"""
    line = bytearray()
    while len(line) <= 1024 * 1024:
        chunk = os.read(fd, 1)
        if not chunk:
            raise ValueError("未收到完整推理配置")
        if chunk == b"\n":
            return json.loads(line.decode("utf-8"))
        line.extend(chunk)
    raise ValueError("推理配置超过上限")


def listen_for_stop(fd, stop, done):
    """管道有数据才读取，避免 Windows CRT 阻塞读锁与原生库加载冲突。"""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            import msvcrt
            peek = ctypes.WinDLL("kernel32", use_last_error=True).PeekNamedPipe
            peek.argtypes = [wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
                             ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD),
                             ctypes.POINTER(wintypes.DWORD)]
            peek.restype = wintypes.BOOL
            handle = msvcrt.get_osfhandle(fd)
        else:
            import select
        pending = b""
        while not done.is_set() and not stop.is_set():
            if os.name == "nt":
                available = wintypes.DWORD()
                if not peek(handle, None, 0, None, ctypes.byref(available), None):
                    stop.set()  # 控制端已关闭，不能继续占用摄像头。
                    return
                size = min(available.value, 4096)
            else:
                size = 4096 if select.select([fd], [], [], 0)[0] else 0
            if not size:
                done.wait(0.05)
                continue
            chunk = os.read(fd, size)
            if not chunk:
                stop.set()
                return
            pending += chunk
            while b"\n" in pending:
                line, pending = pending.split(b"\n", 1)
                if line.strip() == b"stop":
                    stop.set()
                    return
            if len(pending) > 4096:
                stop.set()
                return
    except OSError:
        stop.set()


def model_signature(path):
    path = Path(path).resolve()
    if path.suffix.lower() not in (".pt", ".onnx") or not path.is_file():
        raise ValueError("请选择本地可信来源的 .pt 或部署包中的 model.onnx")
    extra = {}
    if path.suffix.lower() == ".onnx":
        from native_runtime import bundle_info
        info, extra["manifest"] = bundle_info(path)
        extra["imgsz"] = info["input"][-1]
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns, **extra}


def validate_options(options):
    signature = model_signature(options.get("model", ""))
    if options.get("expected_signature") and signature != options["expected_signature"]:
        raise ValueError("模型文件已改变，请重新读取模型类别")
    if options.get("source_kind") == "camera":
        source = options.get("camera", 0)
        if isinstance(source, bool) or not isinstance(source, int) or not 0 <= source <= 99:
            raise ValueError("USB 摄像头编号必须是 0–99 的整数")
    elif options.get("source_kind") == "video":
        source = Path(options.get("video", "")).expanduser()
        if not source.is_file():
            raise ValueError("本地视频不存在；首版不接受 URL/网络视频流")
        source = str(source.resolve())
    else:
        raise ValueError("仅支持 USB 摄像头和本地视频")
    conf = options.get("conf", 0.25)
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not math.isfinite(conf) or not 0 < conf <= 1:
        raise ValueError("置信度必须在 0 到 1 之间")
    size = options.get("imgsz", 640)
    if isinstance(size, bool) or not isinstance(size, int) or not 32 <= size <= 2048:
        raise ValueError("推理尺寸必须是 32–2048 的整数")
    if signature.get("imgsz", size) != size:
        raise ValueError(f"ONNX 输入边长固定为 {signature['imgsz']}，请重新读取模型类别")
    cooldown = options.get("cooldown", 10.0)
    if isinstance(cooldown, bool) or not isinstance(cooldown, (int, float)) or not math.isfinite(cooldown) or cooldown < 0:
        raise ValueError("事件间隔必须为非负秒数")
    device = options.get("device", "").strip()
    if "manifest" in signature:
        if device and not re.fullmatch(r"cpu|auto|[0-9]{1,3}|(?:cuda|tensorrt):(?:0|[1-9][0-9]{0,2})", device):
            raise ValueError("ONNX 设备请选择自动、CPU、CUDA 或 TensorRT")
    elif device and device != "cpu" and not device.isdecimal():
        raise ValueError("设备请留空自动、填写 cpu 或单个 GPU 编号")
    if not options.get("output", "").strip():
        raise ValueError("请指定事件保存目录")
    return signature, source


def describe_model(model, signature):
    if model.task not in ("detect", "segment"):
        raise ValueError(f"模型实际任务是 {model.task}，首版仅支持检测/SEG 的目标计数")
    raw = model.names
    names = dict(enumerate(raw)) if isinstance(raw, list) else raw
    return dict(signature=signature, task=model.task, names={str(k): str(v) for k, v in names.items()})


def detections_from_result(result):
    if result.boxes is None:
        return []
    xyxy = result.boxes.xyxy.cpu().tolist()
    classes = result.boxes.cls.cpu().tolist()
    confidences = result.boxes.conf.cpu().tolist()
    return [dict(class_id=int(cls), confidence=float(conf), xyxy=list(map(float, box)))
            for box, cls, conf in zip(xyxy, classes, confidences)]


def annotate(frame, detections, selected):
    import cv2
    canvas = frame.copy()
    for item in detections:
        x1, y1, x2, y2 = map(round, item["xyxy"])
        color = (70, 80, 230) if item["class_id"] in selected else (80, 200, 90)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        # ASCII id 避免依赖字体下载；完整中文类别名在 UI 与事件 JSON 展示。
        cv2.putText(canvas, f'#{item["class_id"]} {item["confidence"]:.2f}',
                    (max(0, x1), max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return canvas


def encode_jpeg(frame, max_width=None):
    import cv2
    if max_width and frame.shape[1] > max_width:
        ratio = max_width / frame.shape[1]
        frame = cv2.resize(frame, (max_width, max(1, round(frame.shape[0] * ratio))))
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("截图编码失败")
    return data.tobytes()


def run_detection(model, options, metadata, stop, *, capture=None, publish=emit):
    """采集与推理循环；可注入真实/模拟采集，测试与 GUI 使用同一入口。"""
    import cv2
    signature, source = validate_options(options)
    if signature != metadata["signature"]:
        raise ValueError("模型文件已改变，请重新读取模型类别")
    selected = set(options.get("event_classes", []))
    if any(isinstance(k, bool) or not isinstance(k, int) or str(k) not in metadata["names"] for k in selected):
        raise ValueError("事件类别不在模型类别表中，请重新读取并选择")
    rule = AppearanceRule(selected, options.get("cooldown", 10.0))
    video = options["source_kind"] == "video"
    cap = capture
    store = None
    try:
        if cap is None:
            cap = cv2.VideoCapture(source, cv2.CAP_DSHOW) if not video and os.name == "nt" else cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError("无法打开本地视频" if video else "无法打开 USB 摄像头；请检查编号、权限及是否被其他应用占用")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0 or fps > 240:
            fps = 25.0
        session = dict(model=signature, task=metadata["task"], names=metadata["names"],
                       source_kind=options["source_kind"], source=source, conf=options["conf"],
                       imgsz=options["imgsz"], device=metadata.get("engine", options.get("device", "")),
                       cache=metadata.get("cache", "off"),
                       event_classes=sorted(selected), cooldown=rule.cooldown, release=rule.release,
                       started_at=datetime.now(timezone.utc).astimezone().isoformat())
        store = EventStore(options["output"], session)
        publish("started", session_dir=str(store.path), source_fps=fps, **metadata)
        start = time.monotonic()
        frame_index = 0
        last_preview = -math.inf
        pending_frame = None
        def send_preview(canvas, details):
            jpeg = base64.b64encode(encode_jpeg(canvas, 1280)).decode("ascii")
            publish("frame", jpeg=jpeg, **details)

        clock = 0.0
        while not stop.is_set():
            # 本地视频按源帧率顺序播放；推理慢时减速，不丢帧，不做累计计数。
            if video and stop.wait(max(0, frame_index / fps - (time.monotonic() - start))):
                break
            ok, frame = cap.read()
            if not ok:
                if video:
                    if frame_index == 0:
                        raise RuntimeError("视频没有可解码的画面；请检查文件内容/编码，或转换为 MP4/AVI 后重试")
                    if pending_frame is not None:
                        send_preview(*pending_frame)
                    publish("ended", reason="视频播放结束", frames=frame_index, session_dir=str(store.path))
                    return
                raise RuntimeError("摄像头读取中断；请检查连接后重新开始")
            frame_index += 1
            if video:
                pos = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                clock = max(clock, (frame_index - 1) / fps, pos if math.isfinite(pos) and pos > 0 else 0)
            else:
                clock = time.monotonic() - start
            kwargs = dict(conf=options["conf"], imgsz=options["imgsz"], verbose=False, save=False)
            if options.get("device", "").strip():
                kwargs["device"] = options["device"].strip()
            if "manifest" in signature:
                detections = model.detect(frame)
            else:
                results = model.predict(frame, **kwargs)
                detections = detections_from_result(results[0])
            if stop.is_set():
                break
            counts = frame_counts(detections, metadata["names"])
            canvas = annotate(frame, detections, selected)
            triggered = rule.update(counts, clock)
            if triggered:
                record = dict(timestamp=datetime.now(timezone.utc).astimezone().isoformat(),
                              rule="selected_class_appearance", triggered_classes=triggered,
                              triggered_names=[metadata["names"][str(k)] for k in triggered],
                              counts=counts, detections=detections, frame_index=frame_index,
                              source_seconds=round(clock, 3), source_kind=options["source_kind"],
                              source=source, model=signature, conf=options["conf"])
                saved = store.save(encode_jpeg(canvas), record)
                publish("event", record=saved)
            now = time.monotonic()
            details = dict(counts=counts, frame_index=frame_index, source_seconds=round(clock, 3),
                           fps=round(frame_index / max(0.001, now - start), 1))
            pending_frame = (canvas, details)
            if now - last_preview >= 0.1:
                send_preview(*pending_frame)
                pending_frame = None
                last_preview = now
        if pending_frame is not None:
            send_preview(*pending_frame)
        publish("ended", reason="已停止", frames=frame_index, session_dir=str(store.path))
    finally:
        if cap is not None:
            cap.release()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("inspect", "run", "annotate"), required=True)
    args = parser.parse_args()
    # 首行配置与之后的 stop 命令分离，路径不拼接 shell/命令行。
    try:
        options = read_options(sys.stdin.fileno())
        if not isinstance(options, dict):
            raise ValueError("推理配置必须是 JSON 对象")
        if args.mode == "run":
            validate_options(options)
        elif args.mode == "annotate":
            from image_annotations import validate_options as validate_annotation
            validate_annotation(options)
    except (ValueError, TypeError, AttributeError) as exc:
        emit("error", message="推理配置无效：" + str(exc))
        return 2
    stop = threading.Event()
    listener_done = threading.Event()
    listener = None
    os.environ.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true", DO_NOT_TRACK="1")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    with tempfile.TemporaryDirectory(prefix="yolo_live_cache_") as temp:
        os.environ["YOLO_CONFIG_DIR"] = temp
        os.environ["XDG_CACHE_HOME"] = temp
        try:
            signature = model_signature(options.get("model", ""))
            if args.mode in ("run", "annotate"):
                listener = threading.Thread(target=listen_for_stop,
                                            args=(sys.stdin.fileno(), stop, listener_done), daemon=True)
                listener.start()

            def execute():
                if "manifest" in signature:
                    from native_runtime import LiveOnnx
                    model = LiveOnnx(signature)
                else:
                    from ultralytics import YOLO
                    model = YOLO(signature["path"])
                metadata = describe_model(model, signature)
                if args.mode == "inspect" and "manifest" in signature:
                    from native_runtime import probe_hardware
                    metadata["hardware"] = probe_hardware()
                emit("model", **metadata)
                if args.mode == "run":
                    if "manifest" in signature:
                        try:
                            model.start(options, stop, lambda seconds: emit("warming", seconds=seconds))
                        except RuntimeError:
                            if not stop.is_set():
                                raise
                            emit("ended", reason="已停止", frames=0, session_dir="")
                            return
                        try:
                            if stop.is_set():
                                emit("ended", reason="已停止", frames=0, session_dir="")
                                return
                            metadata.update(engine=model.device, cache=model.cache)
                            run_detection(model, options, metadata, stop)
                        finally:
                            model.close()
                    else:
                        run_detection(model, options, metadata, stop)
                elif args.mode == "annotate":
                    from image_annotations import run_annotation
                    run_annotation(model, options, metadata, stop, publish=emit)

            if "manifest" in signature:
                execute()
            else:
                from task_jobs import offline_job
                offline_job(execute)()
        except Exception as exc:
            emit("error", message=str(exc))
            return 2
        finally:
            listener_done.set()
            if listener is not None:
                listener.join(timeout=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
