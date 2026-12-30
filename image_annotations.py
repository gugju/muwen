"""本地图片自动标注；GUI 可做轻量校验，重型依赖仅在工作进程加载。"""
from __future__ import annotations

import base64
from datetime import datetime
import json
import math
from pathlib import Path
import tempfile
import time
import uuid

from annotation_io import IMAGE_EXTS, Shape, annotation_text, images_in


def validate_options(options):
    from live_worker import model_signature
    signature = model_signature(options.get("model", ""))
    if "manifest" in signature:
        raise ValueError("ONNX 支持视频与摄像头，图片自动标注请选择 .pt 权重")
    if options.get("expected_signature") and signature != options["expected_signature"]:
        raise ValueError("模型文件已改变，请重新读取模型类别")
    source = Path(options.get("image_source", "")).resolve()
    if options.get("source_kind") == "image":
        if not source.is_file() or source.suffix.lower() not in IMAGE_EXTS:
            raise ValueError("请选择本地 JPG / JPEG / PNG 图片")
        images = [source]
    elif options.get("source_kind") == "image_folder":
        images = images_in(source)
    else:
        raise ValueError("请选择单张图片或图片文件夹")
    if not images:
        raise ValueError("文件夹中没有 JPG / JPEG / PNG 图片；请选择具体图片目录，不递归子目录")
    conf = options.get("conf", 0.25)
    size = options.get("imgsz", 640)
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not math.isfinite(conf) or not 0 < conf <= 1:
        raise ValueError("置信度必须在 0 到 1 之间")
    if isinstance(size, bool) or not isinstance(size, int) or not 32 <= size <= 2048:
        raise ValueError("推理尺寸必须是 32–2048 的整数")
    device = options.get("device", "").strip()
    if device and device != "cpu" and not device.isdecimal():
        raise ValueError("设备请留空自动、填写 cpu 或单个 GPU 编号")
    selected = options.get("annotation_classes")
    if not isinstance(selected, list) or not selected or any(isinstance(k, bool) or not isinstance(k, int) or k < 0 for k in selected):
        raise ValueError("请至少勾选一个需要标注的模型类别")
    if not options.get("annotation_output", "").strip():
        raise ValueError("请选择图片标注输出目录")
    output = Path(options["annotation_output"]).resolve()
    if output.exists() and not output.is_dir():
        raise ValueError("标注输出位置不是目录")
    return signature, images, output


def result_shapes(result, task, names, selected):
    """严格保持模型类别编号；SEG 必须有与每个框对应的真实 mask。"""
    from live_worker import detections_from_result
    detections = detections_from_result(result)
    if result.boxes is not None and not (len(result.boxes.xyxy) == len(result.boxes.cls) == len(result.boxes.conf)):
        raise ValueError("模型返回的框、类别、置信度数量不一致")
    if result.boxes is not None and any(not math.isfinite(k) or k != int(k) for k in result.boxes.cls.cpu().tolist()):
        raise ValueError("模型返回的类别编号不是整数")
    polygons = []
    if task == "segment" and detections:
        if result.masks is None or len(result.masks.xy) != len(detections):
            raise ValueError("SEG 模型没有返回完整真实轮廓；不会用矩形伪造 SEG 标签")
        polygons = result.masks.xy
    shapes, kept = [], []
    for index, item in enumerate(detections):
        cls = item["class_id"]
        if not 0 <= cls < len(names) or not math.isfinite(item["confidence"]) or not 0 <= item["confidence"] <= 1:
            raise ValueError("模型返回的类别/置信度无效")
        if cls not in selected:
            continue
        if task == "segment":
            points = polygons[index].tolist() if hasattr(polygons[index], "tolist") else polygons[index]
            shapes.append(Shape(names[cls], [(float(x), float(y)) for x, y in points], "polygon"))
        else:
            x1, y1, x2, y2 = item["xyxy"]
            shapes.append(Shape(names[cls], [(x1, y1), (x2, y2)], "box"))
        kept.append(item)
    return shapes, kept


def save_report(session, report):
    # 崩溃/强制停止时至少保留上一份完整报告。
    pending = session / "report.pending.json"
    pending.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(session / "report.json")


def run_annotation(model, options, metadata, stop, *, publish):
    import cv2
    import numpy as np
    from live_worker import annotate, encode_jpeg
    from live_events import frame_counts

    signature, images, output = validate_options(options)
    if signature != metadata["signature"]:
        raise ValueError("模型文件已改变，请重新读取模型类别")
    raw_names = metadata["names"]
    if metadata["task"] not in ("detect", "segment") or set(raw_names) != {str(i) for i in range(len(raw_names))}:
        raise ValueError("标注要求检测/SEG 模型及从 0 连续编号的类别表")
    names = [raw_names[str(i)] for i in range(len(raw_names))]
    if any(not isinstance(n, str) or not n.strip() or n != n.strip() or "\n" in n or "\r" in n for n in names) or len(set(names)) != len(names):
        raise ValueError("模型类别名不能为空、重复或包含换行；无法生成可微调的类别表")
    selected = set(options["annotation_classes"])
    if any(k >= len(names) for k in selected):
        raise ValueError("所选标注类别不在当前模型类别表中")
    output.mkdir(parents=True, exist_ok=True)
    session = output / ("auto-label-" + time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8])
    session.mkdir()
    for subdir in ("images", "labels", "previews"):
        (session / subdir).mkdir()
    (session / "classes.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    report = dict(status="running", model=signature, task=metadata["task"], names=raw_names,
                  source_kind=options["source_kind"], source=str(Path(options["image_source"]).resolve()),
                  conf=options.get("conf", 0.25), imgsz=options.get("imgsz", 640), device=options.get("device", ""),
                  annotation_classes=sorted(selected), started_at=datetime.now().astimezone().isoformat(),
                  total=len(images), processed=0, saved=0, empty=0, failed=0, records=[])
    save_report(session, report)
    publish("annotation_started", session_dir=str(session), total=len(images), task=metadata["task"])
    kwargs = dict(conf=report["conf"], imgsz=report["imgsz"], classes=sorted(selected), verbose=False, save=False)
    if report["device"]:
        kwargs["device"] = report["device"]
    try:
        for index, image in enumerate(images, 1):
            if stop.is_set():
                break
            record = dict(index=index, source=str(image), image_name=image.name, status="failed", objects=0)
            preview_message = None
            try:
                original = image.read_bytes()
                # 标签与复制出的原图使用相同像素坐标，不隐式旋转 EXIF。
                frame = cv2.imdecode(np.frombuffer(original, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
                if frame is None:
                    raise ValueError("图片无法解码，请检查文件是否损坏")
                results = model.predict(frame, **kwargs)
                if stop.is_set():
                    break
                if len(results) != 1:
                    raise ValueError("单图推理未返回唯一结果")
                shapes, detections = result_shapes(results[0], metadata["task"], names, selected)
                height, width = frame.shape[:2]
                target = "yolo_segment" if metadata["task"] == "segment" else "yolo_detect"
                text, _ = annotation_text(image, shapes, (width, height), names, target, session / "labels")
                canvas = annotate(frame, detections, selected)
                if metadata["task"] == "segment":
                    for shape in shapes:
                        cv2.polylines(canvas, [np.array(shape.points, dtype=np.int32)], True, (80, 200, 90), 2)
                scale = min(1.0, 1280 / max(canvas.shape[:2]))
                if scale < 1:
                    canvas = cv2.resize(canvas, (max(1, round(width * scale)), max(1, round(height * scale))))
                preview = encode_jpeg(canvas)
                # 每张图三份文件先完成暂存，失败时回滚该图，不留下可训练的半套结果。
                destinations = [session / "images" / image.name, session / "labels" / (image.stem + ".txt"),
                                session / "previews" / (image.stem + ".jpg")]
                committed = []
                with tempfile.TemporaryDirectory(prefix=".pending-", dir=session) as pending:
                    staged = [Path(pending) / str(i) for i in range(3)]
                    staged[0].write_bytes(original)
                    staged[1].write_text(text, encoding="utf-8")
                    staged[2].write_bytes(preview)
                    try:
                        for src, dst in zip(staged, destinations):
                            src.replace(dst)
                            committed.append(dst)
                    except Exception:
                        for dst in committed:
                            dst.unlink(missing_ok=True)
                        raise
                record.update(status="saved" if shapes else "empty", objects=len(shapes),
                              min_confidence=min((d["confidence"] for d in detections), default=None),
                              image=str(destinations[0]), label=str(destinations[1]), preview=str(destinations[2]))
                report["saved"] += 1
                report["empty"] += int(not shapes)
                preview_message = dict(jpeg=base64.b64encode(preview).decode("ascii"),
                                       counts=frame_counts(detections, raw_names), frame_index=index,
                                       source_seconds=0, fps=0, image_name=image.name, image_total=len(images))
            except Exception as exc:
                record["error"] = str(exc)[:2000]
                report["failed"] += 1
            report["processed"] += 1
            report["records"].append(record)
            save_report(session, report)
            if preview_message:
                publish("frame", **preview_message)
            publish("image_result", record=record, total=len(images), processed=report["processed"],
                    saved=report["saved"], empty=report["empty"], failed=report["failed"])
    except Exception:
        report["status"] = "error"
        save_report(session, report)
        raise
    report["status"] = "stopped" if stop.is_set() else ("completed_with_errors" if report["failed"] else "completed")
    report["ended_at"] = datetime.now().astimezone().isoformat()
    save_report(session, report)
    reason = "标注已停止（保留已完成结果）" if stop.is_set() else ("图片标注完成（部分失败）" if report["failed"] else "图片标注完成")
    publish("ended", reason=reason, session_dir=str(session), processed=report["processed"], saved=report["saved"],
            empty=report["empty"], failed=report["failed"], total=len(images))
    return session
