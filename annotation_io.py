"""检测/实例分割标注转换。仅按真实轮廓生成 SEG，不把检测框伪装成 mask。

所有坐标在内部使用图片像素坐标；源标注保留，训练使用独立副本。
"""
from __future__ import annotations

import json
import math
import vision_backend
import os
import shutil
import time
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from product_info import APP_DISPLAY_NAME

FORMATS = {
    "auto": "自动识别（YOLO / VOC / Labelme）",
    "yolo_detect": "YOLO 检测 TXT",
    "yolo_segment": "YOLO SEG TXT",
    "voc": "Pascal VOC XML（检测框）",
    "labelme": "Labelme JSON（框 / 多边形）",
}
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


class AnnotationError(ValueError):
    pass


@dataclass
class Shape:
    label: str
    points: list[tuple[float, float]]
    kind: str  # box / polygon


def images_in(directory):
    directory = Path(directory)
    if not directory.is_dir():
        raise AnnotationError(f"图片目录不存在: {directory}")
    images = sorted(p for p in directory.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    stems = [p.stem.casefold() for p in images]
    if len(stems) != len(set(stems)):
        raise AnnotationError("图片存在同名不同扩展名，无法唯一对应标签，请先重命名")
    return images


def image_size(path):
    # 延迟导入，命令行/GUI 均不加载 torch 或 cv2。
    from PIL import Image
    try:
        with Image.open(path) as image:
            width, height = image.size
    except Exception as exc:
        raise AnnotationError(f"无法读取图片尺寸: {path}: {exc}") from exc
    if width <= 0 or height <= 0:
        raise AnnotationError(f"图片尺寸非法: {path}")
    return width, height


def class_names(values):
    names = [str(n).strip() for n in values if str(n).strip()]
    if not names or len(names) != len(set(names)):
        raise AnnotationError("类别表不能为空，且类别名不能重复")
    return names


def source_for(image, label_dir, source_format="auto"):
    image, label_dir = Path(image), Path(label_dir)
    extensions = {"yolo_detect": [".txt"], "yolo_segment": [".txt"],
                  "voc": [".xml"], "labelme": [".json"],
                  "auto": [".txt", ".xml", ".json"]}
    if source_format not in extensions:
        raise AnnotationError(f"不支持的源格式: {source_format}")
    candidates = [label_dir / (image.stem + ext)
                  for ext in extensions[source_format]]
    candidates = [p for p in candidates if p.is_file()]
    # 外部工具编辑后的最新文件优先；不拿旧 TXT 覆盖新 JSON/XML。
    return max(candidates, key=lambda p: (p.stat().st_mtime_ns,
                                          p.suffix == ".json")) if candidates else None


def _check(shape, width, height, names):
    if shape.label not in names:
        raise AnnotationError(f"未知类别 {shape.label!r}，请先统一 classes.txt")
    if shape.kind not in ("box", "polygon"):
        raise AnnotationError(f"不支持的轮廓类型: {shape.kind}")
    if len(shape.points) < (3 if shape.kind == "polygon" else 2):
        raise AnnotationError("轮廓点不足（多边形至少三个顶点）")
    if shape.kind == "box" and len(shape.points) != 2:
        raise AnnotationError("矩形必须恰好有两个对角点")
    for x, y in shape.points:
        if not math.isfinite(x) or not math.isfinite(y):
            raise AnnotationError("坐标包含 NaN / Inf")
        if x < -1e-5 or y < -1e-5 or x > width + 1e-5 or y > height + 1e-5:
            raise AnnotationError(f"坐标越出图片边界: ({x:g}, {y:g}) / {width}×{height}")
    if shape.kind == "polygon":
        pts = shape.points
        area2 = abs(sum(x * pts[(i + 1) % len(pts)][1] -
                        y * pts[(i + 1) % len(pts)][0]
                        for i, (x, y) in enumerate(pts)))
        if area2 <= 1e-8:
            raise AnnotationError("多边形面积为零，请检查重复点或错误轮廓")
    else:
        x0, y0, x1, y1 = bounds(shape)
        if x1 <= x0 or y1 <= y0:
            raise AnnotationError("矩形宽高必须大于零")


def bounds(shape):
    xs, ys = zip(*shape.points)
    return min(xs), min(ys), max(xs), max(ys)


def read_annotation(image, source, names, source_format="auto", *, verified_size=None):
    names = class_names(names)
    width, height = verified_size or image_size(image)
    source = Path(source)
    shapes = []
    try:
        if source.suffix.lower() == ".txt":
            for lineno, line in enumerate(source.read_text(encoding="utf-8-sig").splitlines(), 1):
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                cls, coords = vision_backend.label(line)
                if not 0 <= cls < len(names):
                    raise AnnotationError(f"第 {lineno} 行类别编号越界: {cls}")
                if any(not math.isfinite(v) or v < 0 or v > 1 for v in coords):
                    raise AnnotationError(f"第 {lineno} 行坐标必须为 0~1 的有限数值")
                if len(coords) == 4:
                    if source_format == "yolo_segment":
                        raise AnnotationError("检测框 TXT 不能作为 SEG 标签")
                    cx, cy, w, h = coords
                    normalized = [(cx - w / 2, cy - h / 2), (cx + w / 2, cy + h / 2)]
                    # Ultralytics save_txt 使用有限有效数字，边缘框可能有 1e-6
                    # 以内的舍入外溢；只修正这种误差，真实越界仍报错。
                    if any(v < -1e-6 or v > 1 + 1e-6 for point in normalized for v in point):
                        raise AnnotationError(f"第 {lineno} 行矩形边界越出图片")
                    pts = [(max(0.0, min(1.0, x)) * width,
                            max(0.0, min(1.0, y)) * height) for x, y in normalized]
                    shapes.append(Shape(names[cls], pts, "box"))
                elif len(coords) >= 6 and len(coords) % 2 == 0:
                    if source_format == "yolo_detect":
                        raise AnnotationError("多边形 TXT 不是 YOLO 检测格式，请选 SEG 或自动识别")
                    pts = [(coords[i] * width, coords[i + 1] * height)
                           for i in range(0, len(coords), 2)]
                    shapes.append(Shape(names[cls], pts, "polygon"))
                else:
                    raise AnnotationError(f"第 {lineno} 行格式错误：框需要4个坐标，多边形需要至少6个")
        elif source.suffix.lower() == ".json":
            data = json.loads(source.read_text(encoding="utf-8-sig"))
            if (data.get("imageWidth"), data.get("imageHeight")) != (width, height):
                raise AnnotationError("Labelme JSON 的图片尺寸与实际图片不一致")
            groups = set()
            for item in data.get("shapes", []):
                group = item.get("group_id")
                if group is not None:
                    if group in groups:
                        raise AnnotationError("同一 group_id 的多轮廓/孔洞暂不支持，不能无损转 YOLO SEG")
                    groups.add(group)
                kind = item.get("shape_type", "polygon")
                if kind not in ("rectangle", "polygon"):
                    raise AnnotationError(f"暂不支持 Labelme {kind}，请使用矩形或多边形")
                pts = [(float(x), float(y)) for x, y in item["points"]]
                shapes.append(Shape(item["label"], pts,
                                    "box" if kind == "rectangle" else "polygon"))
        elif source.suffix.lower() == ".xml":
            root = ET.parse(source).getroot()
            if (int(root.findtext("size/width", "0")),
                    int(root.findtext("size/height", "0"))) != (width, height):
                raise AnnotationError("VOC XML 的图片尺寸与实际图片不一致")
            for item in root.findall("object"):
                b = item.find("bndbox")
                if b is None:
                    raise AnnotationError("VOC object 缺少 bndbox")
                pts = [(float(b.findtext("xmin")), float(b.findtext("ymin"))),
                       (float(b.findtext("xmax")), float(b.findtext("ymax")))]
                shapes.append(Shape(item.findtext("name", ""), pts, "box"))
        else:
            raise AnnotationError(f"不支持的文件扩展名: {source.suffix}")
        for shape in shapes:
            _check(shape, width, height, names)
    except AnnotationError as exc:
        raise AnnotationError(f"{source.name}: {exc}") from exc
    except (ValueError, TypeError, KeyError, OSError, ET.ParseError) as exc:
        raise AnnotationError(f"{source.name}: 无法解析标注: {exc}") from exc
    return shapes, (width, height)


def annotation_text(image, shapes, size, names, target_format, output_dir):
    width, height = size
    for shape in shapes:
        _check(shape, width, height, names)
    if target_format == "yolo_segment" and any(s.kind != "polygon" for s in shapes):
        raise AnnotationError("SEG 需要真实多边形轮廓；检测框/矩形标注不能自动补成真实 mask。请用 Labelme 补画多边形")
    if target_format in ("yolo_detect", "yolo_segment", "yolo_auto"):
        lines = []
        for shape in shapes:
            kind = shape.kind if target_format == "yolo_auto" else (
                "polygon" if target_format == "yolo_segment" else "box")
            if kind == "box":
                x0, y0, x1, y1 = bounds(shape)
                coords = [(x0 + x1) / (2 * width), (y0 + y1) / (2 * height),
                          (x1 - x0) / width, (y1 - y0) / height]
            else:
                coords = [v for x, y in shape.points for v in (x / width, y / height)]
            lines.append(str(names.index(shape.label)) + " " +
                         " ".join(f"{max(0.0, min(1.0, v)):.10g}" for v in coords))
        return "\n".join(lines) + ("\n" if lines else ""), ".txt"
    if target_format == "labelme":
        data = {"version": "5.0.1", "flags": {}, "shapes": [],
                "imagePath": os.path.relpath(image, output_dir).replace("\\", "/"),
                "imageData": None, "imageHeight": height, "imageWidth": width}
        for shape in shapes:
            x0, y0, x1, y1 = bounds(shape)
            pts = [(x0, y0), (x1, y1)] if shape.kind == "box" else shape.points
            data["shapes"].append({"label": shape.label, "points": pts,
                                   "group_id": None,
                                   "shape_type": "rectangle" if shape.kind == "box" else "polygon",
                                   "flags": {}})
        return json.dumps(data, ensure_ascii=False, indent=2) + "\n", ".json"
    if target_format == "voc":
        root = ET.Element("annotation")
        ET.SubElement(root, "filename").text = Path(image).name
        ET.SubElement(root, "path").text = str(Path(image).absolute())
        node = ET.SubElement(root, "size")
        for tag, value in (("width", width), ("height", height), ("depth", 3)):
            ET.SubElement(node, tag).text = str(value)
        for shape in shapes:
            obj = ET.SubElement(root, "object")
            ET.SubElement(obj, "name").text = shape.label
            ET.SubElement(obj, "difficult").text = "0"
            box = ET.SubElement(obj, "bndbox")
            x0, y0, x1, y1 = bounds(shape)
            for tag, value in zip(("xmin", "ymin", "xmax", "ymax"),
                                  (math.floor(round(x0, 6)), math.floor(round(y0, 6)),
                                   math.ceil(round(x1, 6)), math.ceil(round(y1, 6)))):
                ET.SubElement(box, tag).text = str(value)
        return ET.tostring(root, encoding="unicode") + "\n", ".xml"
    raise AnnotationError(f"不支持的目标格式: {target_format}")


def convert_dataset(images_dir, labels_dir, names, target_format, output_dir,
                    source_format="auto"):
    """先完整校验再写新目录；源缺标注的图片列入 missing，不偷偷当背景。"""
    names = class_names(names)
    output = Path(output_dir).resolve()
    if output == Path(labels_dir).resolve() or output == Path(images_dir).resolve():
        raise AnnotationError("输出必须使用新目录，不能覆盖图片或源标注目录")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise AnnotationError(f"输出目录非空，请选择新的空目录: {output}")
    plan, missing, boxes, polygons = [], [], 0, 0
    for image in images_in(images_dir):
        source = source_for(image, labels_dir, source_format)
        if source is None:
            missing.append(image.name)
            continue
        shapes, size = read_annotation(image, source, names, source_format)
        text, ext = annotation_text(image, shapes, size, names, target_format, output)
        plan.append((image.stem + ext, text))
        boxes += sum(s.kind == "box" for s in shapes)
        polygons += sum(s.kind == "polygon" for s in shapes)
    if not plan:
        raise AnnotationError("没有可转换的图片与标注配对")
    report = {"source_format": source_format, "target_format": target_format,
              "converted": len(plan), "objects": boxes + polygons,
              "missing": missing, "box_only": boxes, "polygons": polygons,
              "polygon_to_box": polygons if target_format in ("yolo_detect", "voc") else 0,
              "notes": ["VOC 导出会将矩形边界向外取整，且不保留 difficult/truncated 等附加元数据"]
                       if target_format == "voc" else []}
    output.mkdir(parents=True, exist_ok=True)
    for filename, text in plan:
        (output / filename).write_text(text, encoding="utf-8")
    (output / "classes.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    (output / "conversion_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _replace_with_backup(path, text):
    """同步外部编辑结果时，旧衍生文件备份；不删除原生 JSON/XML。"""
    path = Path(path)
    if path.exists() and path.read_text(encoding="utf-8-sig") == text:
        return False
    if path.exists():
        backup = path.parent / ".annotation_backups" / uuid.uuid4().hex
        backup.mkdir(parents=True)
        shutil.copy2(path, backup / path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return True


def sync_yolo_labels(images_dir, labels_dir, names):
    """将最新的 JSON/XML 转为原工作流能配对复制的 TXT，保留多边形。"""
    names = class_names(names)
    plan = []
    for image in images_in(images_dir):
        source = source_for(image, labels_dir)
        if source is None:
            continue
        shapes, size = read_annotation(image, source, names)
        # 内部允许框/多边形共存；训练导出会严格统一为所选任务。
        text, _ = annotation_text(image, shapes, size, names, "yolo_auto", labels_dir)
        if source.suffix != ".txt":
            plan.append((Path(labels_dir) / (image.stem + ".txt"), text))
    return sum(_replace_with_backup(path, text) for path, text in plan)


def seed_editor(images_dir, labels_dir, names, editor, *, write_classes=True):
    """给外部编辑器准备标签；禁止 labelImg 把多边形降成框后覆盖原轮廓。"""
    names = class_names(names)
    plan = []
    for image in images_in(images_dir):
        source = source_for(image, labels_dir)
        if source is None:
            continue
        shapes, size = read_annotation(image, source, names)
        if editor == "labelimg" and any(s.kind == "polygon" for s in shapes):
            raise AnnotationError("这批标注包含多边形，labelImg 无法保留轮廓。请在软件选择 Labelme；若只需要框，可另存转换副本")
        target = "labelme" if editor == "labelme" else "yolo_detect"
        text, ext = annotation_text(image, shapes, size, names, target, labels_dir)
        dest = Path(labels_dir) / (image.stem + ext)
        if source != dest:
            if editor == "labelme" and dest.is_file():
                existing, existing_size = read_annotation(image, dest, names)
                same = existing_size == size and len(existing) == len(shapes)
                if same:
                    for old, new in zip(existing, shapes):
                        if (old.kind != new.kind or old.label != new.label or
                                len(old.points) != len(new.points) or
                                any(abs(a - b) > 1e-4 for p, q in zip(old.points, new.points)
                                    for a, b in zip(p, q))):
                            same = False
                            break
                if same:
                    # 同一原生标注同步后的 TXT 通常时间更新；不能因此重写
                    # JSON，丢掉客户的 flags、description、imageData 等字段。
                    continue
            plan.append((dest, text))
    for path, text in plan:
        _replace_with_backup(path, text)
    Path(labels_dir).mkdir(parents=True, exist_ok=True)
    if write_classes:
        _replace_with_backup(Path(labels_dir) / "classes.txt", "\n".join(names) + "\n")
    return len(plan)


def import_predictions(images_dir, prediction_labels, rest_labels, names):
    """新预测替换旧衍生标签前归档，避免旧 JSON/漏检标签污染新预测。"""
    names = class_names(names)
    images = images_in(images_dir)
    prediction_labels, rest_labels = Path(prediction_labels), Path(rest_labels)
    plan, polygons = [], 0
    for image in images:
        source = prediction_labels / (image.stem + ".txt")
        if source.is_file():
            shapes, _ = read_annotation(image, source, names)
            polygons += sum(s.kind == "polygon" for s in shapes)
            plan.append(source)
    rest_labels.mkdir(parents=True, exist_ok=True)
    archive = rest_labels / ".prediction_backups" / (
        time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8])
    saved = 0
    for image in images:
        for ext in (".txt", ".json", ".xml"):
            old = rest_labels / (image.stem + ext)
            if old.is_file():
                archive.mkdir(parents=True, exist_ok=True)
                old.rename(archive / old.name)
                saved += 1
    for source in plan:
        shutil.copy2(source, rest_labels / source.name)
    return {"copied": len(plan), "polygons": polygons, "archived": saved,
            "archive": str(archive) if saved else ""}


def inspect_dataset(dataset_root, names, task, *, images_root=None, labels_root=None):
    if task not in ("detect", "segment"):
        raise AnnotationError(f"不支持的训练任务: {task}")
    names = class_names(names)
    root = Path(dataset_root)
    image_base = Path(images_root) if images_root else root / "images"
    label_base = Path(labels_root) if labels_root else root / "labels"
    data, missing, polygon_to_box = {}, [], 0
    for split in ("train", "val", "test"):
        image_dir = image_base / split
        if not image_dir.is_dir():
            if split == "test":
                continue
            raise AnnotationError(f"缺少 {split} 图片目录: {image_dir}")
        records = []
        for image in images_in(image_dir):
            source = source_for(image, label_base / split)
            if source is None:
                missing.append(f"{split}/{image.name}")
                continue
            shapes, size = read_annotation(image, source, names)
            # 在任何输出落盘前验证 SEG 是否有真实轮廓。
            annotation_text(image, shapes, size, names,
                            "yolo_segment" if task == "segment" else "yolo_detect", root)
            polygon_to_box += sum(s.kind == "polygon" for s in shapes)
            records.append((image, source, shapes, size))
        if split in ("train", "val") and not records:
            raise AnnotationError(f"{split} 没有有效图片与标签配对（背景图片请提供空标签文件）")
        data[split] = records
    if not any(shapes for _, _, shapes, _ in data.get("train", [])):
        raise AnnotationError("train 没有任何目标标注，无法训练目标检测/分割模型")
    return data, {"task": task, "counts": {s: len(r) for s, r in data.items()},
                  "missing": missing,
                  "polygon_to_box": polygon_to_box if task == "detect" else 0}


def prepare_training_dataset(dataset_root, project_root, names, task, *, images_root=None, labels_root=None):
    """训练副本的图片/标签完全隔离，原数据集及其类别表不改动。"""
    data, report = inspect_dataset(dataset_root, names, task, images_root=images_root, labels_root=labels_root)
    stamp = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    source_name = Path(dataset_root).name
    output = Path(project_root) / "training_data" / source_name / task / stamp
    target_format = "yolo_segment" if task == "segment" else "yolo_detect"
    for split, records in data.items():
        image_dir, label_dir = output / "images" / split, output / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for image, source, shapes, size in records:
            shutil.copy2(image, image_dir / image.name)
            text, _ = annotation_text(image, shapes, size, names, target_format, label_dir)
            (label_dir / (image.stem + ".txt")).write_text(text, encoding="utf-8")
    (output / "classes.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    p = output.resolve().as_posix()
    lines = [f"# {APP_DISPLAY_NAME} 训练任务副本，原标注保留", "path: " + json.dumps(p),
             "train: images/train", "val: images/val"]
    if data.get("test"):
        lines.append("test: images/test")
    lines.append("names:")
    lines += [f"  {i}: {json.dumps(name, ensure_ascii=False)}" for i, name in enumerate(names)]
    yaml_path = output / "data.yaml"
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    report["source"] = str(Path(dataset_root).resolve())
    report["images_root"] = str(Path(images_root).resolve() if images_root else Path(dataset_root).resolve() / "images")
    report["labels_root"] = str(Path(labels_root).resolve() if labels_root else Path(dataset_root).resolve() / "labels")
    report["classes"] = names
    (output / "preparation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(yaml_path), report
