"""外部标注微调：单个图片/标签目录、独立类别表、修改前快照。"""
import json
from pathlib import Path
import shutil
import time
import uuid

import annotation_io as aio
import dataset_sources


def resolve(images_dir, labels_dir, classes_file):
    if not all(str(value).strip() for value in (images_dir, labels_dir, classes_file)):
        raise aio.AnnotationError("请完整选择外部图片目录、标签目录和类别文件")
    source = {key: str(Path(value).expanduser().resolve()) for key, value in
              (("images_dir", images_dir), ("labels_dir", labels_dir), ("classes_file", classes_file))}
    for key, title in (("images_dir", "图片"), ("labels_dir", "标签")):
        if not Path(source[key]).is_dir():
            raise aio.AnnotationError(f"{title}目录不存在: {source[key]}")
    if not aio.images_in(source["images_dir"]):
        raise aio.AnnotationError("图片目录没有 JPG/JPEG/PNG；请选择具体 train / val / test 子目录或平铺图片目录")
    source["names"] = dataset_sources.read_class_file(source["classes_file"])
    return source


def inspect(source, editor=None):
    images = aio.images_in(source["images_dir"])
    paired, missing, boxes, polygons = 0, [], 0, 0
    for image in images:
        label = aio.source_for(image, source["labels_dir"])
        if label is None:
            missing.append(image.name)
            continue
        shapes, _ = aio.read_annotation(image, label, source["names"])
        paired += 1
        boxes += sum(shape.kind == "box" for shape in shapes)
        polygons += sum(shape.kind == "polygon" for shape in shapes)
    if editor == "labelimg" and polygons:
        raise aio.AnnotationError("这批标注包含多边形，labelImg 无法保留真实轮廓。请在③选择 Labelme")
    return {"images": len(images), "paired": paired, "missing": missing,
            "boxes": boxes, "polygons": polygons}


def backup(source, report):
    """完整复制选中标签目录的原标注，失败即中止，禁止无快照继续修改。"""
    labels = Path(source["labels_dir"])
    files = sorted(p for p in labels.iterdir() if p.is_file() and p.suffix.lower() in (".txt", ".json", ".xml"))
    snapshot = labels / ".annotation_backups" / ("external-" + time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8])
    originals = snapshot / "originals"
    try:
        originals.mkdir(parents=True)
        for file in files:
            shutil.copy2(file, originals / file.name)
        manifest = dict(source, report=report, files=[p.name for p in files], status="backup_complete")
        (snapshot / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError as exc:
        raise aio.AnnotationError(f"备份失败，未开始微调或同步；请检查标签目录写入权限与磁盘空间: {exc}") from exc
    return str(snapshot)


def prepare_edit(source, editor):
    # 启动前重新读取类别和标注；GUI 确认后若文件有变动也不能沿用过期校验。
    expected_names = source["names"]
    source = resolve(source["images_dir"], source["labels_dir"], source["classes_file"])
    if source["names"] != expected_names:
        raise aio.AnnotationError("类别表在确认后发生变化，请重新检查再打开微调")
    report = inspect(source, editor)
    snapshot = backup(source, report)
    classes_target = Path(source["labels_dir"]) / "classes.txt"
    try:
        aio.seed_editor(source["images_dir"], source["labels_dir"], source["names"], editor,
                        write_classes=classes_target.resolve() != Path(source["classes_file"]))
    except (aio.AnnotationError, OSError) as exc:
        raise aio.AnnotationError(f"准备微调失败；修改前文件已备份到 {snapshot}: {exc}") from exc
    return dict(source, backup=snapshot, report=report,
                editor_classes=str(classes_target))


def sync(source):
    expected_names = source["names"]
    source = resolve(source["images_dir"], source["labels_dir"], source["classes_file"])
    if source["names"] != expected_names:
        raise aio.AnnotationError("类别表在确认后发生变化，请重新检查再读取结果")
    report = inspect(source)
    snapshot = backup(source, report)
    count = aio.sync_yolo_labels(source["images_dir"], source["labels_dir"], source["names"])
    return count, snapshot
