"""Read-only inspection, lazy previews and independent dataset versions."""
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import uuid

from PIL import Image, ImageDraw
import annotation_io as aio
import dataset_sources


@dataclass
class Sample:
    image: Path
    labels: Path
    split: str
    source: Path = None
    shapes: list = field(default_factory=list)
    state: str = "未标注"
    problem: str = ""
    duplicate: bool = False
    fingerprint: str = ""
    score: float = None
    revision: str = ""
    reviewed: bool = False

    @property
    def review_path(self):
        return self.labels / ".review" / (self.image.name + ".json")

    def signature(self, names):
        source = aio.source_for(self.image, self.labels)
        digest = hashlib.sha256(json.dumps([self.fingerprint, names]).encode())
        for path in dict.fromkeys([source, self.target]):
            if path and path.is_file():
                digest.update(path.suffix.encode())
                digest.update(path.read_bytes())
        return digest.hexdigest()

    @property
    def target(self):
        return self.labels / (self.image.stem + ".txt")


@dataclass
class Dataset:
    root: Path
    names: list
    samples: list
    classes: Path = None
    readonly: bool = False

    @property
    def distribution(self):
        return Counter(shape.label for row in self.samples for shape in row.shapes)


def _metadata(path):
    try:
        obj = json.loads(path.read_text("utf-8"))
        return obj if isinstance(obj, dict) else {}
    except (OSError, ValueError):
        return {}


def _scores(root):
    scores = {}
    for file in ("report.json", "import.json", "snapshot.json"):
        rows = _metadata(root / file).get("records")
        for item in rows if isinstance(rows, list) else []:
            if not isinstance(item, dict):
                continue
            value, name = item.get("min_confidence"), item.get("image")
            if isinstance(name, str) and isinstance(value, (float, int)) and 0 <= value <= 1:
                scores[Path(name).name if file == "report.json" else name] = value
    return scores


def save_review(data, row, shapes):
    if data.readonly or row.problem or not data.classes or not data.names:
        raise ValueError("当前样本无法编辑")
    if not row.target.resolve().is_relative_to(data.root) or not row.review_path.resolve().is_relative_to(data.root):
        raise ValueError("标注路径越出数据集")
    with row.image.open("rb") as stream:
        if (hashlib.file_digest(stream, "sha256").hexdigest() != row.fingerprint
                or dataset_sources.read_class_file(data.classes) != data.names
                or row.signature(data.names) != row.revision):
            raise ValueError("文件已发生变化，请刷新数据集，避免覆盖其他修改。")
    text, _ = aio.annotation_text(row.image, shapes, aio.image_size(row.image), data.names,
                                  "yolo_auto", row.labels)
    aio._replace_with_backup(row.target, text)
    if aio.source_for(row.image, row.labels) != row.target:
        row.target.touch()
        if aio.source_for(row.image, row.labels) != row.target:
            raise ValueError("其他格式的标注时间较新，请检查文件时间后刷新。")
    row.source = row.target
    row.shapes, _ = aio.read_annotation(row.image, row.source, data.names)
    row.state = "已标注" if row.shapes else "背景"
    row.revision = row.signature(data.names)
    aio._replace_with_backup(row.review_path, json.dumps(dict(revision=row.revision)))
    row.reviewed = True


def inspect(root, remaining=False, cancelled=lambda: False):
    root = Path(root).resolve()
    if remaining:
        images, labels = root / "images_all", root / "rest_labels"
        classes = root / "dataset/classes.txt"
    else:
        paths = dataset_sources.discover(root)
        images, labels = Path(paths["images_root"]), Path(paths["labels_root"])
        classes = Path(paths["classes_file"]) if paths["classes_file"] else None
    names = dataset_sources.read_class_file(classes) if classes and classes.is_file() else []
    splits = [s for s in ("train", "val", "test") if (images / s).is_dir()] or [""]
    data = Dataset(root, names, [], classes, (root / "snapshot.json").is_file())
    scores = _scores(root)
    seen = {}
    for split in splits:
        for path in aio.images_in(images / split):
            if cancelled():
                raise InterruptedError("扫描已取消")
            sample = Sample(path, labels / split, split)
            data.samples.append(sample)
            try:
                with path.open("rb") as stream:
                    sample.fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
                if sample.fingerprint in seen:
                    seen[sample.fingerprint].duplicate = sample.duplicate = True
                seen[sample.fingerprint] = sample
                with Image.open(path) as image:
                    size = image.size
                    image.verify()
                sample.source = aio.source_for(path, sample.labels)
                if path.stem.casefold() == "classes":
                    raise ValueError("图片名与 classes.txt 冲突，请重命名")
                if sample.source:
                    sample.shapes, _ = aio.read_annotation(path, sample.source, names, verified_size=size)
                    sample.state = "已标注" if sample.shapes else "背景"
                sample.score = scores.get(path.relative_to(root).as_posix(), scores.get(path.name))
                sample.revision = sample.signature(names)
                sample.reviewed = _metadata(sample.review_path).get("revision") == sample.revision
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
                sample.state, sample.problem = "异常", str(exc)
    return data


def preview(row, size=(176, 110)):
    with Image.open(row.image) as image:
        width, height = image.size
        image.thumbnail(size)
        result = image.convert("RGB")
    draw = ImageDraw.Draw(result)
    for shape in row.shapes:
        points = [(x * result.width / width, y * result.height / height) for x, y in shape.points]
        if shape.kind == "polygon":
            draw.line(points + points[:1], "#45f3cf", 2)
        else:
            draw.rectangle(points, outline="#63fa88", width=2)
    return result


def copy_set(data, destination, samples=None, snapshot=False, note="", names=None):
    """Stage all files on the destination volume and publish a new directory only once."""
    rows = data.samples if samples is None else samples
    if not rows:
        raise ValueError("没有可复制的图片")
    names = aio.class_names(names or data.names)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    tag = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    target = destination / tag
    with tempfile.TemporaryDirectory(dir=destination, prefix=".pending-") as temp:
        stage = Path(temp) / "data"
        stage.mkdir()
        records = []
        for row in rows:
            if row.problem:
                raise ValueError(f"请先处理 {row.image.name} 的异常：{row.problem}")
            out = stage / "images" / row.split / row.image.name
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(row.image, out)
            with out.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != row.fingerprint:
                    raise ValueError("扫描后图片已变化，请刷新再试")
            label_dir = stage / "labels" / row.split
            label_dir.mkdir(parents=True, exist_ok=True)
            label_hash = None
            current = aio.source_for(row.image, row.labels)
            if current != row.source:
                raise ValueError("扫描后标注来源已变化，请刷新再试")
            if current:
                label = label_dir / current.name
                shutil.copy2(current, label)
                shapes, _ = aio.read_annotation(out, label, names)
                if shapes != row.shapes:
                    raise ValueError("标注或类别已变化，请刷新再试")
                label_hash = hashlib.sha256(label.read_bytes()).hexdigest()
            if row.reviewed and row.signature(names) == row.revision:
                aio._replace_with_backup(label_dir / ".review" / (out.name + ".json"),
                                         json.dumps(dict(revision=row.revision)))
            records.append(dict(image=out.relative_to(stage).as_posix(), sha256=row.fingerprint,
                                label_sha256=label_hash, min_confidence=row.score))
        (stage / "classes.txt").write_text("\n".join(names) + "\n", encoding="utf8")
        manifest = dict(version=tag, note=note, source=str(data.root), names=names, records=records)
        (stage / ("snapshot.json" if snapshot else "import.json")).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
        stage.rename(target)
    return target
