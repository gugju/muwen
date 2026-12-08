"""Copy an external flat, annotated dataset into reproducible train/val/test splits."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import shutil
import tempfile
import time
import uuid

import annotation_io as aio
import dataset_sources


@dataclass(frozen=True)
class Sample:
    image: Path
    label: Path
    classes: frozenset[str]
    image_stamp: tuple[int, int]
    label_stamp: tuple[int, int]


@dataclass(frozen=True)
class SplitPlan:
    source: dict
    buckets: dict[str, list[Sample]]
    missing: list[str]
    ratios: dict[str, int]
    seed: int

    @property
    def counts(self):
        return {name: len(samples) for name, samples in self.buckets.items()}

    @property
    def absent_classes(self):
        result = {}
        for split, samples in self.buckets.items():
            present = {name for sample in samples for name in sample.classes}
            result[split] = [name for name in self.source["names"] if name not in present]
        return result


def _ratios(train, val):
    if type(train) is not int or type(val) is not int or min(train, val) < 1 or train + val > 100:
        raise aio.AnnotationError("训练和验证比例必须是正整数，合计不能超过 100%。")
    return {"train": train, "val": val, "test": 100 - train - val}


def _counts(total, ratios):
    active = [split for split in ratios if ratios[split]]
    if total < len(active):
        raise aio.AnnotationError(
            f"有效配对只有 {total} 张，无法填满 {len(active)} 个子集；请补齐标签或将测试比例设为 0%。")
    counts = {k: total * ratios[k] // 100 for k in active}
    by_remainder = sorted(active, key=lambda k: -(total * ratios[k] % 100))
    for k in by_remainder[:total - sum(counts.values())]:
        counts[k] += 1
    for k in active:
        if not counts[k]:
            donor = max(active, key=counts.get)
            counts[donor] -= 1
            counts[k] = 1
    return counts


def _assign(samples, counts, seed):
    random.Random(seed).shuffle(samples)
    popularity = Counter(name for sample in samples for name in sample.classes)
    if not popularity:
        raise aio.AnnotationError("没有任何目标标注。空标签可作背景，但不能单独用于训练。")
    # 留一张带标注的验证图，不能从训练集拿走某个类别唯一的样本。
    anchor = min((i for i, s in enumerate(samples)
                  if s.classes and all(popularity[name] > 1 for name in s.classes)),
                 key=lambda i: (len(samples[i].classes), -min(popularity[n] for n in samples[i].classes)),
                 default=None)
    if anchor is None:
        raise aio.AnnotationError("无法同时让训练包含所有已标注类别、验证包含目标；请为稀有类别补充样本。")
    buckets = {name: [] for name in counts}
    buckets["val"].append(samples[anchor])
    reserved = {anchor}
    uncovered = set(popularity)
    indices = {name: [] for name in popularity}
    for i, sample in enumerate(samples):
        if i != anchor:
            for name in sample.classes:
                indices[name].append(i)
    for name in sorted(popularity, key=lambda name: (popularity[name], name)):
        if name in uncovered:
            chosen = max(indices[name], key=lambda i: len(samples[i].classes & uncovered))
            buckets["train"].append(samples[chosen])
            reserved.add(chosen)
            uncovered.difference_update(samples[chosen].classes)
    if len(buckets["train"]) > counts["train"]:
        raise aio.AnnotationError("当前比例下训练子集不足以保留所有已标注类别；请提高训练比例或增加样本。")
    unused = iter(s for i, s in enumerate(samples) if i not in reserved)
    for name, bucket in buckets.items():
        bucket.extend(next(unused) for _ in range(counts[name] - len(bucket)))
    return buckets


def _stamp(path):
    info = path.stat()
    return info.st_size, info.st_mtime_ns


def plan_split(dataset_root, images_root=None, labels_root=None, classes_file=None, *,
               train=70, val=20, seed=0):
    ratios = _ratios(train, val)
    if type(seed) is not int or not 0 <= seed <= 2_147_483_647:
        raise aio.AnnotationError("随机种子必须是 0 到 2147483647 的整数。")
    source = dataset_sources.resolve_flat(dataset_root, images_root, labels_root, classes_file)
    samples, missing, seen = [], [], {}
    for image in aio.images_in(source["images_root"]):
        label = aio.source_for(image, source["labels_root"])
        if label is None:
            missing.append(image.name)
            continue
        if label.resolve() == Path(source["classes_file"]).resolve():
            raise aio.AnnotationError(f"图片 {image.name} 错把类别表匹配为标签，请重命名图片。")
        image_stamp, label_stamp = _stamp(image), _stamp(label)
        shapes, _ = aio.read_annotation(image, label, source["names"])
        with image.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").digest()
        if image_stamp != _stamp(image) or label_stamp != _stamp(label):
            raise aio.AnnotationError(f"读取时源文件发生变化：{image.name}，请关闭标注软件后重试。")
        if digest in seen:
            raise aio.AnnotationError(
                f"图片内容完全重复：{seen[digest]} / {image.name}。请先去重，避免划分后评估泄漏。")
        seen[digest] = image.name
        samples.append(Sample(image, label, frozenset(s.label for s in shapes), image_stamp, label_stamp))
    if not samples:
        raise aio.AnnotationError("没有配对图片与标签。请检查目录、同名标签和文件扩展名。")
    return SplitPlan(source, _assign(samples, _counts(len(samples), ratios), seed), missing, ratios, seed)


def write_split(plan, project_root):
    root = Path(project_root).resolve(strict=True)
    if not root.is_dir():
        raise aio.AnnotationError("请选择已有的项目根目录作为输出位置。")
    parent = (root / "external_splits" / (Path(plan.source["dataset_root"]).name or "dataset")).resolve()
    if not parent.is_relative_to(root) or any(
        parent.is_relative_to(Path(plan.source[key])) for key in ("images_root", "labels_root")
    ):
        raise aio.AnnotationError("输出目录不能位于原图片/标签目录中或跳出项目；请另选项目根目录。")
    names = plan.source["names"]
    if dataset_sources.read_class_file(plan.source["classes_file"]) != names:
        raise aio.AnnotationError("类别表发生变化，请重新检查后划分。")
    final = parent / (time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:12])
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".split-", dir=parent) as temporary:
        output = Path(temporary) / "dataset"
        for split, samples in plan.buckets.items():
            images, labels = output / "images" / split, output / "labels" / split
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            for sample in samples:
                for src, stamp, dst in ((sample.image, sample.image_stamp, images / sample.image.name),
                                        (sample.label, sample.label_stamp, labels / sample.label.name)):
                    if _stamp(src) == stamp:
                        shutil.copy2(src, dst)
                        if _stamp(src) == stamp:
                            continue
                    raise aio.AnnotationError(f"划分时源文件发生变化：{src.name}，请重试。")
        (output / "classes.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
        lines = [f"{split}: images/{split}" for split in plan.buckets] + ["names:"]
        lines += [f"  {i}: {json.dumps(name, ensure_ascii=False)}" for i, name in enumerate(names)]
        (output / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
        report = dict(source=plan.source, seed=plan.seed, ratios=plan.ratios,
                      counts=plan.counts, missing=plan.missing, absent_classes=plan.absent_classes)
        (output / "split_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
        if final.exists():
            raise aio.AnnotationError("输出目录已存在，请重新执行划分。")
        output.rename(final)
    return final
