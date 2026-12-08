import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import annotation_io as aio
import dataset_sources
import external_split


def snapshot(directory):
    return {path.relative_to(directory): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in directory.rglob("*") if path.is_file()}


class ExternalSplitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="toolkit_split_")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.source = root / "外部 源"
        self.images = self.source / "images"
        self.labels = root / "独立 标签"
        self.project = root / "输出 项目"
        for path in (self.images, self.labels, self.project):
            path.mkdir(parents=True)
        (self.source / "classes.txt").write_text("正方体\n四面体\n", encoding="utf-8")

    def record(self, index, label="0 0.5 0.5 0.5 0.5\n"):
        image = self.images / f"样本 {index}.png"
        Image.new("RGB", (32, 32), (index, 100, 100)).save(image)
        if label is not None:
            (self.labels / f"{image.stem}.txt").write_text(label, encoding="utf-8")
        return image

    def plan(self, **kwargs):
        return external_split.plan_split(self.source, labels_root=self.labels, **kwargs)

    def test_split_uses_copies_preserves_polygon_and_reports_unlabelled(self):
        for index in range(9):
            self.record(index, "" if index == 1 else "0 0.5 0.5 0.5 0.5\n")
        polygon_img = self.record(9, None)
        polygon = aio.Shape("四面体", [(8, 8), (24, 8), (24, 24)], "polygon")
        label, _ = aio.annotation_text(polygon_img, [polygon], (32, 32), ["正方体", "四面体"],
                                       "labelme", self.labels)
        polygon_path = self.labels / f"{polygon_img.stem}.json"
        polygon_path.write_text(label, encoding="utf-8")
        missing = self.record(10, None)
        before = snapshot(self.source), snapshot(self.labels)
        plan = self.plan(seed=42)
        self.assertEqual(plan.counts, {"train": 7, "val": 2, "test": 1})
        self.assertEqual(plan.buckets, self.plan(seed=42).buckets)
        self.assertEqual(plan.missing, [missing.name])
        self.assertTrue(any(polygon_img == s.image for s in plan.buckets["train"]))
        self.assertEqual(plan.absent_classes["train"], [])
        self.assertIn("四面体", plan.absent_classes["val"])
        dst = external_split.write_split(plan, self.project)
        self.assertNotEqual(dst, external_split.write_split(plan, self.project))
        self.assertEqual(before, (snapshot(self.source), snapshot(self.labels)))
        self.assertEqual((dst / "labels/train" / polygon_path.name).read_bytes(), polygon_path.read_bytes())
        self.assertEqual(len(list(dst.glob("images/*/*.png"))), 10)
        self.assertTrue(any(p.read_bytes() == b"" for p in dst.glob("labels/*/*.txt")))
        self.assertFalse(any(dst.glob(f"images/*/{missing.name}")))
        self.assertEqual(json.loads((dst / "split_report.json").read_text(encoding="utf-8"))["counts"],
                         plan.counts)
        source = dataset_sources.resolve_external(dst)
        _, report = aio.inspect_dataset(dst, source["names"], "detect")
        self.assertEqual(report["counts"], plan.counts)
        self.assertEqual(report["polygon_to_box"], 1)

    def test_tiny_dataset_requires_capacity_for_nonzero_test(self):
        self.record(1)
        self.record(2)
        with self.assertRaisesRegex(aio.AnnotationError, "测试比例设为 0%"):
            self.plan()
        plan = self.plan(train=80, val=20)
        self.assertEqual(plan.counts, {"train": 1, "val": 1})
        result = external_split.write_split(plan, self.project)
        self.assertFalse((result / "images/test").exists())
        self.assertNotIn("test:", (result / "data.yaml").read_text(encoding="utf-8"))

    def test_discovers_images_and_labels_in_one_flat_directory(self):
        flat = self.project.parent / "照片与标注"
        flat.mkdir()
        (flat / "classes.txt").write_text("物品\n", encoding="utf-8")
        for i in range(3):
            Image.new("RGB", (32, 32), (i, 0, 0)).save(flat / f"{i}.png")
            (flat / f"{i}.txt").write_text("0 .5 .5 .4 .4\n", encoding="utf-8")
        plan = external_split.plan_split(flat)
        self.assertEqual(plan.source["images_root"], str(flat))
        self.assertEqual(plan.source["labels_root"], str(flat))
        self.assertEqual(plan.counts, {"train": 1, "val": 1, "test": 1})

    def test_rejects_duplicate_images_and_split_source(self):
        one = self.record(1)
        two = self.record(2)
        two.write_bytes(one.read_bytes())
        with self.assertRaisesRegex(aio.AnnotationError, "内容完全重复"):
            self.plan()
        (self.images / "test").mkdir()
        with self.assertRaisesRegex(aio.AnnotationError, "已有 train/val/test"):
            self.plan()
        self.assertFalse((self.project / "external_splits").exists())

    def test_fails_without_publishing_when_sources_change_or_overlap(self):
        for index in range(3):
            self.record(index)
        plan = self.plan()
        with self.assertRaisesRegex(aio.AnnotationError, "原图片/标签目录"):
            external_split.write_split(plan, self.labels)
        self.assertFalse((self.labels / "external_splits").exists())
        (self.labels / "样本 1.txt").write_text("", encoding="utf-8")
        with self.assertRaisesRegex(aio.AnnotationError, "源文件发生变化"):
            external_split.write_split(plan, self.project)
        self.assertFalse(list(self.project.rglob("data.yaml")))
        self.assertFalse(list(self.project.rglob(".split-*")))

    def test_missing_positive_or_bad_labels_block_split(self):
        self.record(1)
        self.record(2, "")
        with self.assertRaisesRegex(aio.AnnotationError, "验证包含目标"):
            self.plan(train=80, val=20)
        self.record(2, "9 0.5 0.5 0.5 0.5\n")
        with self.assertRaises(aio.AnnotationError):
            self.plan(train=80, val=20)
        self.assertFalse((self.project / "external_splits").exists())


if __name__ == "__main__":
    unittest.main()
