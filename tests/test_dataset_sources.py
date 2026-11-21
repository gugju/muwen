import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import annotation_io as aio
import dataset_sources as sources


def digest(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


class SourceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="external_dataset_")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dataset = self.root / "药片数据"
        self.images = self.dataset / "images"
        self.labels = self.root / "别人的标签"
        for split in ("train", "val"):
            (self.images / split).mkdir(parents=True)
            (self.labels / split).mkdir(parents=True)
            Image.new("RGB", (32, 32)).save(self.images / split / "药片.png")
            (self.labels / split / "药片.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
        self.classes = self.dataset / "药片数据.yaml"
        self.classes.write_text("path: irrelevant\nnames:\n  0: pill\ndownload: https://example.invalid/dataset.zip\n", encoding="utf-8")

    def resolve(self):
        return sources.resolve_external(self.dataset, labels_root=self.labels)

    def test_discovery_and_external_labels(self):
        discovered = sources.discover(self.dataset)
        self.assertEqual(discovered["classes_file"], str(self.classes))
        source = self.resolve()
        self.assertEqual(source["labels_root"], str(self.labels))
        self.assertEqual(source["names"], ["pill"])
        _, report = aio.inspect_dataset(self.dataset, source["names"], "detect",
                                        images_root=source["images_root"], labels_root=source["labels_root"])
        self.assertEqual(report["counts"], {"train": 1, "val": 1})

    def test_txt_bom_and_yaml_names_list(self):
        self.classes.write_text("names: [pill, bottle]\n", encoding="utf-8-sig")
        self.assertEqual(sources.read_class_file(self.classes), ["pill", "bottle"])
        text = self.dataset / "classes.txt"
        text.write_text("药片\n瓶子\n", encoding="utf-8-sig")
        self.assertEqual(sources.read_class_file(text), ["药片", "瓶子"])
        self.assertEqual(sources.discover(self.dataset)["classes_file"], str(text))

    def test_invalid_names_never_renumber(self):
        for content in ("names: {1: pill}", "names: {true: pill}", "names: {a: pill}",
                        "names: {0: pill, '0': bottle}", "names: [pill, '']",
                        "names: {0: pill, 0: bottle}", "names: [pill]\nnames: [bottle]",
                        "names: [pill, pill]", "names: [12]", "names: []", "nc: 1"):
            with self.subTest(content=content):
                self.classes.write_text(content, encoding="utf-8")
                with self.assertRaises(aio.AnnotationError):
                    sources.read_class_file(self.classes)
        text = self.dataset / "classes.txt"
        text.write_text("pill\n\nbottle\n", encoding="utf-8")
        with self.assertRaises(aio.AnnotationError):
            sources.read_class_file(text)

    def test_unsafe_or_invalid_yaml_refused(self):
        for content in ("!!python/object/apply:os.system ['echo not-executed']", "names: ["):
            self.classes.write_text(content, encoding="utf-8")
            with self.assertRaises(aio.AnnotationError):
                sources.read_class_file(self.classes)

    def test_ambiguous_class_files_no_project_fallback(self):
        self.classes.rename(self.dataset / "one.yaml")
        (self.dataset / "two.yaml").write_text("names: [wrong]", encoding="utf-8")
        self.assertEqual(sources.discover(self.dataset)["classes_file"], "")
        (self.root / "dataset").mkdir()
        (self.root / "dataset/classes.txt").write_text("unrelated-project-class\n", encoding="utf-8")
        with self.assertRaisesRegex(aio.AnnotationError, "类别文件"):
            self.resolve()
        source = sources.resolve_external(self.dataset, labels_root=self.labels,
                                          classes_file=self.dataset / "one.yaml")
        self.assertEqual(source["names"], ["pill"])

    def test_split_parent_validation(self):
        with self.assertRaisesRegex(aio.AnnotationError, "train 和 val"):
            sources.resolve_external(self.dataset, labels_root=self.labels / "train")
        with self.assertRaisesRegex(aio.AnnotationError, "标签目录不存在"):
            sources.resolve_external(self.dataset)

    def test_copy_isolated_and_safe_yaml(self):
        before = digest(self.dataset), digest(self.labels)
        source = self.resolve()
        data, report = aio.prepare_training_dataset(self.dataset, self.root / "output", source["names"], "detect",
                images_root=self.images, labels_root=self.labels)
        result = yaml.safe_load(Path(data).read_text(encoding="utf-8"))
        self.assertEqual(result["names"], {0: "pill"})
        self.assertNotIn("download", result)
        self.assertTrue(Path(result["path"]).is_absolute())
        self.assertEqual(Path(data).parent.joinpath("classes.txt").read_text(), "pill\n")
        self.assertEqual(report["labels_root"], str(self.labels))
        self.assertEqual(before, (digest(self.dataset), digest(self.labels)))
        stored = json.loads(Path(data).with_name("preparation_report.json").read_text(encoding="utf-8"))
        self.assertEqual(stored["classes"], ["pill"])

    def test_box_seg_refused_without_copy(self):
        with self.assertRaisesRegex(aio.AnnotationError, "真实多边形"):
            aio.prepare_training_dataset(self.dataset, self.root / "output", ["pill"], "segment",
                                         images_root=self.images, labels_root=self.labels)
        self.assertFalse((self.root / "output").exists())

    def test_missing_labels_and_class_range(self):
        Image.new("RGB", (32, 32)).save(self.images / "val/unlabelled.png")
        _, report = aio.inspect_dataset(self.dataset, ["pill"], "detect", labels_root=self.labels)
        self.assertEqual(report["missing"], ["val/unlabelled.png"])
        (self.labels / "train/药片.txt").write_text("1 0.5 0.5 0.5 0.5\n", encoding="utf-8")
        with self.assertRaises(aio.AnnotationError):
            aio.inspect_dataset(self.dataset, ["pill"], "detect", labels_root=self.labels)


if __name__ == "__main__":
    unittest.main()
