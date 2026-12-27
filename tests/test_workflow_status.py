"""Regression cases for the project inventory and final split using isolated files."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import tool_core as core
from workflow_status import scan_project


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.images = self.root / "images_all"
        self.labels = self.root / "rest_labels"
        self.output = self.root / "final_dataset"
        self.images.mkdir()
        self.labels.mkdir()
        for i in range(10):
            Image.new("RGB", (16, 16), (i, 0, 0)).save(self.images / f"{i}.jpg")
            if i < 8:
                (self.labels / f"{i}.txt").write_text("0 .5 .5 .3 .3", encoding="utf-8")
        self.enterContext(patch.object(core, "log"))

    def test_coverage_uses_both_splits_and_ignores_unrelated_labels(self):
        base = self.root / "dataset"
        for split in ("train", "val"):
            (base / "images" / split).mkdir(parents=True)
            (base / "labels" / split).mkdir(parents=True)
        for i in range(99):
            (base / f"images/train/{i}.jpg").touch()
        (base / "images/val/0.jpg").touch()
        (base / "labels/train/0.txt").touch()
        (base / "labels/val/classes.txt").touch()
        (base / "labels/train/unrelated.txt").touch()
        status = scan_project(self.root)
        self.assertEqual((status.sampled, status.annotated), (100, 1))
        self.assertFalse(status.done[2])
        for i in range(1, 99):
            (base / f"labels/train/{i}.xml").touch()
        self.assertFalse(scan_project(self.root).done[2])
        (base / "labels/val/0.json").touch()
        self.assertTrue(scan_project(self.root).done[2])

    def test_training_run_needs_corresponding_metadata(self):
        run = self.root / "result/run"
        (run / "weights").mkdir(parents=True)
        (run / "weights/best.pt").touch()
        self.assertFalse(scan_project(self.root).done[3])
        (run / "args.yaml").write_text("data: C:/training_data/dataset/detect/data.yaml\n")
        self.assertTrue(scan_project(self.root).done[3])
        (run / "args.yaml").write_text("data: C:/training_data/final_dataset/segment/data.yaml\n")
        core.run_split(self.images, self.labels, self.output)
        status = scan_project(self.root)
        self.assertFalse(status.done[3])
        self.assertTrue(status.done[6])

    def test_background_is_created_only_in_output(self):
        status = scan_project(self.root)
        self.assertEqual((status.remaining, status.paired), (10, 8))
        expected = core.split_counts(8, 2, .7, .2, True)
        before = {p.name: p.read_bytes() for p in self.labels.iterdir()}
        result = core.run_split(self.images, self.labels, self.output, empty_bg=True,
                                expected_counts=expected)
        self.assertEqual(result, dict(train=7, val=2, test=1, total=10, missing=0))
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.labels.iterdir()})
        self.assertEqual({p.stem for p in self.output.glob("labels/*/*.txt") if not p.stat().st_size},
                         {"8", "9"})
        self.assertEqual(scan_project(self.root).paired, 8)
        with self.assertRaises(core.JobError):
            core.run_split(self.images, self.labels, self.output)

    def test_skip_missing_keeps_existing_empty_background(self):
        (self.labels / "1.txt").write_bytes(b"")
        result = core.run_split(self.images, self.labels, self.output)
        self.assertEqual(result, dict(train=5, val=1, test=2, total=8, missing=2))
        self.assertEqual(len(list(self.output.glob("labels/*/1.txt"))), 1)

    def test_changed_counts_and_invalid_ratio_fail_before_creating_output(self):
        expected = core.split_counts(8, 2, .7, .2, True)
        (self.labels / "8.txt").touch()
        with self.assertRaisesRegex(core.JobError, "变化"):
            core.run_split(self.images, self.labels, self.output, empty_bg=True,
                           expected_counts=expected)
        with self.assertRaises(core.JobError):
            core.run_split(self.images, self.labels, self.output, .8, .3)
        self.assertFalse(self.output.exists())
