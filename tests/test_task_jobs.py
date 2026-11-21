import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import annotation_tools
import task_jobs
import tool_core


class TaskTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="yolo_task_tests_")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.dataset = self.root / "dataset"
        self.model = self.root / "custom.pt"
        self.model.write_bytes(b"test-model-placeholder")
        for split in ("train", "val"):
            images = self.dataset / "images" / split
            labels = self.dataset / "labels" / split
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            Image.new("RGB", (32, 32)).save(images / "a.png")
            (labels / "a.txt").write_text("0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9", encoding="utf-8")
        (self.dataset / "classes.txt").write_text("item\n", encoding="utf-8")

    def test_editor_commands(self):
        cmd = annotation_tools.editor_command("labelimg", "a.exe", "images", "labels", "classes.txt")
        self.assertEqual(cmd, ["a.exe", "images", "classes.txt", "labels"])
        cmd = annotation_tools.editor_command("labelme", "b.exe", "images", "labels", "classes.txt")
        self.assertEqual(cmd, ["b.exe", "images", "--output", "labels", "--labels", "classes.txt"])

    def test_missing_model_no_download(self):
        with self.assertRaisesRegex(tool_core.JobError, "本地模型不存在"):
            task_jobs.local_model_path(self.root / "not_found-seg.pt")

    def test_custom_checkpoint_task_mismatch_refused(self):
        fake = types.SimpleNamespace(task="detect")
        with patch.object(tool_core, "_load_yolo", return_value=fake):
            with self.assertRaisesRegex(tool_core.JobError, "模型实际任务"):
                task_jobs.run_train_task(str(self.dataset), str(self.model), str(self.root), "segment", amp=False)
        self.assertFalse((self.root / "training_data").exists())

    def test_task_parameters_and_seg_metric_training_source(self):
        calls = []
        save_dir = self.root / "result/custom-seg"
        fake = types.SimpleNamespace(task="segment", trainer=types.SimpleNamespace(save_dir=save_dir))
        fake.train = lambda **kwargs: calls.append(kwargs)
        with patch.object(tool_core, "_load_yolo", return_value=fake):
            result = task_jobs.run_train_task(str(self.dataset), str(self.model), str(self.root), "segment",
                                              epochs=1, imgsz=64, batch=1, amp=False, device="cpu")
        self.assertEqual(result, str(save_dir))
        self.assertEqual(calls[0]["name"], "custom-seg")
        self.assertIn("segment", calls[0]["data"])
        self.assertFalse(calls[0]["amp"])

    def test_prediction_outputs_are_unique(self):
        from unittest.mock import Mock
        fake = types.SimpleNamespace(task="segment", predict=Mock(return_value=[]))
        with patch.object(tool_core, "_load_yolo", return_value=fake):
            for _ in range(2):
                task_jobs.run_predict_task(str(self.model), str(self.dataset / "images/train"), 0.3, "out")
        names = [call.kwargs["name"] for call in fake.predict.call_args_list]
        self.assertNotEqual(names[0], names[1])

    def test_external_roots_class_file_not_training_parameters(self):
        import yaml
        external_labels = self.root / "external-labels"
        (self.dataset / "labels").rename(external_labels)
        classes = self.root / "external.yaml"
        classes.write_text("names: {0: pill}\ndownload: ignored\n", encoding="utf-8")
        calls = []
        fake = types.SimpleNamespace(task="detect", trainer=types.SimpleNamespace(save_dir=self.root / "result"))
        fake.train = lambda **kwargs: calls.append(kwargs)
        with patch.object(tool_core, "_load_yolo", return_value=fake):
            task_jobs.run_train_task(str(self.dataset), str(self.model), str(self.root), "detect",
                images_root=str(self.dataset / "images"), labels_root=str(external_labels), classes_file=str(classes),
                epochs=1, amp=False)
        for field in ("images_root", "labels_root", "classes_file"):
            self.assertNotIn(field, calls[0])
        data = yaml.safe_load(Path(calls[0]["data"]).read_text(encoding="utf-8"))
        self.assertEqual(data["names"], {0: "pill"})
        self.assertNotIn("download", data)

    def test_invalid_external_source_refused_before_model_load(self):
        classes = self.root / "invalid.yaml"
        classes.write_text("names: {1: pill}\n", encoding="utf-8")
        with patch.object(tool_core, "_load_yolo") as loader:
            with self.assertRaises(ValueError):
                task_jobs.run_train_task(str(self.dataset), str(self.model), str(self.root), "detect",
                                         classes_file=str(classes), amp=False)
        loader.assert_not_called()
        self.assertFalse((self.root / "training_data").exists())


if __name__ == "__main__":
    unittest.main()
