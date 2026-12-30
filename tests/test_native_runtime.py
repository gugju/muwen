import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import image_annotations
import live_worker
import native_runtime as runtime


class NativeRuntimeTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.model = root / "model.onnx"
        self.model.write_bytes(b"placeholder")
        self.file = root / "manifest.json"
        self.info = dict(format="onnx", task="detect", model=self.model.name, names={"0": "零件"},
                         input=[1, 3, 320, 320], sha256=hashlib.sha256(b"placeholder").hexdigest())
        self.file.write_text(json.dumps(self.info))
        self.options = dict(output=folder.name, source_kind="camera", model=str(self.model), imgsz=320)

    def test_changed_labels_and_wrong_size_rejected(self):
        signature, _ = live_worker.validate_options(self.options)
        with self.assertRaisesRegex(ValueError, "320"):
            live_worker.validate_options(dict(self.options, imgsz=640))
        self.info["names"]["0"] = "new"
        self.file.write_text(json.dumps(self.info))
        with self.assertRaisesRegex(ValueError, "改变"):
            live_worker.validate_options(dict(self.options, expected_signature=signature))

    def test_no_automatic_download_or_guessing(self):
        self.file.unlink()
        with self.assertRaisesRegex(ValueError, "manifest"):
            live_worker.model_signature(self.model)
        self.file.write_text(json.dumps(dict(self.info, names={"1": "wrong"})))
        with self.assertRaisesRegex(ValueError, "部署清单"):
            live_worker.model_signature(self.model)

    def test_python_only(self):
        with patch.dict("os.environ", VISION_BACKEND="python"):
            self.assertFalse(runtime.package_runtime(self.model.parent))
            with self.assertRaisesRegex(ValueError, "Rust"):
                runtime.LiveOnnx(live_worker.model_signature(self.model))

    def test_auto_annotation_remains_pt_only(self):
        with self.assertRaisesRegex(ValueError, "图片自动标注"):
            image_annotations.validate_options(self.options)
