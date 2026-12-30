from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import live_worker as worker


class Values:
    def __init__(self, values):
        self.values = values

    def cpu(self):
        return self

    def tolist(self):
        return self.values


class Capture:
    def __init__(self, frames=3, opened=True):
        self.frames, self.opened = frames, opened
        self.index = 0
        self.released = False

    def isOpened(self):
        return self.opened

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return 100
        return self.index * 10

    def read(self):
        if self.index >= self.frames:
            return False, None
        self.index += 1
        return True, np.zeros((32, 48, 3), dtype=np.uint8)

    def release(self):
        self.released = True


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="live_worker_test_")
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.model = root / "模型.pt"
        self.model.write_bytes(b"test-placeholder")
        self.video = root / "视频.avi"
        self.video.touch()
        self.options = dict(model=str(self.model), source_kind="video", video=str(self.video),
                            conf=0.25, imgsz=64, device="cpu", cooldown=0,
                            event_classes=[0], output=str(root / "事件"))
        self.metadata = dict(signature=worker.model_signature(self.model), task="detect", names={"0": "行人"})
        self.messages = []

    def publish(self, kind, **data):
        self.messages.append(dict(type=kind, **data))

    def model_stub(self, failure=False):
        result = types.SimpleNamespace(boxes=types.SimpleNamespace(
            xyxy=Values([[1, 1, 20, 20]]), cls=Values([0]), conf=Values([0.9])))
        def predict(*args, **kwargs):
            if failure:
                raise RuntimeError("inference failed")
            return [result]
        return types.SimpleNamespace(predict=predict)

    def run_capture(self, cap, model=None, stop=None):
        worker.run_detection(model or self.model_stub(), self.options, self.metadata,
                             stop or threading.Event(), capture=cap, publish=self.publish)

    def test_last_frame_is_published_even_when_preview_is_throttled(self):
        cap = Capture(frames=3)
        with patch.object(worker.time, "monotonic", return_value=0):
            self.run_capture(cap)
        frames = [m for m in self.messages if m["type"] == "frame"]
        self.assertEqual(frames[-1]["frame_index"], 3)
        self.assertEqual(self.messages[-1]["type"], "ended")
        self.assertTrue(cap.released)
        events = [m for m in self.messages if m["type"] == "event"]
        self.assertEqual(len(events), 1)
        self.assertTrue(Path(events[0]["record"]["screenshot"]).is_file())

    def test_only_published_previews_encoded(self):
        with patch.object(worker, "encode_jpeg", wraps=worker.encode_jpeg) as encode, \
                patch.object(worker.time, "monotonic", return_value=1), \
                patch.object(threading.Event, "wait", return_value=False):
            self.run_capture(Capture(frames=10))
        self.assertEqual([m["frame_index"] for m in self.messages if m["type"] == "frame"], [1, 10])
        self.assertEqual(sum(len(call.args) == 2 for call in encode.call_args_list), 2)
        self.assertTrue(any(m["type"] == "event" for m in self.messages))

    def test_undecodable_video_is_error_not_success(self):
        cap = Capture(frames=0)
        with self.assertRaisesRegex(RuntimeError, "解码"):
            self.run_capture(cap)
        self.assertTrue(cap.released)

    def test_capture_failure_releases_device(self):
        cap = Capture(opened=False)
        with self.assertRaisesRegex(RuntimeError, "打开"):
            self.run_capture(cap)
        self.assertTrue(cap.released)

    def test_inference_failure_releases_device(self):
        cap = Capture()
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            self.run_capture(cap, self.model_stub(failure=True))
        self.assertTrue(cap.released)

    def test_cooperative_stop_releases_device_and_does_not_infer(self):
        cap = Capture()
        stop = threading.Event()
        stop.set()
        self.run_capture(cap, self.model_stub(failure=True), stop)
        self.assertEqual(self.messages[-1]["reason"], "已停止")
        self.assertEqual(cap.index, 0)
        self.assertTrue(cap.released)

    def test_invalid_options_do_not_create_output(self):
        for values in ({"conf": True}, {"cooldown": True}, {"conf": float("nan")},
                       {"imgsz": True}, {"device": "cuda:0"}, {"source_kind": "url"},
                       {"source_kind": "camera", "camera": -1}, {"output": ""}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                worker.validate_options(dict(self.options, **values))
        self.assertFalse(Path(self.options["output"]).exists())

    def test_changed_model_refused(self):
        self.options["expected_signature"] = dict(self.metadata["signature"])
        self.model.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "已改变"):
            worker.validate_options(self.options)

    def test_cli_loads_and_exits_while_control_pipe_remains_open(self):
        checkpoint = Path(worker.__file__).parent / "yolo11n.pt"
        if not checkpoint.is_file():
            self.skipTest("Local trusted yolo11n.pt not installed; no downloads")
        options = dict(self.options, model=str(checkpoint))
        proc = subprocess.Popen([sys.executable, "-u", worker.__file__, "--mode", "run"],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            proc.stdin.write((json.dumps(options) + "\n").encode("utf-8"))
            proc.stdin.flush()
            # 不关闭控制管道：模型初始化与退出均不能依赖 stdin EOF。
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.fail("Worker hung while control pipe was open")
            output = proc.stdout.read().decode("utf-8", errors="replace")
            self.assertIn('"type": "model"', output)
            self.assertIn('"type": "error"', output)
            self.assertEqual(proc.returncode, 2)  # 空视频应报错，不假装完成。
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                stream.close()

    def test_unsupported_task_refused_and_segment_counts_boxes(self):
        with self.assertRaisesRegex(ValueError, "首版仅支持"):
            worker.describe_model(types.SimpleNamespace(task="classify"), {})
        result = worker.describe_model(types.SimpleNamespace(task="segment", names=["目标"]), {})
        self.assertEqual(result["names"], {"0": "目标"})
        self.assertEqual(worker.detections_from_result(types.SimpleNamespace(boxes=None)), [])

    def test_real_local_segment_architecture_processes_video_without_download(self):
        from task_jobs import offline_job
        @offline_job
        def check():
            import torch
            from ultralytics import YOLO
            import ultralytics
            torch.set_num_threads(2)
            # 随机初始化的本地架构只用于验证 SEG 推理管线，不评估精度。
            architecture = Path(ultralytics.__file__).parent / "cfg/models/11/yolo11-seg.yaml"
            if not architecture.is_file():
                self.skipTest("Local SEG architecture unavailable; no downloads")
            model = YOLO(str(architecture))
            checkpoint = self.video.parent / "segment.pt"
            model.save(str(checkpoint))
            video = self.video.parent / "segment.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (48, 32))
            self.assertTrue(writer.isOpened())
            try:
                for _ in range(2):
                    writer.write(np.zeros((32, 48, 3), dtype=np.uint8))
            finally:
                writer.release()
            options = dict(self.options, model=str(checkpoint), video=str(video), event_classes=[])
            metadata = worker.describe_model(model, worker.model_signature(checkpoint))
            worker.run_detection(model, options, metadata, threading.Event(), publish=self.publish)
            frames = [m for m in self.messages if m["type"] == "frame"]
            self.assertEqual(frames[-1]["frame_index"], 2)
            self.assertTrue(all(v == 0 for v in frames[-1]["counts"].values()))
            self.assertEqual(self.messages[-1]["reason"], "视频播放结束")
            self.assertEqual(metadata["task"], "segment")
        check()


if __name__ == "__main__":
    unittest.main()
