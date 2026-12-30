"""Measure live inference including pipe overhead and compare with Ultralytics on the same ONNX."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import live_worker
from native_runtime import LiveOnnx


def video_test(frame, options):
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "input.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, frame.shape[1::-1])
        assert writer.isOpened()
        for _ in range(6):
            writer.write(frame)
        writer.release()
        opts = dict(options, output=temp, video=str(path), source_kind="video", event_classes=[0])
        # Keep the controller connected. EOF is a stop request in the live protocol.
        with tempfile.TemporaryFile() as output, subprocess.Popen(
                [sys.executable, "-u", live_worker.__file__, "--mode", "run"],
                stdin=subprocess.PIPE, stdout=output, stderr=subprocess.STDOUT,
                env=dict(os.environ, PYTHONIOENCODING="utf8")) as proc:
            proc.stdin.write((json.dumps(opts) + "\n").encode())
            proc.stdin.flush()
            try:
                proc.wait(timeout=90)
            except subprocess.TimeoutExpired:
                proc.kill()
                raise
            output.seek(0)
            log = output.read().decode("utf8", "replace")
        rows = [json.loads(line.removeprefix(live_worker.MARKER)) for line in
                log.splitlines() if line.startswith(live_worker.MARKER)]
        assert proc.returncode == 0 and rows[-1]["type"] == "ended" and rows[-1]["frames"] == 6, log[-500:]
        assert any(d["type"] == "frame" and d["frame_index"] == 6 for d in rows)
        print("Video frames:", rows[-1]["frames"], "events:", sum(r["type"] == "event" for r in rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    sig = live_worker.model_signature(args.model)
    options = dict(model=sig["path"], expected_signature=sig, device=args.device, conf=0.25, imgsz=sig["imgsz"])
    frame = cv2.imdecode(np.fromfile(args.image, np.uint8), cv2.IMREAD_COLOR)
    model = LiveOnnx(sig)
    start = time.perf_counter()
    model.start(options)
    try:
        items = model.detect(frame)
        print(f"{args.device}: first frame incl. startup {(time.perf_counter()-start)*1000:.1f} ms", flush=True)
        times = []
        for _ in range(args.repeat):
            start = time.perf_counter()
            items = model.detect(frame)
            times.append((time.perf_counter() - start) * 1000)
        print(f"{len(items)} detections, warm median {median(times):.2f} ms, p95 {np.percentile(times,95):.2f} ms")
    finally:
        model.close()
    if args.video:
        video_test(frame, options)
    if args.compare:
        os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", KMP_DUPLICATE_LIB_OK="TRUE")
        from ultralytics import YOLO
        ref = YOLO(sig["path"], task=model.task).predict(frame, rect=False, imgsz=model.size,
                                                         device="cpu", conf=options["conf"], verbose=False)[0]
        expected = live_worker.detections_from_result(ref)
        assert len(items) == len(expected), (items, expected)
        delta = []
        for d in expected:
            def distance(other):
                return max(abs(a-b) for a, b in zip(other["xyxy"], d["xyxy"]))
            matched = min((x for x in items if x["class_id"] == d["class_id"]), key=distance)
            delta.append(distance(matched))
            items.remove(matched)
        print(f"Matched {len(delta)} boxes, max corner difference {max(delta, default=0):.2f} px")


if __name__ == "__main__":
    main()
