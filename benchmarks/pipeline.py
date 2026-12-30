"""Deterministic local dataset and preview microbenchmarks. No user files required."""
import argparse
import base64
from pathlib import Path
import statistics
import sys
import tempfile
import time

import cv2
import numpy as np
from PySide6.QtGui import QImage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dataset_library as library
import vision_backend
from live_worker import encode_jpeg


def measure(title, fn, repeat):
    fn()
    elapsed = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        elapsed.append((time.perf_counter()-start)*1000)
    print(f"{title}: {statistics.median(elapsed):.2f} ms median ({repeat} trials)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=int, default=300)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    rng = np.random.default_rng(9)
    frame = cv2.resize(rng.integers(0, 256, (135, 240, 3), dtype=np.uint8), (1920, 1080))

    def previews(interval):
        for i in range(30):
            if i % interval == 0:
                data = base64.b64encode(encode_jpeg(frame, 1280))
            if i % 3 == 0:
                img = QImage.fromData(base64.b64decode(data, validate=True), "JPEG")
                assert img.width() == 1280

    measure("30 encodes, 10 decodes", lambda: previews(1), args.repeat)
    measure("10 encodes, 10 decodes", lambda: previews(3), args.repeat)
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        (root / "classes.txt").write_text("nut\n")
        for i in range(args.images):
            pic = frame.copy()
            cv2.putText(pic, str(i), (150, 300), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4)
            ok, data = cv2.imencode(".jpg", pic, [cv2.IMWRITE_JPEG_QUALITY, 85])
            assert ok
            (root / f"{i:05}.jpg").write_bytes(data)
            (root / f"{i:05}.txt").write_text("0 0.5 0.5 0.3 0.4\n")
        vision_backend.CACHE = root / "cache"
        print("backend:", "Rust" if vision_backend.native else "Python")
        dataset = library.inspect(root)
        assert len(dataset.samples) == args.images and dataset.distribution["nut"] == args.images
        measure(f"scan {args.images}", lambda: library.inspect(root), args.repeat)
        rows = dataset.samples[:24]
        start = time.perf_counter()
        for row in rows:
            library.preview(row, (178, 214))
        print(f"cold {len(rows)}: {(time.perf_counter() - start)*1000:.2f} ms")
        measure(f"warm preview {len(rows)}", lambda: [library.preview(r, (178, 214)) for r in rows], args.repeat)


if __name__ == "__main__":
    main()
