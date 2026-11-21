"""离线 CPU 微型检测/SEG 真实训练与预测；仅使用合成数据和本地架构。"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from PIL import Image, ImageDraw
import annotation_io
import task_jobs
import tool_core
import torch
from ultralytics import YOLO
import ultralytics


def main():
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(prefix="yolo_seg_e2e_", dir="C:/tmp") as temporary:
        root = Path(temporary)
        dataset = root / "dataset"
        for split, count in (("train", 4), ("val", 2)):
            images, labels = dataset / "images" / split, dataset / "labels" / split
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            for i in range(count):
                image_path = images / f"sample{i}.png"
                image = Image.new("RGB", (96, 96), (30, 30, 30))
                points = [(15 + i, 15), (75, 15), (75, 50), (50, 50), (50, 80), (15 + i, 80)]
                ImageDraw.Draw(image).polygon(points, fill=(220, 60 + i * 10, 30))
                image.save(image_path)
                shape = annotation_io.Shape("item", points, "polygon")
                text, _ = annotation_io.annotation_text(image_path, [shape], (96, 96), ["item"], "labelme", labels)
                (labels / f"sample{i}.json").write_text(text, encoding="utf-8")
        (dataset / "classes.txt").write_text("item\n", encoding="utf-8")
        original_hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in dataset.rglob("*") if p.is_file()}
        for task, architecture in (("detect", "yolo11.yaml"), ("segment", "yolo11-seg.yaml")):
            cfg = Path(ultralytics.__file__).parent / "cfg/models/11" / architecture
            local_model = root / f"fixture-{task}.pt"
            YOLO(str(cfg)).save(str(local_model))
            command = [sys.executable, str(REPO / "task_jobs.py"), "--job", "train",
                       "--task", task, "--dataset_root", str(dataset), "--model", str(local_model),
                       "--project_root", str(root), "--epochs", "1", "--imgsz", "64",
                       "--batch", "2", "--workers", "0", "--device", "cpu", "--amp", "0"]
            started = time.monotonic()
            result = subprocess.run(command, cwd=REPO, text=True, encoding="utf-8", errors="replace",
                                    capture_output=True, timeout=120,
                                    env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            output = result.stdout + result.stderr
            if result.returncode:
                print(output[-16000:])
                raise AssertionError(f"{task} training failed: {result.returncode}")
            saved = [line.split("SAVE_DIR:", 1)[1].strip()
                     for line in output.splitlines() if line.startswith("SAVE_DIR:")]
            assert len(saved) == 1
            run = Path(saved[0])
            best = run / "weights/best.pt"
            assert best.is_file()
            csv_header = (run / "results.csv").read_text(encoding="utf-8").splitlines()[0]
            suffix = "M" if task == "segment" else "B"
            assert f"metrics/mAP50({suffix})" in csv_header
            prediction = task_jobs.run_predict_task(str(best), str(dataset / "images/val"),
                                                    0.00001, str(root / "predict_out"), device="cpu")
            assert Path(prediction).is_dir()
            report = annotation_io.import_predictions(dataset / "images/val", Path(prediction) / "labels",
                                                       root / "rest_labels" / task, ["item"])
            print(f"PASS REAL {task}: best.pt + {suffix} metrics + prediction; "
                  f"labels={report['copied']} polygons={report['polygons']} "
                  f"elapsed={time.monotonic() - started:.1f}s")
        # 验证原 final-split 复制逻辑对多边形 TXT 仍兼容。
        rest_images, rest_labels = root / "images_all", root / "rest_labels_manual"
        rest_images.mkdir()
        rest_labels.mkdir()
        for i in range(10):
            image = rest_images / f"rest{i}.png"
            Image.new("RGB", (96, 96), "white").save(image)
            shape = annotation_io.Shape("item", [(10, 10), (80, 10), (80, 80), (10, 80)], "polygon")
            text, _ = annotation_io.annotation_text(image, [shape], (96, 96), ["item"], "yolo_segment", rest_labels)
            (rest_labels / f"rest{i}.txt").write_text(text, encoding="utf-8")
        final = root / "final_dataset"
        tool_core.run_split(str(rest_images), str(rest_labels), str(final), class_names=["item"])
        yaml_path, report = annotation_io.prepare_training_dataset(final, root, ["item"], "segment")
        assert report["counts"] == {"train": 7, "val": 2, "test": 1}
        assert "final_dataset" in yaml_path
        assert original_hashes == {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in dataset.rglob("*") if p.is_file()}
        print("PASS SEG final split 7/2/1 and second-training data preparation; originals unchanged")
        print("REAL TASK E2E OK (tiny synthetic runs validate plumbing, not model quality)")


if __name__ == "__main__":
    main()
