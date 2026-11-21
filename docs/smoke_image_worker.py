"""无 Qt 的真实 SEG 数据结构检查 / 本地随机 SEG 权重准备；不下载、不训练。"""
import argparse
from pathlib import Path
import sys
import threading

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import image_annotations as ia
from live_worker import model_signature
from task_jobs import offline_job


@offline_job
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root
    import numpy as np
    from PIL import Image
    import ultralytics
    import torch
    from ultralytics import YOLO
    from ultralytics.engine.results import Results

    # 仅从已安装包读取模型架构，随机权重验证管线，不评估精度。
    architecture = Path(ultralytics.__file__).parent / "cfg/models/11/yolo11-seg.yaml"
    assert architecture.is_file()
    model = YOLO(str(architecture))
    checkpoint = root / "random-seg.pt"
    model.save(str(checkpoint))
    print("PASS local random SEG checkpoint prepared (not trained)", flush=True)

    images = root / "seg-input"
    images.mkdir()
    image = images / "轮廓.png"
    Image.new("RGB", (48, 32)).save(image)
    frame = np.zeros((32, 48, 3), dtype=np.uint8)
    mask = np.zeros((1, 32, 48), dtype=np.float32)
    mask[0, 3:29, 2:35] = 1
    result = Results(frame, str(image), {0: "药片"}, boxes=torch.tensor([[2, 3, 35, 29, .9, 0]]), masks=torch.from_numpy(mask))
    class Model:
        def predict(self, *a, **k):
            return [result]
    options = dict(model=str(checkpoint), source_kind="image", image_source=str(image), conf=.25,
                   imgsz=64, device="cpu", annotation_output=str(root / "seg-structure"), annotation_classes=[0])
    metadata = dict(signature=model_signature(checkpoint), task="segment", names={"0": "药片"})
    session = ia.run_annotation(Model(), options, metadata, threading.Event(), publish=lambda *a, **k: None)
    import json
    report = json.loads((session / "report.json").read_text(encoding="utf-8"))
    assert report["saved"] == 1, report
    from annotation_io import read_annotation
    shapes, _ = read_annotation(session / "images/轮廓.png", session / "labels/轮廓.txt", ["药片"], "yolo_segment")
    assert shapes and shapes[0].kind == "polygon"
    assert (session / "previews/轮廓.jpg").is_file()
    print("PASS actual Ultralytics Results/Masks.xy polygon export", flush=True)


if __name__ == "__main__":
    main()
