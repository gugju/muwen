"""Run from a deployed bundle with Python, Ultralytics and the matching runtime."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error("需要本地图片")
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    from ultralytics import YOLO
    root = Path(__file__).resolve().parent
    info = json.loads((root / "manifest.json").read_text("utf8"))
    path = root / info["model"]
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != info["sha256"]:
            raise ValueError("部署模型校验不一致")
    image = args.image.resolve()
    os.chdir(root)
    model = YOLO(path.name, task=info["task"])
    results = model.predict(source=str(image), device="cpu", imgsz=info["input"][-1],
                            rect=False, save=True, project=str(root / "predictions"), name="run")
    print(results[0].save_dir)


if __name__ == "__main__":
    main()
