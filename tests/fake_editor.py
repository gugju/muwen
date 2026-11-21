"""测试用外部标注进程，不替代真实 Labelme 验收。"""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--labels", required=True)
args = parser.parse_args()
directory = Path(args.labels)
directory.mkdir(parents=True, exist_ok=True)
(directory / "目标.json").write_text(json.dumps({
    "imageWidth": 100, "imageHeight": 80, "imageData": None,
    "shapes": [{"label": "目标", "shape_type": "polygon", "group_id": None,
                "points": [[10, 10], [80, 10], [80, 60], [10, 60]]}]
}, ensure_ascii=False), encoding="utf-8")
print("FAKE_EDITOR_SAVED")
