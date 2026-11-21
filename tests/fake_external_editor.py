"""模拟已载入外部框后的保存；验证 GUI 子进程闭环，不替代真实编辑器验收。"""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--images", required=True)
parser.add_argument("--labels", required=True)
parser.add_argument("--classes", required=True)
parser.add_argument("--editor", required=True)
args = parser.parse_args()
images, labels = Path(args.images), Path(args.labels)
assert Path(args.classes).suffix == ".txt"
assert Path(args.classes).read_text(encoding="utf-8-sig").strip() == "pill"
assert (images / "药片.png").is_file()
if args.editor == "labelme":
    native = labels / "药片.json"
    data = json.loads(native.read_text(encoding="utf-8"))
    assert data["shapes"][0]["label"] == "pill"
    assert data["shapes"][0]["shape_type"] == "rectangle"
    assert data["shapes"][0]["points"] == [[30.0, 20.0], [70.0, 60.0]]
    data["shapes"][0]["points"] = [[10, 10], [90, 70]]
    native.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
else:
    assert (labels / "药片.txt").read_text(encoding="utf-8").split() == ["0", "0.5", "0.5", "0.4", "0.5"]
    (labels / "药片.txt").write_text("0 0.3 0.5 0.4 0.5\n", encoding="utf-8")
print("FAKE_EXTERNAL_EDITOR_LOADED_AND_SAVED")
