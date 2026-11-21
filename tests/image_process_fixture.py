"""图片标注 QProcess 停止、缺失结束消息等测试，不加载模型。"""
import argparse
import json
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--mode")
parser.add_argument("--scenario", required=True)
args = parser.parse_args()
options = json.loads(sys.stdin.readline())


def emit(kind, **data):
    print("YOLO_LIVE:" + json.dumps(dict(type=kind, **data)), flush=True)


if args.scenario == "empty":
    sys.exit(0)
emit("annotation_started", session_dir=options["annotation_output"], total=1, task="detect")
if args.scenario == "hang":
    while True:
        time.sleep(.05)
if args.scenario == "bad_progress":
    emit("image_result", processed=-1, total=1, saved=0, empty=0, failed=0)
for line in sys.stdin:
    if line.strip() == "stop":
        emit("ended", reason="标注已停止", processed=0, total=1, saved=0, empty=0, failed=0)
        break
