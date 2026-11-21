"""Qt 进程生命周期测试专用；不加载模型、不打开摄像头。"""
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
if args.scenario == "bad_protocol":
    print("YOLO_LIVE:[]", flush=True)
    # 保持进程直到收到 stop，验证解析错误会请求停止。
elif args.scenario == "hang":
    emit("started", session_dir=options["output"])
    while True:
        time.sleep(0.05)
else:
    emit("started", session_dir=options["output"])
    emit("frame", jpeg="this-is-not-base64!", counts={"0": 1}, frame_index=1, source_seconds=0, fps=1)

for line in sys.stdin:
    if line.strip() == "stop":
        emit("ended", reason="已停止", frames=0)
        break
