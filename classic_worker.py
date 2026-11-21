"""所选 Python 中的传统机器学习进程；不导入 torch / ultralytics。"""
import json
import sys
import threading

import classic_ml as ml
from live_worker import listen_for_stop, read_options

MARKER = "CV_ML:"
_lock = threading.Lock()


def emit(kind, **data):
    with _lock:
        print(MARKER + json.dumps(dict(type=kind, **data), ensure_ascii=False, allow_nan=False), flush=True)


def main():
    stop, done = threading.Event(), threading.Event()
    try:
        options = read_options(sys.stdin.fileno())
        if not isinstance(options, dict):
            raise ValueError("任务配置必须是对象")
        threading.Thread(target=listen_for_stop, args=(sys.stdin.fileno(), stop, done), daemon=True).start()
        def heartbeat():
            while not done.wait(2):
                emit("heartbeat")
        threading.Thread(target=heartbeat, daemon=True).start()
        if options.get("action") == "inspect":
            data = ml.scan_dataset(options, stop)
            train, val = ml.split_records(data)
            emit("inspected", task=data["task"], names=data["names"], total=len(data["records"]),
                 train=len(train), validation=len(val))
        elif options.get("action") == "train":
            ml.train(options, stop, emit)
        elif options.get("action") == "predict":
            ml.predict(options, stop, emit)
        else:
            raise ValueError("未知传统机器学习任务")
        emit("ended", reason="任务完成")
        return 0
    except ml.Stopped:
        emit("ended", reason="已停止；已完整保存的结果保留")
        return 0
    except Exception as exc:
        emit("error", message=str(exc))
        return 1
    finally:
        done.set()


if __name__ == "__main__":
    raise SystemExit(main())
