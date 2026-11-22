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
            ml.validate_preprocessing(options.get("preprocessing"))
            data = ml.scan_dataset(options, stop)
            train, val = ml.split_records(data)
            emit("inspected", task=data["task"], names=data["names"], total=len(data["records"]),
                 train=len(train), validation=len(val))
        elif options.get("action") == "train":
            ml.train(options, stop, emit)
        elif options.get("action") == "predict":
            ml.predict(options, stop, emit)
        elif options.get("action") == "preprocess":
            import base64
            import cv2
            import numpy as np
            ml.check_stop(stop)
            frame = ml.decode_image(options.get("preview_source", ""))
            processor = ml.Features(options.get("preprocessing"))
            color, gray, mask = processor.process(frame)
            if mask is not None:
                color = cv2.bitwise_and(color, color, mask=mask)
            if not processor.config["use_color"]:
                color = cv2.cvtColor(cv2.cvtColor(color, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            tiles = [cv2.resize(frame, (256, 256)), cv2.resize(color, (256, 256), interpolation=cv2.INTER_NEAREST),
                     cv2.resize(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), (256, 256), interpolation=cv2.INTER_NEAREST)]
            image = np.concatenate(tiles, axis=1)
            ml.check_stop(stop)
            jpeg = ml.preview(image, "左：原图（拉伸展示） | 中：颜色支路 / HSV 掩膜 | 右：实际 HOG 灰度输入", [], [])
            emit("preview", jpeg=base64.b64encode(jpeg).decode("ascii"))
            emit("preprocessed", feature_size=ml.feature_size(processor.config), width=processor.config["width"], height=processor.config["height"])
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
