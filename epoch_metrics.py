"""One schema for Ultralytics epoch events and read-only results.csv comparisons."""
import csv
import json
import math
from pathlib import Path
import time

PREFIX = "YOLO_EPOCH:"
FIELDS = {"map95": "mAP50-95", "map50": "mAP50", "precision": "Precision", "recall": "Recall",
          "box": "Box loss", "cls": "Cls loss", "seg": "Seg loss", "val": "Val box loss"}


def parse_row(row, task):
    row = {k.strip(): value for k, value in row.items() if k}
    suffix = "M" if task == "segment" else "B"
    fields = dict(epoch="epoch", box="train/box_loss", cls="train/cls_loss",
                  seg="train/seg_loss", val="val/box_loss")
    for k in ("map95", "map50", "precision", "recall"):
        fields[k] = f"metrics/{FIELDS[k] if k.startswith('map') else k}({suffix})"
    point = {}
    for name, column in fields.items():
        try:
            n = float(row[column])
            if math.isfinite(n):
                point[name] = int(n) if name == "epoch" else n
        except (ValueError, KeyError, TypeError, OverflowError):
            continue
    return point


def load_series(folder, task):
    path = Path(folder) / "results.csv"
    if path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("训练记录超过 16 MB")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [parse_row(row, task) for row in csv.DictReader(stream)]
    return [p for p in rows if p.get("epoch", 0) > 0]


def attach(model, task):
    if not hasattr(model, "add_callback"):
        return
    started = time.monotonic()
    last = 0

    def publish(trainer):
        nonlocal last
        try:
            with Path(trainer.csv).open(encoding="utf-8-sig") as f:
                header = f.readline()
                tail = next(reversed(f.readlines()))
            p = parse_row(next(csv.DictReader([header, tail])), task)
            if p.get("epoch", 0) <= last:
                return
            last = p["epoch"]
            p["total"] = int(trainer.epochs)
            p["seconds"] = round(time.monotonic() - started, 2)
            device = trainer.device
            p["device"] = str(device)
            if device.type == "cuda":
                import torch
                p["memory"] = round(torch.cuda.memory_reserved(device) / 1024**3, 2)
                try:
                    p["gpu"] = int(torch.cuda.utilization(device))
                except Exception:
                    pass
            print("\n" + PREFIX + json.dumps(p, allow_nan=False), flush=True)
        except Exception as exc:
            print(f"[监控] 本轮指标不可用：{exc}", flush=True)

    model.add_callback("on_fit_epoch_end", publish)
