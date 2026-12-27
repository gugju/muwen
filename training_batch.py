"""Freeze the inputs for a training queue and correlate output by position, not UI text."""
import csv
import math
from pathlib import Path
import uuid

import tool_core as core


def metrics(run):
    values = core.read_results_summary(run["save_dir"]) if run.get("ok") and run.get("save_dir") else {}
    suffix = "M" if run.get("task") == "segment" else "B"

    def number(field):
        value = (values or {}).get(f"metrics/{field}({suffix})")
        return value if isinstance(value, (int, float)) and math.isfinite(value) else None

    return {"map50": number("mAP50"), "map95": number("mAP50-95")}


def comparison_rows(runs):
    rows = []
    for run in runs:
        task = run.get("task", "detect")
        ok = bool(run.get("ok") and run.get("save_dir"))
        row = dict(model=run["model"], task=task, metric_kind="mask" if task == "segment" else "box",
                   ok=ok, status="ok" if ok else "fail", elapsed=run.get("elapsed"),
                   save_dir=run.get("save_dir", ""))
        if "map50" in run:
            row.update(map50=run["map50"], map95=run["map95"])
        else:
            row.update(metrics(run))
        rows.append(row)
    return rows


def write_comparison(root, rows):
    if not root or not Path(root).is_dir():
        return None
    folder = Path(root) / "result"
    folder.mkdir(exist_ok=True)
    segment = rows and rows[0]["task"] == "segment"
    path = folder / ("compare_summary_segment.csv" if segment else "compare_summary.csv")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(["model", "task", "metric_kind", "status", "map50", "map50_95",
                      "elapsed_sec", "save_dir"])
        for row in rows:
            out.writerow([row[k] for k in ("model", "task", "metric_kind", "status",
                                           "map50", "map95", "elapsed", "save_dir")])
    return str(path)


class TrainingBatch:
    def __init__(self, root, task, models, parameters):
        self.root = root
        self.index = 0
        self.runs = [
            dict(id=uuid.uuid4().hex, model=model, task=task, save_dir="", elapsed=0.0, ok=False,
                 parameters=dict(parameters, model=path, task=task, project_root=root))
            for model, path in models
        ]

    @property
    def current(self):
        return self.runs[self.index]

    def complete(self, code, elapsed, stopped):
        run = self.current
        ok = code == 0 and not stopped and bool(run["save_dir"])
        run.update(ok=ok, elapsed=elapsed)
        run.update(metrics(run))
        if code == 0 and not stopped and not run["save_dir"]:
            run["error"] = "训练退出时没有返回结果目录"
        status = "stopped" if stopped else "success" if ok else "failed"
        changes = [(run, status, code)]
        self.index += 1
        if stopped:
            changes.extend((r, "cancelled", None) for r in self.runs[self.index:])
            self.index = len(self.runs)
        return changes

    def commands(self, python, script):
        for index, run in enumerate(self.runs, 1):
            command = [python, script, "--job", "train"]
            for name, value in run["parameters"].items():
                command.extend(["--" + name, str(value)])
            yield run, command, f"训练 {run['model']} ({index}/{len(self.runs)})"
