"""Read-only project inventory. File coverage is separate from training validation."""
from dataclasses import dataclass
import os
from pathlib import Path

import tool_core as core


@dataclass(frozen=True)
class WorkflowStatus:
    done: tuple = (False,) * 7
    sampled: int = 0
    annotated: int = 0
    remaining: int = 0
    paired: int = 0


def _coverage(images, labels):
    """Match only files in this split. An explicitly empty label is a background."""
    names = core.list_images(images)
    if not names or not labels.is_dir():
        return len(names), 0
    with os.scandir(labels) as entries:
        stems = {os.path.normcase(os.path.splitext(f.name)[0]) for f in entries
                 if f.name.lower().endswith((".txt", ".xml", ".json"))
                 and f.name.lower() != "classes.txt" and f.is_file()}
    paired = sum(os.path.normcase(os.path.splitext(n)[0]) in stems for n in names)
    return len(names), paired


def _training_runs(result):
    first = second = False
    for directory, _, files in os.walk(result):
        if "args.yaml" not in files:
            continue
        run = Path(directory)
        if not (run / "weights" / "best.pt").is_file():
            continue
        try:
            with (run / "args.yaml").open(encoding="utf-8", errors="replace") as stream:
                data = next((line.split(":", 1)[1].strip() for line in stream
                             if line.startswith("data:")), "")
        except OSError:
            continue
        parts = data.replace("\\", "/").split("/")
        if "final_dataset" in parts:
            second = True
        elif data:
            first = True
        if first and second:
            break
    return first, second


def scan_project(root):
    if not root or not os.path.isdir(root):
        return WorkflowStatus()
    root = Path(root)
    dataset = root / "dataset"
    remaining, paired = _coverage(root / "images_all", root / "rest_labels")
    train, labeled_train = _coverage(dataset / "images/train", dataset / "labels/train")
    val, labeled_val = _coverage(dataset / "images/val", dataset / "labels/val")
    sampled = train + val
    annotated = labeled_train + labeled_val
    first, second = _training_runs(root / "result")
    final = bool(core.list_images(root / "final_dataset/images/train"))
    done = (remaining > 0 or sampled > 0,
            train > 0 and (dataset / "classes.txt").is_file(),
            sampled > 0 and annotated == sampled,
            first, paired > 0, final, final and second)
    return WorkflowStatus(done, sampled, annotated, remaining, paired)
