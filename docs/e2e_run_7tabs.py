#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""驱动 tool_core 跑通 7 页签流程（无 GUI；标注用本地 best.pt 代替 labelImg）。"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

TOOL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOL_DIR))
import tool_core as core  # noqa: E402

PROJECT = Path(r"D:\00software\mimo\yolo train\e2e-runs\proj_e2e")
VIDEO_SRC = Path(r"D:\00software\gangzhu\videos")
BEST_PT = Path(r"D:\00software\ultralytics-8.4.67\runs\detect\result\yolov8n-33\weights\best.pt")
LOCAL_WEIGHT = TOOL_DIR / "yolov8n.pt"
PY = sys.executable

report: list[dict] = []


def step(n: int, title: str, fn):
    t0 = time.time()
    entry = {"tab": n, "title": title, "status": "running"}
    print(f"\n{'='*60}\n[TAB {n}] {title}\n{'='*60}", flush=True)
    try:
        result = fn()
        entry["status"] = "PASS"
        entry["seconds"] = round(time.time() - t0, 2)
        entry["result"] = result
        print(f"[TAB {n}] PASS ({entry['seconds']}s)", flush=True)
    except Exception as e:
        entry["status"] = "FAIL"
        entry["seconds"] = round(time.time() - t0, 2)
        entry["error"] = f"{type(e).__name__}: {e}"
        print(f"[TAB {n}] FAIL: {e}", flush=True)
        traceback.print_exc()
        report.append(entry)
        raise
    report.append(entry)
    return result


def count_imgs(d: Path) -> int:
    return len(core.list_images(str(d)))


def write_yolo_label(img_path: Path, label_dir: Path, fallback: bool = False):
    """优先用 best.pt 标注；无检出且 fallback 时写中心伪标签，保证链路可训练。"""
    from ultralytics import YOLO
    import numpy as np

    label_dir.mkdir(parents=True, exist_ok=True)
    txt = label_dir / (img_path.stem + ".txt")
    model = YOLO(str(BEST_PT))
    r = model.predict(source=str(img_path), conf=0.1, verbose=False)[0]
    lines = []
    if r.boxes is not None and len(r.boxes):
        xywhn = r.boxes.xywhn.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy().astype(int)
        for c, (cx, cy, w, h) in zip(clss, xywhn):
            lines.append(f"{int(c)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    if not lines and fallback:
        lines.append("0 0.500000 0.500000 0.150000 0.150000")
        return "fallback"
    if not lines:
        return "empty"
    txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "labeled"


def label_split_dir(img_dir: Path, lbl_dir: Path) -> dict:
    from ultralytics import YOLO
    model = YOLO(str(BEST_PT))
    stats = {"labeled": 0, "fallback": 0, "empty": 0}
    lbl_dir.mkdir(parents=True, exist_ok=True)
    for name in core.list_images(str(img_dir)):
        img_path = img_dir / name
        txt = lbl_dir / (Path(name).stem + ".txt")
        r = model.predict(source=str(img_path), conf=0.1, verbose=False)[0]
        lines = []
        if r.boxes is not None and len(r.boxes):
            xywhn = r.boxes.xywhn.cpu().numpy()
            clss = r.boxes.cls.cpu().numpy().astype(int)
            for c, (cx, cy, w, h) in zip(clss, xywhn):
                lines.append(f"{int(c)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        if not lines:
            lines.append("0 0.500000 0.500000 0.150000 0.150000")
            stats["fallback"] += 1
        else:
            stats["labeled"] += 1
        txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return stats


def _rmtree_force(path: Path):
    """Windows：清除只读后强制删除目录（上次 E2E 残留的只读视频会挡住 rmtree）。"""
    def _on_error(func, p, exc_info):
        try:
            os.chmod(p, 0o666)
            func(p)
        except Exception:
            pass
    if path.exists():
        for root, dirs, files in os.walk(path):
            for name in dirs + files:
                try:
                    os.chmod(os.path.join(root, name), 0o666)
                except Exception:
                    pass
        shutil.rmtree(path, onerror=_on_error)


def main():
    if PROJECT.exists():
        _rmtree_force(PROJECT)
    PROJECT.mkdir(parents=True)

    # copy a small video subset (stable input, avoid touching originals)
    video_dir = PROJECT / "_videos_in"
    video_dir.mkdir()
    vids = sorted(VIDEO_SRC.glob("*.mp4"))[:2]
    if not vids:
        raise RuntimeError(f"no videos in {VIDEO_SRC}")
    for v in vids:
        shutil.copy2(v, video_dir / v.name)

    imgs_all = PROJECT / "images_all"
    dataset = PROJECT / "dataset"
    rest_labels = PROJECT / "rest_labels"
    final_ds = PROJECT / "final_dataset"
    predict_out = PROJECT / "predict_out"

    # ---- Tab1 extract ----
    def tab1():
        core.run_extract(str(video_dir), str(imgs_all), fps_extract=5.0,
                         dedup=False)
        n = count_imgs(imgs_all)
        if n <= 0:
            raise RuntimeError("extract produced 0 images")
        return {"images": n}

    r1 = step(1, "视频抽帧", tab1)

    # ---- Tab2 move20 ----
    def tab2():
        stats = core.run_move20(str(imgs_all), str(dataset),
                                sample_ratio=0.2, inner_train_ratio=0.7,
                                class_names=("gangzhu",))
        train_n = count_imgs(dataset / "images" / "train")
        val_n = count_imgs(dataset / "images" / "val")
        remain = count_imgs(imgs_all)
        if train_n + val_n <= 0:
            raise RuntimeError("move20 produced empty dataset")
        if remain <= 0:
            raise RuntimeError("no images left for later predict (step5)")
        return {**stats, "train_imgs": train_n, "val_imgs": val_n,
                "remaining": remain}

    r2 = step(2, "抽取20%到dataset", tab2)

    # ---- Tab3 label (labelImg substitute: best.pt auto-label + fallback) ----
    def tab3():
        out = {}
        for split in ("train", "val"):
            img_d = dataset / "images" / split
            lbl_d = dataset / "labels" / split
            out[split] = label_split_dir(img_d, lbl_d)
            n_txt = len(list(lbl_d.glob("*.txt")))
            if n_txt <= 0:
                raise RuntimeError(f"no labels written for {split}")
            out[f"{split}_txt"] = n_txt
        return out

    r3 = step(3, "标注(自动代替labelImg)", tab3)

    # ---- Tab4 first train ----
    def tab4():
        yaml_path = dataset / "dataset.yaml"
        core.build_yaml(str(dataset), ["gangzhu"], str(yaml_path))
        # absolute weight path so cwd does not matter
        model = str(LOCAL_WEIGHT if LOCAL_WEIGHT.is_file() else "yolov8n.pt")
        save_dir = core.run_train(
            data=str(yaml_path), model=model, project_root=str(PROJECT),
            epochs=3, imgsz=64, batch=4, patience=50, copy_paste=0.0,
            workers=0, cache_ram=False, device="0", seed=0,
        )
        best = Path(save_dir) / "weights" / "best.pt"
        last = Path(save_dir) / "weights" / "last.pt"
        use_pt = best if best.is_file() else last
        if not use_pt.is_file():
            raise RuntimeError(f"no weights under {save_dir}")
        return {"save_dir": str(save_dir), "weights": str(use_pt)}

    r4 = step(4, "第一次训练", tab4)

    # ---- Tab5 predict rest ----
    def tab5():
        # Use freshly trained weights if present; else known-good best.pt
        weights = r4.get("weights") if isinstance(r4, dict) else None
        if not weights or not Path(weights).is_file():
            weights = str(BEST_PT)
        save_dir = core.run_predict(
            weights=weights, source_dir=str(imgs_all), conf=0.25,
            project=str(predict_out), name="predict1",
        )
        pred_labels = Path(save_dir) / "labels"
        n = core.post_predict_copy(str(pred_labels), str(rest_labels))
        # Ensure rest_labels cover remaining images (fallback fill for empty preds)
        stats = {"copied_txt": n}
        missing = []
        for name in core.list_images(str(imgs_all)):
            stem = Path(name).stem
            txt = rest_labels / f"{stem}.txt"
            if not txt.is_file():
                # try best.pt again at lower conf; else fallback box
                r = label_split_dir(imgs_all, rest_labels)
                stats["refill"] = r
                break
        # final guarantee: every rest image has a txt so split can pair
        refilled = 0
        for name in core.list_images(str(imgs_all)):
            stem = Path(name).stem
            txt = rest_labels / f"{stem}.txt"
            if not txt.is_file():
                txt.write_text("0 0.500000 0.500000 0.150000 0.150000\n",
                               encoding="utf-8")
                refilled += 1
        stats["fallback_txt"] = refilled
        stats["rest_labels"] = len(list(rest_labels.glob("*.txt")))
        if stats["rest_labels"] <= 0:
            raise RuntimeError("rest_labels empty")
        return stats

    r5 = step(5, "预测剩余80%", tab5)

    # ---- Tab6 final split ----
    def tab6():
        out = core.run_split(str(imgs_all), str(rest_labels), str(final_ds),
                             r_train=0.7, r_val=0.2, empty_bg=True)
        for split in ("train", "val"):
            if out.get(split, 0) <= 0:
                raise RuntimeError(f"final_dataset {split} empty: {out}")
        return out

    r6 = step(6, "最终划分70/20/10", tab6)

    # ---- Tab7 second train on final_dataset ----
    def tab7():
        yaml_path = final_ds / "final_dataset.yaml"
        core.build_yaml(str(final_ds), ["gangzhu"], str(yaml_path))
        model = str(LOCAL_WEIGHT if LOCAL_WEIGHT.is_file() else "yolov8n.pt")
        save_dir = core.run_train(
            data=str(yaml_path), model=model, project_root=str(PROJECT),
            epochs=3, imgsz=64, batch=4, patience=50, copy_paste=0.0,
            workers=0, cache_ram=False, device="0", seed=0,
        )
        best = Path(save_dir) / "weights" / "best.pt"
        last = Path(save_dir) / "weights" / "last.pt"
        use_pt = best if best.is_file() else last
        if not use_pt.is_file():
            raise RuntimeError(f"no weights under {save_dir}")
        return {"save_dir": str(save_dir), "weights": str(use_pt)}

    r7 = step(7, "第二次训练(final_dataset)", tab7)

    summary = {
        "project": str(PROJECT),
        "tab1_extract_images": r1,
        "tab2_move20": r2,
        "tab3_label": r3,
        "tab4_train": r4,
        "tab5_predict": r5,
        "tab6_split": r6,
        "tab7_train2": r7,
        "steps": report,
        "all_pass": all(s.get("status") == "PASS" for s in report),
    }
    out_json = TOOL_DIR / "docs" / "e2e_7tabs_report.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print("\nALL STEPS PASS" if summary["all_pass"] else "\nSOME STEPS FAILED")
    print(f"Report: {out_json}")
    return 0 if summary["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
