"""检测/SEG 训练的新增任务入口；保持原 tool_core.py 不变。"""
from __future__ import annotations

import argparse
from functools import wraps
import os
from pathlib import Path
import sys
import time
import traceback
import uuid
from unittest.mock import patch

import annotation_io
import dataset_sources
import tool_core as core
import training_analysis
import epoch_metrics


def offline_job(function):
    """作业进程内拦截依赖的隐式资源下载，结束后恢复库函数。"""
    @wraps(function)
    def run(*args, **kwargs):
        os.environ["YOLO_AUTOINSTALL"] = "false"
        os.environ["YOLO_OFFLINE"] = "true"
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        try:
            from ultralytics.utils import downloads
        except ImportError as exc:
            raise core.JobError(
                f"训练/预测环境缺少依赖: {exc}\n请手动安装 ultralytics，软件不会自动安装。\n"
                "安装指引: https://docs.ultralytics.com/quickstart/") from exc
        original_is_url = downloads.is_url

        def local_url(url, check=False):
            # check=True 通常用于字体等资源的联网探测，离线任务不探测。
            return False if check else original_is_url(url, check=False)

        def refuse_download(*download_args, **download_kwargs):
            url = download_kwargs.get("url") or (download_args[0] if download_args else "")
            raise core.JobError(f"缺少本地运行资源，需要你先下载: {url}\n工具不会自动下载/安装，请准备资源后重试。")

        with patch.object(downloads, "is_url", side_effect=local_url), \
             patch.object(downloads, "safe_download", side_effect=refuse_download):
            return function(*args, **kwargs)
    return run


def local_model_path(model):
    try:
        model_path = Path(model).expanduser()
        candidates = [model_path, Path(__file__).parent / model_path]
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate.resolve())
    except (OSError, RuntimeError, ValueError) as exc:
        raise core.JobError(f"无法访问本地模型: {model}：{exc}") from exc
    raise core.JobError(
        f"本地模型不存在: {model}\n为避免隐式联网下载，请先下载完整权重，再在软件中选择文件。\n"
        "下载页: https://github.com/ultralytics/assets/releases")


@offline_job
def run_train_task(dataset_root, model, project_root, task="detect", *,
                   images_root=None, labels_root=None, classes_file=None, **params):
    model = local_model_path(model)
    if images_root or labels_root or classes_file:
        source = dataset_sources.resolve_external(dataset_root, images_root, labels_root, classes_file)
        names = source["names"]
        images_root, labels_root = source["images_root"], source["labels_root"]
    else:
        names = core.read_classes(os.path.join(dataset_root, "classes.txt"))
        if not names:
            names = core.read_classes(os.path.join(project_root, "dataset", "classes.txt"))
    # 尽量早地检查标签，避免有问题的数据触发模型初始化或训练。
    annotation_io.inspect_dataset(dataset_root, names, task, images_root=images_root, labels_root=labels_root)
    try:
        y = core._load_yolo(model)
    except ImportError as exc:
        raise core.JobError(
            f"训练环境缺少依赖: {exc}\n请在该 Python 环境安装 ultralytics、Pillow；"
            "软件不会自动安装。https://docs.ultralytics.com/quickstart/") from exc
    if y.task != task:
        label = "实例分割" if task == "segment" else "目标检测"
        raise core.JobError(
            f"选择的是{label}，模型实际任务是 {y.task}: {model}\n"
            "SEG 请使用 -seg 权重；自定义 best.pt 也必须来自对应任务。")
    # GPU 上的自动 AMP 校验可能下载参考权重，离线工作流明确拒绝隐式下载。
    import torch
    if params.get("amp", True) and torch.cuda.is_available() and params.get("device") != "cpu":
        reference = Path.cwd() / "yolo26n.pt"
        if not reference.is_file():
            raise core.JobError("缺少 AMP 检查参考权重 yolo26n.pt，请先下载到工具目录；不会自动下载")
        import zipfile
        if not zipfile.is_zipfile(reference):
            raise core.JobError("AMP 检查参考权重 yolo26n.pt 不完整，请重新下载完整文件")
    core.log(f"＝ 准备{'实例分割 SEG' if task == 'segment' else '目标检测'}训练标签（原标注保留）")
    data, report = annotation_io.prepare_training_dataset(dataset_root, project_root, names, task,
                                                        images_root=images_root, labels_root=labels_root)
    core.log(f"  配对张数: {report['counts']}；缺标签跳过 {len(report['missing'])} 张")
    if report["polygon_to_box"]:
        core.log(f"  {report['polygon_to_box']} 个多边形仅在训练副本中转为外接矩形")
    core.log(f"  训练数据: {data}")
    name = Path(model).stem
    if task == "segment" and "seg" not in name.lower():
        name += "-seg"
    kwargs = {k: v for k, v in params.items() if v is not None}
    kwargs.update(data=data, project=os.path.join(project_root, "result"), name=name)
    core.log(f"＝ 开始训练: {Path(model).name} ({task})")
    epoch_metrics.attach(y, task)
    y.train(**kwargs)
    save_dir = str(y.trainer.save_dir)
    try:
        analysis_path = training_analysis.save_analysis(save_dir, task=task, dataset_report=report)
        core.log(f"  训练诊断: {analysis_path}")
    except (OSError, training_analysis.AnalysisError) as exc:
        core.log(f"  训练已完成，未能生成诊断报告: {exc}")
    core.log(f"＝ 训练完成: {save_dir}")
    core.log(f"SAVE_DIR: {save_dir}")
    return save_dir


@offline_job
def run_predict_task(weights, source, conf, project, device=None):
    # 每次新目录，避免 ultralytics save_txt 的追加行为混合旧框/旧多边形。
    weights = local_model_path(weights)
    name = "predict-" + time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    if not core.list_images(source):
        raise core.JobError(f"没有待预测图片: {source}")
    y = core._load_yolo(weights)
    if y.task not in ("detect", "segment"):
        raise core.JobError(f"当前只支持检测/SEG 预测，所选权重任务是 {y.task}")
    kwargs = dict(source=source, save=True, show=False, save_txt=True,
                  conf=conf, project=project, name=name, exist_ok=False)
    if device is not None:
        kwargs["device"] = device
    core.log(f"＝ 开始预测: {source} ({y.task}, conf={conf})")
    results = y.predict(**kwargs)
    save_dir = str(results[0].save_dir) if results else os.path.join(project, name)
    core.log(f"SAVE_DIR: {save_dir}")
    return save_dir


def main():
    parser = argparse.ArgumentParser(description="YOLO 检测 / 实例分割任务")
    parser.add_argument("--job", required=True, choices=["train", "predict"])
    parser.add_argument("--task", default="detect", choices=["detect", "segment"])
    parser.add_argument("--dataset_root")
    parser.add_argument("--images_root")
    parser.add_argument("--labels_root")
    parser.add_argument("--classes_file")
    parser.add_argument("--model")
    parser.add_argument("--project_root")
    for key, typ, default in (("epochs", int, 300), ("imgsz", int, 224),
                              ("batch", int, 32), ("patience", int, 50),
                              ("copy_paste", float, 0.3), ("workers", int, 2)):
        parser.add_argument("--" + key, type=typ, default=default)
    parser.add_argument("--cache_ram", type=int, choices=[0, 1], default=0)
    parser.add_argument("--amp", type=int, choices=[0, 1], default=1)
    for key in ("lr0", "lrf", "weight_decay", "mosaic", "fliplr", "degrees"):
        parser.add_argument("--" + key, type=float, default=None)
    parser.add_argument("--cos_lr", type=int, choices=[0, 1], default=None)
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--weights")
    parser.add_argument("--source")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--project")
    args = parser.parse_args()
    try:
        if args.job == "train":
            if not all((args.dataset_root, args.model, args.project_root)):
                raise core.JobError("train 需要 dataset_root、model 和 project_root")
            params = {key: getattr(args, key) for key in (
                "epochs", "imgsz", "batch", "patience", "copy_paste", "workers",
                "lr0", "lrf", "weight_decay", "mosaic", "fliplr", "degrees", "device", "seed")}
            if args.cos_lr is not None:
                params["cos_lr"] = bool(args.cos_lr)
            params["amp"] = bool(args.amp)
            if args.cache_ram:
                params["cache"] = "ram"
            run_train_task(args.dataset_root, args.model, args.project_root, args.task,
                           images_root=args.images_root, labels_root=args.labels_root,
                           classes_file=args.classes_file, **params)
        else:
            if not all((args.weights, args.source, args.project)):
                raise core.JobError("predict 需要 weights、source 和 project")
            run_predict_task(args.weights, args.source, args.conf, args.project, args.device)
    except (core.JobError, annotation_io.AnnotationError) as exc:
        core.log(f"JOB_ERROR: {exc}")
        return 2
    except KeyboardInterrupt:
        return 130
    except Exception:
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
