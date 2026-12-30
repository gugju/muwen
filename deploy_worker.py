"""Build a self-contained model directory outside the desktop process."""
import argparse
from contextlib import chdir
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import uuid

from task_jobs import local_model_path, offline_job


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, size):
    import numpy as np
    x = np.zeros((1, 3, size, size), np.float32)
    if path.suffix == ".onnx":
        import onnxruntime
        session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        outputs = session.run(None, {session.get_inputs()[0].name: x})
    else:
        import torch
        with torch.inference_mode():
            with path.open("rb") as stream:
                model = torch.jit.load(stream, map_location="cpu").eval()
            output = model(torch.from_numpy(x))
            outputs = list(output) if isinstance(output, (list, tuple)) else [output]
            outputs = [o.detach().cpu().numpy() for o in outputs]
    if not outputs or any(o.size == 0 or not np.isfinite(o).all() for o in outputs):
        raise ValueError("模型输出为空或含非有限值")
    return [list(o.shape) for o in outputs]


@offline_job
def export(weights, output, fmt, size, gpu=False):
    import torch
    from ultralytics import YOLO, __version__
    source = Path(local_model_path(weights))
    if source.suffix.lower() != ".pt" or fmt not in ("onnx", "torchscript"):
        raise ValueError("请选择本地 .pt 和支持的导出格式")
    if not 32 <= size <= 2048 or size % 32:
        raise ValueError("边长必须是 32 至 2048 之间的 32 倍数")
    if fmt == "onnx":
        import onnx, onnxruntime  # Fail before conversion when verification is unavailable.
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    parent = Path(output).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + fmt + "-" + uuid.uuid4().hex[:6]
    with tempfile.TemporaryDirectory(dir=parent, prefix=".pending-") as temp:
        stage = Path(temp)
        local = stage / "model.pt"
        shutil.copyfile(source, local)
        with chdir(stage):
            model = YOLO(local.name)
        if model.task not in ("detect", "segment"):
            raise ValueError("仅支持检测与实例分割")
        args = {"simplify": False, "opset": 17} if fmt == "onnx" else {}
        # PyTorch JIT on Windows can reject an absolute path containing Chinese.
        with chdir(stage):
            artifact = Path(model.export(format=fmt, device="cpu", imgsz=size, batch=1, **args)).resolve()
        if artifact.resolve() != local.with_suffix("." + fmt) or not artifact.is_file():
            raise ValueError("未生成预期模型文件")
        print("正在验证导出模型…", flush=True)
        shapes = verify(artifact, size)
        bundle = stage / "bundle"
        bundle.mkdir()
        manifest = dict(format=fmt, model=artifact.name, source=source.name, task=model.task,
                        names=model.names, ultralytics=__version__, sha256=checksum(artifact),
                        input=[1, 3, size, size], outputs=shapes, verified="CPU FP32")
        artifact.rename(bundle / artifact.name)
        (bundle / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
        shutil.copyfile(Path(__file__).with_name("deploy_predict.py"), bundle / "predict.py")
        if fmt == "onnx":
            from native_runtime import package_runtime
            if package_runtime(bundle, gpu):
                print("Rust ONNX Runtime 已完成启动验证", flush=True)
        bundle.rename(parent / name)
    return parent / name


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--format", choices=["onnx", "torchscript"], required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--gpu-runtime", action="store_true")
    args = parser.parse_args()
    try:
        print("SAVE_DIR:", export(args.weights, args.output, args.format, args.imgsz, args.gpu_runtime), flush=True)
    except Exception as exc:
        print(f"JOB_ERROR: 导出失败，{exc}", flush=True)
        raise SystemExit(1)
