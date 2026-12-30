"""ONNX bundle packaging and the live worker's bounded request/reply pipe."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

from vision_backend import BIN

EXE = BIN / "vision-runtime.exe"


def runtime_dll():
    from importlib.util import find_spec
    package = find_spec("onnxruntime")
    if not package or not package.origin:
        raise ValueError("请在推理环境安装 onnxruntime 或 onnxruntime-gpu")
    dll = Path(package.origin).parent / "capi" / "onnxruntime.dll"
    if not dll.is_file():
        raise ValueError("当前推理环境缺少 onnxruntime.dll")
    return dll


def bundle_info(model):
    path = Path(model)
    manifest = path.with_name("manifest.json")
    if path.name != "model.onnx" or not manifest.is_file():
        raise ValueError("请选择平台导出的 ONNX 部署包内的 model.onnx，并保留 manifest.json")
    raw = manifest.read_bytes()
    info = json.loads(raw)
    if (not isinstance(info, dict) or info.get("format") != "onnx" or info.get("model") != path.name
            or info.get("task") not in ("detect", "segment") or not isinstance(info.get("names"), dict)
            or not info["names"] or set(info["names"]) != set(map(str, range(len(info["names"]))))
            or not isinstance(info.get("input"), list) or len(info["input"]) != 4
            or not isinstance(info["input"][3], int) or not 32 <= info["input"][3] <= 2048
            or info["input"][:3] != [1, 3, info["input"][3]]):
        raise ValueError("部署清单中的类别、尺寸或任务无效")
    return info, hashlib.sha256(raw).hexdigest()


def package_runtime(bundle, gpu=False):
    if not EXE.is_file() or os.getenv("VISION_BACKEND", "").lower() == "python":
        if gpu:
            raise ValueError("GPU 部署需要先运行 build_native.ps1")
        return False
    dll = runtime_dll()
    shutil.copyfile(EXE, bundle / EXE.name)
    shutil.copyfile(dll, bundle / dll.name)
    for name in ("LICENSE", "ThirdPartyNotices.txt"):
        shutil.copyfile(dll.parent.parent / name, bundle / ("onnxruntime-" + name))
    if gpu:
        for provider in ("shared", "cuda", "tensorrt"):
            name = f"onnxruntime_providers_{provider}.dll"
            if provider == "tensorrt" and not (dll.parent / name).exists():
                continue
            shutil.copyfile(dll.parent / name, bundle / name)
    # Test the packaged runtime before publishing the staged directory.
    test = subprocess.run([str(bundle / EXE.name), "--stream"], cwd=bundle, input=b"",
                          capture_output=True, timeout=90, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if test.returncode or not json.loads(test.stdout).get("ready"):
        raise RuntimeError("Rust 部署校验失败 " + test.stderr.decode("utf8", "replace")[-600:])
    return True


class LiveOnnx:
    def __init__(self, signature):
        if not EXE.is_file() or os.getenv("VISION_BACKEND", "").lower() == "python":
            raise ValueError("实时 ONNX 需要启用 Rust 组件，请先运行 build_native.ps1 或改用 .pt")
        self.path = Path(signature["path"])
        info, digest = bundle_info(self.path)
        if digest != signature["manifest"]:
            raise ValueError("部署清单已改变，请重新读取模型类别")
        self.size = info["input"][-1]
        self.task, self.names = info["task"], info["names"]
        self.process = None

    def start(self, options):
        device = options.get("device", "").strip() or "cpu"
        if device.isdecimal():
            device = "cuda:" + device
        env = os.environ.copy()
        dll = runtime_dll()
        # Load the installed runtime, never execute a program supplied by a selected dataset.
        if device != "cpu":
            env["PATH"] = os.pathsep.join([str(dll.parent), str(dll.parents[2] / "torch/lib"), env["PATH"]])
        self.errors = tempfile.TemporaryFile()
        try:
            self.process = subprocess.Popen(
                [str(EXE), "--bundle", str(self.path.parent), "--ort", str(dll), "--stream",
                 "--conf", str(options["conf"]), "--device", device],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errors, env=env, cwd=BIN,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if not self._read().get("ready"):
                raise RuntimeError("Rust 推理引擎没有就绪")
        except BaseException:
            self.close()
            raise

    def _read(self):
        data = self.process.stdout.readline(1024 * 1024)
        if not data:
            self.errors.seek(max(0, self.errors.seek(0, 2) - 1200))
            raise RuntimeError("Rust ONNX 推理失败 " + self.errors.read().decode("utf8", "replace"))
        return json.loads(data)

    def detect(self, frame):
        h, w, channels = frame.shape
        if channels != 3 or frame.dtype.name != "uint8" or not 0 < w * h <= 34_000_000:
            raise ValueError("需要 8 位 BGR 视频帧，最多 3400 万像素")
        pipe = self.process.stdin
        pipe.write(struct.pack("<II", w, h))
        pipe.write(memoryview(frame).cast("B") if frame.flags.c_contiguous else frame.tobytes())
        pipe.flush()
        return self._read()["detections"]

    def close(self):
        if self.process:
            p = self.process
            try:
                p.stdin.close()
            except OSError:
                pass
            try:
                p.wait(3)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            p.stdout.close()
            self.process = None
        self.errors.close()
