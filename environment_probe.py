"""在被检查的 Python 中运行；标准库入口，诊断不安装、不联网。"""
from __future__ import annotations

import importlib
import importlib.metadata
import json
import os
import socket
import sys
import tempfile

MARKER = "YOLO_ENV_REPORT:"
PACKAGES = {"torch": "torch", "ultralytics": "ultralytics", "Pillow": "PIL",
            "PySide6": "PySide6", "labelme": "labelme", "labelImg": "labelImg"}


def inventory():
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": sys.executable, "version": sys.version.split()[0],
            "prefix": sys.prefix, "base_prefix": sys.base_prefix, "packages": packages}


def refuse_network(*args, **kwargs):
    raise RuntimeError("环境体检禁止联网；请手动准备本地依赖")


def inspect_runtime(report):
    # 即使第三方库尝试更新/遥测，也不允许这次诊断建立网络连接。
    socket.socket.connect = refuse_network
    socket.socket.connect_ex = refuse_network
    socket.create_connection = refuse_network
    checks = {}
    for name in ("Pillow", "torch", "ultralytics"):
        try:
            module = importlib.import_module(PACKAGES[name])
            if name == "Pillow":
                importlib.import_module("PIL.Image")
            checks[name] = {"ok": True, "version": report["packages"][name]}
        except Exception as exc:
            checks[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:1800]}
            continue
        if name == "torch":
            cuda = {"available": False, "build": module.version.cuda, "devices": []}
            try:
                cuda["available"] = bool(module.cuda.is_available())
                if cuda["available"]:
                    for index in range(module.cuda.device_count()):
                        props = module.cuda.get_device_properties(index)
                        cuda["devices"].append({"index": index, "name": props.name,
                                                "memory_gib": round(props.total_memory / 1024**3, 1)})
                    # 检测真实 CUDA 分配/计算，不能仅凭驱动枚举就称训练可用。
                    for device in cuda["devices"]:
                        tensor = module.ones(1, device=f'cuda:{device["index"]}')
                        assert (tensor + 1).item() == 2
                        del tensor
            except Exception as exc:
                cuda["error"] = f"{type(exc).__name__}: {exc}"[:1800]
            report["cuda"] = cuda
    report["checks"] = checks
    report["training_ok"] = all(row["ok"] for row in checks.values())
    return report


def main():
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["DO_NOT_TRACK"] = "1"
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    report = inventory()
    if "--runtime" in sys.argv:
        # 第三方库初次导入的设置/缓存也放到临时目录，不写客户项目或个人设置。
        with tempfile.TemporaryDirectory(prefix="yolo_env_probe_") as cache:
            os.environ["YOLO_CONFIG_DIR"] = cache
            os.environ["XDG_CACHE_HOME"] = cache
            report = inspect_runtime(report)
    print(MARKER + json.dumps(report, ensure_ascii=True))


if __name__ == "__main__":
    main()
