"""有界环境发现与只读体检；不依赖 Qt，不安装、不下载、不加载 pt pickle。"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import ctypes
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile

PROBE = Path(__file__).with_name("environment_probe.py")
MARKER = "YOLO_ENV_REPORT:"
CONTAINERS = {"envs", "venvs", ".venvs", ".virtualenvs", ".conda", "00software",
              "software", "tools", "apps", "programs", "python"}
ENV_NAME = re.compile(r"python|conda|venv|labelme|labelimg|yolo|environment|^env", re.I)
SKIP_DIRS = {"windows", "wpsystem", "system volume information", "$recycle.bin",
             "recovery", "__pycache__", "node_modules", ".git", "windowsapps",
             "pkgs", "lib", "libs", "include", "share", ".cache", "cache", "scripts"}


def is_file(path):
    try:
        return Path(path).is_file()
    except (OSError, ValueError):
        return False


class Cancelled(Exception):
    pass


def path_key(path):
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def fixed_drives():
    if os.name != "nt":
        return []
    mask = ctypes.windll.kernel32.GetLogicalDrives()
    return [Path(f"{chr(65 + index)}:/") for index in range(26)
            if mask & (1 << index) and ctypes.windll.kernel32.GetDriveTypeW(f"{chr(65 + index)}:\\") == 3]


def registry_pythons():
    if os.name != "nt":
        return []
    import winreg
    found = []
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        for view in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
            try:
                with winreg.OpenKey(hive, r"SOFTWARE\Python\PythonCore", 0, winreg.KEY_READ | view) as key:
                    for i in range(winreg.QueryInfoKey(key)[0]):
                        tag = winreg.EnumKey(key, i)
                        try:
                            with winreg.OpenKey(key, tag + r"\InstallPath") as install:
                                found.append(Path(winreg.QueryValue(install, "")))
                        except OSError:
                            pass
            except OSError:
                pass
    return found


def discover_paths(configured=None, extra_roots=(), *, use_system=True,
                   directory_limit=600, candidate_limit=64, entry_limit=30000, cancel=None):
    """只扫固定盘一级和已知容器（最多五层），不递归遍历整盘或跟随目录链接。"""
    configured = configured or {}
    result = {key: [] for key in ("python", "labelme", "labelimg")}
    result["notes"] = []
    seen_files = {key: set() for key in result if key != "notes"}
    queue = deque()
    seen_dirs = set()

    def add_file(key, path, source):
        token = path_key(path)
        if token not in seen_files[key] and is_file(path):
            if len(result[key]) >= candidate_limit:
                note = f"{key} 候选上限 {candidate_limit}，可添加具体环境目录继续查找"
                if note not in result["notes"]:
                    result["notes"].append(note)
                return
            seen_files[key].add(token)
            result[key].append({"path": str(Path(path).absolute()), "source": source})

    def seed(path, source, depth=0):
        queue.append((Path(path), source, depth))

    for key in seen_files:
        if configured.get(key):
            path = Path(configured[key])
            add_file(key, path, "当前配置")
            seed(path.parent.parent if path.parent.name.lower() == "scripts" else path.parent, "配置附近")
    for root in extra_roots:
        seed(root, "指定目录")
    if use_system:
        current = Path(sys.executable)
        if current.name.lower() == "pythonw.exe":
            current = current.with_name("python.exe")
        add_file("python", current, "界面环境")
        seed(current.parent, "界面环境附近")
        for key, command in (("python", "python"), ("labelme", "labelme"), ("labelimg", "labelImg")):
            hit = shutil.which(command)
            if hit:
                add_file(key, hit, "PATH")
                seed(Path(hit).parent.parent if Path(hit).parent.name.lower() == "scripts" else Path(hit).parent, "PATH 附近")
        for var in ("VIRTUAL_ENV", "CONDA_PREFIX"):
            if os.environ.get(var):
                seed(os.environ[var], var)
        if os.environ.get("CONDA_EXE"):
            seed(Path(os.environ["CONDA_EXE"]).parent.parent, "Conda 安装")
        user = Path(os.environ.get("USERPROFILE", str(Path.home())))
        for name in ("anaconda3", "miniconda3", ".conda", ".venvs", ".virtualenvs",
                     "AppData/Local/Programs/Python"):
            seed(user / name, "用户环境目录")
        env_file = user / ".conda/environments.txt"
        try:
            for line in env_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    seed(line.strip(), "Conda 环境记录")
        except OSError:
            pass
        for root in registry_pythons():
            seed(root, "Python 注册信息")
        for drive in fixed_drives():
            seed(drive, "固定磁盘")

    visited = 0
    inspected_entries = 0
    while queue and visited < directory_limit:
        if cancel and cancel.is_set():
            raise Cancelled()
        root, source, depth = queue.popleft()
        token = path_key(root)
        if token in seen_dirs:
            continue
        try:
            if not root.is_dir() or root.is_symlink() or \
                    getattr(root.lstat(), "st_file_attributes", 0) & 0x400 or \
                    (hasattr(root, "is_junction") and root.is_junction()):
                continue
        except (OSError, ValueError):
            continue
        seen_dirs.add(token)
        visited += 1
        for key, paths in (("python", ("python.exe", "Scripts/python.exe", "bin/python")),
                           ("labelme", ("labelme.exe", "Scripts/labelme.exe", "bin/labelme")),
                           ("labelimg", ("labelImg.exe", "Scripts/labelImg.exe", "bin/labelImg"))):
            for name in paths:
                if name == "Scripts/python.exe" and not is_file(root / "pyvenv.cfg"):
                    continue  # 不把散落的 venv 启动器误认为完整环境。
                add_file(key, root / name, source)
        # 嵌套项目 venv 和 conda/envs 直接检查；不会打开数据集/模型/系统目录。
        if depth < 5:
            try:
                with os.scandir(root) as entries:
                    for entry in entries:
                        if cancel and cancel.is_set():
                            raise Cancelled()
                        inspected_entries += 1
                        if inspected_entries > entry_limit:
                            result["notes"].append(f"扫描条目达到上限 {entry_limit}；可指定具体环境目录补充扫描")
                            queue.clear()
                            break
                        if entry.name.lower() in SKIP_DIRS or entry.name.startswith("$"):
                            continue
                        if not entry.is_dir(follow_symlinks=False):
                            continue
                        if depth == 0 or root.name.lower() in {"envs", "venvs", ".venvs", ".virtualenvs"} or \
                                entry.name.lower() in CONTAINERS or ENV_NAME.search(entry.name):
                            seed(entry.path, source, depth + 1)
            except OSError:
                pass
    if queue:
        result["notes"].append(f"扫描目录达到上限 {directory_limit}；可指定具体环境目录补充扫描")
    return result


def run_command(command, timeout=12, cancel=None):
    """无窗口、可取消、带超时的子进程；从不拼接 shell 命令。"""
    if cancel and cancel.is_set():
        raise Cancelled()
    env = os.environ.copy()
    env.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true", DO_NOT_TRACK="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    proc = subprocess.Popen([str(arg) for arg in command], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, env=env, cwd=str(PROBE.parent),
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    deadline = time.monotonic() + timeout
    try:
        while True:
            if cancel and cancel.is_set():
                raise Cancelled()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"检查超过 {timeout} 秒；可重新体检")
            try:
                out, err = proc.communicate(timeout=min(0.2, remaining))
                return proc.returncode, out.decode("utf-8", errors="replace"), err.decode("utf-8", errors="replace")
            except subprocess.TimeoutExpired:
                pass
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()


def probe_python(path, runtime=False, cancel=None):
    try:
        command = [path, str(PROBE)] + (["--runtime"] if runtime else [])
        code, out, err = run_command(command, 45 if runtime else 12, cancel)
        if code != 0:
            raise RuntimeError((err or out or f"退出码 {code}")[-1800:])
        for line in reversed(out.splitlines()):
            if line.startswith(MARKER):
                data = json.loads(line[len(MARKER):])
                data["ok"] = True
                return data
        raise RuntimeError("解释器未返回体检结果（可能是无效启动器）")
    except Cancelled:
        raise
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:1800], "python": str(path)}


def scan_environments(configured=None, extra_roots=(), cancel=None, progress=None, **kwargs):
    result = discover_paths(configured, extra_roots, cancel=cancel, **kwargs)
    candidates = result["python"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = {pool.submit(probe_python, row["path"], cancel=cancel): row for row in candidates}
        for count, future in enumerate(as_completed(pending), 1):
            pending[future]["probe"] = future.result()
            if progress:
                progress(count, len(candidates))
    return result


def check_editor(editor, path, cancel=None):
    if not path or not is_file(path):
        return {"component": editor, "status": "缺失", "detail": f"未选择或文件不存在：{path}"}
    try:
        code, out, err = run_command([path, "--help"], 30, cancel)
        if code != 0 or not ("usage" in out.lower() or "用法" in out):
            raise RuntimeError((err or out or f"退出码 {code}")[-1800:])
        if editor == "labelme" and not all(flag in out for flag in ("--output", "--labels")):
            raise RuntimeError("该版本缺少 --output / --labels 启动参数")
        return {"component": editor, "status": "通过", "detail": f"启动参数检查通过；窗口保存流程需实际标注验收。\n{path}"}
    except Cancelled:
        raise
    except Exception as exc:
        return {"component": editor, "status": "失败", "detail": str(exc)}


def check_model(model, task, app_dir, context=""):
    """只检查存在性和 ZIP 容器目录，不执行来自权重的 pickle。"""
    paths = [Path(model), Path(app_dir) / model]
    path = next((p for p in paths if is_file(p)), None)
    name = f"{context} {Path(model).name}".strip()
    if path is None:
        return {"component": name, "status": "缺失", "detail": f"本地权重不存在：{model}\n请手动下载完整 .pt 并选择路径"}
    if path.suffix.lower() != ".pt":
        return {"component": name, "status": "需确认", "detail": f"当前离线训练要求本地 .pt 权重：{path}"}
    try:
        path = path.resolve()
        size = path.stat().st_size
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            if not any(p.endswith("/data.pkl") or p == "data.pkl" for p in names):
                raise ValueError("ZIP 内没有 PyTorch data.pkl")
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        return {"component": name, "status": "需确认", "detail": f"权重不是现代 PyTorch ZIP 或文件损坏：{exc}\n旧格式不一定无效；请确认来源后在训练时验证。\n{path}"}
    filename = path.name.lower()
    # 只给可识别官方预设文件名做任务判断，不用 best.pt 的名字猜真实任务。
    preset = re.fullmatch(r"yolo(?:v?\d+)[nslmx](-seg)?\.pt", filename)
    if preset and ("segment" if preset.group(1) else "detect") != task:
        return {"component": name, "status": "失败", "detail": f"预设权重名与 {task} 任务不匹配：{path}"}
    return {"component": name, "status": "需确认", "detail":
            f"本地文件 {size / 1024**2:.1f} MiB；ZIP 目录可读。\n{path}\n"
            "体检不反序列化权重；实际任务与完整可加载性在训练启动时验证。"}


def health_check(python, editors, models=(), app_dir=None, cancel=None, progress=None):
    rows = []
    data = probe_python(python, runtime=True, cancel=cancel) if python else {"ok": False, "error": "未选择训练 Python"}
    rows.append({"component": "训练 Python", "status": "通过" if data["ok"] else "失败",
                 "detail": f'{python}\nPython {data.get("version", "")}' if data["ok"] else data["error"]})
    if data["ok"]:
        for name, check in data.get("checks", {}).items():
            rows.append({"component": name, "status": "通过" if check["ok"] else "失败",
                         "detail": f'可加载，版本 {check.get("version")}' if check["ok"] else check["error"]})
        cuda = data.get("cuda", {})
        gpu_ok = bool(cuda.get("available") and not cuda.get("error"))
        gpu_error = cuda.get("error")
        rows.append({"component": "GPU / CUDA", "status": "失败" if gpu_error else ("通过" if gpu_ok else "提示"),
                     "detail": (f'PyTorch CUDA {cuda.get("build")}；CUDA 实际运算通过\n' +
                                "\n".join(f'{g["index"]}: {g["name"]} / {g["memory_gib"]} GiB' for g in cuda["devices"]))
                               if gpu_ok else (f"CUDA 枚举/运算失败：{gpu_error}\n可尝试在④/⑦设置 device=cpu；torch 加载结果单独列出。" if gpu_error else
                                               "CUDA 不可用；CPU 可用性以 torch 加载结果为准。没有 GPU 不等于环境缺失。")})
        if gpu_ok and any(m.get("device", "").lower() != "cpu" for m in models):
            rows.append(check_model("yolo26n.pt", "detect", app_dir or PROBE.parent, "GPU AMP 参考"))
        for model in models:
            device = model.get("device", "").strip().lower().replace("cuda:", "").replace(" ", "")
            if device and device != "cpu":
                valid = re.fullmatch(r"\d+(,\d+)*", device)
                indices = [g["index"] for g in cuda.get("devices", [])]
                auto = device in ("-1", "-1,-1")
                ok = bool(gpu_ok and (auto or (valid and all(int(i) in indices for i in device.split(",")))))
                rows.append({"component": model.get("context", "训练") + " 设备", "status": "通过" if ok else "失败",
                             "detail": f"所选 device={device}" + ("" if ok else "；请改为 cpu、留空自动或可用 GPU 编号")})
    if progress:
        progress("训练依赖与 GPU 已检查，正在检查标注启动器…")
    for editor, path in editors.items():
        rows.append(check_editor(editor, path, cancel))
    for model in models:
        if cancel and cancel.is_set():
            raise Cancelled()
        rows.append(check_model(model["path"], model["task"], app_dir or PROBE.parent, model.get("context", "")))
    return {"rows": rows, "runtime": data, "checked_at": time.strftime("%Y-%m-%d %H:%M:%S")}
