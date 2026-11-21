"""通过真正的 .bat/PowerShell 启动路径检查 Qt 主窗口是否可见。"""
import ctypes
from ctypes import wintypes
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import uuid

REPO = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.name == "nt", "Windows launcher test")
class LauncherTests(unittest.TestCase):
    def test_bat_opens_visible_gui_without_modifying_customer_config(self):
        if importlib.util.find_spec("PySide6") is None or importlib.util.find_spec("PIL") is None:
            self.skipTest("GUI dependencies unavailable in test interpreter")
        customer_config = REPO / "config.json"
        before = customer_config.read_bytes() if customer_config.exists() else None
        user = ctypes.WinDLL("user32", use_last_error=True)
        user.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
        user.FindWindowW.restype = wintypes.HWND
        user.IsWindowVisible.argtypes = [wintypes.HWND]
        user.IsWindowVisible.restype = wintypes.BOOL
        user.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        user.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        title = "YOLO Launcher Test " + uuid.uuid4().hex
        window = None
        with tempfile.TemporaryDirectory(prefix="yolo_launcher_test_") as temp:
            root = Path(temp) / "中文目录 带空格"
            root.mkdir()
            launcher = root / "启动工具.bat"
            shutil.copyfile(REPO / "启动工具.bat", launcher)
            shutil.copyfile(REPO / "launch_tool.ps1", root / "launch_tool.ps1")
            (root / "config.json").write_text(json.dumps({"gui_python_exe": sys.executable}), encoding="utf-8")
            # 最小 Qt GUI：移除业务逻辑，仍保留实际启动器隐藏窗口的准确模式。
            (root / "yolo_tool.py").write_text(
                "from PySide6.QtWidgets import QApplication,QWidget\n"
                "from PySide6.QtCore import QTimer\n"
                "app=QApplication([])\nwin=QWidget()\n"
                f"win.setWindowTitle({title!r})\n"
                "win.resize(320,160)\nwin.show()\n"
                "QTimer.singleShot(12000,app.quit)\napp.exec()\n", encoding="utf-8")
            proc = subprocess.Popen(["cmd.exe", "/d", "/c", str(launcher)],
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                proc.wait(timeout=15)
                output = proc.stdout.read().decode("utf-8", errors="replace")
                error = proc.stderr.read().decode("utf-8", errors="replace")
                self.assertEqual(proc.returncode, 0, output + error)
                self.assertIn("GUI environment ready", output)
                deadline = time.monotonic() + 8
                while not window and time.monotonic() < deadline:
                    window = user.FindWindowW(None, title)
                    time.sleep(0.05)
                self.assertTrue(window, "Launcher did not create the Qt window: " + output + error)
                deadline = time.monotonic() + 2
                while not user.IsWindowVisible(window) and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertTrue(user.IsWindowVisible(window),
                                "Launcher started Python but hid the Qt main window")
            finally:
                if window:
                    pid = wintypes.DWORD()
                    user.GetWindowThreadProcessId(window, ctypes.byref(pid))
                    child = kernel.OpenProcess(0x00100000, False, pid.value)
                    user.PostMessageW(window, 0x0010, 0, 0)  # 仅关闭本测试唯一标题的窗口。
                    if child:
                        kernel.WaitForSingleObject(child, 5000)
                        kernel.CloseHandle(child)
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)
                proc.stdout.close()
                proc.stderr.close()
        after = customer_config.read_bytes() if customer_config.exists() else None
        self.assertEqual(before, after, "Launcher regression modified customer configuration")


if __name__ == "__main__":
    unittest.main()
