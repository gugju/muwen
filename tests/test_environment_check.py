from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import environment_check as checks
import environment_probe


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="env_check_test_")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def exe(self, relative):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.parent.name.lower() == "scripts":
            (path.parent.parent / "pyvenv.cfg").touch()
        path.touch()
        return str(path)

    def test_cross_drive_venv_and_nested_conda(self):
        venv = self.exe("E/labelme-env/Scripts/python.exe")
        labelme = self.exe("E/labelme-env/Scripts/labelme.exe")
        conda = self.exe("D/00software/anaconda/envs/yolo/python.exe")
        labelimg = self.exe("D/00software/anaconda/envs/labelimg/Scripts/labelImg.exe")
        result = checks.discover_paths(extra_roots=[self.root / "E", self.root / "D"], use_system=False)
        self.assertEqual({r["path"] for r in result["python"]}, {venv, conda})
        self.assertEqual(result["labelme"][0]["path"], labelme)
        self.assertEqual(result["labelimg"][0]["path"], labelimg)

    def test_preserve_config_order_and_deduplicate(self):
        path = self.exe("labelme-env/Scripts/labelme.exe")
        result = checks.discover_paths({"labelme": path}, [self.root], use_system=False)
        self.assertEqual(len(result["labelme"]), 1)
        self.assertEqual(result["labelme"][0]["source"], "当前配置")

    def test_package_cache_and_orphan_launcher_are_excluded(self):
        self.exe("anaconda/pkgs/python-3.11/python.exe")
        self.exe("drive/Scripts/python.exe")
        (self.root / "drive/pyvenv.cfg").unlink()
        result = checks.discover_paths(extra_roots=[self.root], use_system=False)
        self.assertFalse(result["python"])

    def test_bounded_scan_and_permission_failure(self):
        self.exe("labelme-env/Scripts/labelme.exe")
        result = checks.discover_paths(extra_roots=[self.root], use_system=False, directory_limit=1)
        self.assertTrue(result["notes"])
        with patch.object(Path, "is_file", side_effect=PermissionError("denied")):
            result = checks.discover_paths(extra_roots=[self.root], use_system=False)
        self.assertFalse(result["labelme"])

    def test_candidate_limit_and_cancel(self):
        self.exe("labelme-env/Scripts/python.exe")
        self.exe("venv2/Scripts/python.exe")
        result = checks.discover_paths(extra_roots=[self.root], use_system=False, candidate_limit=1)
        self.assertEqual(len(result["python"]), 1)
        self.assertTrue(result["notes"])
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(checks.Cancelled):
            checks.discover_paths(extra_roots=[self.root], use_system=False, cancel=cancel)

    def test_real_inventory_and_missing_python(self):
        report = checks.probe_python(sys.executable)
        self.assertTrue(report["ok"], report)
        self.assertIn("Pillow", report["packages"])
        self.assertFalse(checks.probe_python(str(self.root / "missing.exe"))["ok"])

    def test_timeout_and_cancellation_kill_process(self):
        with self.assertRaises(TimeoutError):
            checks.run_command([sys.executable, "-c", "import time; time.sleep(8)"], timeout=0.1)
        cancel = threading.Event()
        cancel.set()
        started = time.monotonic()
        with self.assertRaises(checks.Cancelled):
            checks.run_command([sys.executable, "-c", "import time; time.sleep(8)"], cancel=cancel)
        self.assertLess(time.monotonic() - started, 3)

    def test_editor_help_missing_and_bad_arguments(self):
        path = self.exe("labelme-env/Scripts/labelme.exe")
        with patch.object(checks, "run_command", return_value=(0, "usage: labelme --output --labels", "")):
            self.assertEqual(checks.check_editor("labelme", path)["status"], "通过")
        with patch.object(checks, "run_command", return_value=(0, "usage: wrong app", "")):
            self.assertEqual(checks.check_editor("labelme", path)["status"], "失败")
        self.assertEqual(checks.check_editor("labelimg", "")["status"], "缺失")

    def model(self, name):
        path = self.root / name
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("archive/data.pkl", "not-unpickled")
        return path

    def test_weights_never_unpickle_or_claim_task(self):
        custom = self.model("best.pt")
        row = checks.check_model(str(custom), "segment", self.root)
        self.assertEqual(row["status"], "需确认")
        self.assertIn("不反序列化", row["detail"])
        preset = self.model("yolo11n.pt")
        self.assertEqual(checks.check_model(str(preset), "segment", self.root)["status"], "失败")
        self.assertEqual(checks.check_model("missing-seg.pt", "segment", self.root)["status"], "缺失")
        broken = self.root / "broken.pt"
        broken.write_bytes(b"broken")
        self.assertEqual(checks.check_model(str(broken), "detect", self.root)["status"], "需确认")

    def test_cpu_only_not_environment_failure_and_invalid_device(self):
        runtime = {"ok": True, "version": "3.10", "checks": {"torch": {"ok": True, "version": "2.8"}},
                   "cuda": {"available": False, "build": None, "devices": []}}
        with patch.object(checks, "probe_python", return_value=runtime):
            report = checks.health_check("py.exe", {}, [{"path": "missing.pt", "task": "detect", "device": "0"}])
        gpu = next(r for r in report["rows"] if r["component"] == "GPU / CUDA")
        self.assertEqual(gpu["status"], "提示")
        self.assertTrue(any(r["component"].endswith("设备") and r["status"] == "失败" for r in report["rows"]))

    def test_runtime_import_error_is_not_inventory_success(self):
        data = {"packages": {"torch": None, "ultralytics": None, "Pillow": None}}
        with patch.object(environment_probe.importlib, "import_module", side_effect=ImportError("missing")), \
             patch.object(environment_probe.socket.socket, "connect"), \
             patch.object(environment_probe.socket.socket, "connect_ex"), \
             patch.object(environment_probe.socket, "create_connection"):
            report = environment_probe.inspect_runtime(data)
        self.assertFalse(report["training_ok"])
        self.assertIn("ImportError", report["checks"]["torch"]["error"])

    def test_gpu_compute_failure_does_not_falsely_fail_torch_import(self):
        data = {"ok": True, "packages": {"torch": "test", "ultralytics": "test", "Pillow": "test"}}
        cuda = types.SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
                                     get_device_properties=lambda i: types.SimpleNamespace(name="GPU", total_memory=1024**3))
        torch = types.SimpleNamespace(cuda=cuda, version=types.SimpleNamespace(cuda="test"),
                                      ones=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("CUDA incompatible")))
        with patch.object(environment_probe.importlib, "import_module", return_value=torch), \
             patch.object(environment_probe.socket.socket, "connect"), \
             patch.object(environment_probe.socket.socket, "connect_ex"), \
             patch.object(environment_probe.socket, "create_connection"):
            runtime = environment_probe.inspect_runtime(data)
        self.assertTrue(runtime["checks"]["torch"]["ok"])
        self.assertTrue(runtime["training_ok"])
        self.assertIn("CUDA incompatible", runtime["cuda"]["error"])
        with patch.object(checks, "probe_python", return_value=runtime):
            report = checks.health_check("python", {})
        self.assertEqual(next(r for r in report["rows"] if r["component"] == "GPU / CUDA")["status"], "失败")


if __name__ == "__main__":
    unittest.main()
