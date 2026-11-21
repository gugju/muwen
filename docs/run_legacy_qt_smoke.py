"""重用原 Qt 冒烟，重定向配置、数据和截图，不改原脚本/客户资产。"""
import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import yolo_tool


def main():
    config = REPO / "config.json"
    digest = hashlib.sha256(config.read_bytes()).hexdigest() if config.exists() else None
    original = REPO.parent / "smoke_qt.py"
    spec = importlib.util.spec_from_file_location("legacy_smoke", original)
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)
    with tempfile.TemporaryDirectory(prefix="legacy_qt_safe_") as temp:
        yolo_tool.CONFIG_PATH = str(Path(temp) / "config.json")
        smoke.TEST_ROOT = temp
        shots = REPO.parent / "qt_shots_tasks" / ("legacy-" + time.strftime("%Y%m%d-%H%M%S"))
        shots.mkdir(parents=True)
        smoke.SHOTS = str(shots)
        smoke.main()
    assert digest == (hashlib.sha256(config.read_bytes()).hexdigest() if config.exists() else None)
    print("LEGACY SMOKE CUSTOMER CONFIG UNCHANGED")


if __name__ == "__main__":
    main()
