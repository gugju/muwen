"""Windows + NVIDIA opt-in check. Supply a trusted exported ONNX model and a local image."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from live_worker import model_signature
from native_runtime import EXE, LiveOnnx, package_runtime, probe_hardware, runtime_dll, runtime_env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    hw = probe_hardware()
    assert hw["tensorrt"] and hw["gpus"], hw["issues"]
    device = f"tensorrt:{hw['gpus'][0]['id']}"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        folder = root / "deployment"
        folder.mkdir()
        for name in ("manifest.json", "model.onnx"):
            shutil.copyfile(args.model.parent / name, folder / name)
        assert package_runtime(folder, gpu=True)
        os.environ["MUWEN_TRT_CACHE"] = str(root / "engines")
        model = LiveOnnx(model_signature(folder / "model.onnx"))
        stop = threading.Event()
        timer = threading.Timer(2, stop.set)
        timer.start()
        try:
            model.start(dict(device=device, conf=0.25), stop=stop)
        except RuntimeError:
            assert stop.is_set() and model.process is None
        else:
            model.close()
            raise AssertionError("expected cancellation during cold startup")
        finally:
            timer.cancel()
        print("PASS cancelled startup", flush=True)
        env = runtime_env(runtime_dll())
        outputs = []
        for requested, state in ((device, "built"), ("auto", "hit")):
            start = time.perf_counter()
            proc = subprocess.run([folder / EXE.name, args.image.resolve(), "--device", requested],
                                  cwd=folder, capture_output=True, env=env, timeout=900)
            assert proc.returncode == 0, proc.stderr.decode("utf8", "replace")[-1400:]
            run = Path(proc.stdout.decode("utf8").strip())
            data = json.loads((run / "results.json").read_text("utf8"))
            assert data["device"] == device and data["cache"] == state, data
            outputs.append(data["detections"])
            print("PASS", requested, state, round(time.perf_counter() - start, 2), "s",
                  len(outputs[-1]), "objects", flush=True)
        assert outputs[0] == outputs[1]


if __name__ == "__main__":
    main()
