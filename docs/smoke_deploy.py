"""Create disposable YOLO11 weights, export and run each delivered prediction script."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from PIL import Image

REPO = Path(__file__).resolve().parents[1]


def main():
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        env = dict(os.environ, YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
                   KMP_DUPLICATE_LIB_OK="TRUE", OMP_NUM_THREADS="2")
        def run(*args):
            result = subprocess.run([sys.executable, *args], cwd=root, env=env, timeout=180,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            assert not result.returncode, result.stdout.decode(errors="replace")[-2400:]

        run("-c", """
from pathlib import Path
import ultralytics
base = Path(ultralytics.__file__).parent / "cfg/models/11"
for name in ("yolo11", "yolo11-seg"):
    ultralytics.YOLO(str(base / (name + ".yaml"))).save(name + ".pt")
""")
        Image.new("RGB", (128, 96), "orange").save(root / "sample.jpg")
        for name, task in [("yolo11", "detect"), ("yolo11-seg", "segment")]:
            for fmt in ("onnx", "torchscript"):
                out = root / "部署" / name / fmt
                run(REPO/"deploy_worker.py", "--output", out, "--weights", name+".pt",
                    "--format", fmt, "--imgsz", "64")
                bundle, = out.iterdir()
                info = json.loads((bundle/"manifest.json").read_text("utf8"))
                assert info["task"] == task and info["outputs"] and info["format"] == fmt
                exe = bundle / "vision-runtime.exe"
                if fmt == "onnx" and (REPO / "native-bin" / exe.name).exists() and env.get("VISION_BACKEND") != "python":
                    assert exe.is_file()
                    subprocess.run([exe, root / "sample.jpg"], check=True, timeout=90,
                                   env=dict(env, PATH=os.environ["SystemRoot"] + "/System32"), cwd=root)
                    result, = (bundle / "predictions").rglob("results.json")
                    assert json.loads(result.read_text("utf8"))["device"] == "cpu"
                    assert result.with_name("preview.png").is_file()
                run(bundle/"predict.py", root/"sample.jpg")
                assert list((bundle/"predictions").rglob("sample.jpg"))
                print("PASS", task, fmt, info["outputs"], flush=True)


if __name__ == "__main__":
    main()
