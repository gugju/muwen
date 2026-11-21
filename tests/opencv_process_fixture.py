"""使用真实 HighGUI 窗口与生产循环，注入鼠标/按键；只用于隔离冒烟。"""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import opencv_annotations as manual


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shot", required=True)
    parser.add_argument("--scenario", default="scripted", choices=("scripted", "close", "voc"))
    args = parser.parse_args()
    original_init = manual.OpenCVWindow.__init__
    original_wait = cv2.waitKeyEx
    captured = {}
    step = 0

    def init(window, *a, **kw):
        original_init(window, *a, **kw)
        captured["window"] = window

    def wait(delay):
        nonlocal step
        original_wait(10)  # 真实窗口的事件循环。
        window = captured["window"]
        if args.scenario == "close":
            cv2.destroyWindow(window.TITLE)
            return -1
        e = window.session.editor
        scale, ox, oy, _ = window.transform()
        def drag(x1, y1, x2, y2):
            p1, p2 = (round(ox + x1 * scale), round(oy + y1 * scale)), (round(ox + x2 * scale), round(oy + y2 * scale))
            window.mouse(cv2.EVENT_LBUTTONDOWN, *p1, 0)
            window.mouse(cv2.EVENT_MOUSEMOVE, *p2, cv2.EVENT_FLAG_LBUTTON)
            window.mouse(cv2.EVENT_LBUTTONUP, *p2, 0)
        if step == 0:
            assert len(e.boxes) == 1, "existing TXT not loaded"
            window.action("draw")
            drag(110, 90, 250, 150)
            assert len(e.boxes) == 2
        elif step == 1:
            window.action("select")
            drag(180, 120, 200, 140)
            assert abs(e.boxes[1].x1 - 130) < 2
        elif step == 2:
            b = e.boxes[1]
            drag(b.x2, b.y2, 320, 200)
            assert abs(e.boxes[1].x2 - 320) < 2
            window.action(1)
            assert e.boxes[1].class_id == 1
        elif step == 3:
            window.action("delete")
            assert len(e.boxes) == 1
            window.action("undo")
            assert len(e.boxes) == 2
            if args.scenario == "voc":
                window.action("save")
                assert window.session.unsaved_count == 0
            window.action("next")
            assert window.session.index == 1 and not window.session.editor.boxes
            if args.scenario == "voc":
                window.action("save")  # 明确确认空图背景。
        elif step == 4:
            window.action("prev")
            assert window.session.index == 0 and len(window.session.editor.boxes) == 2
            window.action("select")
            b = window.session.editor.boxes[1]
            drag((b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2, (b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2)
            window.note = "真实 OpenCV 窗口验证通过。已保存两张 VOC XML，覆盖前备份原 XML；未写入 YOLO TXT。" if args.scenario == "voc" else "真实 OpenCV 窗口验证：画框、移动、四角缩放、切类别、删除撤销与切图通过。框未保存。"
        elif step == 5:
            path = Path(args.shot)
            path.parent.mkdir(parents=True, exist_ok=True)
            ok, image = cv2.imencode(".png", window.render())
            assert ok
            path.write_bytes(image.tobytes())
        elif step in (6, 7):
            step += 1
            return ord("q")
        step += 1
        return -1

    with patch.object(manual.OpenCVWindow, "__init__", init), patch.object(cv2, "waitKeyEx", wait):
        result = manual.main()
    assert "torch" not in sys.modules and "ultralytics" not in sys.modules
    return result


if __name__ == "__main__":
    raise SystemExit(main())
