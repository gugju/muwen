from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from opencv_annotations import Box, BoxEditor, ManualSession, OpenCVWindow, validate_options


class EditorTests(unittest.TestCase):
    def test_reverse_draw_and_outside_bounds(self):
        e = BoxEditor(100, 80)
        e.begin(90, 70)
        e.end(-20, -20)
        self.assertEqual(e.boxes, [Box(0, 0, 0, 90, 70)])

    def test_click_and_line_do_not_make_empty_boxes(self):
        e = BoxEditor(100, 80)
        for point in ((10, 10), (10, 70)):
            e.begin(10, 10)
            e.end(*point)
        self.assertEqual(e.boxes, [])
        self.assertEqual(e.history, [])

    def test_move_preserves_size_when_dragged_outside(self):
        e = BoxEditor(100, 80, [Box(0, 10, 10, 50, 40)])
        e.mode = "select"
        e.begin(30, 25, 2)
        e.end(200, 200)
        self.assertEqual(e.boxes, [Box(0, 60, 50, 100, 80)])
        e.undo()
        self.assertEqual(e.boxes, [Box(0, 10, 10, 50, 40)])

    def test_resize_all_corners_and_no_crossing(self):
        for point, corner in (((10, 10), 0), ((50, 10), 1), ((50, 40), 2), ((10, 40), 3)):
            e = BoxEditor(100, 80, [Box(0, 10, 10, 50, 40)])
            e.mode = "select"
            e.begin(*point, 2)
            self.assertEqual(e.gesture[4], corner)
            e.end(90, 70)
            b = e.boxes[0]
            self.assertTrue(0 <= b.x1 < b.x2 <= 100)
            self.assertTrue(0 <= b.y1 < b.y2 <= 80)

    def test_tiny_imported_box_resize_stays_inside(self):
        e = BoxEditor(100, 80, [Box(0, 0, 0, .2, .2)])
        e.mode = "select"
        e.begin(0, 0, .01)
        e.end(90, 70)
        self.assertEqual(e.boxes[0], Box(0, 0, 0, .2, .2))

    def test_cancel_restores_uncommitted_gesture(self):
        for mode in ("draw", "select"):
            e = BoxEditor(100, 80, [Box(0, 10, 10, 50, 40)])
            e.mode = mode
            e.begin(30, 25, 2)
            e.drag(70, 60)
            e.cancel()
            self.assertEqual(e.boxes, [Box(0, 10, 10, 50, 40)])
            self.assertEqual(e.history, [])

    def test_class_change_delete_undo(self):
        e = BoxEditor(100, 80)
        e.begin(10, 10)
        e.end(40, 30)
        e.choose_class(1)
        self.assertEqual(e.boxes[0].class_id, 1)
        e.delete()
        self.assertEqual(e.boxes, [])
        e.undo()
        self.assertEqual(e.boxes[0].class_id, 1)
        e.undo()
        self.assertEqual(e.boxes[0].class_id, 0)
        e.undo()
        self.assertEqual(e.boxes, [])

    def test_nested_boxes_possible_in_draw_mode(self):
        e = BoxEditor(100, 80, [Box(0, 0, 0, 100, 80)])
        e.begin(20, 20)
        e.end(60, 50)
        self.assertEqual(len(e.boxes), 2)

    def test_topmost_box_selected(self):
        e = BoxEditor(100, 80, [Box(0, 0, 0, 90, 70), Box(1, 20, 20, 60, 50)])
        e.mode = "select"
        e.begin(40, 30, 2)
        self.assertEqual(e.selected, 1)

    def test_history_bounded(self):
        e = BoxEditor(100, 80)
        for _ in range(70):
            e.begin(1, 1)
            e.end(10, 10)
        self.assertEqual(len(e.history), 50)


class SessionTests(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        self.temp = tempfile.TemporaryDirectory(prefix="opencv_manual_test_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.images = self.root / "中文图片"
        self.images.mkdir()
        Image.new("RGB", (100, 80), "white").save(self.images / "药片.png")
        Image.new("RGB", (100, 80), "gray").save(self.images / "包装.png")
        self.labels = self.root / "已有标签"
        self.labels.mkdir()
        (self.labels / "药片.txt").write_text("0 0.5 0.5 0.4 0.5\n", encoding="utf-8")
        self.options = dict(source_kind="manual_folder", image_source=str(self.images),
                            manual_classes="药片,包装", manual_labels=str(self.labels))

    def snapshot(self):
        return {str(p.relative_to(self.root)): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}

    def test_no_model_no_output_required(self):
        images, names, labels = validate_options(self.options)
        self.assertEqual(len(images), 2)
        self.assertEqual(names, ["药片", "包装"])
        self.assertEqual(labels, self.labels)

    def test_classes_reject_missing_empty_or_duplicate(self):
        for text in ("", "药片,", "药片,药片", ",包装"):
            with self.assertRaises(ValueError):
                validate_options(dict(self.options, manual_classes=text))

    def test_chinese_separator(self):
        self.assertEqual(validate_options(dict(self.options, manual_classes="药片，包装"))[1], ["药片", "包装"])

    def test_missing_source_or_labels_rejected(self):
        for options in (dict(self.options, image_source=""), dict(self.options, manual_labels=str(self.root / "missing"))):
            with self.assertRaises(ValueError):
                validate_options(options)

    def test_same_stem_rejected(self):
        from PIL import Image
        Image.new("RGB", (10, 10)).save(self.images / "药片.jpg")
        with self.assertRaises(ValueError):
            validate_options(self.options)

    def test_memory_edits_survive_navigation_without_file_writes(self):
        before = self.snapshot()
        s = ManualSession(*validate_options(self.options))
        index = next(i for i, p in enumerate(s.images) if p.stem == "药片")
        s.load(index)
        self.assertEqual(s.editor.boxes, [Box(0, 30, 20, 70, 60)])
        s.editor.selected = 0
        s.editor.delete()
        s.load(1 - index)
        s.load(index)
        self.assertEqual(s.editor.boxes, [])
        self.assertEqual(before, self.snapshot())

    def test_seg_input_rejected_without_writing(self):
        (self.labels / "药片.txt").write_text("0 0.1 0.1 0.9 0.1 0.9 0.9\n", encoding="utf-8")
        before = self.snapshot()
        s = ManualSession(*validate_options(self.options))
        with self.assertRaises(ValueError):
            s.load(next(i for i, p in enumerate(s.images) if p.stem == "药片"))
        self.assertEqual(before, self.snapshot())

    def test_corrupt_image_rejected(self):
        path = self.images / "损坏.jpg"
        path.write_bytes(b"broken")
        s = ManualSession(*validate_options(self.options))
        with self.assertRaises(ValueError):
            s.load(next(i for i, p in enumerate(s.images) if p == path))

    def test_mouse_transform_zoom_and_pan(self):
        import cv2
        w = OpenCVWindow(ManualSession(*validate_options(dict(self.options, manual_labels=""))))
        scale, ox, oy, _ = w.transform()
        def mouse(kind, x, y):
            w.mouse(kind, round(ox + x * scale), round(oy + y * scale), 0)
        mouse(cv2.EVENT_LBUTTONDOWN, 20, 20)
        mouse(cv2.EVENT_MOUSEMOVE, 60, 50)
        mouse(cv2.EVENT_LBUTTONUP, 60, 50)
        b = w.session.editor.boxes[0]
        self.assertAlmostEqual(b.x1, 20, delta=1)
        self.assertAlmostEqual(b.y2, 50, delta=1)
        w.mouse(cv2.EVENT_MOUSEWHEEL, 400, 300, 120 << 16)
        self.assertEqual(w.zoom, 1.25)
        w.mouse(cv2.EVENT_MBUTTONDOWN, 400, 300, 0)
        w.mouse(cv2.EVENT_MOUSEMOVE, 450, 320, 0)
        w.mouse(cv2.EVENT_MBUTTONUP, 450, 320, 0)
        self.assertIsNone(w.panning)
        self.assertEqual(w.render().shape, (760, 1200, 3))

    def test_exit_requires_confirmation_and_action_cancels_confirmation(self):
        w = OpenCVWindow(ManualSession(*validate_options(self.options)))
        w.key(ord("q"))
        self.assertFalse(w.exit_requested)
        w.key(ord("v"))
        w.key(ord("q"))
        self.assertFalse(w.exit_requested)
        w.key(ord("q"))
        self.assertTrue(w.exit_requested)


if __name__ == "__main__":
    unittest.main()
