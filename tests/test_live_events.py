import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from live_events import AppearanceRule, EventStore, frame_counts


class AppearanceTests(unittest.TestCase):
    def test_current_frame_counts_include_zero_not_cumulative(self):
        names = {"0": "人", "1": "车"}
        self.assertEqual(frame_counts([{"class_id": 0}, {"class_id": 0}], names), {"0": 2, "1": 0})
        self.assertEqual(frame_counts([], names), {"0": 0, "1": 0})

    def test_continuous_slow_inference_does_not_rearm(self):
        rule = AppearanceRule([0], cooldown=0)
        self.assertEqual(rule.update({"0": 1}, 0), [0])
        self.assertEqual(rule.update({"0": 1}, 2), [])
        self.assertEqual(rule.update({"0": 2}, 20), [])

    def test_single_missed_frame_does_not_rearm(self):
        rule = AppearanceRule([0], cooldown=0)
        rule.update({"0": 1}, 0)
        rule.update({"0": 0}, 2)
        self.assertEqual(rule.update({"0": 1}, 2.1), [])

    def test_disappearance_and_cooldown_are_per_class(self):
        rule = AppearanceRule([0, 1], cooldown=5)
        self.assertEqual(rule.update({"0": 1, "1": 1}, 0), [0, 1])
        rule.update({"0": 0, "1": 1}, 1)
        rule.update({"0": 0, "1": 1}, 2)
        self.assertEqual(rule.update({"0": 1, "1": 1}, 3), [])
        self.assertEqual(rule.update({"0": 1, "1": 1}, 5), [0])
        self.assertEqual(rule.update({"0": 1, "1": 1}, 10), [])

    def test_unselected_classes_never_trigger(self):
        self.assertEqual(AppearanceRule([]).update({"0": 5}, 0), [])
        self.assertEqual(AppearanceRule([1]).update({"0": 5, "1": 0}, 0), [])

    def test_invalid_interval(self):
        for cooldown, release in ((-1, 1), (float("nan"), 1), (0, 0), (0, float("inf"))):
            with self.subTest(cooldown=cooldown, release=release), self.assertRaises(ValueError):
                AppearanceRule([0], cooldown=cooldown, release=release)


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="live_events_test_")
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name) / "中文事件"

    def test_sessions_unique_and_events_are_complete(self):
        first = EventStore(self.output, {"names": {"0": "行人"}})
        second = EventStore(self.output, {})
        self.assertNotEqual(first.path, second.path)
        record = first.save(b"test-jpeg", {"triggered_names": ["行人"]})
        self.assertEqual(Path(record["screenshot"]).read_bytes(), b"test-jpeg")
        self.assertEqual(json.loads(Path(record["record_path"]).read_text(encoding="utf-8")), record)
        self.assertEqual(json.loads((first.path / "events.jsonl").read_text(encoding="utf-8")), record)
        self.assertFalse(list(first.path.glob(".pending-*")))

    def test_failed_save_never_reports_or_indexes_partial_event(self):
        store = EventStore(self.output, {})
        with patch.object(store, "_write_json", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                store.save(b"test-jpeg", {"name": "行人"})
        self.assertFalse((store.path / "events.jsonl").exists())
        self.assertEqual(len(list(store.path.glob(".pending-*"))), 1)

    def test_empty_screenshot_refused(self):
        with self.assertRaises(ValueError):
            EventStore(self.output, {}).save(b"", {})


if __name__ == "__main__":
    unittest.main()
