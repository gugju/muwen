"""No Qt or torch imports: isolated project registry, training states and old config."""
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from app_config import Config
from project_store import ProjectStore
from training_batch import TrainingBatch, comparison_rows, write_comparison


class ProjectStoreTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "数据 'A'"
        self.root.mkdir()
        self.store = ProjectStore(self.root.parent / "projects.sqlite3")
        self.models = [(f"模型 ({i}), best.pt", str(self.root / f"{i}.pt")) for i in range(3)]
        self.batch = TrainingBatch(str(self.root), "segment", self.models,
                                   dict(dataset_root=str(self.root / "外部 数据"), epochs=30))
        self.store.enqueue(self.root, "tab7", self.batch.runs)

    def test_project_identity_and_persistence(self):
        other = self.root.parent / "other"
        self.store.remember(other)
        self.store.remember(str(self.root) + "/.")
        reopened = ProjectStore(self.store.path)
        self.assertEqual(set(reopened.projects()), {str(other), str(self.root)})
        self.assertEqual(reopened.history(other), [])
        self.assertEqual(len(reopened.history(self.root)), 3)
        self.assertFalse(list(self.root.iterdir()))

    def test_separate_sessions_do_not_overwrite_active_jobs(self):
        run = self.batch.current
        self.store.started(run["id"])
        other = ProjectStore(self.store.path)
        self.assertEqual({r["status"] for r in other.history(self.root)}, {"unconfirmed"})
        self.assertEqual([r["status"] for r in self.store.history(self.root)],
                         ["queued", "queued", "running"])

    def test_history_preserves_seg_metrics_params_and_paths(self):
        run = self.batch.current
        self.store.started(run["id"])
        run["save_dir"] = str(self.root)
        (self.root / "results.csv").write_text(
            "metrics/mAP50(B),metrics/mAP50(M),metrics/mAP50-95(M)\n.95,.63,.44\n", encoding="utf8")
        self.store.finish(self.batch.complete(0, 2.5, False))
        row = ProjectStore(self.store.path).history(self.root)[-1]
        self.assertEqual(row["status"], "success")
        self.assertEqual((row["map50"], row["map95"]), (.63, .44))
        self.assertEqual(row["stage"], "tab7")
        self.assertEqual(json.loads(row["parameters"])["epochs"], 30)
        self.assertEqual(row["save_dir"], str(self.root))
        summary = write_comparison(self.root, comparison_rows(self.batch.runs))
        self.assertEqual(Path(summary).name, "compare_summary_segment.csv")

    def test_cancel_transitions_and_completed_rows_are_final(self):
        self.store.started(self.batch.current["id"])
        self.store.finish(self.batch.complete(1, .5, True))
        self.store.started(self.batch.runs[2]["id"])
        self.store.finish([(self.batch.runs[0], "success", 0)])
        self.assertEqual([r["status"] for r in self.store.history(self.root)],
                         ["cancelled", "cancelled", "stopped"])

    def test_missing_save_dir_is_not_success(self):
        change = self.batch.complete(0, .1, False)[0]
        self.assertEqual(change[1], "failed")
        self.assertIn("结果目录", change[0]["error"])

    def test_future_schema_is_not_downgraded(self):
        db = sqlite3.connect(self.store.path)
        db.execute("PRAGMA user_version=2")
        db.close()
        with self.assertRaises(sqlite3.DatabaseError):
            self.store.history(self.root)

    def test_legacy_json_migration_stays_independent(self):
        path = self.root.parent / "config.json"
        path.write_text('{"version":1,"tab4":{"model":"old.pt"},"custom":42}', encoding="utf8")
        cfg = Config(path)
        self.assertEqual(cfg["tab4"]["models"], ["old.pt"])
        cfg.save()
        self.assertEqual(json.loads(path.read_text("utf8"))["custom"], 42)
        self.assertEqual(len(self.store.history(self.root)), 3)
