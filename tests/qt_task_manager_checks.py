"""Real short child processes with an isolated Qt main loop, no model or network."""
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yolo_tool
from history_dialog import HistoryDialog
from task_manager import JobRunner, TaskManager
from training_batch import TrainingBatch


class TaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setQuitOnLastWindowClosed(False)
        cls.app.setStyle("Fusion")

    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="qt_history_")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.project = self.root / "演示项目"
        self.project.mkdir()
        self.enterContext(patch.object(yolo_tool, "CONFIG_PATH", str(self.root / "config.json")))

    def until(self, condition):
        deadline = time.monotonic() + 10
        while not condition():
            self.assertLess(time.monotonic(), deadline)
            self.app.processEvents()
            time.sleep(.01)

    def window(self):
        w = yolo_tool.App()
        w.setAttribute(Qt.WA_DontShowOnScreen)
        self.addCleanup(w.close)
        w.cb_root.setCurrentText(str(self.project))
        w._show_compare_window = lambda rows: None
        return w

    def test_owner_guards_and_routes_stop(self):
        called = []
        tasks = TaskManager()
        self.assertTrue(tasks.begin("live", lambda: called.append("live")))
        self.assertFalse(tasks.begin("runner"))
        self.assertFalse(tasks.finish("runner"))
        tasks.stop()
        self.assertEqual(called, ["live"])
        self.assertTrue(tasks.finish("live"))
        self.assertFalse(tasks.busy)
        self.assertFalse(tasks.can_stop)

    def test_browser_cannot_interrupt_desktop_job_or_cross_projects(self):
        import json
        from deployment_page import Session
        w = self.window()
        w.ed_python.setText(sys.executable)
        model = self.project / "sample.pt"
        model.touch()
        params = dict(model=str(model), task="detect", project_root=str(self.project),
                      dataset_root=str(self.project), imgsz=64, epochs=1, batch=2)
        session = Session(w, {"parameters": json.dumps(params)}, 0)
        w.deployment.session = session
        service = session.service
        self.addCleanup(w.deployment.shutdown)
        with patch.object(w, "submit_training") as submit, patch.object(w.tasks, "stop") as stop:
            # Queued while idle, consumed only after another job acquired the runner.
            service.commands.put(dict(nonce=session.nonce, epochs=2))
            self.assertTrue(w.set_busy(True, "tab4"))
            session.tick()
            self.assertFalse(service.state["canStart"])
            self.assertFalse(service.state["canStop"])
            service.commands.put(dict(nonce=session.nonce))
            session.tick()
            submit.assert_not_called()
            stop.assert_not_called()
            w.tasks.finish("runner")
        w.cb_root.setCurrentText(str(self.root))
        self.assertIsNone(w.deployment.session)
        self.assertFalse(service.thread.is_alive())

    def test_fast_exit_waits_for_delivery_and_failed_launch_continues(self):
        log, codes, done = [], [], []
        runner = JobRunner(log.append, codes.append)
        runner.start([sys.executable, "-c", "print('first')"], on_done=lambda: done.append(1))
        runner.proc.wait(timeout=5)
        self.assertTrue(runner.is_running)
        runner.start([str(self.root / "missing.exe")], on_done=lambda: done.append(2))
        runner.start([sys.executable, "-c", "print('last')"], on_done=lambda: done.append(3))
        self.assertEqual(runner.queue_len, 3)
        self.until(lambda: len(codes) == 3)
        self.assertEqual(codes, [0, -1, 0])
        self.assertEqual(done, [1, 3])
        self.assertEqual((log[0], log[-1]), ("first", "last"))
        self.assertIn("JOB_ERROR:", log[1])
        self.assertFalse(runner.is_running)

    def queue(self, w, snippets):
        models = [(f"权重 ({i}), best.pt", f"model-{i}.pt") for i in range(len(snippets))]
        w.set_busy(True, "tab4")
        batch = w._train_batch = TrainingBatch(str(self.project), "detect", models,
                                              dict(dataset_root=str(self.project / "dataset"), epochs=10))
        w.store.enqueue(self.project, "tab4", batch.runs)
        for run, script in zip(batch.runs, snippets):
            w.runner.start([sys.executable, "-c", script], desc="任意描述",
                           on_start=lambda r=run: w._training_started(r))

    def test_queue_history_project_isolation_and_weight_reuse(self):
        w = self.window()
        run = self.project / "result" / "sample"
        (run / "weights").mkdir(parents=True)
        (run / "weights/best.pt").touch()
        (run / "results.csv").write_text("metrics/mAP50(B),metrics/mAP50-95(B)\n.82,.64\n")
        self.queue(w, ["print('JOB_ERROR: 数据不匹配'); raise SystemExit(2)",
                       f"print('SAVE_DIR: ' + {str(run)!r})"])
        self.assertFalse(w.tasks.begin("live"))
        w.cb_root.setCurrentText(str(self.root))
        self.until(lambda: not w.tasks.busy)
        self.assertTrue((self.project / "result/compare_summary.csv").is_file())
        self.assertFalse((self.root / "result").exists())
        self.assertEqual(w.store.history(self.root), [])
        records = w.store.history(self.project)
        self.assertEqual([r["status"] for r in records], ["success", "failed"])
        self.assertIn("不匹配", records[1]["error"])
        self.assertEqual(records[0]["map95"], .64)
        w.close()
        reopened = self.window()
        dialog = HistoryDialog(reopened)
        self.assertEqual(dialog.table.rowCount(), 2)
        self.assertTrue(dialog.analysis.isEnabled())
        self.assertIn("epochs=10", dialog.details.toPlainText())
        with patch.object(reopened, "_analyze_csv") as analyze:
            dialog.analysis.click()
            analyze.assert_called_once_with(run / "results.csv")
        dialog.predict.click()
        self.assertEqual(reopened.cb_weights.currentText(), str(run / "weights/best.pt"))
        self.assertEqual(reopened.nb.currentIndex(), 4)
        self.assertFalse(reopened.tasks.busy)
        (run / "weights/best.pt").unlink()
        dialog.reload()
        self.assertFalse(dialog.predict.isEnabled())

    def test_close_stops_active_and_cancels_waiting_before_exit(self):
        w = self.window()
        w.show()
        self.queue(w, ["import time; time.sleep(25)", "print('should never run')"])
        with patch.object(yolo_tool, "msg_okcancel", return_value=True):
            w.close()
            self.until(lambda: not w.isVisible())
        self.assertFalse(w.runner.is_running)
        self.assertFalse(w.tasks.busy)
        self.assertEqual([r["status"] for r in w.store.history(self.project)], ["cancelled", "stopped"])

    def test_unavailable_database_keeps_config_and_queue_functional(self):
        w = self.window()
        w.store.path = self.root
        w.save_config_from_widgets()
        self.assertTrue((self.root / "config.json").is_file())
        self.assertTrue(any("项目库暂不可用" in msg for msg, _ in w._log_entries))
        w.set_busy(True, "extract")
        w.runner.start([sys.executable, "-c", "print('ok')"])
        self.until(lambda: not w.tasks.busy)
        self.assertTrue(w.history_button.isEnabled())


if __name__ == "__main__":
    unittest.main()
