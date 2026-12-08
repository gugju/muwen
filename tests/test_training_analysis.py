import csv
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import training_analysis as analysis


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="toolkit_analysis_")
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name)

    def curve(self, values, *, mask=False, losses=None, gap=0.2, precision=0.85, recall=0.55):
        suffixes = ["B", "M"] if mask else ["B"]
        loss = "seg_loss" if mask else "box_loss"
        with (self.run_dir / "results.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow([" epoch ", f" train/{loss}", f"val/{loss}"] +
                            [f" metrics/{metric}({suffix}) " for suffix in suffixes
                             for metric in ("mAP50-95", "mAP50", "precision", "recall")])
            for i, value in enumerate(values, 1):
                score = [value, min(1.0, value + gap), precision, recall]
                writer.writerow([i, *(losses[i - 1] if losses else (1, 1)),
                                 *([0.99, 0.99, 0.99, 0.99] if mask else []), *score])

    def args(self, content):
        (self.run_dir / "args.yaml").write_text(content, encoding="utf-8")

    def test_detect_suggestions_cite_evidence_and_actual_parameters(self):
        self.curve([0.09, 0.16, 0.22, 0.27, 0.32, 0.35, 0.41, 0.46])
        self.args("task: detect\nepochs: 8\nimgsz: 224\npatience: 50\nseed: 42\n")
        report = analysis.analyze_run(self.run_dir)
        self.assertIn("检测框 (B)", report)
        self.assertIn("第 8 轮", report)
        self.assertIn("`epochs` 8 → 10", report)
        self.assertIn("`imgsz` 224 → 288", report)
        self.assertIn("漏检，试降低", report)
        self.assertIn("不是训练参数", report)
        self.assertIn("固定验证集与随机种子", report)

    def test_seg_uses_mask_for_overfit_signal_not_box_scores(self):
        self.curve([0.3, 0.4, 0.52, 0.66, 0.65, 0.6, 0.57, 0.51], mask=True, gap=0.05,
                   losses=[(2 - i * 0.1, 1 + i * 0.09) for i in range(8)])
        self.args("task: segment\nepochs: 40\npatience: 50\n")
        text = analysis.analyze_run(self.run_dir, dataset_report={"counts": {"train": 40, "val": 10},
                                                                 "missing": ["val/1.png"]})
        self.assertIn("轮廓 (M)", text)
        self.assertIn("第 4 轮，mAP50-95 **0.660**", text)
        self.assertIn("过拟合迹象", text)
        self.assertIn("`patience` 50 → 35", text)
        self.assertIn("验证样本较少", text)
        self.assertNotIn("0.990", text)
        self.assertNotIn("到预算末尾仍有提升", text)

    def test_short_and_invalid_metrics_do_not_invent_trends(self):
        path = self.run_dir / "results.csv"
        path.write_text("epoch,metrics/mAP50-95(B),metrics/mAP50(B)\n"
                        "1,0.2,0.8\n2,NaN,1\n3,1.2,0.9\n", encoding="utf-8")
        report = analysis.analyze_run(self.run_dir)
        self.assertIn("忽略了 2 条", report)
        self.assertIn("不判断趋势", report)
        self.assertIn("没有足够证据", report)
        self.assertNotIn("NaN", report)
        with self.assertRaisesRegex(analysis.AnalysisError, "mAP50-95"):
            analysis.analyze_run(self.run_dir, task="segment")
        path.write_text("epoch,metrics/mAP50-95(B)\n1,inf\n", encoding="utf-8")
        with self.assertRaisesRegex(analysis.AnalysisError, "没有可用的"):
            analysis.analyze_run(self.run_dir)

    def test_save_does_not_overwrite_and_original_metrics_stay_unchanged(self):
        self.curve([0.1, 0.2, 0.3])
        raw = (self.run_dir / "results.csv").read_bytes()
        before = sorted(self.run_dir.iterdir())
        report = analysis.analyze_run(self.run_dir)
        self.assertEqual(before, sorted(self.run_dir.iterdir()))
        path = analysis.save_analysis(self.run_dir, task="detect", dataset_report=None)
        self.assertEqual(path.read_text(encoding="utf-8"), report)
        path.write_text("user kept this", encoding="utf-8")
        self.assertEqual(path, analysis.save_analysis(self.run_dir, task="detect", dataset_report=None))
        self.assertEqual(path.read_text(encoding="utf-8"), "user kept this")
        self.assertEqual(raw, (self.run_dir / "results.csv").read_bytes())


if __name__ == "__main__":
    unittest.main()
