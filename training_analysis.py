"""Explainable, offline advice for YOLO detect/segment training runs."""
from __future__ import annotations

import csv
from dataclasses import dataclass
import math
from pathlib import Path
from statistics import median


REPORT_NAME = "training_analysis.md"
_PARAMETERS = ("epochs", "imgsz", "batch", "patience", "lr0", "weight_decay", "mosaic", "seed")


class AnalysisError(ValueError):
    pass


@dataclass(frozen=True)
class Epoch:
    number: int
    map95: float
    map50: float | None
    precision: float | None
    recall: float | None
    train_loss: float | None
    val_loss: float | None


def _read_text(path, limit):
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise AnalysisError(f"{path.name} 超出可分析大小。")
    try:
        return data.decode("utf-8-sig")
    except UnicodeError as exc:
        raise AnalysisError(f"{path.name} 不是有效的 UTF-8 文件。") from exc


def _load_args(path):
    try:
        import yaml
        args = yaml.safe_load(_read_text(path, 128 * 1024))
    except (ImportError, OSError, AnalysisError):
        return {}
    except yaml.YAMLError:
        return {}
    return args if isinstance(args, dict) else {}


def _number(value, hi=None):
    if isinstance(value, bool):
        return None
    try:
        n = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return n if math.isfinite(n) and n >= 0 and (hi is None or n <= hi) else None


def _history(csv_path, task):
    try:
        reader = csv.DictReader(_read_text(csv_path, 2 * 1024 * 1024).splitlines(), skipinitialspace=True)
    except FileNotFoundError as exc:
        raise AnalysisError("找不到 results.csv；需要有验证指标的 YOLO 训练记录。") from exc
    names = {name.strip() for name in reader.fieldnames or () if name}
    if task not in ("detect", "segment"):
        task = "segment" if "metrics/mAP50-95(M)" in names else "detect"
    suffix = "M" if task == "segment" else "B"
    loss = "seg_loss" if task == "segment" else "box_loss"
    key = f"metrics/mAP50-95({suffix})"
    if key not in names:
        raise AnalysisError(f"缺少 {key} 列，不能分析此任务。")
    valid, skipped = {}, 0
    for row in reader:
        row = {label.strip(): value for label, value in row.items() if label is not None}
        index, map95 = _number(row.get("epoch"), 1_000_000), _number(row.get(key), 1)
        if index is None or not index.is_integer() or map95 is None:
            skipped += 1
            continue

        def metric(name):
            return _number(row.get(f"metrics/{name}({suffix})"), 1)

        valid[int(index)] = Epoch(int(index), map95, metric("mAP50"), metric("precision"),
                                  metric("recall"), _number(row.get(f"train/{loss}")),
                                  _number(row.get(f"val/{loss}")))
    if not valid:
        raise AnalysisError("没有可用的 epoch 与 mAP50-95 数据；空值、NaN 和越界指标不会参与判断。")
    return [valid[i] for i in sorted(valid)], task, skipped


def _metric(value):
    return f"{value:.3f}" if value is not None else "未记录"


def _relative_change(early, late, field):
    first, last = ([getattr(row, field) for row in rows] for rows in (early, late))
    if None in first + last or median(first) <= 0:
        return None
    return (median(last) - median(first)) / median(first)


def _suggestions(rows, best, params):
    if len(rows) < 3:
        return []
    last = rows[-1]
    suggestions = []
    if len(rows) >= 8:
        window = min(10, max(3, len(rows) // 4))
        early, recent = rows[:window], rows[-window:]
        train_change = _relative_change(early, recent, "train_loss")
        val_change = _relative_change(early, recent, "val_loss")
        patience, epochs = params.get("patience"), params.get("epochs")
        if (best.map95 - last.map95 >= 0.04 and train_change is not None and train_change <= -0.15
                and val_change is not None and val_change >= 0.10):
            trial = "试用较短的 `patience`，验证是否能更早停止并保留最佳权重。"
            if patience is not None and (patience == 0 or patience > 10):
                target = 10 if patience == 0 else max(10, round(patience * 0.7))
                trial = f"试 `patience` {patience:g} → {target}，对比最佳 mAP 与实际训练时长。"
            suggestions.append(("过拟合迹象",
                                f"末轮比最佳轮低 {best.map95-last.map95:.3f}；"
                                f"早末段损失中位数变化：训练 {train_change:+.1%}、验证 {val_change:+.1%}。",
                                "优先复核验证分布与标签；" + trial))
        elif (epochs is not None and 1 <= epochs < 2000 and len(rows) >= epochs
              and best.number >= recent[0].number and recent[-1].map95 - recent[0].map95 >= 0.02):
            target = min(2000, math.ceil(epochs * 1.25))
            suggestions.append(("到预算末尾仍有提升",
                                f"末 {window} 个记录的 mAP50-95 净升 {recent[-1].map95-recent[0].map95:.3f}。",
                                f"试 `epochs` {epochs:g} → {target}；保持原 `patience`，观察是否仍获益。"))
        elif max(r.map95 for r in recent) - min(r.map95 for r in recent) <= 0.01 and patience and patience > 15:
            target = max(10, round(patience * 0.7))
            suggestions.append(("近期趋稳", f"末 {window} 个记录的 mAP50-95 波动不超过 0.010。",
                                f"如更看重用时，单独试 `patience` {patience:g} → {target}；不因此断言精度会提高。"))
    if best.map50 is not None and best.map50 - best.map95 >= 0.18:
        size = params.get("imgsz")
        if size is None or 32 <= size < 1536:
            trial = "在同一验证集上尝试较大的 `imgsz`"
            if size is not None:
                target = min(1536, 32 * math.ceil(size * 1.25 / 32))
                trial = f"单独试 `imgsz` {size:g} → {target}"
            suggestions.append(("严格定位指标偏弱", f"最佳轮 mAP50 与 mAP50-95 相差 {best.map50-best.map95:.3f}。",
                                f"先检查框或轮廓贴合度，再{trial}；同时记录显存与推理时延。"))
    if best.precision is not None and best.recall is not None and abs(best.precision - best.recall) >= 0.20:
        problem = "优先排查漏检，试降低" if best.precision > best.recall else "优先排查误检，试提高"
        suggestions.append(("精确率和召回率差距明显",
                            f"最佳轮 precision={best.precision:.3f}、recall={best.recall:.3f}。",
                            f"{problem}预测的 `conf`（以当前阈值为中心试 0.05 的改动），用同一批图核对代价。"
                            "这不是训练参数，也不保证改变训练 mAP。"))
    return suggestions


def analyze_run(run_dir, *, task=None, dataset_report=None):
    """Read results.csv and optional args.yaml without touching weights or networking."""
    root = Path(run_dir)
    args = _load_args(root / "args.yaml")
    try:
        rows, task, skipped = _history(root / "results.csv", task or args.get("task"))
    except csv.Error as exc:
        raise AnalysisError("无法解析 results.csv，请使用原始 YOLO 训练结果。") from exc
    params = {name: value for name in _PARAMETERS if (value := _number(args.get(name))) is not None}
    best, last = max(rows, key=lambda row: row.map95), rows[-1]
    metric = "轮廓 (M)" if task == "segment" else "检测框 (B)"
    lines = [
        "# 训练诊断", "",
        f"**{metric}** · 有效验证轮次 {len(rows)} 个（不代表训练已跑满）。", "",
        f"- 最佳记录：第 {best.number} 轮，mAP50-95 **{best.map95:.3f}**，mAP50 {_metric(best.map50)}。",
        f"- 最后记录：第 {last.number} 轮，mAP50-95 **{last.map95:.3f}**，mAP50 {_metric(last.map50)}。",
        f"- 最佳轮 precision {_metric(best.precision)}，recall {_metric(best.recall)}。",
    ]
    if skipped:
        lines.append(f"- 忽略了 {skipped} 条缺少有效 epoch 或 mAP50-95 的记录。")
    if len(rows) < 8:
        lines.append("- 记录不足 8 轮，不判断趋势、训练是否收敛或过拟合。")
    if dataset_report:
        counts = dataset_report.get("counts", {})
        val = counts.get("val")
        lines.append(f"- 训练副本：train {counts.get('train', '未知')} 张 / val {val} 张；"
                     f"缺标签跳过 {len(dataset_report.get('missing', []))} 张。")
        if isinstance(val, int) and val < 20:
            lines.append("- 验证样本较少，单次指标容易波动，建议补充验证数据后复测。")
    lines += ["", "## 本次记录的参数", "",
              " · ".join(f"`{key}={value:g}`" for key, value in params.items())
              if params else "没有可用的 args.yaml 参数，建议不猜测原设置。", "",
              "## 下一轮可验证的调整", ""]
    suggestions = _suggestions(rows, best, params)
    for title, evidence, trial in suggestions:
        lines += [f"### {title}", "", evidence, "", f"**建议：** {trial}", ""]
    if not suggestions:
        lines += ["没有足够证据推荐改参数。先保留当前设置，补齐验证记录或检查错检、漏检样本。", ""]
    lines.append("建议基于本地规则，不会应用到配置。对照时固定验证集与随机种子，每次只改一项；"
                 "不要用测试集挑选参数。")
    return "\n".join(lines) + "\n"


def save_analysis(run_dir, *, task, dataset_report):
    path = Path(run_dir) / REPORT_NAME
    if not path.is_file():
        text = analyze_run(run_dir, task=task, dataset_report=dataset_report)
        try:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(text)
        except FileExistsError:
            pass  # 保留较早生成或手动编辑的诊断报告。
    return path
