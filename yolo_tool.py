#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
YOLO数据集工具箱 —— GUI 主程序（Qt 版）
================================
版本: v4.2 (2026-12-08) — 外部数据划分、跨目录权重与训练诊断
运行方式: 双击 启动工具.bat（优先用带 ultralytics 的 yolo 环境 Python）

七个页签对应完整工作流:
  ①视频抽帧 → ②抽取20% → ③启动标注 → ④第一次训练
  → ⑤预测剩余80% → ⑥微调+最终划分 → ⑦第二次训练

旧版 tkinter 界面保留在 yolo_tool_tk.py 备查。
"""

import csv
import html
import io
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time

from PySide6.QtCore import QEasingCurve, QSize, Qt, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog,
    QFrame, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLayout, QLineEdit,
    QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
    QScrollArea, QSpinBox, QStackedWidget, QTabWidget, QTextBrowser, QTextEdit, QVBoxLayout, QWidget)

import qt_charts
import qt_theme
import annotation_dialogs
import annotation_io
import annotation_tools
import dataset_sources
import editor_sources
import environment_dialog
import external_split
import live_page
import classic_page
import task_jobs
import tool_core as core
import training_analysis

APP_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(APP_DIR, "config.json")
APP_TITLE = "YOLO 数据集工具箱"
APP_VERSION = "v4.2"

STEP_TITLES = [
    "① 视频抽帧",
    "② 抽取20%",
    "③ 启动标注",
    "④ 第一次训练",
    "⑤ 预测剩余80%",
    "⑥ 微调+最终划分",
    "⑦ 第二次训练",
]
STEP_SHORT = ["①抽帧", "②抽取", "③标注", "④训练", "⑤预测", "⑥划分", "⑦二训"]


def infer_workflow_steps(root):
    """根据项目目录产物推断 7 步完成状态，返回 list[bool]。"""
    done = [False] * 7
    if not root or not os.path.isdir(root):
        return done

    def n_img(d):
        return len(core.list_images(d)) if os.path.isdir(d) else 0

    def n_txt(d):
        if not os.path.isdir(d):
            return 0
        return sum(1 for f in os.listdir(d)
                   if f.lower().endswith(".txt") and os.path.isfile(os.path.join(d, f)))

    done[0] = n_img(os.path.join(root, "images_all")) > 0
    ds_img = os.path.join(root, "dataset", "images", "train")
    done[1] = n_img(ds_img) > 0 and os.path.isfile(os.path.join(root, "dataset", "classes.txt"))
    done[2] = n_txt(os.path.join(root, "dataset", "labels", "train")) > 0
    res = os.path.join(root, "result")
    best_hits = 0
    second_trained = False
    if os.path.isdir(res):
        for dirpath, dirnames, filenames in os.walk(res):
            dirnames[:] = [d for d in dirnames if d not in ("__pycache__",)]
            if "best.pt" in filenames:
                best_hits += 1
            # run 目录的 args.yaml 记录了实际使用的数据集（best.pt 在 weights/ 下）；
            # 只有数据集指向 final_dataset 才是「⑦ 二次训练」的产物
            if "args.yaml" in filenames and os.path.isfile(
                    os.path.join(dirpath, "weights", "best.pt")):
                try:
                    with open(os.path.join(dirpath, "args.yaml"), "r",
                              encoding="utf-8", errors="replace") as af:
                        if "final_dataset" in af.read():
                            second_trained = True
                except Exception:
                    pass
    done[3] = best_hits >= 1
    done[4] = n_txt(os.path.join(root, "rest_labels")) > 0
    done[5] = n_img(os.path.join(root, "final_dataset", "images", "train")) > 0
    # ⑦ 二次训练：有 final_dataset 且存在用 final_dataset 训练出的 run
    done[6] = done[5] and second_trained
    return done


DEFAULT_CONFIG = {
    "version": 2,
    # 环境路径留空 = 首次启动自动探测（find_python_exe / find_labelimg_exe）
    "python_exe": "",
    "labelimg_exe": "",
    "labelme_exe": "",
    "annotation_editor": "labelimg",
    "project_root": "",
    "recent_projects": [],
    "classes_text": "gangzhu",
    "ui": {"theme": "paper"},
    "live": {},
    "tab1": {"video_dir": "", "fps": 5.0,
             "dedup_on": False, "dedup_threshold": 90},
    "tab2": {"sample_ratio": 0.2, "inner_train_ratio": 0.7},
    "tab3": {"annotation_source": "project", "external_annotation": {}},
    "tab4": {"data_source": "project", "external_dataset": {},
             "task": "detect", "models": ["yolov8n.pt"], "epochs": 300, "imgsz": 224, "batch": 32,
             "patience": 50, "copy_paste": 0.3, "workers": 2, "cache_ram": False,
             "adv_show": False,
             "adv": {"lr0": "", "lrf": "", "weight_decay": "", "mosaic": "",
                     "fliplr": "", "degrees": "", "cos_lr": True,
                     "device": "", "seed": ""}},
    "tab5": {"conf": 0.25, "weight_path": ""},
    "tab6": {"annotation_source": "project", "external_annotation": {},
             "r_train": 0.7, "r_val": 0.2, "empty_bg": False,
             "empty_warn_ratio": 0.3},
    "tab7": {"data_source": "project", "external_dataset": {},
             "task": "detect", "models": ["yolov8n.pt"], "epochs": 300, "imgsz": 224, "batch": 32,
             "patience": 50, "copy_paste": 0.3, "workers": 2, "cache_ram": False,
             "adv_show": False,
             "adv": {"lr0": "", "lrf": "", "weight_decay": "", "mosaic": "",
                     "fliplr": "", "degrees": "", "cos_lr": True,
                     "device": "", "seed": ""}},
}

# 预设模型下拉值（多选）
PRESET_MODELS = ["yolov8n.pt", "yolov8s.pt", "yolo11n.pt", "yolo11s.pt"]
PRESET_SEG_MODELS = ["yolov8n-seg.pt", "yolov8s-seg.pt", "yolo11n-seg.pt", "yolo11s-seg.pt"]

# 高级参数详细说明（悬停 ❓ 显示）
ADV_DESCRIPTIONS = {
    "lr0": "【初始学习率】\n"
           "每次更新权重的步长，最关键的调参项之一。\n"
           "· 太大(>0.05)：loss 震荡不收敛，甚至发散\n"
           "· 太小(<0.0001)：收敛极慢，且易陷入局部最优\n"
           "· 建议：用预训练权重微调常用 0.01；从头训练或小数据集\n"
           "  可降到 0.001~0.005；数据集很小(几十张)时 0.0005 更稳",
    "lrf": "【终值学习率系数】\n"
           "训练结束时学习率降到多少，最终 lr = lr0 × lrf。\n"
           "· 默认 0.01 = 结束时降为初始的 1/100\n"
           "· 越大说明结束时的学习率越高，后期调参幅度大\n"
           "· 一般保持默认即可，通常无需修改",
    "weight_decay": "【权重衰减 / L2 正则化】\n"
                    "惩罚过大权重，抑制过拟合。\n"
                    "· 默认 0.0005 适合大多数场景\n"
                    "· 数据量少、容易过拟合时调大(0.001~0.005)\n"
                    "· 欠拟合(训练/验证损失都高)时可调小甚至归零",
    "mosaic": "【马赛克增强】\n"
              "把 4 张图拼成 1 张训练，大幅增加样本多样性，\n"
              "提升小目标和遮挡场景的鲁棒性。\n"
              "· 默认 1.0（每个 batch 都做）\n"
              "· 数据集本身很小(≤几百张)或目标密集难分时，\n"
              "  建议降到 0.5 或 0，否则合成图太乱影响学习\n"
              "· ultralytics 会在最后 10 个 epoch 自动关闭它",
    "fliplr": "【水平翻转增强】\n"
              "随机水平镜像的概率（0~1）。\n"
              "· 默认 0.5 = 一半图片翻转，通用增强手段\n"
              "· 若目标有左右语义（如车牌文字、方向箭头、\n"
              "  左右不对称部件），必须设为 0 防止学错方向",
    "degrees": "【随机旋转增强】\n"
               "图片随机旋转的角度范围（度）。\n"
               "· 默认 0 = 不旋转\n"
               "· 目标姿态多变时设 5~30，帮助模型学旋转不变性\n"
               "· 注意：旋转会带来框的噪声，数值不宜过大；\n"
               "  若检测物有明确上下(如文字)则保持 0",
    "cos_lr": "【余弦退火学习率调度】\n"
              "学习率按余弦曲线从初始值平滑下降到 lrf。\n"
              "· 相比直线下降，后期衰减更缓慢平缓，收敛通常更稳\n"
              "· ultralytics 默认开启，一般建议保持勾选\n"
              "· 个别场景(短训练/实验对比)可取消改为固定线性下降",
    "device": "【训练设备】\n"
              "指定用哪块 GPU 或 CPU 训练。\n"
              "· 0 = 第一块显卡；0,1 = 两张卡并行(需显存够)\n"
              "· cpu = 用 CPU 训练（非常慢，不推荐）\n"
              "· 留空 = 自动选择（有 GPU 用 GPU）",
    "seed": "【随机种子】\n"
            "固定随机种子后，两次训练的数据打乱/增强顺序一致，\n"
            "结果可复现，便于做对照实验。\n"
            "· 默认 0；改一个不同数字 = 换一种随机轨迹\n"
            "· 做「同一参数跑两次看波动」或论文复现时有用",
}


# ================================================================ #
# 配置持久化
# ================================================================ #

class Config:
    def __init__(self):
        self.data = json.loads(json.dumps(DEFAULT_CONFIG))  # 深拷贝默认值
        self.load()

    def load(self):
        if not os.path.isfile(CONFIG_PATH):
            self.auto_detect()   # 全新机器：默认值空白，自动探测环境
            return
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                disk = json.load(f)
            for k, v in disk.items():
                if k == "version":
                    continue        # 版本号始终以程序内置为准
                if isinstance(v, dict) and isinstance(self.data.get(k), dict):
                    self.data[k].update(v)   # tab 子字典合并，兼容新增字段
                else:
                    self.data[k] = v
            self._migrate_v1()
            self.auto_detect()   # 配置里缺的环境路径用自动探测补齐
        except Exception:
            # 配置损坏：备份后用默认值
            try:
                shutil.copy2(CONFIG_PATH, CONFIG_PATH + ".bak")
            except Exception:
                pass
            self.auto_detect()

    def _migrate_v1(self):
        """v1 → v2: 训练页签单值 model 字段 → models 列表"""
        for key in ("tab4", "tab7"):
            t = self.data.get(key, {})
            if isinstance(t, dict) and "model" in t:
                m = (t.get("model") or "").strip()
                if m:
                    t["models"] = [m]
                t.pop("model", None)

    def auto_detect(self):
        """python_exe / labelimg_exe 为空时自动探测，让新机器 clone 即用"""
        if not self.data.get("python_exe"):
            found = core.find_python_exe()
            self.data["python_exe"] = found or ""
        if not self.data.get("labelimg_exe"):
            found = core.find_labelimg_exe()
            self.data["labelimg_exe"] = found or ""

    def save(self):
        try:
            with open(CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump(self.data, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def __getitem__(self, key):
        return self.data[key]

    def get(self, key, default=None):
        return self.data.get(key, default)

    def setdefault(self, key, default=None):
        return self.data.setdefault(key, default)

    def __setitem__(self, key, value):
        self.data[key] = value


# ================================================================ #
# 子进程任务管理器（同一时刻至多一个重活）
# ================================================================ #

class JobRunner:
    """
    Popen + 读线程 + 队列轮询。GUI 只在主线程碰 Qt 对象。
    支持任务队列：连续 start() 会排队逐个执行；stop() 终止当前并清空队列。
    """

    def __init__(self, on_line=None, on_exit=None):
        self.q = queue.Queue()
        self.proc = None
        self.on_line = on_line or (lambda line: None)
        self.on_exit = on_exit or (lambda code: None)
        self.stopped_by_user = False
        self.pending = []          # [(cmd_list, desc, on_done)] 待执行队列
        self.desc = ""             # 当前任务描述
        self.start_time = 0.0      # 当前任务启动时间（用于统计用时）
        self.last_elapsed = 0.0    # 上一个任务实际耗时（秒）
        self._on_done = None

    @property
    def is_running(self):
        return self.proc is not None and self.proc.poll() is None

    @property
    def queue_len(self):
        """当前执行中 + 排队中的任务数"""
        return (1 if self.is_running else 0) + len(self.pending)

    def start(self, cmd_list, desc="", on_done=None):
        """入队并启动（若当前空闲则立即执行第一个）"""
        self.pending.append((cmd_list, desc, on_done))
        if not self.is_running:
            self._launch_next()

    def _launch_next(self):
        if not self.pending:
            return
        cmd_list, desc, on_done = self.pending.pop(0)
        self.desc = desc
        self._on_done = on_done
        self.stopped_by_user = False
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.proc = subprocess.Popen(
            cmd_list, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
            env=env, cwd=APP_DIR, creationflags=creationflags)
        self.start_time = time.time()

        def reader():
            try:
                for line in self.proc.stdout:
                    self.q.put(line.rstrip("\r\n"))
            finally:
                self.q.put(None)

        threading.Thread(target=reader, daemon=True).start()
        QTimer.singleShot(100, self._poll)

    def _poll(self):
        alive = True
        while True:
            try:
                line = self.q.get_nowait()
            except queue.Empty:
                break
            if line is None:                      # 结束哨兵
                alive = False
                continue
            if "%|" in line:                      # tqdm 进度条只保留末帧
                continue
            self.on_line(line)
        if alive and self.is_running:
            QTimer.singleShot(100, self._poll)
        elif not alive:
            # stdout 关闭 ≠ 进程退出（CUDA 清理等可能延后），
            # 必须真正 wait() 拿准确退出码，否则会误报 -1 失败
            proc, self.proc = self.proc, None
            if proc is not None:
                try:
                    code = proc.wait(timeout=10)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    code = -1
            else:
                code = -1
            self.last_elapsed = time.time() - self.start_time
            self.on_exit(code if code is not None else -1)
            # 队列续跑（用户主动停止则清空不续）
            if not self.stopped_by_user and self.pending:
                self._launch_next()

    def stop(self):
        """终止当前任务并清空队列（多模型排队时一键全停）"""
        if not self.proc:
            self.pending.clear()
            return
        self.stopped_by_user = True
        self.pending.clear()

        def killer():
            pid = self.proc.pid
            try:
                self.proc.terminate()
            except Exception:
                pass
            try:
                self.proc.wait(3)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            # DataLoader 子进程在 Windows 上会残留，连进程树一起收掉
            if os.name == "nt":
                try:
                    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                                   capture_output=True, timeout=10)
                except Exception:
                    pass

        threading.Thread(target=killer, daemon=True).start()


# ================================================================ #
# 小部件工厂
# ================================================================ #

def make_btn(parent, text, kind="secondary", on_click=None):
    b = QPushButton(text, parent)
    b.setProperty("kind", kind)
    if on_click:
        b.clicked.connect(on_click)
    return b


def mk_label(parent, text, kind=None, word_wrap=False):
    lb = QLabel(text, parent)
    if kind:
        lb.setProperty("kind", kind)
    lb.setWordWrap(word_wrap)
    return lb


def msg_error(parent, title, text):
    QMessageBox.critical(parent, title, text)


def msg_info(parent, title, text):
    QMessageBox.information(parent, title, text)


def msg_yesno(parent, title, text):
    r = QMessageBox.question(parent, title, text,
                             QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
    return r == QMessageBox.Yes


def msg_okcancel(parent, title, text):
    r = QMessageBox.question(parent, title, text,
                             QMessageBox.Ok | QMessageBox.Cancel,
                             QMessageBox.Cancel)
    return r == QMessageBox.Ok


# ================================================================ #
# 分段选择器式页签条（Segmented Control）
# ================================================================ #

class QaButton(QPushButton):
    """快捷操作按钮：发出悬停进/出信号（弹性展开用）。"""
    entered = Signal()
    left = Signal()

    def enterEvent(self, event):
        super().enterEvent(event)
        self.entered.emit()

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.left.emit()


class SegmentedBar(QFrame):
    """圆角胶囊容器 + 当前项亮色胶囊，点击任意分段直接切换。"""

    def __init__(self, items, on_select=None, parent=None):
        super().__init__(parent)
        self._items = list(items)
        self._on_select = on_select
        self._sel = 0
        self._pal = None
        self._tier = "m"
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self._buttons = []
        for i, text in enumerate(self._items):
            b = QPushButton(text, self)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _c=False, idx=i: self._click(idx))
            lay.addWidget(b, 1)   # 等分通栏宽度，选中项整块方块高亮
            self._buttons.append(b)

    def _click(self, idx):
        self.set_selected(idx)
        if self._on_select:
            self._on_select(idx)

    def set_selected(self, idx):
        if 0 <= idx < len(self._items) and idx != self._sel:
            self._sel = idx
            self._restyle()
        elif self._pal is not None:
            self._restyle()

    def apply_palette(self, pal, tier="m"):
        self._pal = pal
        self._tier = tier
        self._restyle()

    def _restyle(self):
        pal = self._pal or qt_theme.get_palette()
        self.setStyleSheet(
            f"QFrame {{ background: {pal['tab_bg']}; border-radius: 2px; }}")
        for i, b in enumerate(self._buttons):
            b.setStyleSheet(qt_theme.seg_style(pal, self._tier, i == self._sel))


# ================================================================ #
# GUI 主应用
# ================================================================ #

class App(QMainWindow):
    def __init__(self):
        super().__init__()
        self._ui_queue = queue.Queue()
        self.setWindowTitle(APP_TITLE)
        self.resize(1040, 800)
        self.setMinimumSize(720, 520)

        self.cfg = Config()
        self.runner = JobRunner(on_line=self._on_job_line,
                                on_exit=self._on_job_exit)
        self.start_buttons = []          # 所有需要互斥禁用的按钮
        self.stop_buttons = {}           # name -> button
        self.train_tabs_meta = {}        # tab4/tab7 -> yaml kind
        self._train_vars = {}            # tab4/tab7 -> 控件集合
        self._annotation_vars = {}       # tab3/tab6 -> 外部标注路径
        self._last_save_dir = ""
        self._on_done_hook = None
        self._train_batch = None         # 多模型对比: [{model, save_dir, elapsed}]
        self._batch_running = False
        self._last_label_stats = None    # 步骤⑤ 质量报告缓存
        self._log_entries = []           # (msg, error) 供主题切换时重绘颜色
        self._step_widgets = []
        self._step_done = [False] * 7
        self._compare_win = None
        self._py_checked = None
        self._py_ok = False
        self._light_busy = False
        self._editor_proc = None
        self._conversion_dialog = None

        self.theme_mode = qt_theme.normalize_mode(
            self.get_ui_cfg().get("theme", "dark"))
        self.pal = qt_theme.get_palette(self.theme_mode)
        self._tier = qt_theme.tier_for(self.width())

        self._build_ui()
        self.setStyleSheet(qt_theme.build_qss(self.pal, self._tier))
        self._load_config_to_widgets()
        self.refresh_yaml_labels()

        QTimer.singleShot(80, self._drain_ui)
        self.log("欢迎使用 YOLO 数据集工具箱。请先在顶部选择项目根目录。")
        self.log("流程建议按页签顺序: 抽帧→抽取20%→标注→训练→预测→微调划分→二次训练")
        self._report_env()
        qt_theme.try_dark_titlebar(self, qt_theme.is_dark_palette(self.theme_mode))
        self.refresh_workflow_steps()

        # 窗口尺寸换档去抖
        self._resize_timer = QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.setInterval(250)
        self._resize_timer.timeout.connect(self._apply_win_scale)

    # ---------------- 主题 ---------------- #

    def get_ui_cfg(self):
        ui = self.cfg.setdefault("ui", {"theme": "dark"})
        if not isinstance(ui, dict):
            ui = {"theme": "dark"}
            self.cfg["ui"] = ui
        return ui

    def apply_theme(self, mode=None):
        mode = qt_theme.normalize_mode(mode or self.theme_mode)
        self.theme_mode = mode
        self.pal = qt_theme.get_palette(mode)
        self.get_ui_cfg()["theme"] = mode
        self.cfg.save()
        self.setStyleSheet(qt_theme.build_qss(self.pal, self._tier))
        if getattr(self, "cb_theme", None):
            self.cb_theme.blockSignals(True)
            self.cb_theme.setCurrentText(
                f"{self.pal.get('label', self.theme_mode)} ({self.theme_mode})")
            self.cb_theme.blockSignals(False)
        if getattr(self, "logbox", None):
            self._rebuild_log()
        if getattr(self, "_qa_buttons", None):
            self._update_qa_icons()
        if getattr(self, "_last_label_stats", None):
            self._fill_metric_cards(self._last_label_stats)
        qt_theme.try_dark_titlebar(self, qt_theme.is_dark_palette(self.theme_mode))
        self.refresh_workflow_steps()
        self.log(f"已切换到{self.pal['label']}主题")

    def on_theme_combo(self, text):
        mode = qt_theme.label_to_mode(text)
        if mode != self.theme_mode:
            self.apply_theme(mode)

    # ---------------- 窗口自适应缩放 ---------------- #

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if getattr(self, "_resize_timer", None):
            self._resize_timer.start()

    def _apply_win_scale(self):
        """窗口宽度换档时联动字号/圆角（小/中/大三档）"""
        tier = qt_theme.tier_for(self.width())
        if tier == self._tier:
            return
        self._tier = tier
        self.setStyleSheet(qt_theme.build_qss(self.pal, tier))
        self.refresh_workflow_steps()

    # ---------------- 快捷操作列（Quick Actions，方案06） ---------------- #

    def _build_quick_actions(self):
        """内容区左侧圆形图标按钮列：常用动作一键直达。

        悬停弹性展开（方案02 Expanding Tab）：默认只留图标，
        悬停时按钮展开显示文字，整列宽度弹性过渡。
        """
        rail = QFrame()
        self.qa_rail = rail
        rail.setFixedWidth(56)
        lay = QVBoxLayout(rail)
        lay.setContentsMargins(6, 8, 6, 8)
        lay.setSpacing(10)
        self._qa_buttons = {}
        self._qa_labels = {}
        self.qa_stop_btn = None
        spec = [
            # (id, 展开文字, 悬停提示, 图标, 样式, 槽)
            ("open_result", "结果文件夹", "打开结果文件夹（result/）", "folder",
             "primary", self.open_result_dir),
            ("open_final", "最终数据集", "打开最终数据集（final_dataset/）", "box",
             "secondary", self.open_final_dir),
            ("open_predict", "预测输出", "打开预测输出（predict_out/predict1/）",
             "chart", "secondary", self.open_predict_dir),
            ("refresh", "刷新状态", "刷新步骤状态", "refresh", "secondary",
             self._qa_refresh),
            ("stop", "停止任务", "停止当前任务（连进程树一起终止）", "stop",
             "secondary", self._qa_stop),
        ]
        for id_, label, tip, icon, kind, slot in spec:
            b = QaButton(rail)
            b.setObjectName("qa")
            b.setProperty("kind", kind)
            b.setFixedHeight(42)
            b.setMinimumWidth(42)
            b.setToolTip(tip)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(slot)
            b.entered.connect(lambda idx=id_: self._qa_enter(idx))
            b.left.connect(self._qa_leave)
            lay.addWidget(b, 0, Qt.AlignHCenter)
            self._qa_buttons[id_] = (b, icon)
            self._qa_labels[id_] = label
            if id_ == "stop":
                self.qa_stop_btn = b
                b.setEnabled(False)   # 空闲时与其它停止按钮一致置灰
        lay.addStretch(1)
        self._qa_collapse_timer = QTimer(self)
        self._qa_collapse_timer.setSingleShot(True)
        self._qa_collapse_timer.setInterval(60)
        self._qa_collapse_timer.timeout.connect(self._qa_collapse)
        self._qa_anim = None
        self._update_qa_icons()
        return rail

    def _qa_enter(self, id_):
        """悬停进入：该按钮展开显示文字，整列弹性变宽（方案02）"""
        self._qa_collapse_timer.stop()
        b, _icon = self._qa_buttons[id_]
        if not b.text():
            b.setText(self._qa_labels[id_])
        wide = max(120, b.sizeHint().width() + 12)
        self._animate_rail(wide, out=True)

    def _qa_leave(self):
        """悬停离开：短暂延迟后收起（防止按钮间移动闪缩）"""
        self._qa_collapse_timer.start()

    def _qa_collapse(self):
        for b, _icon in self._qa_buttons.values():
            b.setText("")
        self._animate_rail(56, out=False)

    def _animate_rail(self, width, out=True):
        if self._qa_anim is not None:
            self._qa_anim.stop()
        start = self.qa_rail.width()
        self._qa_anim = QVariantAnimation(self)
        self._qa_anim.setStartValue(start)
        self._qa_anim.setEndValue(width)
        self._qa_anim.setDuration(300)
        # 展开用 OutBack（过冲回弹 = 弹性），收起用 InBack
        self._qa_anim.setEasingCurve(
            QEasingCurve.OutBack if out else QEasingCurve.InBack)
        self._qa_anim.valueChanged.connect(
            lambda v: self.qa_rail.setFixedWidth(int(v)))
        self._qa_anim.start()

    def _update_qa_icons(self):
        """按当前主题色重绘图标（主色按钮用反色，停止用危险色）。"""
        for id_, (b, icon) in self._qa_buttons.items():
            if b.property("kind") == "primary":
                color = self.pal.get("btn_primary_fg",
                                     self.pal.get("accent_on",
                                                  self.pal["foreground"]))
            elif id_ == "stop":
                color = self.pal.get("danger", self.pal["foreground"])
            else:
                color = self.pal["foreground"]
            b.setIcon(qt_theme.make_icon(icon, color, 22))
            b.setIconSize(QSize(22, 22))

    def _qa_refresh(self):
        self.refresh_workflow_steps()

    def _qa_stop(self):
        self.log("■ 已请求停止当前任务")
        self.runner.stop()

    # ---------------- 工作流步骤指示 ---------------- #

    def _goto_tab(self, index):
        if 0 <= index < self.nb.count():
            self.nb.setCurrentIndex(index)

    def _build_step_indicator(self, parent):
        row = QHBoxLayout()
        row.setSpacing(2)
        self._step_widgets = []
        for i, short in enumerate(STEP_SHORT):
            chip = QPushButton(short, parent)
            chip.setCursor(Qt.PointingHandCursor)
            chip.clicked.connect(lambda _c=False, idx=i: self._goto_tab(idx))
            row.addWidget(chip)
            self._step_widgets.append(chip)
        row.addStretch(1)
        btn = make_btn(parent, "刷新状态", on_click=self.refresh_workflow_steps)
        row.addWidget(btn)
        return row

    def refresh_workflow_steps(self):
        if not self._step_widgets:
            return
        root = self.p_root()
        try:
            self._step_done = infer_workflow_steps(root)
        except Exception:
            self._step_done = [False] * 7
        pal = self.pal or qt_theme.get_palette(self.theme_mode)
        if getattr(self, "workspace_bar", None):
            self.workspace_bar.apply_palette(pal, self._tier)
            self.workspace_bar.set_selected(self.workspace_stack.currentIndex())
        next_idx = next((i for i, d in enumerate(self._step_done) if not d), None)
        sel_idx = self.nb.currentIndex()
        self.seg_bar.apply_palette(pal, self._tier)
        self.seg_bar.set_selected(sel_idx)
        for i, chip in enumerate(self._step_widgets):
            done = self._step_done[i]
            is_next = (i == next_idx)
            is_sel = (i == sel_idx)
            text = f"✓ {STEP_SHORT[i]}" if done else STEP_SHORT[i]
            if is_sel:
                fg = pal.get("step_pill_fg", pal.get("foreground"))
            elif done:
                fg = pal.get("step_done_fg", pal.get("accent"))
            elif is_next:
                fg = pal.get("step_next_fg", pal.get("foreground"))
            else:
                fg = pal.get("step_idle_fg", pal.get("muted"))
            chip.setText(text)
            chip.setStyleSheet(qt_theme.chip_style(pal, self._tier, is_sel, fg))
            base = STEP_TITLES[i]
            self.nb.setTabText(i, f"✓ {base}" if done else base)
        self._update_page_title(sel_idx, next_idx)

    def _update_page_title(self, sel_idx, next_idx):
        """页面大标题 + 状态徽标 + 步计数，随页签/步骤状态同步"""
        if not getattr(self, "page_title", None):
            return
        i = sel_idx if sel_idx is not None and 0 <= sel_idx < 7 else 0
        self.page_title.setText(STEP_TITLES[i])
        pal = self.pal
        if self._step_done[i]:
            text = "✓ 已完成"
            bg, fg = pal.get("accent"), pal.get("accent_on")
        elif i == next_idx:
            text = "下一步"
            bg, fg = pal.get("elevated"), pal.get("foreground")
        else:
            text = "未开始"
            bg, fg = "transparent", pal.get("muted")
        self.page_badge.setText(text)
        self.page_badge.setStyleSheet(
            f"background: {bg}; color: {fg};"
            f" border: 1px solid {pal.get('border')};"
            f" border-radius: 8px; padding: 2px 10px; font-size: 9pt;")
        self.page_counter.setText(f"第 {i + 1} 步 / 共 7 步")

    def _on_tab_changed(self, _idx):
        self.refresh_workflow_steps()

    def _report_env(self):
        """启动时展示环境探测结果，缺失时给出明确指引"""
        py = self.cfg["python_exe"]
        li = self.cfg["labelimg_exe"]
        if py and os.path.isfile(py):
            self.log(f"Python 解释器: {py}")
        else:
            self.log("[警告] 未找到可用的 Python 解释器，训练/预测将不可用。\n"
                     "       请修改 config.json 的 python_exe，"
                     "指向装有 ultralytics 的 python.exe", error=True)
        if li and os.path.isfile(li):
            self.log(f"labelImg: {li}")
        else:
            self.log("[警告] 未找到 labelImg，标注功能不可用。\n"
                     "       可在页签③点『自动检测路径』或手动浏览选择", error=True)

    # ---------------- 基础设施 ---------------- #

    def log(self, msg, error=False):
        self._log_entries.append((str(msg), bool(error)))
        if len(self._log_entries) > 5000:
            del self._log_entries[:1000]
        self._append_log_html(str(msg), error)

    def _append_log_html(self, msg, error):
        text = html.escape(msg).replace("\n", "<br>")
        color = self.pal.get("log_err", "#c0392b") if error else \
            self.pal.get("log_fg", "#000000")
        self.logbox.append(f'<span style="color:{color}">{text}</span>')
        sb = self.logbox.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _rebuild_log(self):
        """主题切换后按当前配色重绘全部日志（HTML 颜色是写死的，需重写）"""
        self.logbox.clear()
        for msg, err in self._log_entries[-2000:]:
            self._append_log_html(msg, err)

    def _call_ui(self, fn, *args, **kwargs):
        """工作线程到主线程的唯一通道：入队即可，绝不直接碰 Qt 控件"""
        self._ui_queue.put((fn, args, kwargs))

    def _drain_ui(self):
        while True:
            try:
                fn, args, kwargs = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            try:
                fn(*args, **kwargs)
            except Exception:
                pass
        QTimer.singleShot(80, self._drain_ui)

    def set_busy(self, busy, stop_name=None):
        for b in self.start_buttons:
            b.setEnabled(not busy)
        for name, b in self.stop_buttons.items():
            b.setEnabled(bool(busy) and name == stop_name)
        if getattr(self, "qa_stop_btn", None):
            self.qa_stop_btn.setEnabled(bool(busy) and stop_name is not None)
        self._annotation_busy = bool(busy)
        self._refresh_external_split_guard()
        if getattr(self, "classic_page", None):
            self.classic_page.set_external_busy(busy)

    def save_config_from_widgets(self):
        c = self.cfg
        if getattr(self, "live_page", None):
            c["live"] = self.live_page.get_config()
        if getattr(self, "classic_page", None):
            c["classic_ml"] = self.classic_page.get_config()
        c["project_root"] = self.cb_root.currentText().strip()
        c["classes_text"] = self.txt_classes.toPlainText().strip()
        c["labelimg_exe"] = self.ed_labelimg.text().strip()
        c["labelme_exe"] = self.ed_labelme.text().strip()
        c["annotation_editor"] = self.cb_editor.currentData()
        c["python_exe"] = self.ed_python.text().strip()
        # GUI 与训练可使用不同环境，启动器不要误用缺少 Qt 的训练环境。
        gui_py = sys.executable
        if gui_py.lower().endswith("pythonw.exe"):
            gui_py = os.path.join(os.path.dirname(gui_py), "python.exe")
        c["gui_python_exe"] = gui_py
        c["tab1"].update({"video_dir": self.ed_video_dir.text().strip(),
                          "fps": float(self.sp_fps.value()),
                          "dedup_on": bool(self.ck_dedup.isChecked()),
                          "dedup_threshold": float(self.sp_dedup_th.value())})
        c["tab2"].update({"sample_ratio": float(self.sp_sample.value()),
                          "inner_train_ratio": float(self.sp_inner.value())})
        for key, v in self._annotation_vars.items():
            c[key].update({"annotation_source": v["mode"].currentData(),
                "external_annotation": dict({k: ed.text().strip() for k, ed in v["paths"].items()},
                                            split=v["split"].currentData())})
        for key in ("tab4", "tab7"):
            v = self._train_vars.get(key)
            if v is None:
                continue
            adv, _ = self._collect_adv(v)
            task = v["task"].currentData()
            v["task_models"][task] = self._collect_models(v)
            c[key].update({
                "data_source": v["data_source"].currentData(),
                "external_dataset": {k: ed.text().strip() for k, ed in v["source_paths"].items()},
                "task": task,
                "models_by_task": v["task_models"],
                "models": self._collect_models(v),
                "epochs": int(v["epochs"].value()),
                "imgsz": int(v["imgsz"].value()),
                "batch": int(v["batch"].value()),
                "patience": int(v["patience"].value()),
                "copy_paste": float(v["copy_paste"].value()),
                "workers": int(v["workers"].value()),
                "cache_ram": bool(v["cache"].isChecked()),
                "adv_show": bool(v["adv_show"].isChecked()),
                "adv": adv})
        c["tab5"].update({"conf": float(self.sp_conf.value()),
                          "weight_path": self.cb_weights.currentText().strip()})
        ewr = min(0.95, max(0.05, float(self.sp_empty_warn.value())))
        c["tab6"].update({"r_train": float(self.sp_rtrain.value()),
                          "r_val": float(self.sp_rval.value()),
                          "empty_bg": bool(self.ck_empty_bg.isChecked()),
                          "empty_warn_ratio": ewr})
        # 最近项目历史（去重置顶，最多5个）
        root = c["project_root"]
        recents = c.setdefault("recent_projects", [])
        if root and root in recents:
            recents.remove(root)
        if root:
            recents.insert(0, root)
        c["recent_projects"] = recents[:5]
        self.cb_root.blockSignals(True)
        self.cb_root.clear()
        self.cb_root.addItems(c["recent_projects"])
        self.cb_root.setCurrentText(root)
        self.cb_root.blockSignals(False)
        self.cfg.save()

    def _load_config_to_widgets(self):
        c = self.cfg
        self.cb_root.setCurrentText(c["project_root"])
        self.txt_classes.setPlainText(c["classes_text"])
        self.ed_labelimg.setText(c["labelimg_exe"])
        self.ed_labelme.setText(c.get("labelme_exe", ""))
        self.ed_python.setText(c["python_exe"])
        index = self.cb_editor.findData(c.get("annotation_editor", "labelimg"))
        self.cb_editor.setCurrentIndex(max(0, index))
        t1, t2 = c["tab1"], c["tab2"]
        self.ed_video_dir.setText(t1["video_dir"])
        self.sp_fps.setValue(float(t1["fps"]))
        self.ck_dedup.setChecked(bool(t1.get("dedup_on", False)))
        self.sp_dedup_th.setValue(float(t1.get("dedup_threshold", 90)))
        self.sp_sample.setValue(float(t2["sample_ratio"]))
        self.sp_inner.setValue(float(t2["inner_train_ratio"]))
        for key in ("tab4", "tab7"):
            t = c.get(key, {})
            v = self._train_vars[key]
            source_cfg = t.get("external_dataset", {}) or {}
            for k, ed in v["source_paths"].items():
                ed.setText(str(source_cfg.get(k, "")))
            v["data_source"].setCurrentIndex(max(0, v["data_source"].findData(t.get("data_source", "project"))))
            self._on_training_source_changed(key)
            saved = t.get("models", []) or []
            task = t.get("task", "detect")
            if task not in ("detect", "segment"):
                task = "detect"
            v["task_models"] = dict(t.get("models_by_task", {}) or {})
            v["task_models"][task] = saved
            v["task"].blockSignals(True)
            v["task"].setCurrentIndex(v["task"].findData(task))
            v["task"].blockSignals(False)
            self._on_training_task_changed(key)
            for k in ("epochs", "imgsz", "batch", "patience",
                      "copy_paste", "workers"):
                v[k].setValue(DEFAULT_CONFIG[key][k])
            for k in ("epochs", "imgsz", "batch", "patience", "workers"):
                v[k].setValue(int(t.get(k, DEFAULT_CONFIG[key][k])))
            v["copy_paste"].setValue(float(t.get("copy_paste",
                                                 DEFAULT_CONFIG[key]["copy_paste"])))
            v["cache"].setChecked(bool(t.get("cache_ram", False)))
            adv_cfg = t.get("adv", {}) or {}
            for k, ed in v["adv"].items():
                ed.setText(str(adv_cfg.get(k, "")))
            v["adv_cos"].setChecked(bool(adv_cfg.get("cos_lr", True)))
            v["adv_show"].setChecked(bool(t.get("adv_show", False)))
            self._toggle_adv(key, v["adv_show"].isChecked())
        self.sp_conf.setValue(float(c["tab5"]["conf"]))
        self.cb_weights.setEditText(str(c["tab5"].get("weight_path") or ""))
        t6 = c["tab6"]
        self.sp_rtrain.setValue(float(t6["r_train"]))
        self.sp_rval.setValue(float(t6["r_val"]))
        self.ck_empty_bg.setChecked(bool(t6.get("empty_bg", False)))
        try:
            ewr = float(t6.get("empty_warn_ratio", 0.3))
        except (TypeError, ValueError):
            ewr = 0.3
        if not (0.05 <= ewr <= 0.95):
            ewr = 0.3
        self.sp_empty_warn.setValue(ewr)
        for key, v in self._annotation_vars.items():
            saved = c.get(key, {})
            paths = saved.get("external_annotation", {}) or {}
            for field, edit in v["paths"].items():
                edit.setText(str(paths.get(field, "")))
            v["split"].setCurrentIndex(max(0, v["split"].findData(paths.get("split", "train"))))
            v["mode"].setCurrentIndex(max(0, v["mode"].findData(saved.get("annotation_source", "project"))))
            self._on_annotation_source_changed(key)
        self._update_preview2()
        self._update_preview6()
        self.live_page.load_config(c.get("live", {}) or {})
        self.classic_page.load_config(c.get("classic_ml", {}) or {})

    # 路径派生辅助
    def p_root(self):
        return self.cb_root.currentText().strip()

    def require_root(self):
        root = self.p_root()
        if not root:
            msg_error(self, "提示", "请先在顶部填写项目根目录")
            return None
        if not os.path.isdir(root):
            msg_error(self, "错误", f"项目根目录不存在:\n{root}")
            return None
        return root

    def derived(self, *parts):
        root = self.require_root()
        if root is None:
            return None
        return os.path.join(root, *parts)

    def validate_python_exe(self):
        """验证 python_exe 存在且确实装有 ultralytics（结果缓存，避免反复启动子进程）"""
        py = self.ed_python.text().strip()
        if py.lower().endswith("pythonw.exe"):
            py = os.path.join(os.path.dirname(py), "python.exe")
            self.ed_python.setText(py)
        self.cfg["python_exe"] = py
        if not py or not os.path.isfile(py):
            annotation_dialogs.show_environment_help(
                self, "training", f"训练 Python 不存在: {py}\n请在③标注与环境设置中选择解释器。", py)
            return False
        if self._py_checked == py:
            return self._py_ok
        try:
            r = subprocess.run(
                [py, "-c", "import ultralytics; from PIL import Image"],
                capture_output=True, timeout=20,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self._py_ok = (r.returncode == 0)
        except Exception:
            self._py_ok = False
        self._py_checked = py
        if not self._py_ok:
            self._py_checked = None  # 安装后下次点击即可重试，不缓存缺依赖状态。
            annotation_dialogs.show_environment_help(
                self, "training", f"所选环境缺少 ultralytics / Pillow，或依赖无法加载:\n{py}", py)
        return self._py_ok

    # ---------------- UI 构建 ---------------- #

    def _build_ui(self):
        central = QWidget(self)
        self.setCentralWidget(central)
        root_lay = QVBoxLayout(central)
        root_lay.setContentsMargins(0, 0, 0, 0)
        root_lay.setSpacing(4)

        # —— 顶栏（Transparent Nav 风格）——
        header = QFrame()
        header.setObjectName("header")
        hlay = QVBoxLayout(header)
        hlay.setContentsMargins(10, 8, 10, 6)
        hlay.setSpacing(6)

        title_row = QHBoxLayout()
        self.title_label = mk_label(header, APP_TITLE, "title")
        title_row.addWidget(self.title_label)
        self.badge_label = mk_label(header, APP_VERSION, "badge")
        title_row.addWidget(self.badge_label)
        title_row.addStretch(1)
        title_row.addWidget(mk_label(header, "主题", "muted"))
        self.cb_theme = QComboBox(header)
        self.cb_theme.addItems(qt_theme.theme_display_names())
        self.cb_theme.setCurrentText(
            f"{self.pal.get('label', self.theme_mode)} ({self.theme_mode})")
        self.cb_theme.currentTextChanged.connect(self.on_theme_combo)
        title_row.addWidget(self.cb_theme)
        hlay.addLayout(title_row)

        self.workspace_bar = SegmentedBar(
            ["训练工作流", "模型应用", "传统机器学习"], on_select=self._switch_workspace)
        hlay.addWidget(self.workspace_bar)

        self.training_context = QWidget()
        context_layout = QVBoxLayout(self.training_context)
        context_layout.setContentsMargins(0, 0, 0, 0)
        context_layout.setSpacing(6)

        root_row = QHBoxLayout()
        root_row.addWidget(mk_label(header, "项目根目录", "muted"))
        self.cb_root = QComboBox(header)
        self.cb_root.setEditable(True)
        self.cb_root.setInsertPolicy(QComboBox.NoInsert)
        self.cb_root.setMinimumWidth(300)
        root_row.addWidget(self.cb_root, 1)
        btn_browse = make_btn(header, "浏览…", on_click=self.browse_root)
        root_row.addWidget(btn_browse)
        context_layout.addLayout(root_row)
        self.cb_root.lineEdit().textChanged.connect(
            lambda *_a: self._on_root_changed())

        context_layout.addLayout(self._build_step_indicator(self.training_context))
        hlay.addWidget(self.training_context)
        root_lay.addWidget(header)

        self.workspace_stack = QStackedWidget()
        root_lay.addWidget(self.workspace_stack, 1)
        training_page = QWidget()
        self.workspace_stack.addWidget(training_page)
        root_lay = QVBoxLayout(training_page)
        root_lay.setContentsMargins(0, 0, 0, 0)
        root_lay.setSpacing(4)

        # —— 分段选择器式页签条（通栏色块，选中项方块）——
        seg_wrap = QHBoxLayout()
        seg_wrap.setContentsMargins(10, 2, 10, 2)
        self.seg_bar = SegmentedBar(STEP_TITLES,
                                    on_select=lambda i: self._goto_tab(i))
        seg_wrap.addWidget(self.seg_bar, 1)
        root_lay.addLayout(seg_wrap)

        # —— 页面大标题（方案04 Page Title：当前页签名放大落内容区顶部）——
        title_row = QHBoxLayout()
        title_row.setContentsMargins(14, 0, 14, 0)
        self.page_title = QLabel(STEP_TITLES[0])
        self.page_title.setProperty("kind", "pagetitle")
        title_row.addWidget(self.page_title)
        self.page_badge = QLabel("")
        title_row.addWidget(self.page_badge)
        title_row.addStretch(1)
        self.page_counter = QLabel("第 1 步 / 共 7 步")
        self.page_counter.setProperty("kind", "muted")
        title_row.addWidget(self.page_counter)
        root_lay.addLayout(title_row)

        # —— 快捷操作列 + 页签 ——
        body = QHBoxLayout()
        body.setContentsMargins(8, 0, 8, 0)
        body.setSpacing(6)
        body.addWidget(self._build_quick_actions())
        self.nb = QTabWidget()
        self.nb.tabBar().hide()
        self.nb.currentChanged.connect(self._on_tab_changed)
        body.addWidget(self.nb, 1)
        root_lay.addLayout(body, 1)
        self._build_tab1()
        self._build_tab2()
        self._build_tab3()
        self._make_train_tab(key="tab4", title="④ 第一次训练",
                             yaml_kind="dataset")
        self._build_tab5()
        self._build_tab6()
        self._make_train_tab(key="tab7", title="⑦ 第二次训练",
                             yaml_kind="final_dataset")

        # —— 日志 ——
        logf = QGroupBox("日志")
        log_lay = QVBoxLayout(logf)
        self.logbox = QTextEdit()
        self.logbox.setObjectName("logbox")
        self.logbox.setReadOnly(True)
        self.logbox.setMinimumHeight(140)
        log_lay.addWidget(self.logbox)
        root_lay.addWidget(logf)

        # —— 进度条 + 状态栏 ——
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFixedHeight(12)
        root_lay.addWidget(self.progress)
        self.status_label = mk_label(central, "空闲", "status")
        root_lay.addWidget(self.status_label)
        self._progress_mode = None  # ("epoch", cur, total) | ("raw", cur, total) | None
        self.live_page = live_page.LivePage(self)
        self.workspace_stack.addWidget(self.live_page)
        self.classic_page = classic_page.ClassicPage(self)
        self.workspace_stack.addWidget(self.classic_page)

    def _switch_workspace(self, index):
        self.workspace_stack.setCurrentIndex(index)
        self.training_context.setVisible(index == 0)
        self.workspace_bar.set_selected(index)

    def show_live_detection(self, model=""):
        self._switch_workspace(1)
        if model and not self.live_page.is_running:
            self.live_page.ed_model.setText(model)

    def review_image_annotations(self, session_dir, key):
        """只填写微调来源；不自动启动编辑器，仍走确认与原标签快照。"""
        if self.runner.is_running or self._light_busy:
            raise ValueError("任务仍在运行，请停止或等待完成后再微调")
        if key not in ("tab3", "tab6"):
            raise ValueError("请选择③或⑥微调")
        session = Path(session_dir).resolve()
        source = editor_sources.resolve(str(session / "images"), str(session / "labels"), str(session / "classes.txt"))
        report = editor_sources.inspect(source)
        if not report["images"]:
            raise ValueError("没有已完成的图片标注可供微调")
        v = self._annotation_vars[key]
        v["paths"]["dataset_root"].clear()
        for field in ("images_dir", "labels_dir", "classes_file"):
            v["paths"][field].setText(str(source[field]))
        v["mode"].setCurrentIndex(v["mode"].findData("external"))
        if report["polygons"]:
            self.cb_editor.setCurrentIndex(self.cb_editor.findData("labelme"))
        self._switch_workspace(0)
        self._goto_tab(2 if key == "tab3" else 5)
        self.save_config_from_widgets()
        editor_hint = "已选择 Labelme 保留真实轮廓。" if report["polygons"] else ""
        v["status"].setText(f"已接入图片自动标注结果（{report['images']} 张）。{editor_hint}请检查后打开编辑器复核；修改前仍会备份标签。")

    def _wrap_scroll(self, content):
        """页签内容包一层滚动区：窗口不够高时滚动而不是压扁控件"""
        if content.layout() is not None:
            content.layout().setSizeConstraint(QLayout.SetMinimumSize)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(content)
        return scroll

    def _path_row(self, parent, label, var_widget, on_browse=None):
        row = QHBoxLayout()
        lb = QLabel(label)
        lb.setFixedWidth(110)
        row.addWidget(lb)
        row.addWidget(var_widget, 1)
        btn = make_btn(parent, "浏览…",
                       on_click=on_browse or (lambda: self._browse_dir(var_widget)))
        row.addWidget(btn)
        return row

    def _browse_dir(self, ed):
        d = QFileDialog.getExistingDirectory(self, "选择文件夹", ed.text())
        if d:
            ed.setText(os.path.normpath(d))

    def browse_root(self):
        d = QFileDialog.getExistingDirectory(self, "选择项目根目录",
                                             self.cb_root.currentText())
        if d:
            self.cb_root.setCurrentText(os.path.normpath(d))

    # ---------- 页签① 视频抽帧 ---------- #

    def _build_tab1(self):
        f = QWidget()
        lay = QVBoxLayout(f)
        lay.setContentsMargins(10, 10, 10, 10)
        lf = QGroupBox("输入")
        gl = QVBoxLayout(lf)
        self.ed_video_dir = QLineEdit()
        gl.addLayout(self._path_row(lf, "视频文件夹:", self.ed_video_dir))

        row = QHBoxLayout()
        lb = QLabel("每秒抽帧数:")
        lb.setFixedWidth(110)
        row.addWidget(lb)
        self.sp_fps = QDoubleSpinBox()
        self.sp_fps.setRange(0.5, 30.0)
        self.sp_fps.setSingleStep(0.5)
        self.sp_fps.setDecimals(1)
        self.sp_fps.setValue(5.0)
        row.addWidget(self.sp_fps)
        row.addStretch(1)
        gl.addLayout(row)

        dedup_row = QHBoxLayout()
        self.ck_dedup = QCheckBox("相似帧去重（相邻几乎相同的帧自动跳过）")
        dedup_row.addWidget(self.ck_dedup)
        dedup_row.addWidget(QLabel("阈值:"))
        self.sp_dedup_th = QDoubleSpinBox()
        self.sp_dedup_th.setRange(50, 100)
        self.sp_dedup_th.setSingleStep(5)
        self.sp_dedup_th.setDecimals(0)
        self.sp_dedup_th.setValue(90)
        dedup_row.addWidget(self.sp_dedup_th)
        dedup_row.addWidget(QLabel("% (越大越严格，100=仅跳过完全相同)"))
        dedup_row.addStretch(1)
        gl.addLayout(dedup_row)
        lay.addWidget(lf)

        bf = QHBoxLayout()
        self.btn_extract = make_btn(f, "开始抽帧 ▶", "primary", self.on_extract)
        bf.addWidget(self.btn_extract)
        self.start_buttons.append(self.btn_extract)
        self.btn_stop_extract = make_btn(f, "■ 停止", "danger", self.runner.stop)
        self.btn_stop_extract.setEnabled(False)
        bf.addWidget(self.btn_stop_extract)
        self.stop_buttons["extract"] = self.btn_stop_extract
        bf.addStretch(1)
        lay.addLayout(bf)

        tip = ("说明：支持 mp4/avi/mov/mkv/flv/wmv；输出到 <项目根>/images_all，"
               "命名 <视频名>_00001.jpg。\n剩余的图片将留在 images_all 供步骤⑤预测。")
        lay.addWidget(mk_label(f, tip, "muted", word_wrap=True))
        lay.addStretch(1)
        self.nb.addTab(self._wrap_scroll(f), STEP_TITLES[0])

    def on_extract(self):
        root = self.require_root()
        if root is None:
            return
        video_dir = self.ed_video_dir.text().strip()
        if not video_dir or not os.path.isdir(video_dir):
            msg_error(self, "错误", f"视频文件夹不存在:\n{video_dir}")
            return
        fps = float(self.sp_fps.value())
        out_dir = os.path.join(root, "images_all")
        self.save_config_from_widgets()
        self.status_label.setText("正在抽帧…")
        self.set_busy(True, "extract")
        dedup = bool(self.ck_dedup.isChecked())
        dedup_txt = f"，去重阈值{self.sp_dedup_th.value():g}%" if dedup else ""
        self.log(f"▶ 开始抽帧: {video_dir} @ {fps}帧/秒{dedup_txt} → {out_dir}")
        cmd = [self.cfg["python_exe"],
               os.path.join(APP_DIR, "tool_core.py"),
               "--job", "extract", "--video_dir", video_dir,
               "--out_dir", out_dir, "--fps", str(fps)]
        if dedup:
            cmd += ["--dedup", "1",
                    "--dedup_threshold", str(self.sp_dedup_th.value())]
        self.runner.start(cmd, desc="抽帧")

    # ---------- 页签② 抽取20% ---------- #

    def _build_tab2(self):
        f = QWidget()
        lay = QVBoxLayout(f)
        lay.setContentsMargins(10, 10, 10, 10)
        lf = QGroupBox("比例设置")
        gl = QVBoxLayout(lf)

        row1 = QHBoxLayout()
        lb = QLabel("抽取比例:")
        lb.setFixedWidth(110)
        row1.addWidget(lb)
        self.sp_sample = QDoubleSpinBox()
        self.sp_sample.setRange(0.05, 0.5)
        self.sp_sample.setSingleStep(0.05)
        self.sp_sample.setDecimals(2)
        self.sp_sample.setValue(0.2)
        row1.addWidget(self.sp_sample)
        row1.addWidget(QLabel("(从 images_all 中随机抽取并移动)"))
        row1.addStretch(1)
        gl.addLayout(row1)

        row2 = QHBoxLayout()
        lb = QLabel("内部 train 占比:")
        lb.setFixedWidth(110)
        row2.addWidget(lb)
        self.sp_inner = QDoubleSpinBox()
        self.sp_inner.setRange(0.5, 0.95)
        self.sp_inner.setSingleStep(0.05)
        self.sp_inner.setDecimals(2)
        self.sp_inner.setValue(0.7)
        row2.addWidget(self.sp_inner)
        row2.addWidget(QLabel("(其余给 val)"))
        row2.addStretch(1)
        gl.addLayout(row2)
        lay.addWidget(lf)

        cf = QGroupBox("类别名 (每行一个)")
        cl = QVBoxLayout(cf)
        self.txt_classes = QPlainTextEdit()
        self.txt_classes.setFixedHeight(90)
        cl.addWidget(self.txt_classes)
        lay.addWidget(cf)

        bf = QHBoxLayout()
        self.btn_move20 = make_btn(f, "执行抽取 ▶", "primary", self.on_move20)
        bf.addWidget(self.btn_move20)
        self.start_buttons.append(self.btn_move20)
        bf.addStretch(1)
        lay.addLayout(bf)

        self.lb_preview2 = mk_label(
            f, "（完成抽帧后自动显示预计抽取数量）", "info", word_wrap=True)
        lay.addWidget(self.lb_preview2)
        self.sp_sample.valueChanged.connect(self._update_preview2)
        self.sp_inner.valueChanged.connect(self._update_preview2)

        tip = ("说明：从 <项目根>/images_all 随机移动抽取比例的图片到 "
               "<项目根>/dataset/images/{train,val}，并创建 labels 文件夹与 classes.txt。\n"
               "重复执行会被拒绝（防止两批混合）；如需重来请先清空 dataset 文件夹。")
        lay.addWidget(mk_label(f, tip, "muted", word_wrap=True))
        lay.addStretch(1)
        self.nb.addTab(self._wrap_scroll(f), STEP_TITLES[1])

    def on_move20(self):
        if self._light_busy or self.runner.is_running:
            return
        root = self.require_root()
        if root is None:
            return
        imgs_all = os.path.join(root, "images_all")
        ds = os.path.join(root, "dataset")
        n_imgs = len(core.list_images(imgs_all)) if os.path.isdir(imgs_all) else 0
        if not n_imgs:
            msg_error(self, "错误", f"来源目录没有图片:\n{imgs_all}\n\n"
                                    "请先完成步骤①抽帧")
            return
        sample = float(self.sp_sample.value())
        inner = float(self.sp_inner.value())
        classes = [ln.strip() for ln in
                   self.txt_classes.toPlainText().splitlines() if ln.strip()]
        if not classes:
            msg_error(self, "错误", "类别名为空，至少填写一个类别")
            return
        sampled = max(1, int(n_imgs * sample))
        train_n = max(1, int(sampled * inner))
        val_n = sampled - train_n

        if not msg_yesno(
                self, "确认抽取",
                f"将随机【移动】 {sampled} 张图片 (共{n_imgs}张):\n"
                f"  → dataset/images/train : {train_n} 张\n"
                f"  → dataset/images/val   : {val_n} 张\n"
                f"  剩余 {n_imgs - sampled} 张留在 images_all\n\n确定执行？"):
            return
        self.save_config_from_widgets()
        self.status_label.setText("正在抽取…")
        self._light_busy = True
        self.set_busy(True)
        self.log(f"▶ 抽取: {imgs_all} → {ds}")

        def work():
            code = 0
            core.log_hook = lambda m: self._call_ui(self.log, m)
            try:
                core.run_move20(imgs_all, ds, sample, inner,
                                class_names=tuple(classes))
            except core.JobError as e:
                self._call_ui(self.log, f"JOB_ERROR: {e}", error=True)
                code = 2
            except Exception:
                import traceback
                self._call_ui(self.log, traceback.format_exc(), error=True)
                code = 1
            finally:
                core.log_hook = None
                self._call_ui(self._finish_light, code, "抽取")

        threading.Thread(target=work, daemon=True).start()

    def _finish_light(self, code, what):
        self._light_busy = False
        self.set_busy(False)
        self.status_label.setText("空闲")
        if code == 0:
            self.log(f"✔ {what}完成")
        else:
            self.log(f"✘ {what}失败，详见日志", error=True)
        self.refresh_workflow_steps()

    # ---------- 页签③ 启动标注 ---------- #

    def _build_tab3(self):
        f = QWidget()
        lay = QVBoxLayout(f)
        lay.setContentsMargins(10, 10, 10, 10)
        lf = QGroupBox("选择标注软件")
        gl = QVBoxLayout(lf)
        choice = QHBoxLayout()
        choice.addWidget(QLabel("使用标注软件:"))
        self.cb_editor = QComboBox()
        self.cb_editor.addItem("labelImg · 矩形框（YOLO / VOC）", "labelimg")
        self.cb_editor.addItem("Labelme · 矩形 / 多边形（JSON）", "labelme")
        choice.addWidget(self.cb_editor, 1)
        choice.addWidget(make_btn(lf, "安装指引", on_click=self.on_environment_help))
        gl.addLayout(choice)
        path_group = QGroupBox("路径与环境设置（客户自备）")
        paths = QVBoxLayout(path_group)
        self.ed_labelimg = QLineEdit()
        paths.addLayout(self._path_row(path_group, "labelImg路径:", self.ed_labelimg,
                                   lambda: self._browse_executable(self.ed_labelimg)))
        self.ed_labelme = QLineEdit()
        paths.addLayout(self._path_row(path_group, "Labelme路径:", self.ed_labelme,
                                   lambda: self._browse_executable(self.ed_labelme)))
        self.ed_python = QLineEdit()
        paths.addLayout(self._path_row(path_group, "训练Python:", self.ed_python,
                                   lambda: self._browse_executable(self.ed_python)))
        # 可执行文件选择，不能复用目录浏览按钮。
        for edit in (self.ed_labelimg, self.ed_labelme):
            edit.setPlaceholderText("选择对应环境 Scripts 下的 .exe；缺失时提供安装指引")
        buttons = QHBoxLayout()
        buttons.addWidget(make_btn(lf, "自动定位所选标注软件", on_click=self.on_detect_editor))
        self.btn_environment = make_btn(path_group, "环境自动识别与体检…", "primary", self.on_check_environment)
        buttons.addWidget(self.btn_environment)
        self.start_buttons.append(self.btn_environment)
        buttons.addStretch(1)
        paths.addLayout(buttons)
        lay.addWidget(lf)

        bf = QGroupBox("打开标注")
        bl = QHBoxLayout(bf)
        self.btn_lbl_train = make_btn(bf, "打开 train 标注 ▶", "primary",
                                      lambda: self.on_labelimg("train"))
        bl.addWidget(self.btn_lbl_train)
        self.start_buttons.append(self.btn_lbl_train)
        self.btn_lbl_val = make_btn(bf, "打开 val 标注 ▶", "primary",
                                    lambda: self.on_labelimg("val"))
        bl.addWidget(self.btn_lbl_val)
        self.start_buttons.append(self.btn_lbl_val)
        bl.addStretch(1)
        lay.addWidget(self._make_annotation_source_panel("tab3", "标注数据来源"))
        self._annotation_vars["tab3"]["project_frame"] = bf
        lay.addWidget(bf)

        conversions = QHBoxLayout()
        self.btn_convert = make_btn(f, "标注格式转换…", "primary", self.open_annotation_conversion)
        conversions.addWidget(self.btn_convert)
        self.start_buttons.append(self.btn_convert)
        self.btn_sync = make_btn(f, "读取外部标注结果", on_click=self.on_sync_annotations)
        conversions.addWidget(self.btn_sync)
        self.start_buttons.append(self.btn_sync)
        conversions.addStretch(1)
        lay.addLayout(conversions)
        lay.addWidget(path_group)
        tip = ("labelImg 可保存 YOLO 检测 TXT / VOC XML；Labelme 保存 JSON，支持真实多边形。\n"
               "外部标注保存并关闭后自动读取结果；④/⑦训练时再选择检测或 SEG，原标注保留。\n"
               "环境由客户自行安装；缺失时显示下载/安装指引，不会自动安装。")
        lay.addWidget(mk_label(f, tip, "muted", word_wrap=True))
        lay.addStretch(1)
        self.nb.addTab(self._wrap_scroll(f), STEP_TITLES[2])

    @staticmethod
    def _parse_custom_models(text):
        return [path.strip() for path in next(csv.reader([text], skipinitialspace=True))
                if path.strip()]

    @staticmethod
    def _format_custom_models(paths):
        line = io.StringIO()
        csv.writer(line).writerow(paths)
        return line.getvalue().rstrip("\r\n")

    def _browse_custom_models(self, ed):
        """保留完整绝对路径，路径中含逗号时自动加引号。"""
        paths, _ = QFileDialog.getOpenFileNames(
            self, "选择模型权重文件", "",
            "PyTorch 权重 (*.pt);;模型结构 (*.yaml);;所有文件 (*.*)")
        if not paths:
            return
        cur = self._parse_custom_models(ed.text())
        cur.extend(str(Path(p).resolve()) for p in paths)
        ed.setText(self._format_custom_models(dict.fromkeys(cur)))

    def _resolve_labelimg(self):
        return self._resolve_editor("labelimg")

    def _browse_executable(self, edit):
        path, _ = QFileDialog.getOpenFileName(self, "选择可执行文件", edit.text(),
                                             "可执行文件 (*.exe)")
        if path:
            edit.setText(os.path.normpath(path))

    def on_environment_help(self):
        annotation_dialogs.show_environment_help(
            self, self.cb_editor.currentData(), python_exe=self.ed_python.text().strip())

    def on_check_environment(self):
        if self._light_busy or self.runner.is_running:
            return
        environment_dialog.EnvironmentDialog(self).exec()

    def environment_app_dir(self):
        return APP_DIR

    def environment_model_requests(self):
        requests = []
        for key, context in (("tab4", "④"), ("tab7", "⑦")):
            v = self._train_vars[key]
            for model in self._collect_models(v):
                requests.append({"path": model, "task": v["task"].currentData(),
                                 "device": v["adv"]["device"].text().strip(), "context": context})
        return requests

    def _resolve_editor(self, editor):
        edit = self.ed_labelme if editor == "labelme" else self.ed_labelimg
        exe = edit.text().strip()
        found = annotation_tools.find_editor(editor, exe, self.ed_python.text().strip())
        if found:
            if found != exe:
                edit.setText(found)
                self.cfg[editor + "_exe"] = found
            return found
        annotation_dialogs.show_environment_help(
            self, editor, f"没有找到 {annotation_tools.EDITOR_LABELS[editor]}。\n"
            "请自行安装，随后在本页选择 .exe 或点击自动定位。", self.ed_python.text().strip())
        return None

    def on_detect_labelimg(self):
        found = self._resolve_labelimg()
        if found:
            self.cfg.save()
            self.log(f"labelImg 路径: {found}")
            msg_info(self, "成功", f"已定位 labelImg:\n{found}")

    def on_detect_editor(self):
        editor = self.cb_editor.currentData()
        found = self._resolve_editor(editor)
        if found:
            self.save_config_from_widgets()
            msg_info(self, "已定位标注软件", f"{annotation_tools.EDITOR_LABELS[editor]}:\n{found}")

    def open_annotation_conversion(self):
        if self._annotation_is_external("tab3"):
            try:
                source = self._external_annotation_source("tab3")
            except annotation_io.AnnotationError as exc:
                msg_error(self, "外部标注来源无效", str(exc))
                return
            self._conversion_dialog = annotation_dialogs.ConversionDialog(
                self, source["images_dir"], source["labels_dir"], source["names"])
            self._conversion_dialog.show()
            return
        root = self.p_root()
        names = core.read_classes(os.path.join(root, "dataset", "classes.txt"))
        if not names:
            names = self.txt_classes.toPlainText().splitlines()
        self._conversion_dialog = annotation_dialogs.ConversionDialog(
            self, os.path.join(root, "dataset", "images", "train") if root else "",
            os.path.join(root, "dataset", "labels", "train") if root else "", names)
        self._conversion_dialog.show()

    def on_sync_annotations(self):
        if self._annotation_is_external("tab3"):
            self.on_sync_external_annotations("tab3")
            return
        root = self.require_root()
        if root is None or self._light_busy or self.runner.is_running:
            return
        names = core.read_classes(os.path.join(root, "dataset", "classes.txt"))
        self._light_busy = True
        self.set_busy(True)
        self.status_label.setText("正在读取标注结果…")

        def work():
            try:
                n = 0
                for split in ("train", "val"):
                    imgs = os.path.join(root, "dataset", "images", split)
                    if os.path.isdir(imgs):
                        n += annotation_io.sync_yolo_labels(
                            imgs, os.path.join(root, "dataset", "labels", split), names)
                imgs = os.path.join(root, "images_all")
                labels = os.path.join(root, "rest_labels")
                if os.path.isdir(imgs) and os.path.isdir(labels):
                    n += annotation_io.sync_yolo_labels(imgs, labels, names)
                self._call_ui(self.log, f"✔ 已读取外部标注结果，更新 {n} 个衍生 TXT；原 JSON/XML 保留")
                self._call_ui(self._finish_light, 0, "读取标注")
            except Exception as exc:
                self._call_ui(self.log, str(exc), error=True)
                self._call_ui(self._finish_light, 2, "读取标注")

        threading.Thread(target=work, daemon=True).start()

    def _launch_labelimg(self, img_dir, lbl_dir, classes_txt, tag, *, external_source=None):
        # 保留旧方法名以兼容既有调用，实际按界面选择启动外部工具。
        if self._light_busy or self.runner.is_running:
            return
        editor = self.cb_editor.currentData()
        found = self._resolve_editor(editor)
        if not found:
            return
        if external_source is None and not os.path.isfile(classes_txt):
            names = [ln.strip() for ln in
                     self.txt_classes.toPlainText().splitlines() if ln.strip()]
            if not names:
                msg_error(self, "错误", "类别名为空且找不到 classes.txt")
                return
            os.makedirs(os.path.dirname(classes_txt), exist_ok=True)
            with open(classes_txt, "w", encoding="utf-8") as fo:
                fo.write("\n".join(names) + "\n")
            self.log(f"已生成 classes.txt: {classes_txt}")
        self.save_config_from_widgets()
        self._light_busy = True
        self.set_busy(True)
        self.status_label.setText("正在准备外部标注…")

        def work():
            try:
                if external_source is not None:
                    prepared = editor_sources.prepare_edit(external_source, editor)
                    names = prepared["names"]
                    editor_classes = prepared["editor_classes"]
                    self._call_ui(self.log, f"外部标注修改前备份: {prepared['backup']}")
                    self._call_ui(self.log, f"微调保存目录: {lbl_dir} · 类别来源: {classes_txt}")
                else:
                    names = core.read_classes(classes_txt)
                    annotation_io.seed_editor(img_dir, lbl_dir, names, editor)
                    editor_classes = classes_txt
                cmd = annotation_tools.editor_command(editor, found, img_dir, lbl_dir, editor_classes)
                self._call_ui(self._start_annotation_editor, cmd, editor, img_dir, lbl_dir, names, tag)
            except Exception as exc:
                self._call_ui(self.log, str(exc), error=True)
                self._call_ui(self._finish_light, 2, "准备标注")

        threading.Thread(target=work, daemon=True).start()

    def _start_annotation_editor(self, cmd, editor, img_dir, lbl_dir, names, tag):
        try:
            self._editor_proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except Exception as exc:
            self.log(f"启动标注软件失败: {exc}", error=True)
            self._finish_light(2, "启动标注")
            return
        proc = self._editor_proc
        self.status_label.setText(f"{annotation_tools.EDITOR_LABELS[editor]} 标注中 · 请保存并关闭")
        self.log(f"▶ 已启动 {annotation_tools.EDITOR_LABELS[editor]} ({tag}): {img_dir}")

        def wait_editor():
            try:
                output, _ = proc.communicate()
                if proc.returncode == 0:
                    n = annotation_io.sync_yolo_labels(img_dir, lbl_dir, names)
                    self._call_ui(self.log, f"✔ 已读取标注结果，更新 {n} 个 TXT；原 JSON/XML 保留")
                elif output:
                    self._call_ui(self.log, output[-4000:], error=True)
                self._call_ui(self._finish_annotation_editor, proc.returncode)
            except Exception as exc:
                self._call_ui(self.log, str(exc), error=True)
                self._call_ui(self._finish_annotation_editor, 2)

        threading.Thread(target=wait_editor, daemon=True).start()

    def _finish_annotation_editor(self, code):
        self._editor_proc = None
        self._finish_light(code, "外部标注")

    def on_labelimg(self, split):
        if self._annotation_is_external("tab3"):
            self.on_external_annotation("tab3")
            return
        root = self.require_root()
        if root is None:
            return
        img_dir = os.path.join(root, "dataset", "images", split)
        lbl_dir = os.path.join(root, "dataset", "labels", split)
        classes_txt = os.path.join(root, "dataset", "classes.txt")
        if not os.path.isdir(img_dir):
            msg_error(self, "错误", f"图片目录不存在:\n{img_dir}\n\n"
                                    "请先完成步骤①②")
            return
        self._launch_labelimg(img_dir, lbl_dir, classes_txt, split)

    def _make_annotation_source_panel(self, key, title):
        group = QGroupBox(title)
        layout = QVBoxLayout(group)
        mode = QComboBox()
        mode.addItem("当前项目工作流", "project")
        mode.addItem("外部已标注数据 · 修改原标签（自动备份）", "external")
        layout.addWidget(mode)
        external = QWidget()
        grid = QGridLayout(external)
        grid.setContentsMargins(0, 0, 0, 0)
        paths = {}
        for row, (field, label, placeholder) in enumerate((
                ("dataset_root", "数据集根目录:", "可选；用于自动识别，如 D:/medical-pills"),
                ("images_dir", "图片目录:", "具体 train / val / test 子目录，或平铺图片文件夹"),
                ("labels_dir", "标签目录:", "对应的标签文件夹；可与图片放在不同位置"),
                ("classes_file", "类别文件:", "标注数据自己的 YAML / YML / TXT"))):
            grid.addWidget(QLabel(label), row, 0)
            edit = QLineEdit()
            edit.setPlaceholderText(placeholder)
            paths[field] = edit
            grid.addWidget(edit, row, 1)
            button = make_btn(external, "浏览…", on_click=lambda _checked=False, k=key, name=field: self._browse_annotation_source(k, name))
            grid.addWidget(button, row, 2)
        grid.setColumnStretch(1, 1)
        auto = QHBoxLayout()
        auto.addWidget(QLabel("自动识别子集:"))
        split = QComboBox()
        for name in ("train", "val", "test"):
            split.addItem(name, name)
        auto.addWidget(split)
        auto.addWidget(make_btn(external, "按根目录自动识别", on_click=lambda: self._discover_annotation_source(key)))
        check = make_btn(external, "检查配对与类别", on_click=lambda: self._check_annotation_source(key))
        auto.addWidget(check)
        self.start_buttons.append(check)
        auto.addStretch(1)
        grid.addLayout(auto, 4, 0, 1, 3)
        status = mk_label(external, "选择具体图片/标签文件夹；无需先完成抽帧、抽取或预测。", "muted", word_wrap=True)
        grid.addWidget(status, 5, 0, 1, 3)
        grid.addWidget(mk_label(external,
            "保存会修改所选标签目录；启动前自动备份原 TXT / XML / JSON，图片不移动。\n"
            "仅微调此目录，不用于⑥最终划分；修改完成后可在④/⑦选择外部数据集训练。", "warn", word_wrap=True), 6, 0, 1, 3)
        actions = QHBoxLayout()
        open_button = make_btn(external, "打开外部标注微调 ▶", "primary", lambda: self.on_external_annotation(key))
        sync_button = make_btn(external, "读取此目录微调结果", on_click=lambda: self.on_sync_external_annotations(key))
        actions.addWidget(open_button)
        actions.addWidget(sync_button)
        actions.addStretch(1)
        self.start_buttons.extend((open_button, sync_button))
        grid.addLayout(actions, 7, 0, 1, 3)
        layout.addWidget(external)
        external.hide()
        self._annotation_vars[key] = {"mode": mode, "paths": paths, "split": split,
                                      "external_frame": external, "status": status,
                                      "open": open_button, "sync": sync_button, "check": check}
        mode.currentIndexChanged.connect(lambda _i, k=key: self._on_annotation_source_changed(k))
        for edit in paths.values():
            edit.textChanged.connect(lambda _s, k=key: self._invalidate_annotation_source(k))
        return group

    def _annotation_is_external(self, key):
        v = self._annotation_vars.get(key)
        return bool(v and v["mode"].currentData() == "external")

    def _on_annotation_source_changed(self, key):
        v = self._annotation_vars[key]
        external = self._annotation_is_external(key)
        v["external_frame"].setVisible(external)
        if v.get("project_frame"):
            v["project_frame"].setVisible(not external)
        self._refresh_external_split_guard()

    def _refresh_external_split_guard(self):
        enabled = not self._annotation_is_external("tab6") and not getattr(self, "_annotation_busy", False)
        if getattr(self, "btn_split", None):
            self.btn_split.setEnabled(enabled)
        if getattr(self, "_final_split_group", None):
            self._final_split_group.setEnabled(enabled)

    def _invalidate_annotation_source(self, key):
        self._annotation_vars[key]["status"].setText("路径已变更，请检查配对与类别。直接选择文件夹时，无需填写数据集根目录。")

    def _browse_annotation_source(self, key, field):
        paths = self._annotation_vars[key]["paths"]
        initial = paths[field].text().strip() or paths["dataset_root"].text().strip()
        if field == "classes_file":
            selected, _ = QFileDialog.getOpenFileName(self, "选择外部类别文件", initial, "类别文件 (*.yaml *.yml *.txt)")
        else:
            selected = QFileDialog.getExistingDirectory(self, "选择外部" + {"dataset_root": "数据集根目录", "images_dir": "图片目录", "labels_dir": "标签目录"}[field], initial)
        if selected:
            paths[field].setText(selected)
            if field == "dataset_root":
                self._discover_annotation_source(key)

    def _discover_annotation_source(self, key):
        v = self._annotation_vars[key]
        root = v["paths"]["dataset_root"].text().strip()
        if not root:
            msg_error(self, "选择数据集", "请先选择数据集根目录；也可以直接填写图片、标签和类别文件")
            return
        try:
            found = dataset_sources.discover(root)
        except annotation_io.AnnotationError as exc:
            msg_error(self, "数据集路径无效", str(exc))
            return
        split = v["split"].currentData()
        values = {"dataset_root": found["dataset_root"], "classes_file": found["classes_file"],
                  "images_dir": os.path.join(found["images_root"], split),
                  "labels_dir": os.path.join(found["labels_root"], split)}
        for field, edit in v["paths"].items():
            edit.setText(values[field])

    def _external_annotation_source(self, key):
        paths = self._annotation_vars[key]["paths"]
        return editor_sources.resolve(*(paths[k].text().strip() for k in ("images_dir", "labels_dir", "classes_file")))

    def _check_annotation_source(self, key):
        if self._light_busy or self.runner.is_running:
            return
        self._invalidate_annotation_source(key)
        try:
            source = self._external_annotation_source(key)
            report = editor_sources.inspect(source, self.cb_editor.currentData())
        except annotation_io.AnnotationError as exc:
            msg_error(self, "外部标注检查未通过", str(exc))
            return
        names = source["names"]
        self._annotation_vars[key]["status"].setText(
            f"图片 {report['images']} 张 / 已配对 {report['paired']} 张 / 待补标 {len(report['missing'])} 张；"
            f"矩形 {report['boxes']} 个 / 多边形 {report['polygons']} 个\n"
            f"类别 {len(names)} 个：{'、'.join(names[:10])}{'…' if len(names) > 10 else ''}；保存位置：{source['labels_dir']}")

    def _confirm_external_annotation(self, source, report, action):
        return msg_yesno(self, "确认外部标注" + action,
            f"图片：{source['images_dir']}\n标签保存目录：{source['labels_dir']}\n"
            f"类别文件：{source['classes_file']}\n类别：{'、'.join(source['names'][:10])}\n"
            f"图片 {report['images']} 张，已有标签 {report['paired']} 张，待补标 {len(report['missing'])} 张\n\n"
            "将修改这个标签目录，先备份原 TXT / XML / JSON 到目录内 .annotation_backups。\n"
            "图片不移动，不修改类别文件，不重新划分。请勿改变类别顺序。继续？")

    def on_external_annotation(self, key):
        if self._light_busy or self.runner.is_running:
            return
        try:
            source = self._external_annotation_source(key)
            report = editor_sources.inspect(source, self.cb_editor.currentData())
        except annotation_io.AnnotationError as exc:
            msg_error(self, "外部标注来源无效", str(exc))
            return
        if not self._confirm_external_annotation(source, report, "微调"):
            return
        self._launch_labelimg(source["images_dir"], source["labels_dir"], source["classes_file"],
                              "外部微调 " + key, external_source=source)

    def on_sync_external_annotations(self, key):
        if self._light_busy or self.runner.is_running:
            return
        try:
            source = self._external_annotation_source(key)
            report = editor_sources.inspect(source)
        except annotation_io.AnnotationError as exc:
            msg_error(self, "外部标注来源无效", str(exc))
            return
        if not self._confirm_external_annotation(source, report, "结果同步"):
            return
        self.save_config_from_widgets()
        self._light_busy = True
        self.set_busy(True)
        self.status_label.setText("正在读取外部微调结果…")

        def work():
            try:
                count, snapshot = editor_sources.sync(source)
                self._call_ui(self.log, f"外部标注同步前备份: {snapshot}")
                self._call_ui(self.log, f"✔ 已读取 {source['labels_dir']}，更新 {count} 个 TXT；原 JSON/XML 保留")
                self._call_ui(self._finish_light, 0, "外部标注同步")
            except Exception as exc:
                self._call_ui(self.log, str(exc), error=True)
                self._call_ui(self._finish_light, 2, "外部标注同步")

        threading.Thread(target=work, daemon=True).start()

    # ---------- 训练页签工厂 (④/⑦共用) ---------- #

    def _make_train_tab(self, key, title, yaml_kind):
        f = QWidget()
        lay = QVBoxLayout(f)
        lay.setContentsMargins(10, 10, 10, 10)
        source_group = QGroupBox("训练数据来源")
        source_layout = QVBoxLayout(source_group)
        data_source = QComboBox()
        data_source.addItem("当前项目工作流", "project")
        data_source.addItem("外部已标注数据集", "external")
        source_layout.addWidget(data_source)
        external_frame = QWidget()
        external_grid = QGridLayout(external_frame)
        external_grid.setContentsMargins(0, 0, 0, 0)
        source_paths = {}
        for row, (field, label, placeholder) in enumerate((
                ("dataset_root", "数据集根目录:", "例如 D:/medical-pills"),
                ("images_root", "图片目录:", "平铺图片目录，或包含 train、val 的父目录"),
                ("labels_root", "标签目录:", "同名标签目录，可与图片放在不同位置"),
                ("classes_file", "类别文件:", "数据集自己的 .yaml / .yml / classes.txt"))):
            external_grid.addWidget(QLabel(label), row, 0)
            edit = QLineEdit()
            edit.setPlaceholderText(placeholder)
            source_paths[field] = edit
            external_grid.addWidget(edit, row, 1)
            button = make_btn(external_frame, "浏览…", on_click=lambda _checked=False, k=key, name=field: self._browse_training_source(k, name))
            external_grid.addWidget(button, row, 2)
        external_grid.setColumnStretch(1, 1)
        actions = QHBoxLayout()
        actions.addWidget(make_btn(external_frame, "按根目录自动识别", on_click=lambda: self._discover_training_source(key)))
        actions.addWidget(make_btn(external_frame, "检查配对与类别", on_click=lambda: self._check_training_source(key)))
        split_button = make_btn(external_frame, "一键划分副本…", on_click=lambda: self._start_external_split(key))
        actions.addWidget(split_button)
        self.start_buttons.append(split_button)
        actions.addStretch(1)
        external_grid.addLayout(actions, 4, 0, 1, 3)
        source_status = mk_label(external_frame,
            "已有 train / val 可直接训练；未划分的同名图片与标签可一键另存副本。"
            "仅读取 YAML 的类别表，不改原数据。", "muted", word_wrap=True)
        source_status.setTextFormat(Qt.PlainText)
        external_grid.addWidget(source_status, 5, 0, 1, 3)
        source_layout.addWidget(external_frame)
        external_frame.hide()
        lay.addWidget(source_group)
        lf = QGroupBox("训练参数")
        gl = QVBoxLayout(lf)

        task_row = QHBoxLayout()
        task_row.addWidget(QLabel("训练任务:"))
        var_task = QComboBox()
        var_task.addItem("目标检测 · 矩形框", "detect")
        var_task.addItem("实例分割 SEG · 多边形轮廓", "segment")
        task_row.addWidget(var_task, 1)
        gl.addLayout(task_row)
        task_hint = mk_label(lf, "", "info", word_wrap=True)
        gl.addWidget(task_hint)

        row0 = QHBoxLayout()
        lb = QLabel("模型(可多选):")
        lb.setFixedWidth(110)
        row0.addWidget(lb)
        model_cbs = []
        for m in PRESET_MODELS:
            ck = QCheckBox(m.replace(".pt", ""))
            row0.addWidget(ck)
            model_cbs.append((m, ck))
        row0.addStretch(1)
        gl.addLayout(row0)

        row_custom = QHBoxLayout()
        lb = QLabel("本地模型:")
        lb.setFixedWidth(110)
        row_custom.addWidget(lb)
        var_custom = QLineEdit()
        var_custom.setPlaceholderText("可直接选择其他文件夹或磁盘上的可信权重")
        row_custom.addWidget(var_custom, 1)
        btn_bm = make_btn(lf, "添加权重…", on_click=lambda: self._browse_custom_models(var_custom))
        row_custom.addWidget(btn_bm)
        gl.addLayout(row_custom)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)

        def add_spin(label, widget, col, row_):
            lb = QLabel(label)
            lb.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            grid.addWidget(lb, row_, col)
            grid.addWidget(widget, row_, col + 1)

        v_epochs = QSpinBox()
        v_epochs.setRange(1, 2000)
        v_epochs.setSingleStep(10)
        v_epochs.setValue(300)
        v_imgsz = QSpinBox()
        v_imgsz.setRange(32, 1536)
        v_imgsz.setSingleStep(32)
        v_imgsz.setValue(224)
        v_batch = QSpinBox()
        v_batch.setRange(1, 256)
        v_batch.setValue(32)
        v_patience = QSpinBox()
        v_patience.setRange(0, 1000)
        v_patience.setSingleStep(5)
        v_patience.setValue(50)
        v_cp = QDoubleSpinBox()
        v_cp.setRange(0.0, 1.0)
        v_cp.setSingleStep(0.05)
        v_cp.setDecimals(2)
        v_cp.setValue(0.3)
        v_workers = QSpinBox()
        v_workers.setRange(0, 16)
        v_workers.setValue(2)
        add_spin("epochs:", v_epochs, 0, 0)
        add_spin("imgsz:", v_imgsz, 2, 0)
        add_spin("batch:", v_batch, 4, 0)
        add_spin("patience:", v_patience, 0, 1)
        add_spin("copy_paste:", v_cp, 2, 1)
        add_spin("workers:", v_workers, 4, 1)
        gl.addLayout(grid)

        cache_row = QHBoxLayout()
        v_cache = QCheckBox("启用 cache=ram（更快，但数据集大时可能内存不足）")
        cache_row.addWidget(v_cache)
        cache_row.addStretch(1)
        gl.addLayout(cache_row)

        # —— 高级选项（默认收起，展开可调学习率/增强/设备等，留空=用默认）——
        var_adv_show = QCheckBox(
            "☰ 高级选项（学习率/数据增强/设备等，留空使用默认值）")
        gl.addWidget(var_adv_show)
        adv_frame = QGroupBox("高级参数（留空 = 使用 ultralytics 默认值）")
        adv_grid = QGridLayout(adv_frame)
        adv_grid.setVerticalSpacing(3)

        adv_vars = {}

        def add_adv(adv_key, label, tip, row_):
            var = QLineEdit()
            var.setFixedWidth(120)
            lb = QLabel(label)
            lb.setFixedWidth(140)
            lb.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            adv_grid.addWidget(lb, row_, 0)
            adv_grid.addWidget(var, row_, 1)
            q = QLabel("❓")
            q.setProperty("kind", "info")
            q.setCursor(Qt.WhatsThisCursor)
            q.setToolTip(ADV_DESCRIPTIONS.get(adv_key, ""))
            adv_grid.addWidget(q, row_, 2)
            adv_grid.addWidget(mk_label(adv_frame, tip, "muted"), row_, 3)
            adv_vars[adv_key] = var

        add_adv("lr0", "lr0 初始学习率:", "默认 0.01", 0)
        add_adv("lrf", "lrf 终值学习率:", "默认 0.01", 1)
        add_adv("weight_decay", "weight_decay:", "权重衰减, 默认 0.0005", 2)
        add_adv("mosaic", "mosaic:", "马赛克增强 0~1, 默认 1.0", 3)
        add_adv("fliplr", "fliplr:", "水平翻转概率, 默认 0.5", 4)
        add_adv("degrees", "degrees:", "随机旋转角度, 默认 0.0", 5)
        add_adv("device", "device 设备:", "GPU编号如 0 / 0,1, 留空自动", 6)
        add_adv("seed", "seed 随机种子:", "默认 0", 7)
        adv_cos = QCheckBox("cos_lr 余弦退火调度 (默认开启)")
        adv_cos.setChecked(True)
        adv_grid.addWidget(adv_cos, 8, 0, 1, 4)
        gl.addWidget(adv_frame)
        var_adv_show.toggled.connect(
            lambda on, k=key: self._toggle_adv(k, on))
        adv_frame.hide()

        yrow = QHBoxLayout()
        yrow.addWidget(QLabel("训练数据:"))
        var_yaml = QLabel("")
        var_yaml.setProperty("kind", "info")
        var_yaml.setWordWrap(True)
        yrow.addWidget(var_yaml, 1)
        gl.addLayout(yrow)
        lay.addWidget(lf)

        bf = QHBoxLayout()
        btn_start = make_btn(f, "开始训练 ▶", "primary")
        btn_start.clicked.connect(lambda: self.on_train(key))
        bf.addWidget(btn_start)
        self.start_buttons.append(btn_start)
        btn_stop = make_btn(f, "■ 停止训练", "danger", self.runner.stop)
        btn_stop.setEnabled(False)
        bf.addWidget(btn_stop)
        self.stop_buttons[key] = btn_stop
        bf.addStretch(1)
        bf.addWidget(make_btn(f, "分析训练结果…", on_click=self._view_training_analysis))
        btn_open = make_btn(f, "打开结果文件夹", on_click=self.open_result_dir)
        bf.addWidget(btn_open)
        lay.addLayout(bf)
        lay.addStretch(1)

        self._train_vars[key] = {
            "data_source": data_source, "source_paths": source_paths,
            "external_frame": external_frame, "source_status": source_status, "split_button": split_button,
            "task": var_task, "task_hint": task_hint,
            "task_models": {}, "last_task": None,
            "model_cbs": model_cbs, "custom": var_custom,
            "epochs": v_epochs, "imgsz": v_imgsz,
            "batch": v_batch, "patience": v_patience, "copy_paste": v_cp,
            "workers": v_workers, "cache": v_cache, "yaml": var_yaml,
            "adv_show": var_adv_show, "adv": adv_vars, "adv_cos": adv_cos,
            "adv_frame": adv_frame}
        self.train_tabs_meta[key] = yaml_kind
        data_source.currentIndexChanged.connect(lambda _i, k=key: self._on_training_source_changed(k))
        for edit in source_paths.values():
            edit.textChanged.connect(lambda _s, k=key: self._invalidate_training_source(k))
        var_task.currentIndexChanged.connect(lambda _i, k=key: self._on_training_task_changed(k))
        self.nb.addTab(self._wrap_scroll(f), title)

    def _on_training_source_changed(self, key):
        v = self._train_vars[key]
        v["external_frame"].setVisible(v["data_source"].currentData() == "external")
        self.refresh_yaml_labels()

    def _invalidate_training_source(self, key):
        self._train_vars[key]["source_status"].setText(
            "已有 train / val 可直接检查配对；平铺的同名图片和标签请先选「一键划分副本」。"
            "YAML 仅用于读取类别，不执行下载。")
        self.refresh_yaml_labels()

    def _browse_training_source(self, key, field):
        paths = self._train_vars[key]["source_paths"]
        initial = paths[field].text().strip() or paths["dataset_root"].text().strip()
        if field == "classes_file":
            selected, _ = QFileDialog.getOpenFileName(self, "选择数据集类别文件", initial,
                                                      "类别文件 (*.yaml *.yml *.txt)")
        else:
            selected = QFileDialog.getExistingDirectory(self, "选择" + {"dataset_root": "数据集根目录", "images_root": "图片父目录", "labels_root": "标签父目录"}[field], initial)
        if selected:
            paths[field].setText(selected)
            if field == "dataset_root":
                self._discover_training_source(key)

    def _discover_training_source(self, key):
        paths = self._train_vars[key]["source_paths"]
        root = paths["dataset_root"].text().strip()
        if not root:
            msg_error(self, "选择数据集", "请先选择数据集根目录")
            return
        try:
            source = dataset_sources.discover(root)
        except annotation_io.AnnotationError as exc:
            msg_error(self, "数据集路径无效", str(exc))
            return
        for field, edit in paths.items():
            edit.setText(source[field])

    def _external_training_paths(self, key):
        paths = {k: edit.text().strip() for k, edit in self._train_vars[key]["source_paths"].items()}
        if not all(paths.values()):
            raise annotation_io.AnnotationError("请完整选择数据集根目录、图片目录、标签目录和类别文件；可先按根目录自动识别。")
        return paths

    def _external_training_source(self, key):
        return dataset_sources.resolve_external(**self._external_training_paths(key))

    def _ask_external_split(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("划分外部数据副本")
        layout = QVBoxLayout(dialog)
        layout.addWidget(mk_label(dialog, "把平铺的图片和同名标签复制到项目的 external_splits。"
                                       "原文件和已有划分不会改动。", "muted", word_wrap=True))
        grid = QGridLayout()
        fields = {}
        for row, (name, label, value, hi, suffix) in enumerate((
                ("train", "训练 train", 70, 99, "%"), ("val", "验证 val", 20, 99, "%"),
                ("seed", "随机种子", 0, 2_147_483_647, ""))):
            spin = QSpinBox()
            spin.setRange(1 if suffix else 0, hi)
            spin.setValue(value)
            spin.setSuffix(suffix)
            grid.addWidget(QLabel(label), row, 0)
            grid.addWidget(spin, row, 1)
            fields[name] = spin
        test = QLabel()
        grid.addWidget(QLabel("测试 test"), 3, 0)
        grid.addWidget(test, 3, 1)
        layout.addLayout(grid)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(make_btn(dialog, "取消", on_click=dialog.reject))
        split = make_btn(dialog, "划分并使用", "primary", dialog.accept)
        buttons.addWidget(split)
        layout.addLayout(buttons)

        def refresh():
            remainder = 100 - fields["train"].value() - fields["val"].value()
            test.setText(f"{remainder}%" if remainder >= 0 else "训练与验证合计不能超过 100%")
            split.setEnabled(remainder >= 0)

        fields["train"].valueChanged.connect(refresh)
        fields["val"].valueChanged.connect(refresh)
        refresh()
        dialog.resize(450, dialog.sizeHint().height())
        if dialog.exec() == QDialog.Accepted:
            return {name: spin.value() for name, spin in fields.items()}
        return None

    def _start_external_split(self, key):
        if self._light_busy or self.runner.is_running:
            return
        root = self.require_root()
        if root is None:
            return
        try:
            paths = self._external_training_paths(key)
        except annotation_io.AnnotationError as exc:
            msg_error(self, "请选择外部数据", str(exc))
            return
        options = self._ask_external_split()
        if options is None:
            return
        v = self._train_vars[key]
        self._light_busy = True
        self.set_busy(True)
        v["data_source"].setEnabled(False)
        v["external_frame"].setEnabled(False)
        self.status_label.setText("正在检查划分数据…")

        def enable_source():
            v["data_source"].setEnabled(True)
            v["external_frame"].setEnabled(True)

        def fail(error):
            enable_source()
            self.log(str(error), error=True)
            self._finish_light(2, "外部数据划分")
            msg_error(self, "划分未完成", str(error))

        def finished(plan, output):
            enable_source()
            try:
                counts = " / ".join(f"{name} {count} 张" for name, count in plan.counts.items())
                notes = [f"{split} 未覆盖 {len(names)} 个类别"
                         for split, names in plan.absent_classes.items() if names]
                self.log(f"划分副本: {output} · {counts}；缺标签跳过 {len(plan.missing)} 张")
                if self.p_root() == root:
                    source = {"dataset_root": output, "images_root": output / "images",
                              "labels_root": output / "labels", "classes_file": output / "classes.txt"}
                    for field, edit in v["source_paths"].items():
                        edit.setText(str(source[field]))
                    v["source_status"].setText(
                        f"已选用划分副本：{counts}；缺标签跳过 {len(plan.missing)} 张。"
                        + (f"\n{'；'.join(notes)}，详见 split_report.json。" if notes else ""))
                    self.save_config_from_widgets()
                else:
                    self.log("项目已切换，未替换当前训练数据来源；可手动选择上面的划分副本。")
            finally:
                self._finish_light(0, "外部数据划分")

        def checked(plan):
            if plan.missing and not msg_yesno(
                    self, "缺少同名标签",
                    f"有 {len(plan.missing)} 张图片缺少同名标签，将跳过；不会自动当作背景。"
                    f"\n仍将复制 {sum(plan.counts.values())} 个有效配对。继续划分？"):
                enable_source()
                self._light_busy = False
                self.set_busy(False)
                self.status_label.setText("空闲")
                self.log("已取消划分，未复制数据。")
                return
            self.status_label.setText("正在复制划分数据…")

            def copy():
                try:
                    output = external_split.write_split(plan, root)
                    self._call_ui(finished, plan, output)
                except Exception as exc:
                    self._call_ui(fail, exc)

            threading.Thread(target=copy, daemon=True).start()

        def check():
            try:
                self._call_ui(checked, external_split.plan_split(**paths, **options))
            except Exception as exc:
                self._call_ui(fail, exc)

        threading.Thread(target=check, daemon=True).start()

    def _check_training_source(self, key):
        self._invalidate_training_source(key)
        try:
            source = self._external_training_source(key)
            _, report = annotation_io.inspect_dataset(source["dataset_root"], source["names"],
                self._train_vars[key]["task"].currentData(), images_root=source["images_root"], labels_root=source["labels_root"])
        except annotation_io.AnnotationError as exc:
            msg_error(self, "数据集检查未通过", str(exc))
            return
        names = source["names"]
        preview = "、".join(names[:10]) + ("…" if len(names) > 10 else "")
        counts = " / ".join(f"{split} {count} 张" for split, count in report["counts"].items())
        self._train_vars[key]["source_status"].setText(
            f"配对：{counts}；缺标签跳过 {len(report['missing'])} 张\n"
            f"类别 {len(names)} 个：{preview}；多边形转外接框 {report['polygon_to_box']} 个。原数据保留。")

    def _on_training_task_changed(self, key):
        v = self._train_vars[key]
        task = v["task"].currentData()
        previous = v.get("last_task")
        if previous:
            v["task_models"][previous] = self._collect_models(v)
        presets = PRESET_SEG_MODELS if task == "segment" else PRESET_MODELS
        saved = v["task_models"].get(task)
        if saved is None:
            old_presets = PRESET_MODELS if task == "segment" else PRESET_SEG_MODELS
            old = v["task_models"].get(previous, [])
            saved = [presets[i] for i, model in enumerate(old_presets) if model in old]
            saved = saved or [presets[0]]
        controls = [ck for _, ck in v["model_cbs"]]
        v["model_cbs"] = list(zip(presets, controls))
        for model, ck in v["model_cbs"]:
            ck.setText(model.replace(".pt", ""))
            ck.setChecked(model in saved)
        v["custom"].setText(self._format_custom_models(model for model in saved if model not in presets))
        v["last_task"] = task
        v["task_hint"].setText(
            "SEG：使用真实多边形和 -seg 模型；检测框不能自动变成真实轮廓。"
            if task == "segment" else
            "检测：支持矩形标注，也可从多边形生成外接框。训练副本另存，原标注保留。")
        self._invalidate_training_source(key)
        self.refresh_yaml_labels()

    def _toggle_adv(self, key, show):
        """高级选项区 展开/收起"""
        v = self._train_vars.get(key)
        if v and "adv_frame" in v:
            v["adv_frame"].setVisible(bool(show))

    def _collect_adv(self, v):
        """收集高级参数 dict；数值留空=不传(用默认)，填了才带上。返回 (adv, 错误信息)"""
        adv = {}
        for k, ed in v["adv"].items():
            s = ed.text().strip()
            if not s:
                continue
            try:
                if k == "device":
                    adv[k] = s
                elif k == "seed":
                    adv[k] = int(s)
                else:
                    adv[k] = float(s)
            except ValueError:
                return None, f"{k} 不是合法数值: {s}"
        adv["cos_lr"] = bool(v["adv_cos"].isChecked())
        return adv, None

    def _adv_cmd_args(self, adv):
        """高级参数字典 → 命令行参数列表（值为 None/空的字段不传，用默认）"""
        args = []
        for k in ("lr0", "lrf", "weight_decay", "mosaic", "fliplr", "degrees",
                  "device", "seed"):
            val = adv.get(k)
            if val is None or val == "":
                continue
            args += [f"--{k}", str(val)]
        if "cos_lr" in adv:
            args += ["--cos_lr", "1" if adv["cos_lr"] else "0"]
        return args

    def _collect_models(self, v):
        """收集勾选的预设模型 + 自定义输入，去重保序"""
        models = [m for m, ck in v["model_cbs"] if ck.isChecked()]
        for x in self._parse_custom_models(v["custom"].text()):
            if x and x not in models:
                models.append(x)
        return models

    def _yaml_path_for(self, kind):
        root = self.p_root()
        if not root:
            return ""
        sub = "dataset" if kind == "dataset" else "final_dataset"
        base = "dataset.yaml" if kind == "dataset" else "final_dataset.yaml"
        return os.path.join(root, sub, base)

    def refresh_yaml_labels(self):
        for key in self.train_tabs_meta:
            v = self._train_vars[key]
            sub = "dataset" if self.train_tabs_meta[key] == "dataset" else "final_dataset"
            path = os.path.join(self.p_root(), sub) if self.p_root() else "请选择项目根目录"
            task = "SEG 轮廓" if v["task"].currentData() == "segment" else "检测框"
            if v["data_source"].currentData() == "external":
                path = v["source_paths"]["dataset_root"].text().strip() or "请选择外部数据集"
                output = os.path.join(self.p_root(), "training_data") if self.p_root() else "请在顶部选择项目根目录作为输出位置"
                v["yaml"].setText(path + f"\n{task}训练副本输出：{output}；原图片与标签不改动")
            else:
                v["yaml"].setText(path + f"\n开训时生成{task}专用副本，原标注保留")

    def _on_root_changed(self):
        """项目根目录变更：刷新派生路径显示与数量预览"""
        self.refresh_yaml_labels()
        self._update_preview2()
        self._update_preview6()
        self.refresh_workflow_steps()

    # —— 数量实时预览 ——

    def _update_preview2(self, *_a):
        root = self.p_root()
        if not root or not os.path.isdir(os.path.join(root, "images_all")):
            self.lb_preview2.setText("（完成抽帧后自动显示预计抽取数量）")
            return
        n = len(core.list_images(os.path.join(root, "images_all")))
        sample = float(self.sp_sample.value())
        inner = float(self.sp_inner.value())
        s = max(1, int(n * sample))
        t = max(1, int(s * inner))
        self.lb_preview2.setText(
            f"当前 images_all 共 {n} 张 → 预计抽取 {s} 张"
            f"（train {t} / val {s - t}，剩余 {n - s} 张留待预测）")

    def _update_preview6(self, *_a):
        root = self.p_root()
        if not root:
            self.lb_preview6.setText("")
            return
        imgs = os.path.join(root, "images_all")
        lbls = os.path.join(root, "rest_labels")
        n = len(core.list_images(imgs)) if os.path.isdir(imgs) else 0
        pairs, missing = ([], [])
        if n:
            pairs, missing = core.pair_images_labels(imgs, lbls)
        rt, rv = float(self.sp_rtrain.value()), float(self.sp_rval.value())
        total = len(pairs)
        tr, va = int(total * rt), int(total * rv)
        self.lb_preview6.setText(
            f"当前配对 {total} 对 / 缺标签 {len(missing)} 张 → "
            f"预计 train {tr} / val {va} / test {total - tr - va}")

    def on_train(self, key):
        if self._light_busy or self.runner.is_running:
            return
        root = self.require_root()
        if root is None:
            return
        if not self.validate_python_exe():
            return
        v = self._train_vars[key]
        task = v["task"].currentData()
        external = v["data_source"].currentData() == "external"
        source_args = []
        inspect_paths = {}
        kind = self.train_tabs_meta[key]
        sub = "dataset" if kind == "dataset" else "final_dataset"
        ds_root = os.path.join(root, sub)
        classes_txt = os.path.join(ds_root, "classes.txt")
        if external:
            try:
                source = self._external_training_source(key)
            except annotation_io.AnnotationError as exc:
                msg_error(self, "外部数据集无效", str(exc))
                return
            ds_root, names = source["dataset_root"], source["names"]
            classes_txt = source["classes_file"]
            inspect_paths = {k: source[k] for k in ("images_root", "labels_root")}
            for field in ("images_root", "labels_root", "classes_file"):
                source_args += ["--" + field, source[field]]
        else:
            names = core.read_classes(classes_txt) if os.path.isfile(classes_txt) else []
        if not external and not names:
            # final_dataset 由 dataset 划分而来、类别一致；
            # 旧版划分产物没有 classes.txt 时回退到 dataset 的类别文件
            fallback = os.path.join(root, "dataset", "classes.txt")
            names = core.read_classes(fallback) if os.path.isfile(fallback) else []
            if names:
                classes_txt = fallback
        if not names:
            step_hint = ("请先完成步骤②" if kind == "dataset"
                         else "请先完成步骤⑥（最终划分）")
            msg_error(self, "错误", f"找不到有效的 classes.txt:\n{classes_txt}"
                                    f"\n\n{step_hint}")
            return
        img_train = os.path.join(inspect_paths.get("images_root", os.path.join(ds_root, "images")), "train")
        img_val = os.path.join(inspect_paths.get("images_root", os.path.join(ds_root, "images")), "val")
        if not os.path.isdir(img_train) or not core.list_images(img_train):
            msg_error(self, "错误", f"训练图片目录为空:\n{img_train}")
            return
        if not os.path.isdir(img_val) or not core.list_images(img_val):
            msg_error(self, "错误", f"验证图片目录为空:\n{img_val}")
            return

        try:
            _, report = annotation_io.inspect_dataset(ds_root, names, task, **inspect_paths)
        except annotation_io.AnnotationError as exc:
            msg_error(self, "标注与训练任务不匹配", str(exc))
            return
        if external or report["missing"] or report["polygon_to_box"]:
            source_summary = (f"外部数据集: {ds_root}\n图片: {source['images_root']}\n"
                              f"标签: {source['labels_root']}\n类别文件: {classes_txt}\n"
                              f"类别 {len(names)} 个: {'、'.join(names[:10])}{'…' if len(names) > 10 else ''}\n"
                              f"输出项目: {root}\n\n") if external else ""
            if not msg_yesno(
                    self, "确认训练数据",
                    source_summary +
                    f"训练任务: {'实例分割 SEG' if task == 'segment' else '目标检测'}\n"
                    f"配对图片: {report['counts']}\n"
                    f"缺标注跳过: {len(report['missing'])} 张（背景图请提供空标签）\n"
                    f"多边形另存外接框: {report['polygon_to_box']} 个\n\n"
                    "原图片与标注不改动。继续训练？"):
                return
        models = self._collect_models(v)
        if not models:
            msg_error(self, "错误", "请至少勾选一个模型，或在自定义栏填写模型名")
            return
        try:
            resolved_models = {}
            for model in models:
                path = task_jobs.local_model_path(model)
                filename = model.lower()  # 只按名称识别内置预设；自定义模型验证实际任务。
                if filename in PRESET_MODELS + PRESET_SEG_MODELS:
                    expected = "segment" if "-seg" in filename else "detect"
                    if expected != task:
                        raise core.JobError("模型与训练任务不匹配，请使用对应的检测 / -seg 模型")
                resolved_models.setdefault(os.path.normcase(path), (model, path))
        except core.JobError as exc:
            annotation_dialogs.show_environment_help(
                self, "training", str(exc), self.ed_python.text().strip())
            return
        adv, adv_err = self._collect_adv(v)
        if adv_err:
            msg_error(self, "错误", f"高级参数格式错误:\n{adv_err}\n\n"
                                    "数值类请填数字（如 0.01），留空则使用默认值")
            return
        self.save_config_from_widgets()
        models = [model for model, _ in resolved_models.values()]
        # 多模型对比批次记录
        self._train_batch = [{"model": m, "task": task, "save_dir": "", "elapsed": 0.0,
                              "ok": False} for m in models]
        self._batch_running = True
        self.status_label.setText(f"训练中 {models[0]} (1/{len(models)})")
        self.set_busy(True, key)
        self.log(f"▶ 加入训练队列 {len(models)} 个模型: {', '.join(models)}")
        self.log(f"  源数据集: {ds_root} · 任务 {task} · 使用独立训练副本")
        if external:
            self.log(f"  图片: {source['images_root']} · 标签: {source['labels_root']}")
            self.log(f"  类别文件: {classes_txt} · 输出项目: {root}")
        adv_args = self._adv_cmd_args(adv)
        for i, (model, model_path) in enumerate(resolved_models.values(), 1):
            cmd = [self.cfg["python_exe"],
                   os.path.join(APP_DIR, "task_jobs.py"),
                   "--job", "train",
                   "--task", task, "--dataset_root", ds_root, "--model", model_path,
                   "--project_root", root,
                   "--epochs", str(v["epochs"].value()),
                   "--imgsz", str(v["imgsz"].value()),
                   "--batch", str(v["batch"].value()),
                   "--patience", str(v["patience"].value()),
                   "--copy_paste", str(v["copy_paste"].value()),
                   "--workers", str(v["workers"].value()),
                   "--cache_ram", "1" if v["cache"].isChecked() else "0"]
            cmd += source_args + adv_args
            self.runner.start(cmd, desc=f"训练 {model} ({i}/{len(models)})",
                              on_done=self._on_train_job_done)

    def _on_train_job_done(self):
        """单个模型训练收尾：记录完成状态（save_dir 已在 SAVE_DIR 行记录）"""
        pass  # 完成状态在 _on_job_exit 统一处理

    def _set_progress(self, kind, cur, total, suffix=""):
        """更新底部进度条。kind: epoch|raw|reset"""
        if kind == "reset" or not total:
            self.progress.setValue(0)
            self._progress_mode = None
            return
        try:
            cur_f = float(cur)
            total_f = float(total)
            pct = max(0.0, min(100.0, cur_f * 100.0 / total_f)) if total_f else 0.0
            self.progress.setValue(int(pct))
            self._progress_mode = (kind, cur, total)
            if suffix:
                self.status_label.setText(suffix)
        except (TypeError, ValueError):
            pass

    def _collect_batch_metrics(self):
        """把当前/最近一次多模型批次整理成对比行。"""
        batch = self._train_batch or []
        rows = []
        for item in batch:
            m = item.get("model", "")
            ok = bool(item.get("ok")) and bool(item.get("save_dir"))
            row = {
                "model": m,
                "task": item.get("task", "detect"),
                "metric_kind": "mask" if item.get("task") == "segment" else "box",
                "ok": ok,
                "status": "ok" if ok else "fail",
                "map50": None,
                "map95": None,
                "elapsed": item.get("elapsed"),
                "save_dir": item.get("save_dir") or "",
            }
            if ok:
                r = core.read_results_summary(item["save_dir"]) or {}
                suffix = "M" if item.get("task") == "segment" else "B"
                row["map50"] = r.get(f"metrics/mAP50({suffix})")
                row["map95"] = r.get(f"metrics/mAP50-95({suffix})")
            rows.append(row)
        return rows

    def _write_compare_csv(self, rows):
        """汇总写入 <root>/result/compare_summary.csv，返回路径或 None"""
        root = (self.cb_root.currentText() or "").strip() or \
               (self.cfg.get("project_root") or "").strip()
        if not root or not os.path.isdir(root):
            return None
        out_dir = os.path.join(root, "result")
        try:
            os.makedirs(out_dir, exist_ok=True)
            segment = rows and rows[0].get("task") == "segment"
            path = os.path.join(out_dir, "compare_summary_segment.csv" if segment else "compare_summary.csv")
            import csv
            with open(path, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["model", "task", "metric_kind", "status", "map50", "map50_95",
                            "elapsed_sec", "save_dir"])
                for r in rows:
                    w.writerow([
                        r.get("model"), r.get("task"), r.get("metric_kind"), r.get("status"),
                        r.get("map50"), r.get("map95"),
                        r.get("elapsed"), r.get("save_dir") or "",
                    ])
            return path
        except Exception as e:
            self.log(f"[警告] 写入对比 CSV 失败: {e}", error=True)
            return None

    def _show_compare_window(self, rows):
        """弹出对比窗口（使用当前主题色）。"""
        try:
            self._compare_win = qt_charts.CompareWindow(self, rows, pal=self.pal)
            self._compare_win.show()
            self._compare_win.raise_()
        except Exception as e:
            self.log(f"[警告] 打开对比图失败: {e}", error=True)

    def _print_training_summary(self):
        """多模型训练结束后输出对比汇总表 + CSV + 对比图"""
        rows = self._collect_batch_metrics()
        self.log("=" * 64)
        self.log("多模型训练对比汇总:")
        metric_kind = "轮廓 mask" if rows and rows[0].get("task") == "segment" else "检测框 box"
        self.log(f"指标: {metric_kind}，来自各 run 的 results.csv 末轮")
        self.log(f"{'模型':<16}{'mAP50':>12}{'mAP50-95':>12}{'用时':>10}")
        any_ok = False
        for r in rows:
            m = r["model"]
            if not r["ok"]:
                self.log(f"{m:<16}{'失败/未完成':>34}")
                continue
            any_ok = True
            mAP50, mAP95 = r.get("map50"), r.get("map95")
            elapsed = r.get("elapsed") or 0.0
            if mAP50 is None or mAP95 is None:
                self.log(f"{m:<16}  (无 results.csv)")
            else:
                try:
                    self.log(f"{m:<16}{float(mAP50):>12.3f}{float(mAP95):>12.3f}"
                             f"{float(elapsed):>9.1f}s")
                except (TypeError, ValueError):
                    self.log(f"{m:<16}  (指标读取异常)")
            if r.get("save_dir"):
                self._last_training_run = r["save_dir"]
                best = os.path.join(r["save_dir"], "weights", "best.pt")
                if os.path.isfile(best):
                    self.log(f"  └ best.pt: {best}")
        csv_path = self._write_compare_csv(rows)
        if csv_path:
            self.log(f"对比 CSV: {csv_path}")
        self.log("=" * 64)
        self.log("提示: 结果目录已保存各模型 best.pt 与曲线，可点『打开结果文件夹』查看")
        if any_ok:
            QTimer.singleShot(200, lambda rs=rows: self._show_compare_window(rs))

    def _view_training_analysis(self):
        root = self.p_root()
        initial = getattr(self, "_last_training_run", "") or (os.path.join(root, "result") if root else "")
        path, _ = QFileDialog.getOpenFileName(
            self, "选择 YOLO 训练结果 results.csv", initial, "训练记录 (results.csv)")
        if not path:
            return
        csv_path = Path(path)
        if csv_path.name.lower() != "results.csv":
            msg_error(self, "请选择 results.csv", "选择单个 YOLO 训练目录中的 results.csv，不是多模型对比汇总。")
            return
        try:
            report = training_analysis.analyze_run(csv_path.parent)
        except (OSError, training_analysis.AnalysisError) as exc:
            msg_error(self, "无法分析训练记录", str(exc))
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("训练诊断 · 参数建议")
        layout = QVBoxLayout(dialog)
        location = mk_label(dialog, f"来源：{csv_path.parent.name} / results.csv", "muted", word_wrap=True)
        location.setTextFormat(Qt.PlainText)
        location.setToolTip(str(csv_path))
        layout.addWidget(location)
        browser = QTextBrowser()
        browser.setOpenExternalLinks(False)
        browser.setOpenLinks(False)
        browser.setMarkdown(report)
        layout.addWidget(browser, 1)
        buttons = QHBoxLayout()
        buttons.addWidget(make_btn(dialog, "复制报告", on_click=lambda: QApplication.clipboard().setText(report)))
        buttons.addStretch(1)
        buttons.addWidget(make_btn(dialog, "关闭", on_click=dialog.accept))
        layout.addLayout(buttons)
        dialog.resize(680, 540)
        dialog.exec()

    def open_result_dir(self):
        root = self.require_root()
        if root is None:
            return
        d = os.path.join(root, "result")
        if not os.path.isdir(d):
            msg_info(self, "提示", f"还没有训练结果目录:\n{d}")
            return
        os.startfile(d)

    # ---------- 页签⑤ 预测剩余80% ---------- #

    def _build_tab5(self):
        f = QWidget()
        lay = QVBoxLayout(f)
        lay.setContentsMargins(10, 10, 10, 10)
        lf = QGroupBox("预测设置")
        gl = QVBoxLayout(lf)

        row1 = QHBoxLayout()
        lb = QLabel("本地权重:")
        lb.setFixedWidth(110)
        row1.addWidget(lb)
        self.cb_weights = QComboBox()
        self.cb_weights.setEditable(True)
        self.cb_weights.setInsertPolicy(QComboBox.NoInsert)
        self.cb_weights.setMinimumWidth(300)
        self.cb_weights.lineEdit().setPlaceholderText("可选项目内或其他目录的 .pt 权重")
        row1.addWidget(self.cb_weights, 1)
        row1.addWidget(make_btn(lf, "搜索项目", on_click=self.refresh_best_pt))
        row1.addWidget(make_btn(
            lf, "选择权重…",
            on_click=lambda: self._browse_file(self.cb_weights.lineEdit())))
        gl.addLayout(row1)

        row2 = QHBoxLayout()
        lb = QLabel("conf 阈值:")
        lb.setFixedWidth(110)
        row2.addWidget(lb)
        self.sp_conf = QDoubleSpinBox()
        self.sp_conf.setRange(0.01, 0.95)
        self.sp_conf.setSingleStep(0.01)
        self.sp_conf.setDecimals(2)
        self.sp_conf.setValue(0.25)
        row2.addWidget(self.sp_conf)
        row2.addWidget(QLabel("(置信度低于此值的框丢弃)"))
        row2.addStretch(1)
        gl.addLayout(row2)
        lay.addWidget(lf)

        bf = QHBoxLayout()
        self.btn_predict = make_btn(f, "开始预测 ▶", "primary", self.on_predict)
        bf.addWidget(self.btn_predict)
        self.start_buttons.append(self.btn_predict)
        self.btn_stop_pred = make_btn(f, "■ 停止", "danger", self.runner.stop)
        self.btn_stop_pred.setEnabled(False)
        bf.addWidget(self.btn_stop_pred)
        self.stop_buttons["predict"] = self.btn_stop_pred
        bf.addStretch(1)
        bf.addWidget(make_btn(f, "打开输出文件夹",
                              on_click=self.open_predict_dir))
        lay.addLayout(bf)

        # —— 预测质量报告（指标卡片化，P2）：预测后填充 ——
        self.qf_group = QGroupBox("预测质量报告")
        self.qf_lay = QHBoxLayout(self.qf_group)
        self.qf_lay.setSpacing(8)
        self.qf_group.hide()
        lay.addWidget(self.qf_group)

        tip = ("说明：按权重类型自动预测检测框或 SEG 轮廓，txt 自动回填到 "
               "<项目根>/rest_labels/。每次预测使用新输出目录。\n"
               "之后进入步骤⑥用所选软件微调；多边形请用 Labelme。"
               "注意：没检出目标的图片不会有 txt，最终划分时将被跳过。")
        lay.addWidget(mk_label(f, tip, "muted", word_wrap=True))
        lay.addStretch(1)
        self.nb.addTab(self._wrap_scroll(f), STEP_TITLES[4])

    def refresh_best_pt(self):
        root = self.p_root()
        if not root or not os.path.isdir(root):
            msg_error(self, "提示", "请先填写正确的项目根目录")
            return
        selected = self.cb_weights.currentText().strip()
        pts = core.collect_best_pt(root)
        self.cb_weights.blockSignals(True)
        self.cb_weights.clear()
        self.cb_weights.addItems(pts)
        if selected and selected not in pts:
            self.cb_weights.setCurrentIndex(-1)
            self.cb_weights.setEditText(selected)
        elif selected:
            self.cb_weights.setCurrentIndex(pts.index(selected))
        if pts:
            self.log(f"发现 {len(pts)} 个 best.pt；保留已选权重。")
        else:
            self.log("[注意] 项目根下没有发现 best.pt，可直接选择任意本地权重。")
        self.cb_weights.blockSignals(False)

    def open_predict_dir(self):
        root = self.require_root()
        if root is None:
            return
        d = getattr(self, "_last_predict_dir", "")
        try:
            in_project = bool(d) and os.path.commonpath(
                [os.path.abspath(d), os.path.abspath(root)]) == os.path.abspath(root)
        except ValueError:
            in_project = False
        if not in_project:
            d = os.path.join(root, "predict_out", "predict1")
        if not os.path.isdir(d):
            msg_info(self, "提示", f"还没有预测输出:\n{d}")
            return
        os.startfile(d)

    def _browse_file(self, ed):
        p, _ = QFileDialog.getOpenFileName(
            self, "选择权重文件", ed.text() if isinstance(ed, QLineEdit) else "",
            "PyTorch权重 (*.pt);;所有文件 (*.*)")
        if p and isinstance(ed, QLineEdit):
            ed.setText(str(Path(p).resolve()))

    def on_predict(self):
        if self._light_busy or self.runner.is_running:
            return
        root = self.require_root()
        if root is None:
            return
        if not self.validate_python_exe():
            return
        weights = self.cb_weights.currentText().strip()
        if not weights:
            msg_error(self, "请选择权重", "点「选择权重」浏览任意目录的 .pt，或点「搜索项目」查找 best.pt。")
            return
        try:
            weights = task_jobs.local_model_path(weights)
        except core.JobError as exc:
            msg_error(self, "权重文件不可用", str(exc))
            return
        source = os.path.join(root, "images_all")
        if not core.list_images(source):
            msg_error(self, "错误", f"没有待预测图片:\n{source}")
            return
        rest = os.path.join(root, "rest_labels")
        if os.path.isdir(rest) and any(
                f.lower().endswith((".txt", ".json", ".xml")) and f != "classes.txt"
                for f in os.listdir(rest)):
            if not msg_yesno(
                    self, "确认重新预测",
                    "已有预测或微调标注。新预测将替换本批图片的标签，旧 TXT/JSON/XML 自动归档。\n"
                    "没检出的图片不会沿用旧标签。继续预测？"):
                return
        predict_project = os.path.join(root, "predict_out")
        conf = float(self.sp_conf.value())
        self.save_config_from_widgets()
        self.status_label.setText("正在预测…")
        self.set_busy(True, "predict")
        self.log(f"▶ 开始预测: {source} (conf={conf})")
        self.runner.start(
            [self.cfg["python_exe"], os.path.join(APP_DIR, "task_jobs.py"),
             "--job", "predict", "--weights", weights, "--source", source,
             "--conf", str(conf),
             "--project", predict_project],
            on_done=lambda: self._after_predict(root))

    def _after_predict(self, root):
        self._last_predict_dir = self._last_save_dir
        src_labels = os.path.join(self._last_predict_dir, "labels")
        dst = os.path.join(root, "rest_labels")
        names = core.read_classes(os.path.join(root, "dataset", "classes.txt"))
        report = annotation_io.import_predictions(os.path.join(root, "images_all"), src_labels, dst, names)
        self.log(f"✔ 已回填 {report['copied']} 个预测 TXT → {dst}")
        if report["polygons"]:
            self.log("SEG 预测包含多边形，请在③选择 Labelme 后进入⑥微调")
        if report["archived"]:
            self.log(f"旧标注已归档，可恢复: {report['archive']}")
        self._report_label_quality(root)
        # 步骤条按 rest_labels 推断⑤完成，收尾复制后必须再刷新一次
        self.refresh_workflow_steps()

    def _fill_metric_cards(self, stats):
        """质量报告指标卡片（大数字+胶囊徽标），主题切换时按 palette 重建"""
        if not getattr(self, "qf_group", None):
            return
        while self.qf_lay.count():
            item = self.qf_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        ratio = float(stats.get("empty_ratio", 0.0))
        tone = "accent" if ratio < 0.25 else "warn"
        try:
            warn = float(self.sp_empty_warn.value())
        except Exception:
            warn = 0.3
        cards = [
            ("剩余图片", stats.get("n_images", 0), None, "normal"),
            ("有框", stats.get("n_with_box", 0), None, "accent"),
            ("空标签", stats.get("n_empty_label", 0), None, "normal"),
            ("缺标签", stats.get("n_missing_label", 0), None, "normal"),
            ("框总数", stats.get("n_boxes", 0), None, "normal"),
            ("空/缺比例", f"{ratio * 100:.1f}%", f"阈值 {warn * 100:.0f}%", tone),
        ]
        for label, value, badge, t in cards:
            self.qf_lay.addWidget(
                qt_theme.metric_card(self.pal, label, value, badge, t))
        self.qf_group.show()

    def _report_label_quality(self, root):
        """步骤⑤ 预测质量报告：统计 images_all + rest_labels"""
        imgs = os.path.join(root, "images_all")
        lbls = os.path.join(root, "rest_labels")
        try:
            stats = core.analyze_label_quality(imgs, lbls)
        except Exception as e:
            self.log(f"[警告] 标签质量统计失败: {e}", error=True)
            return None
        self._last_label_stats = stats
        self._fill_metric_cards(stats)
        ratio = stats["empty_ratio"]
        self.log("—— 预测标签质量报告 ——")
        self.log(
            f"剩余图片 {stats['n_images']} ｜ 有框 {stats['n_with_box']} ｜ "
            f"空标签 {stats['n_empty_label']} ｜ 缺标签 {stats['n_missing_label']} ｜ "
            f"框总数 {stats['n_boxes']}")
        self.log(
            f"空/缺比例: {ratio*100:.1f}% ｜ 有框图平均框数: {stats['avg_boxes']:.2f}")
        if stats["n_images"] == 0:
            self.log("[警告] images_all 无图片，无法评估标签质量", error=True)
        elif ratio >= 0.5:
            self.log(
                "[警告] 超过一半图片无有效框，建议降低 conf 重预测或用 labelImg 人工补标后再划分",
                error=True)
        elif ratio >= 0.25:
            self.log("[提示] 无有效框比例偏高，划分前建议抽查 rest_labels")
        else:
            self.log("[提示] 标签覆盖尚可；仍建议抽检后再进入步骤⑥")
        return stats

    # ---------- 页签⑥ 微调+最终划分 ---------- #

    def _build_tab6(self):
        f = QWidget()
        lay = QVBoxLayout(f)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.addWidget(self._make_annotation_source_panel("tab6", "微调数据来源"))
        lf = QGroupBox("第1步: 用所选标注软件微调（③可选择 labelImg / Labelme）")
        gl = QHBoxLayout(lf)
        self.btn_lbl_rest = make_btn(lf, "打开 rest 标注 ▶", "primary",
                                     self.on_labelimg_rest)
        gl.addWidget(self.btn_lbl_rest)
        self.start_buttons.append(self.btn_lbl_rest)
        gl.addWidget(mk_label(
            lf, "（加载 images_all 图片 + rest_labels 标签）", "muted"))
        gl.addStretch(1)
        self._annotation_vars["tab6"]["project_frame"] = lf
        lay.addWidget(lf)

        lf2 = QGroupBox("第2步: 最终划分（复制模式，原件不动）")
        self._final_split_group = lf2
        g2 = QVBoxLayout(lf2)

        row = QHBoxLayout()
        row.addWidget(QLabel("train 比例:"))
        self.sp_rtrain = QDoubleSpinBox()
        self.sp_rtrain.setRange(0.1, 0.9)
        self.sp_rtrain.setSingleStep(0.05)
        self.sp_rtrain.setDecimals(2)
        self.sp_rtrain.setValue(0.7)
        row.addWidget(self.sp_rtrain)
        row.addWidget(QLabel("val 比例:"))
        self.sp_rval = QDoubleSpinBox()
        self.sp_rval.setRange(0.05, 0.5)
        self.sp_rval.setSingleStep(0.05)
        self.sp_rval.setDecimals(2)
        self.sp_rval.setValue(0.2)
        row.addWidget(self.sp_rval)
        row.addWidget(QLabel("test = 余数"))
        row.addStretch(1)
        g2.addLayout(row)

        bg_row = QHBoxLayout()
        self.ck_empty_bg = QCheckBox("无检出图片当背景图纳入（生成空标签）")
        bg_row.addWidget(self.ck_empty_bg)
        bg_row.addWidget(mk_label(
            lf2, "⚠ 风险: 若图中实际有目标但漏检，会被教成背景", "warn"))
        bg_row.addStretch(1)
        g2.addLayout(bg_row)

        ew_row = QHBoxLayout()
        ew_row.addWidget(QLabel("空/缺标签警告阈值:"))
        self.sp_empty_warn = QDoubleSpinBox()
        self.sp_empty_warn.setRange(0.05, 0.95)
        self.sp_empty_warn.setSingleStep(0.05)
        self.sp_empty_warn.setDecimals(2)
        self.sp_empty_warn.setValue(0.3)
        ew_row.addWidget(self.sp_empty_warn)
        ew_row.addWidget(mk_label(
            lf2, "(空+缺标签比例 ≥ 此值时，划分前二次确认)", "muted"))
        ew_row.addStretch(1)
        g2.addLayout(ew_row)
        lay.addWidget(lf2)

        self.lb_preview6 = mk_label(f, "", "info", word_wrap=True)
        lay.addWidget(self.lb_preview6)
        self.sp_rtrain.valueChanged.connect(self._update_preview6)
        self.sp_rval.valueChanged.connect(self._update_preview6)

        bf = QHBoxLayout()
        self.btn_split = make_btn(f, "执行最终划分 ▶", "primary",
                                  self.on_final_split)
        bf.addWidget(self.btn_split)
        self.start_buttons.append(self.btn_split)
        bf.addStretch(1)
        bf.addWidget(make_btn(f, "打开 final_dataset",
                              on_click=self.open_final_dir))
        lay.addLayout(bf)

        tip = ("说明：将 images_all + rest_labels 的配对样本复制划分为 "
               "<项目根>/final_dataset/{images,labels}/{train,val,test}。\n"
               "无标签的图片将被跳过并列出清单；比例之和必须 ≤ 100%。"
               "完成后进入步骤⑦二次训练。")
        lay.addWidget(mk_label(f, tip, "muted", word_wrap=True))
        lay.addStretch(1)
        self.nb.addTab(self._wrap_scroll(f), STEP_TITLES[5])

    def on_labelimg_rest(self):
        if self._annotation_is_external("tab6"):
            self.on_external_annotation("tab6")
            return
        root = self.require_root()
        if root is None:
            return
        img_dir = os.path.join(root, "images_all")
        lbl_dir = os.path.join(root, "rest_labels")
        classes_txt = os.path.join(root, "dataset", "classes.txt")
        if not os.path.isdir(img_dir):
            msg_error(self, "错误", f"图片目录不存在:\n{img_dir}")
            return
        if not os.path.isfile(classes_txt):
            msg_error(self, "错误", f"找不到 classes.txt:\n{classes_txt}\n\n"
                                    "请先完成步骤②")
            return
        os.makedirs(lbl_dir, exist_ok=True)
        self._launch_labelimg(img_dir, lbl_dir, classes_txt, "rest微调")

    def on_final_split(self):
        if self._light_busy or self.runner.is_running:
            return
        if self._annotation_is_external("tab6"):
            msg_error(self, "外部标注不参与最终划分",
                      "当前只微调外部目录。请在④/⑦选择外部数据集训练；若要划分项目 images_all + rest_labels，请切回当前项目工作流。")
            return
        root = self.require_root()
        if root is None:
            return
        imgs = os.path.join(root, "images_all")
        lbls = os.path.join(root, "rest_labels")
        out = os.path.join(root, "final_dataset")
        try:
            names = core.read_classes(os.path.join(root, "dataset", "classes.txt"))
            annotation_io.sync_yolo_labels(imgs, lbls, names)
        except annotation_io.AnnotationError as exc:
            msg_error(self, "标注无法读取", str(exc))
            return
        rt, rv = float(self.sp_rtrain.value()), float(self.sp_rval.value())
        if rt <= 0 or rv <= 0 or rt + rv > 1.0 + 1e-9:
            msg_error(
                self, "错误",
                f"比例非法: train={rt:g} val={rv:g} test={1 - rt - rv:g}，"
                "两项都必须大于0且总和不超过100%")
            return
        pairs, missing = ([], [])
        if os.path.isdir(imgs):
            pairs, missing = core.pair_images_labels(imgs, lbls)
        if not pairs:
            msg_error(self, "错误", f"没有『图片+标签』配对:\n{imgs}\n\n"
                                    "请先完成步骤⑤预测得到 rest_labels")
            return
        # —— 标注质量防呆：划分前重算 stats ——
        empty_bg = bool(self.ck_empty_bg.isChecked())
        warn_ratio = min(0.95, max(0.05, float(self.sp_empty_warn.value())))
        try:
            q = core.analyze_label_quality(imgs, lbls)
        except Exception as e:
            q = None
            self.log(f"[警告] 划分前质量统计失败: {e}", error=True)
        if q:
            self._last_label_stats = q
            self.log(
                f"划分前质量: 图 {q['n_images']} 有框 {q['n_with_box']} "
                f"空 {q['n_empty_label']} 缺 {q['n_missing_label']} "
                f"比例 {q['empty_ratio']*100:.1f}% (阈值 {warn_ratio*100:.0f}%)")
            if q["n_images"] > 0 and q["n_with_box"] == 0 and not empty_bg:
                msg_error(
                    self, "无法划分",
                    f"没有任何带有效框的标签（有框=0，空+缺={q['n_empty_label']+q['n_missing_label']}）。\n"
                    f"请先步骤⑤预测/步骤⑥微调补齐标签；\n"
                    f"若确需全背景数据集，请勾选『无检出图片当背景图纳入』。")
                self.log("✘ 已拒绝划分：无有效框且未勾选 empty_bg", error=True)
                return
            if q["n_images"] > 0 and q["empty_ratio"] >= warn_ratio:
                if not msg_okcancel(
                        self, "标签质量警告",
                        f"空+缺标签比例 {q['empty_ratio']*100:.1f}% "
                        f"≥ 阈值 {warn_ratio*100:.0f}%\n\n"
                        f"图片 {q['n_images']} ｜ 有框 {q['n_with_box']} ｜ "
                        f"空标签 {q['n_empty_label']} ｜ 缺标签 {q['n_missing_label']}\n\n"
                        f"继续划分可能把大量漏检图当作背景/跳过，污染训练集。\n"
                        f"取消 = 返回预测/微调；确定 = 仍要划分\n"
                        f"（empty_bg={'开' if empty_bg else '关'}）"):
                    self.log("✘ 用户取消划分：标签质量未达阈值")
                    return
        total = len(pairs)
        tr = int(total * rt)
        va = int(total * rv)
        te = total - tr - va
        if not msg_yesno(
                self, "确认划分",
                f"共 {total} 个有效配对，将【复制】划分为:\n"
                f"  train {tr} / val {va} / test {te}\n"
                f"  另有 {len(missing)} 张无标签图片跳过\n"
                f"  原件不动，输出到 final_dataset/\n\n确定执行？"):
            return
        self.save_config_from_widgets()
        self.status_label.setText("正在最终划分…")
        self._light_busy = True
        self.set_busy(True)
        self.log(f"▶ 最终划分: {imgs} + {lbls} → {out} ({rt:g}/{rv:g}/余)"
                 + ("，无检出图当背景纳入" if empty_bg else ""))

        names = core.read_classes(os.path.join(root, "dataset", "classes.txt"))

        def work():
            code = 0
            core.log_hook = lambda m: self._call_ui(self.log, m)
            try:
                core.run_split(imgs, lbls, out, rt, rv, empty_bg=empty_bg,
                               class_names=names)
            except core.JobError as e:
                self._call_ui(self.log, f"JOB_ERROR: {e}", error=True)
                code = 2
            except Exception:
                import traceback
                self._call_ui(self.log, traceback.format_exc(), error=True)
                code = 1
            finally:
                core.log_hook = None
                self._call_ui(self._finish_light, code, "最终划分")

        threading.Thread(target=work, daemon=True).start()

    def open_final_dir(self):
        root = self.require_root()
        if root is None:
            return
        d = os.path.join(root, "final_dataset")
        if not os.path.isdir(d):
            msg_info(self, "提示", f"还没有最终数据集:\n{d}")
            return
        os.startfile(d)

    # ---------- JobRunner 回调 ---------- #

    def _on_job_line(self, line):
        if line.startswith("PROGRESS"):
            parts = line.split()
            try:
                cur, total = parts[1].split("/")
                self._set_progress("raw", float(cur), float(total), line)
            except (IndexError, ValueError):
                self.status_label.setText(line)
            return
        if line.startswith("SAVE_DIR:"):
            save_dir = line.split(":", 1)[1].strip()
            self._last_save_dir = save_dir
            # 记录到多模型对比批次中的当前模型
            if self._train_batch and self.runner.desc.startswith("训练 "):
                model = self.runner.desc.rsplit(" (", 1)[0][len("训练 "):].strip()
                for item in self._train_batch:
                    if item["model"] == model and not item["save_dir"]:
                        item["save_dir"] = save_dir
                        break
            return
        if "JOB_ERROR:" in line:
            self.log(line, error=True)
            return
        # 训练 epoch 进度：ultralytics 行形如 "  2/10     0.2G ..."
        if self._train_batch and self.runner.desc.startswith("训练 "):
            s = line.strip()
            if "/" in s:
                head = s.split()[0] if s.split() else ""
                if "/" in head:
                    a, _, b = head.partition("/")
                    if a.isdigit() and b.isdigit() and int(b) > 0 and int(a) >= 0:
                        model = self.runner.desc.rsplit(" (", 1)[0][len("训练 "):].strip()
                        self._set_progress(
                            "epoch", int(a), int(b),
                            f"训练 {model} · epoch {a}/{b}")
        self.log(line)

    def _on_job_exit(self, code):
        # —— 训练队列批次：记录完成情况，队列没空则继续（保持 busy）——
        if self._train_batch and self.runner.desc.startswith("训练 "):
            model = self.runner.desc.rsplit(" (", 1)[0][len("训练 "):].strip()
            for item in self._train_batch:
                if item["model"] == model and not item["ok"]:
                    item["ok"] = (code == 0)
                    item["elapsed"] = self.runner.last_elapsed
                    break
            if code == 0:
                self.log(f"✔ {model} 训练完成 ({self.runner.last_elapsed:.1f}s)")
            else:
                self.log(f"✘ {model} 训练{'被停止' if self.runner.stopped_by_user else '失败'}"
                         f" (exit={code})", error=True)
            if self.runner.pending:
                nxt = self.runner.pending[0][1]
                pos = self.runner.queue_len
                total = len(self._train_batch)
                self.status_label.setText(f"训练中 {nxt} ({pos}/{total})")
                self.log(f"队列中下一个: {nxt} ({pos}/{total})")
                self._set_progress("reset", 0, 0)
                return   # 队列继续，按钮保持禁用

        # —— 常规任务 / 批次结束 ——
        self.set_busy(False)
        self._set_progress("reset", 0, 0)
        self.status_label.setText("空闲")
        self.refresh_workflow_steps()
        if code == 0:
            self.log("✔ 任务完成")
            hook = getattr(self.runner, "_on_done", None)
            if hook:
                try:
                    hook()
                except Exception as e:
                    self.log(f"[警告] 收尾操作出错: {e}", error=True)
            if self._last_save_dir:
                self.log(f"产物目录: {self._last_save_dir}")
        else:
            reason = "被用户停止" if self.runner.stopped_by_user else \
                     f"失败 (exit={code})"
            self.log(f"✘ 任务{reason}", error=True)

        # 多模型批次全部结束 → 输出对比汇总
        if self._train_batch:
            self._print_training_summary()
            self._train_batch = None
            self._batch_running = False

    # ---------- 关闭保护 ---------- #

    def closeEvent(self, event):
        if self.classic_page.is_running:
            if msg_okcancel(self, "传统机器学习任务运行中", "停止当前任务并退出？\n已保存的 VOC 和完整结果保留，未保存的框会丢弃。"):
                self.classic_page.stop()
                def finish_classic_close():
                    if self.classic_page.is_running:
                        QTimer.singleShot(100, finish_classic_close)
                    else:
                        self.close()
                QTimer.singleShot(100, finish_classic_close)
            event.ignore()
            return
        if self.live_page.is_running:
            if msg_okcancel(self, "检测运行中", "停止模型加载/检测并退出？\n已保存的事件会保留。"):
                self.live_page.stop()
                # 等待有界停止完成再退出，避免留下摄像头/推理进程。
                def finish_close():
                    if self.live_page.is_running:
                        QTimer.singleShot(100, finish_close)
                    else:
                        self.close()
                QTimer.singleShot(100, finish_close)
            event.ignore()
            return
        if self._light_busy:
            msg_info(self, "请先完成当前操作", "外部标注请先保存并关闭；转换/划分请等待结束，再退出工具。")
            event.ignore()
            return
        if self.runner.is_running:
            if not msg_okcancel(
                    self, "任务运行中", "后台任务还在运行，确定退出？\n"
                                        "(退出会终止当前任务进程)"):
                event.ignore()
                return
            self.runner.stop()
        self.save_config_from_widgets()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")   # 与 QSS 配合最稳（下拉箭头/复选框渲染一致）
    app.setApplicationName(APP_TITLE)
    win = App()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
