"""Existing v2 JSON preferences and legacy migration."""
import json
import os
import shutil

import tool_core as core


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


class Config:
    def __init__(self, path):
        self.path = str(path)
        self.data = json.loads(json.dumps(DEFAULT_CONFIG))  # 深拷贝默认值
        self.load()

    def load(self):
        if not os.path.isfile(self.path):
            self.auto_detect()   # 全新机器：默认值空白，自动探测环境
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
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
                shutil.copy2(self.path, self.path + ".bak")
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
            with open(self.path, "w", encoding="utf-8") as f:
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
