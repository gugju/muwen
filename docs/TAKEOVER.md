---
feature: yolo-dataset-toolkit-takeover
status: delivered
updated: 2026-09-18
branch: mimo/takeover
commits: 15d91df..15d91df
---

# YOLO 数据集工具箱 · 接手说明

## Report

**What was built** — 接手工作区，尚未改功能代码。

本分支从原仓库 `D:\00software\新建文件夹 (2)`（origin: `https://github.com/gugju/muwen.git`，main @ `15d91df`）本地 clone 而来，落在：

`D:\00software\mimo\yolo train\yolo-dataset-toolkit`

分支：`mimo/takeover`。原目录与 origin/main **保持不变**。本地补齐了未入库的预训练权重（`.pt` 被 gitignore）。

**Verification** — 2026-09-18：

| 命令 | 结果 |
|------|------|
| `python -m py_compile tool_core.py yolo_tool.py` | PASS |
| `ast.parse` 两份源码 | PASS |
| conda `yolo`：ultralytics 8.4.49 / cv2 4.11.0 / torch CUDA True | PASS |
| 权重文件 yolov8n/s、yolo11n、yolo26n 已在工具目录 | PASS |

**Journey log**

- 本机训练材料一度散落在 ultralytics-8.4.67 与多个 Roboflow 数据集目录；真正成体系的训练项目是本 GUI 工具箱。
- 工作区根目录 `D:\00software\mimo\yolo train` 另有一份早期脚本/配置归档（独立 git，分支同名 `mimo/takeover`），与本工具箱仓库相互独立。
- `.pt` / `config.json` 刻意不入库；换机部署见 TECH_DOC §11。

---

## [S1] Problem

用户要求从其 git 中定位 YOLO 数据集训练项目并「接手」：原项目不变，在指定目录以 agent 分支工作。

## [S2] Design

- 源项目：YOLO Dataset Toolkit v3.1（7 提交，github.com/gugju/muwen）
- 接手方式：本地 `git clone` → 工作区 `yolo-dataset-toolkit` → 新分支 `mimo/takeover`
- 不改动原路径、不向 origin 推送、不改用户 global git config
- 功能改动需在本分支另行评审后再动

## [S3] Out of Scope

- 修改 GUI/训练逻辑
- 合并早期脚本归档与本工具箱
- 推送 GitHub / 开 PR
- 在原目录 `新建文件夹 (2)` 做任何写操作

## Tasks

- [x] T1: 确认源仓库与历史 — acceptance: remote/log 与 README 版本一致（covers: S2）
- [x] T2: clone 到工作区并建 mimo/takeover — acceptance: HEAD 在本分支，原仓库 status 仍 main（covers: S2）
- [x] T3: 补齐本地 .pt 权重 — acceptance: 工具目录存在 yolov8n/s、yolo11n、yolo26n（covers: S2）
- [x] T4: 环境与语法核验 — acceptance: py_compile + deps + CUDA 通过（covers: S2）
