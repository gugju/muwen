# YOLO 数据集工具箱 (YOLO Dataset Toolkit)

> 一站式 YOLO 检测数据集制作与训练 GUI 工具 —— 从视频到模型的完整闭环

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![GUI](https://img.shields.io/badge/GUI-PySide6%20Qt-009688)
![Framework](https://img.shields.io/badge/ultralytics-8.4-7B1FA2)
![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11-blue)
![Version](https://img.shields.io/badge/Version-7.4-brightgreen)

一个覆盖 **视频抽帧 → 数据划分 → 标注 → 训练 → 半自动预标注 → 微调 → 最终划分 → 二次训练** 完整流程的图形化工具。适合需要反复制作和训练 YOLO 检测数据集的算法工程师，无需手写脚本、手动改路径。

**7.4（2026-12-30）** 整合 7.2 的可选 PyO3 扩展、7.3 的并行文件校验和 7.4 的 YOLO 数值解析、缩略图磁盘缓存。未安装扩展时自动沿用 Python。

**7.1（2026-12-30）** 只在发送预览时编码，保留末帧和原始事件截图。扫描复用校验过的图片尺寸，新增合成数据性能测试。

**7.0（2026-12-30）** 项目、数据集、七步工作流、模型应用、传统学习、训练监控、部署与 Web 管理采用统一配色。训练历史区分远程训练，结果对比窗口随主题变化。[界面与快捷键](docs/ui-guide.md)

**6.5（2026-12-30）** 训练监控新增四项指标卡、曲线悬停读数与双色实虚线对比。部署页展示导出规格，Web 管理端可切换六种外观和验证指标。

**6.4（2026-12-30）** 标注编辑器支持 F11 全屏、数字键选工具、隐藏标注、目标列表与画布联动。模型应用和传统学习支持专注预览，视频控制栏独立于图像区域。

**6.3（2026-12-30）** 七步工作流显示完成进度，常用操作移到标题栏，训练配置分为数据、模型与参数。数据集采用自适应瀑布流，支持右侧样本属性、本页批量选择和选中目标计数。

**6.2（2026-12-30）** 单行项目栏、分组导航、项目封面、待办统计与可筛选的全局日志，支持折叠侧栏。

**6.1（2026-12-30）** 石墨蓝、雾白青、暮色紫、暖纸白、高对比与跟随系统共用一套配色定义。保留已有主题 ID，区分主操作、选择、完成、警告和失败状态。

**6.0（2026-12-28）** 新增「部署与远程」，可将可信 .pt 权重导出为 ONNX 或 TorchScript，验证后生成推理脚本和清单。可选 Web 管理页允许查看实验、跟踪曲线、复用桌面指定的成功实验并停止本次远程训练。默认关闭，跨机器通过 SSH 转发。[使用指南](docs/deployment.md)

**5.3（2026-12-28）** 模型自动标注记录单图最低置信度。在数据集页导入副本，按「待复核」从低到高排查，未知分数排在最后。Qt 编辑器支持矩形、多边形、调整顶点、撤销重做和换图自动保存。保存即复核，空标签表示背景，旧标签自动备份。复核完成后可创建版本并送往训练。

**5.2（2026-12-28）** 训练控制台接收逐轮指标，绘制损失、mAP、精确率和召回率，显示预计剩余时间与可用的 GPU 指标。支持训练参数预设、历史曲线叠加和参数差异。

**5.1（2026-12-28）** 数据集页可拖入目录，分页查看带标注的缩略图，按状态、类别与划分筛选，检查重复和异常，导入副本、导出选中图片或创建完整只读版本。

**5.0（2026-12-28）** 新增项目首页、最近项目、进度概览与可折叠左侧导航。保留七步向导，可从首页直接进入外部数据训练和模型应用。

**4.4（2026-12-27）** 在顶部选择「训练历史」，按项目查看④/⑦各模型的训练参数、耗时、末轮 mAP 和结果目录。选中成功记录后，可打开诊断，或点「用于⑤预测」带入 best.pt。切换项目和选权重不会启动预测。

每个项目最多展示最近 200 条记录。应用从本版起记录经界面提交的 YOLO 训练，旧结果仍可在④/⑦点「分析训练结果…」选择 results.csv。若程序异常中断或另一窗口仍在训练，原记录显示「其他会话 · 待核实」。退出时选择停止，会一并取消排队模型。

项目目录和历史记录保存在 config.json 旁的 projects.sqlite3，包含本机文件路径。备份时请关闭软件后同时复制这两个文件，数据集、权重和结果目录需要另行备份。数据库不可用时日志会提示，仍可训练。

**4.3（2026-12-27）** 训练页使用单排步骤导航，④/⑦操作固定在底部。右下角可展开日志，发生错误时自动展开。项目统计在后台刷新，③显示训练集和验证集的标注配对进度。若在资源管理器中更换文件，点击「刷新状态」。

⑥预览与确认显示同一组划分数量。缺标签图片默认跳过，勾选背景图后只在输出副本中补空 TXT。请先核对确实没有目标，避免把漏检图片当成背景。

**4.2（2026-12-08）**：④/⑦可对平铺的外部标注一键生成划分副本，④/⑤/⑦可选择其他目录的本地权重；YOLO 训练后生成[离线诊断与参数建议](docs/training-analysis.md)。版本变化见 [更新日志](CHANGELOG.md)。

7.4 技术文档：[中文版](TECH_DOC.zh-CN.md) · [English](TECH_DOC.en.md)（部署、架构、数据/进程协议、算法与验证边界）。

技术选型：[YOLO、传统 OpenCV 与融合方案优缺点对比报告](docs/yolo-opencv-comparison-report.zh-CN.md)（含融合设计、风险与公平验证方案，非横向实测成绩）。

当前 Qt 版支持在③选择 **labelImg / Labelme**，并在④/⑦选择 **目标检测 / 实例分割 SEG**。
标注可在 YOLO 检测 TXT、YOLO SEG TXT、VOC XML、Labelme JSON 之间转换；矩形不能自动补成真实分割轮廓。
详细操作及限制见 [标注与训练任务指南](docs/annotation-workflow.md)。

④/⑦也可直接选择「外部已标注数据集」，分别指定图片、标签和类别文件，无需先走①～③。已有划分可直接训练；未划分数据可点「一键划分副本」后直接使用，原数据不变。见 [外部数据集使用指南](docs/external-dataset.md)。

③/⑥也支持选择外部图片、标签和类别文件，使用 labelImg / Labelme 微调已有框或轮廓。启动前确认保存位置并备份原标签，编辑关闭后自动读取结果；见 [外部标注微调指南](docs/external-annotation.md)。

左侧「模型应用」工作区：加载本地检测/SEG模型，对 USB 摄像头或本地视频显示当前数量，并按所选类别的出现事件保存截图/JSON。不是累计计数或个体跟踪；详细操作与验证边界见 [实时检测指南](docs/live-detection.md)。

「模型应用」也支持单张图片 / 图片文件夹自动标注，独立保存 YOLO 标签、类别表与预览，可转到③/⑥人工微调。操作与输出说明见 [图片自动标注指南](docs/image-annotations.md)。

新增「OpenCV 人工画框」试验入口：不加载模型，在独立 OpenCV 窗口画框、移动、缩放、删除、撤销和切换类别，可仅读取已有检测框。**此 OpenCV 试验入口不保存标签或预览，退出后编辑丢弃**；见 [OpenCV 人工画框指南](docs/opencv-manual-annotations.md)。

左侧「传统机器学习」工作区，支持 **整图分类（类别文件夹）** 和 **目标定位＋分类（Pascal VOC XML）**：HOG＋HSV 颜色特征、OpenCV 线性 SVM，定位使用多尺度滑窗与 NMS。可直接打开人工画框窗口按 S 保存 VOC；训练模型和预测结果另存，原 YOLO 流程保留。详见 [传统机器学习使用指南](docs/classic-ml.md)。这是针对用户样本训练的第一版，不是通用物体识别或实时检测的准确率保证。

## 特性

- 🖥️ **图形界面**：PySide6/Qt，七步训练、五套配色与跟随系统，窗口三档自适应，主动作/停止按钮分色
- 🏷️ **可选外部标注软件**：labelImg 标矩形框；Labelme 标矩形或多边形，保存关闭后自动读取结果
- 🔀 **任务与格式选择**：训练时选择检测 / SEG，模型按任务切换并分别记忆；训练数据另存副本，原标注保留
- 📂 **外部数据集**：图片/标签目录独立选择，自动识别 YAML/TXT 类别，开训前检查配对；保留现有 train/val 划分，原文件不改动
- ✏️ **外部标注微调**：③/⑥选择具体图片/标签文件夹，直接打开已有框；自动备份、保存同步，平铺目录和独立标签路径均支持
- 📹 **视频抽帧**：按每秒 N 帧采样，支持**相似帧去重**（跳过几乎相同的帧，减少重复标注量），自动处理中文文件名/路径
- 🏷️ **半自动标注**：先用少量数据训练初版模型，再自动预测剩余图片生成标注框，人工只需微调
- 🤖 **一键训练**：**多模型排队对比训练**（勾选多个模型顺序训练，结束后自动输出 mAP 对比汇总表）；训练参数图形化配置——基础参数（epochs/imgsz/batch 等）+ **高级选项**（点开可调学习率 lr0/lrf、数据增强 mosaic/fliplr/degrees、权重衰减、cos_lr、device、seed，每个参数带 **❓ 悬停详细中文介绍**，留空用默认值）；后台子进程运行，可随时停止
- 🗂️ **数据集管理**：20% 抽取、70/30、70/20/10 划分自动完成；**无检出图片可选当背景图纳入**（提升精确率）；防呆设计防误操作
- 💾 **参数记忆**：所有路径与参数自动保存，项目根目录记住最近 5 个，下次打开不用重填
- 📊 **数量实时预览**：设置比例时立即显示预计张数
- 🌏 **中文路径安全**：解决 OpenCV 在 Windows 中文路径下静默失败的问题

## 工作流

```
①视频抽帧 → ②抽取20% → ③labelImg标注 → ④第一次训练
     ↓
⑤预测剩余80%生成标签 → ⑥微调+最终划分(70/20/10) → ⑦第二次训练
```

## 快速开始

新配置默认石墨蓝，已有配置保留主题选择。请保留 web_console/themes.json。见[工作台与快捷键](docs/ui-guide.md)。

### 环境要求

- Windows 10/11
- Python 3.11（需有 NVIDIA GPU 训练才快）

### 安装

```bash
# 1. 创建 conda 环境
conda create -n yolo python=3.11 -y
conda activate yolo

# 2. 安装依赖
pip install -r requirements.txt

# 可选，在训练环境安装 ONNX 导出与验证组件
pip install -r requirements-onnx.txt

# 3. 安装所需标注工具（建议独立环境，避免 Qt 依赖冲突）
conda create -n labelimg python=3.11 -y
conda activate labelimg
python -m pip install labelImg==1.8.6
# 在本仓库根目录检查；提示待修复时按指南执行 --apply
python patch_labelimg_local.py --check
# 如需多边形，请另在合适的独立环境安装：pip install labelme
```

### 运行

```bash
# 方式一：双击 启动工具.bat（自动探测 python 环境，无需配置）
# 方式二：命令行
conda activate yolo
python yolo_tool.py
```

> 环境由客户自行准备。启动器先检查 GUI 所需的 PySide6 / Pillow，缺失时给出安装指引。
> 在③可以选择训练 Python、标注软件及其路径；GUI 环境和训练环境可分别配置。
> 新装 labelImg 1.8.6 如遇中文类别、滚轮或画框闪退，请先查看 [labelImg 兼容补丁](docs/external-annotation.md#labelimg-兼容修复)。
> GPU 训练请先按 PyTorch 官网安装匹配显卡/驱动的版本，工具不会自动安装。
>
> ⚠️ 当前 GUI 的训练/预测任务禁止隐式下载或安装。预训练权重需提前下载到工具目录，或用「浏览」选择本地文件。
> GPU AMP 检查需要完整的本地 yolo26n.pt。安装指引链接需网络访问，但数据处理、转换和本地训练不依赖联网。

### 使用步骤

1. 顶部选择**项目根目录**（空文件夹，所有产物自动组织在其下）
2. 页签① 选视频文件夹 → 设置每秒帧数 → 抽帧
3. 页签② 设置抽取比例/类别名 → 执行抽取（自动生成 train/val 和 classes.txt）
4. 页签③ 选择 labelImg / Labelme，标注 train / val 图片，保存并关闭外部软件
5. 页签④ 选择检测 / SEG 任务及对应模型与参数 → 开始第一次训练
6. 页签⑤ 刷新选择 best.pt → 预测剩余图片（txt 自动回填）
7. 页签⑥ 用所选软件微调（多边形必须用 Labelme）→ 最终划分（70/20/10 复制模式）
8. 页签⑦ 再选择检测 / SEG，对最终数据集进行第二次训练

## 项目结构

```
├── yolo_tool.py        # GUI 主程序（PySide6/Qt，7页签）
├── app_config.py       # JSON 设置与旧配置迁移
├── task_manager.py     # 工作区互斥、停止入口与子进程队列
├── training_batch.py   # 训练参数快照、批次状态、指标与 CSV
├── project_store.py    # SQLite 项目和训练历史
├── history_dialog.py   # 历史查询、诊断与权重复用
├── workflow_status.py  # 后台扫描项目、统计图片与标注配对进度
├── tool_core.py        # 核心逻辑层（抽帧/划分/训练/预测，可独立命令行使用）
├── annotation_io.py    # 检测/SEG标注转换、校验、训练副本
├── dataset_sources.py  # 外部图片/标签路径和类别文件只读解析
├── editor_sources.py   # 外部标注微调校验、修改前快照、编辑准备与同步
├── annotation_tools.py # labelImg / Labelme 路径与启动适配
├── patch_labelimg_local.py # labelImg 1.8.6 兼容性检查 / 手动应用
├── annotation_dialogs.py # Qt 转换窗口与环境指引
├── task_jobs.py        # 新检测/SEG训练及预测入口
├── environment_check.py # 固定盘/Conda/venv发现、依赖/GPU/权重体检
├── environment_probe.py # 隔离子进程读取包版本与运行检查
├── environment_dialog.py # Qt 环境选择与体检报告
├── live_page.py        # 模型应用/实时检测 Qt 工作区
├── live_worker.py      # 独立环境中的模型加载、USB/视频推理及停止协议
├── image_annotations.py # 单图/文件夹自动标注、原编号导出、进度和独立输出
├── live_events.py      # 当前帧数量、出现事件规则与原子留档
├── qt_theme.py         # Qt 主题和图标
├── web_console/        # 浏览器控制台和桌面共用主题表，运行时需要保留
├── studio.py           # 项目概览与导航
├── qt_charts.py        # 检测框/轮廓训练指标对比
├── launch_tool.ps1     # 客户环境检查与启动
├── 启动工具.bat         # Windows 一键启动脚本
├── TECH_DOC.zh-CN.md   # 7.4 中文技术文档
├── TECH_DOC.en.md      # 7.4 English technical documentation
├── TECH_DOC.md         # 保留历史交接记录，链接现行中英技术文档
├── requirements.txt    # Python 依赖
└── config.json         # 运行时自动生成（路径/参数记忆）
```

## 技术架构

GUI（Qt 主线程）负责交互；抽帧/训练走 JobRunner 子进程，模型应用与传统机器学习走 QProcess 子进程。转换/同步通过工作线程、队列回到 Qt 主线程。详见 [中文技术文档](TECH_DOC.zh-CN.md) / [English technical documentation](TECH_DOC.en.md)。

## 目录产物约定

以项目根 `P:\` 为例，工具自动创建：

```
P:\
├── images_all/       # 抽帧输出（剩余图片供预测）
├── dataset/          # 手工标注集（20%）
├── rest_labels/      # 预测标签回填
├── final_dataset/    # 最终数据集（70/20/10）
├── predict_out/      # 预测可视化输出
├── training_data/    # 各任务的训练副本（图片/标签复制，需预留磁盘空间）
├── annotation_exports/ # 格式转换另存产物
└── result/           # 训练 runs（best.pt 等）
```

## 常见问题

| 问题 | 解决 |
|---|---|
| 本地模型不存在 | 先下载完整权重，再拷入工具目录或浏览选择；不会自动下载 |
| 标注软件打不开 | 在③选择软件，点「自动定位所选标注软件」；缺失时查看安装指引 |
| 环境不在常见位置 | ③点「环境自动识别与体检…」，补充扫描目录；选择候选后体检、应用 |
| SEG 提示只有检测框 | 用 Labelme 补画真实多边形，不能从矩形恢复真实轮廓 |
| 显存不足 | 调小 batch 或 imgsz |
| 运行产物误删 | config.json 会自动备份（.bak） |

③新增环境体检可发现不同盘的 Python、Conda、venv 与标注启动器，读取包版本、实际加载训练依赖、测试 CUDA 运算，并检查④/⑦所选本地权重。扫描/体检不改路径；只有点击「应用所选路径」才保存。支持取消与复制报告，不自动安装或下载。详见 [环境体检指南](docs/environment-check.md)。

## 许可证

[MIT](LICENSE)

## 致谢

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [labelImg](https://github.com/HumanSignal/labelImg)
