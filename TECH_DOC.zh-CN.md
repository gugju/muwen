# 视觉数据标注与模型训练部署软件 V8.1.1 — 技术文档（中文）

软件版本：**8.1.1**；文档日期：2026-12-31；保留历史 `v4.1` 和 `v4.0` 标签。

面向部署、维护与二次开发。本文以当前 Qt 实现为准，不将旧 tkinter 描述视为现行架构。[English](TECH_DOC.en.md) · [使用说明](README.md) · [更新日志](CHANGELOG.md)。

product_info.py 统一提供名称和版本。桌面程序、Web 控制台与训练配置共用这份信息。桌面端的“关于”可复制版本信息，不读取项目数据。

## 1. 产品范围

| 工作区 | 功能 | 边界 |
|---|---|---|
| 训练工作流 | 抽帧、抽样、人工标注、YOLO 检测/SEG训练、预标注、微调、划分、二次训练 | 保留七步语义；可直接训练外部数据集 |
| 模型应用 | 本地可信 `.pt` 或平台 ONNX 部署包、USB/视频检测、类别事件留档、图片自动标注、内存画框 | 不跟踪身份，不接网络流 |
| 传统机器学习 | 类别文件夹分类，VOC XML 定位＋分类；HOG＋HSV＋SVM | 分类器/定位器分别训练，不是通用识别器 |

Qt 主线程更新控件，训练和 PT 推理由所选 Python 子进程运行，数据集扫描可加载 PyO3 扩展，视频 ONNX 推理通过独立 Rust 进程执行。任务入口互斥；多模型训练队列串行，不同时训练、推理和人工标注。

**v5.0** 新增项目首页、最近项目、进度概览与可折叠左侧导航。保留七步向导，可从首页直接进入外部数据训练和模型应用。

**v5.1** 数据集页可拖入目录，分页查看带标注的缩略图，按状态、类别与划分筛选，检查重复和异常，导入副本、导出选中图片或创建完整只读版本。

**v5.2** 训练控制台接收逐轮指标，绘制损失、mAP、精确率和召回率，显示预计剩余时间与可用的 GPU 指标。支持训练参数预设、历史曲线叠加和参数差异。

**v5.3** 模型自动标注记录单图最低置信度。在数据集页导入副本，按「待复核」从低到高排查，未知分数排在最后。Qt 编辑器支持矩形、多边形、调整顶点、撤销重做和换图自动保存。保存即复核，空标签表示背景，旧标签自动备份。复核完成后可创建版本并送往训练。

**v6.0** 新增「部署与远程」，可将可信 .pt 权重导出为 ONNX 或 TorchScript，验证后生成推理脚本和清单。可选 Web 管理页允许查看实验、跟踪曲线、复用桌面指定的成功实验并停止本次远程训练。默认关闭，跨机器通过 SSH 转发。[使用指南](docs/deployment.md)

**v6.1** 石墨蓝、雾白青、暮色紫、暖纸白、高对比与跟随系统共用一套配色定义。保留已有主题 ID，区分主操作、选择、完成、警告和失败状态。

**v6.2** 单行项目栏、分组导航、项目封面、待办统计与可筛选的全局日志，支持折叠侧栏。

**v6.3** 七步工作流显示完成进度，常用操作移到标题栏，训练配置分为数据、模型与参数。数据集采用自适应瀑布流，支持右侧样本属性、本页批量选择和选中目标计数。

**v6.4** 标注编辑器支持 F11 全屏、数字键选工具、隐藏标注、目标列表与画布联动。模型应用和传统学习支持专注预览，视频控制栏独立于图像区域。

**v6.5** 训练监控新增四项指标卡、曲线悬停读数与双色实虚线对比。部署页展示导出规格，Web 管理端可切换六种外观和验证指标。

**v7.0** 项目、数据集、七步工作流、模型应用、传统学习、训练监控、部署与 Web 管理采用统一配色。训练历史区分远程训练，结果对比窗口随主题变化。[界面与快捷键](docs/ui-guide.md)

**v7.1** 只在发送预览时编码，保留末帧和原始事件截图。扫描复用校验过的图片尺寸，新增合成数据性能测试。

**v7.4** 整合 7.2 的可选 PyO3 扩展、7.3 的并行文件校验和 7.4 的 YOLO 数值解析、缩略图磁盘缓存。未安装扩展时自动沿用 Python。

**v7.8** 整合 7.5 的 Rust 检测和分割推理、7.6 的实时视频管道、7.7 的 Windows 独立部署及 7.8 的设备切换与基准测试。

**v8.0** Python 保留 Qt、训练和标注。数据集页显示扫描引擎，ONNX 导出后可直接转到实时检测。独立部署、性能数据和回退方法见[混合架构说明](docs/native.md)。

**v8.1** ONNX 实时检测新增自动选卡、CPU、CUDA 和 TensorRT 选择。显示实际引擎与缓存状态，按模型、显卡、驱动 API 和运行库隔离缓存。

## 2. 环境与部署

Windows 10/11；推荐 Python 3.11。CPU 可运行 YOLO 与传统机器学习，较大的 YOLO 训练建议匹配硬件的 NVIDIA GPU/PyTorch。推荐基线不代表其他 Python/依赖组合已全部验收。

[requirements.txt](requirements.txt) 的下界为 ultralytics≥8.4.0、opencv-python≥4.8.0、numpy≥1.24、PySide6≥6.6、Pillow≥9.0、PyYAML≥6.0；这是范围而非锁定环境。

在仓库根目录手工准备并运行：

```powershell
conda create -n yolo python=3.11 -y
conda activate yolo
python -m pip install -r requirements.txt
pwsh -NoProfile -File launch_tool.ps1 -CheckOnly
python yolo_tool.py
```

GUI 需 PySide6/Pillow；YOLO 计算解释器需实际加载 torch/ultralytics；SVM 需 OpenCV/NumPy/Pillow。GUI 与计算 Python 可分开；labelImg/Labelme 建议各用独立环境。

labelImg 1.8.6 的中文 YOLO 类别表和 PyQt5 崩溃用 `patch_labelimg_local.py` 处理。使用标注环境的 Python；默认只检查，显式 `--apply` 才核验点位、备份并调整安装文件。工具箱不自动运行脚本。见[外部标注指南](docs/external-annotation.md#labelimg-兼容修复)。

双击 `启动工具.bat` 调用 `launch_tool.ps1` 检查并启动 GUI。③/模型应用可设置计算环境；体检有界扫描，点击“应用所选路径”才保存，任意深层目录可能需手工补充。

GUI 作业不自动安装/下载依赖或权重。提前准备可信本地 `.pt`，GPU AMP 检查还需工作目录内完整 `yolo26n.pt`。本地资源齐备后处理无需联网；旧 `tool_core.py` 独立 CLI 保留原行为，不适用上述 GUI 离线承诺。

## 3. 模块架构

```mermaid
flowchart TD
    A["yolo_tool.py：App / Qt 主线程"] --> B["JobRunner：Popen / 队列 / QTimer"]
    B --> C["tool_core.py：基础数据业务"]
    B --> D["task_jobs.py：检测 / SEG"]
    A --> E["live_page.py：QProcess"]
    E --> F["live_worker.py：模型 / 视频 / 图片"]
    F --> G["live_events.py / image_annotations.py"]
    A --> H["classic_page.py：QProcess"]
    H --> I["classic_worker.py / classic_ml.py：SVM"]
    E --> J["opencv_annotations.py：内存画框"]
    H --> K["opencv_annotations.py：VOC 保存"]
```

| 模块 | 职责 |
|---|---|
| `workflow_status.py` | 只读扫描项目文件，按 train/val 各自的同名标注统计配对，结果经主线程队列更新 |
| `yolo_tool.py` / `studio.py` | 项目概览、工作区导航与共享训练入口 |
| `library_page.py` / `dataset_library.py` / `native_editor.py` | 后台扫描、版本副本、标注与复核 |
| `monitor_page.py` / `epoch_metrics.py` | 训练事件、逐轮曲线和历史对比 |
| `deployment_page.py` / `deploy_worker.py` / `deploy_predict.py` | 桌面部署控制、独立导出验证和推理脚本 |
| `remote_server.py` / `web_console/` | 回环 HTTP 服务和浏览器控制台。Qt 定时读取限定指令，HTTP 线程只读取状态快照 |
| `app_config.py` | JSON 配置读写和旧版迁移 |
| `task_manager.py` | TaskManager 管理互斥和停止入口，JobRunner 串行派发子进程 |
| `training_batch.py` | 参数快照、按队列顺序匹配输出、末轮指标和 CSV |
| `project_store.py` / `history_dialog.py` | SQLite 项目与训练记录、历史选择及结果复用 |
| `tool_core.py` / `task_jobs.py` | 原抽帧/抽样/配对/划分；新检测/SEG入口及离线保护 |
| `annotation_io.py` | 标签校验、格式转换、统一几何、训练副本 |
| `dataset_sources.py` / `editor_sources.py` | 外部训练解析；外部编辑快照、准备与同步 |
| `external_split.py` / `training_analysis.py` | 只读检查与生成划分副本；YOLO 本地指标诊断、报告和参数建议 |
| `annotation_tools.py` / `annotation_dialogs.py` | 编辑器适配、转换窗口与安装指引 |
| `environment_check.py` / `environment_probe.py` / `environment_dialog.py` | 有界发现、隔离依赖/GPU检查、Qt报告 |
| `live_page.py` / `live_worker.py` / `live_events.py` | 当前推理入口、进程、出现规则与事件存储 |
| `image_annotations.py` / `opencv_annotations.py` | 图片自动标注；HighGUI人工框编辑 |
| `classic_page.py` / `classic_worker.py` / `classic_ml.py` | SVM工作区、协议、算法 |
| `classic_preprocessing.py` | 轻量参数契约、颜色/灰度分支与定位轮廓过滤；重型依赖延迟加载 |
| `qt_theme.py` / `qt_charts.py` | 五套配色、跟随系统、图标、检测/SEG训练指标对比。共享颜色表位于 web_console/themes.json |

`realtime_panel.py`、`realtime_job.py`、`realtime_core.py` 是未接入当前 GUI 的早期实现，其规则/存储结构不代表现行实时检测。`yolo_tool_tk.py` 和旧 `ui_*` 是历史留档。

### 本地训练历史与生命周期

每个窗口通过 TaskManager 管理一个前台任务。训练模型按提交顺序执行，启动失败或非零退出后继续下一项。主动停止将当前记录标为 stopped，其余排队项同一事务写为 cancelled。关闭窗口会等待退出码和写库。项目文件扫描独立运行。

`config.json` 旁的 `projects.sqlite3` 使用 SQLite user_version 1，按规范化绝对路径区分项目。每次提交生成批次编号，每个模型独立记录编号、阶段、数据集路径、提交参数、时间、状态、错误、退出码、输出和末轮指标。检测使用 B，分割使用 M。项目切换不影响批次归属。数据库损坏、被锁或版本过高时提示并继续任务。历史仅保留路径和元数据，请单独备份原文件。

「训练历史」显示所选项目最近 200 条记录。其他会话未收尾的记录显示待核实，避免覆盖并行窗口状态。旧训练不自动导入。权重复用仅填写⑤，用户确认后才运行。

## 4. 七步流程与数据来源

1. ①按帧率抽帧到 `images_all/`，可过滤相似帧。
2. ②默认随机**移动** 20% 到 `dataset/`，该手工集内部 70/30 分 train/val，并创建类别表。
3. ③labelImg 标矩形，Labelme 标矩形/多边形；保存关闭后读取。
4. ④选择检测/SEG及可信本地模型，校验标签、创建训练副本、训练。
5. ⑤用 `best.pt` 预测剩余图片，新建预测目录，标签同步到 `rest_labels/`；重预测确认并备份被替换标签。
6. ⑥微调剩余标签，默认 70/20/10 **复制**到 `final_dataset/`；不自动并入最初的手工 20%。
7. ⑦对最终数据集二次训练。

项目路径停止输入 200 ms 后，单个后台线程扫描目录。扫描期间的新请求合并，只接受最新一轮结果。切页、换主题和调整比例复用快照，外部修改文件后可点「刷新状态」。③只检查同名 TXT/XML/JSON 文件覆盖率（含空标签），开训前单独校验内容。④/⑦操作栏固定，日志默认收起，错误自动展开。

⑥后台检查保留原有 JSON/XML 同步转 TXT 逻辑。预览、确认和复制共用 `split_counts`，按比例向下取整，余数归 test。默认跳过缺标签图片，选择纳入背景时仅在输出副本新建空 TXT。复制前重新核对配对和缺失数量，变化时中止。

现有 YOLO 默认 epochs=300、imgsz=224、batch=32、patience=50、workers=2，并非所有目标的最优设置。小目标可增大 imgsz，显存不足降低 batch；高级参数留空不强制覆盖框架默认。

外部训练选择分别包含 `train/val`（可选 test）的图片/标签**父目录**，或在④/⑦对平铺图片及同名标签生成划分副本后直接训练；外部微调选择**具体子集或平铺目录**。不重排已有数据划分，不解析 YAML 任意分割路径列表。⑥外部模式禁用项目最终划分。见 [外部训练](docs/external-dataset.md) / [外部微调](docs/external-annotation.md)。

④/⑤/⑦可从其他目录选择本地权重，训练和预测子进程接收完整路径；项目根仅决定工作流数据与输出。成功训练后同目录保存 `training_analysis.md`，离线检查验证指标、曲线和实际参数；不自动应用建议。[诊断指南](docs/training-analysis.md)

## 5. 标签与几何契约

| 场景 | 格式 |
|---|---|
| YOLO 检测 | `class cx cy width height`，坐标归一化到 0–1 |
| YOLO SEG | `class x1 y1 ... xn yn`，真实多边形顶点、归一化坐标 |
| Pascal VOC | 同名 XML，对象类别与像素框；SVM定位标签及转换 |
| Labelme | JSON rectangle/polygon |
| SVM整图分类 | 类别文件夹名是标签，无每图TXT/XML |

类别表TXT（如 `classes.txt`）每行一个类别名，与每图YOLO标注TXT不同；YAML只读 `names`，不执行 `download` 或使用 path/train/val 重定向目录。编号从0连续、名称非空唯一。外部来源不回退到项目类别。

按 stem 配对，当前层 JPG/JPEG/PNG，不递归；相关入口拒绝同 stem 不同扩展名。坐标遵循原像素方向，不隐式应用 EXIF 自动旋转。TXT/XML/JSON共存通常取修改时间最新文件；转换可明确指定源格式。

矩形不能补成真实 mask；多边形只在另存结果/训练副本中转外接框。圆、线、位图mask、孔洞/多轮廓实例不静默近似；VOC导出不保证保留 difficult/truncated 等附加元数据。YOLO缺标签经提示可跳过，SVM定位**缺XML报错**。自动预测零目标不是人工确认背景。见 [标注与训练契约](docs/annotation-workflow.md)。

## 6. 模型应用与事件

实际 `task` 决定 detect/segment，不按文件名猜测；分类/姿态/OBB不支持。实时SEG按框计数/显示，不渲染或测量mask面积。仅USB和本地视频，无RTSP/网络流。

数量为**当前帧框数**，不是累计数量或身份ID。所选类别首次出现触发，持续存在不重复；实际观测缺席至少1秒后重新布防，并满足每类冷却间隔。慢推理的长正检出间隔不等于消失。视频按源时间顺序读、不跳帧；USB按运行时间。停止后的数量只代表最后一帧。

事件先写 `.pending-*`；截图/JSON完整后提交事件目录，再追加JSONL。`event.json`是主记录，界面仅保留最近200行。不录整段视频、不上传、不通知外部。

图片自动标注导出原类别编号的YOLO检测/SEG标签、图片副本和预览，筛选不重排编号。空TXT也算saved但需复核，失败图不入成功配对；`processed = saved + failed`，empty是saved子集，停止后processed可小于total。转③/⑥仅填写路径，不自动编辑/划分。见 [实时检测](docs/live-detection.md) / [图片标注](docs/image-annotations.md)。

## 7. 传统机器学习

分类和定位分别训练，预测任务必须匹配模型。

- 默认特征：64×64图/裁剪；HOG **1764维**＋HSV 8×4×4=**128维**，各自L2后拼接再L2，共**1892维**，与4.0逐值一致。4.1宽高可设32–128的16倍数，维数为 `36×((宽−16)/8+1)×((高−16)/8+1)+128`；关闭颜色支路时128维置零。
- SVM：OpenCV `C_SVC`，线性核，C=2；CPU，最多10000个特征样本，无自动超参搜索；单XML上限64 MB，训练超限失败且不写完成索引，应减小画布或样本。
- 分类：2–50类，每类至少3张不同图；seed=42，按类约20%验证，至少2训练/1验证。总选一个已学类别，没有可靠“未知物体”拒识。
- 定位：至少4张图、1–50类，每类至少在3张图出现；每图同名VOC XML。按**原图**划分且每类至少2训练/1验证，裁剪只来自训练图。每类one-vs-rest，其他目标及框外低重叠背景为负样本，至少3个背景裁剪。
- 搜索：训练框相对尺寸中位数的0.75/1/1.25模板；最长边最多960；映射回原图分别处理宽高。默认最多3000候选（允许200–20000），超限加大步长，可能漏小目标。
- 后处理：默认有符号SVM间隔阈值0，**不是概率**；同类IoU>0.35做NMS，总计最多100框。
- 指标：分类准确率、混淆矩阵（行真实/列预测）；定位完整验证图IoU≥0.5匹配计算P/R，**不是mAP**。

4.1预处理：缩放→亮度/对比度→高斯/中值去噪→Lab亮度CLAHE→颜色/灰度分支。HSV颜色直方图可使用范围掩膜，H下限>上限支持跨0红色范围；灰度支路做固定/Otsu/自适应二值化（可反向）→HSV掩膜→形态学→Canny→HOG。形态学可扩张掩膜边界，颜色直方图仍用原HSV掩膜。核/自适应邻域等在特征画布像素上计算，S/V下限≤上限、奇数核及其他参数均校验。

定位轮廓过滤单独启用：最终HOG灰度输入找非零外轮廓，至少一个轮廓同时满足最小面积、宽高比、圆度、填充率才保留SVM正候选，然后NMS。几何指标映射回原图（面积为像素²），只筛框、不补漏检、不缩框；需二值化/HSV/Canny至少一项启用，分类忽略。三联样图预览只读且拉伸展示，不是精度评估，实际定位按裁剪处理。参数范围及用途见 [SVM操作指南](docs/classic-ml.md)。

新格式 `opencv-classic-v2` / 特征 `hog-hsv128-preprocess-l2-v2`；完整训练才写 `model.json`，保存 `preprocessing` / `feature_size`，训练/预测报告也记录参数。预测**仅用模型保存值**，当前训练控件不能覆盖；改参数需重新训练。「读取模型参数」只读且不加载OpenCV。兼容旧 `opencv-classic-v1` / `hog64-hsv128-l2-v1` 默认特征；4.0不支持新格式，缺参数或SVM维数不一致拒绝加载。索引**不是标签**，SVM XML不是VOC。FileStorage内存序列化兼容中文路径，不用pickle/joblib；只加载可信模型。

精确重复图会拒绝，同场景/连续帧仍可能泄漏。固定特征对复杂背景、遮挡、尺度变化敏感，不保证实时或通用精度；正式效果需另拍独立场景验收。见 [SVM操作指南](docs/classic-ml.md)。

## 8. 子进程协议与生命周期

| 路径 | 协议 | 生命周期 |
|---|---|---|
| JobRunner / task_jobs | UTF-8 日志、`SAVE_DIR:` 和 `JOB_ERROR:`，每轮最多取 200 项，空闲轮询间隔约 50 ms | 读线程等待真实退出码，停止清空排队项，Windows 优先终止所持进程树 |
| live_worker / HighGUI | 首行stdin JSON；stdout `YOLO_LIVE:` JSON，type区分消息；后续stdin `stop` | 优先正常停止，5秒后可kill所持进程；实时/图片加载90秒、处理无消息60秒请求停止 |
| classic_worker | 首行stdin JSON；stdout `CV_ML:` JSON；action为inspect/train/predict/preprocess；后续stop | 每2秒heartbeat；90秒无活动请求停止，5秒后可kill；区分结束/错误/停止 |

Windows用 `PeekNamedPipe` 在可读时读取，避免阻塞stdin与原生库加载冲突。首行原始读取避免文本预取控制命令。GUI检查消息大小/JSON/图像；节流保留最新预览，不能将任意stdout字符串当成功。具体字段以worker/page源码为准，不是另行稳定的公共API。

## 9. 输出与配置

```text
项目根/
  images_all/                 抽帧及剩余图片
  dataset/                   最初手工集和类别表
  rest_labels/               剩余标签、.prediction_backups/
  final_dataset/             剩余图片最终复制划分
  training_data/             每任务/模型的训练副本
  predict_out/               每次新预测目录
  annotation_exports/        另存转换结果
  result/                    YOLO runs、weights/best.pt、results.csv
```

独立输出：

```text
事件/时间-ID/                 session.json、events.jsonl、事件ID/{snapshot.jpg,event.json}
图片/auto-label-时间-ID/      images/、labels/、previews/、classes.txt、report.json
SVM/svm-classify-时间-ID/     classifier.xml、report.json、model.json
SVM/svm-detect-时间-ID/       detector-N.xml、report.json、model.json
结果/svm-predict-时间-ID/     previews/、report.json、predictions.csv（分类）或Annotations/（定位）
```

GUI目录 `config.json` 记忆本机路径/主题/任务及传统模式参数，被Git忽略。**配置schema `version: 2` 不是软件4.1**，显示用 `APP_VERSION`；旧model单值迁移models列表，损坏配置尝试 `.bak` 备份。旧配置缺预处理时默认；非法预处理提示并恢复默认。配置备份不能恢复误删数据集/模型/运行产物。

## 10. 安全、恢复与许可

训练副本、转换、模型应用通常只读另存；②明确移动图片，确认后的外部编辑明确修改标签目录，不能称“所有操作不改原件”。

外部编辑前 `.annotation_backups/external-时间-ID/originals/` 保存TXT/XML/JSON快照与manifest，失败不启动编辑器；源图不移动。编辑准备可能生成衍生classes.txt/JSON/TXT，所选类别文件保留，替换前备份。恢复前关闭编辑器、保留当前修改，再核对并复制备份；同名文件被替换，备份后新增文件不自动删除。

OpenCV两入口：模型应用的**内存试验不保存**；传统工作区**VOC模式**可S/Ctrl+S保存当前图，覆盖前 `.xml.bak-*`，备份失败不覆盖，空XML需确认背景。关闭/停止丢弃未保存更改。

失败/停止可留报告或暂存文件；无完成标志不可当成功，自动空标签不当真背景。历史副本、事件和备份不自动清理，需管理容量。

不可信 `.pt` 反序列化可能执行内容；只用可信权重。报告含路径/硬件，截图含原画面，分享前核查隐私。[MIT许可](LICENSE)不替代Ultralytics/编辑器等依赖许可，商用单独核查。软著定稿资料和历史留档不随本文更新。

## 11. 验证与缺口

4.1发布验证：**155**项普通单测、**37**项独立Qt单测（传统16＋模型应用21），编译/差异检查，真实Qt→子进程预处理预览/非默认参数分类定位/重载预测/VOC保存通过；旧七步五主题/三档与传统模式五主题/两窗口冒烟通过。参数页签和 `v4.1` 徽标已截图目检，客户配置/合成源数据不变；默认特征逐值兼容、非法参数/维数、64 MB 模型保护覆盖。全部使用隔离合成样本，非真实对象精度验收，复验命令见下及 [CHANGELOG](CHANGELOG.md)。

4.0发布记录：**139**项普通单测、**31**项独立Qt单测通过，原七步五主题/三档窗口、真实Qt→SVM分类/定位、重载、VOC保存备份通过；截图已目检 `v4.0`，隔离配置保证客户配置不变。后续新增测试可改变数量。

仓库根目录、相应依赖环境运行：

```powershell
python -m unittest discover -s tests -q
python tests/qt_training_workflow_checks.py -q
python tests/qt_task_manager_checks.py -q
python docs/smoke_training_history.py
python tests/qt_live_page_checks.py -q
python tests/qt_classic_page_checks.py -q
python docs/smoke_classic_ml.py
pwsh -NoProfile -File launch_tool.ps1 -CheckOnly
```

Qt/torch检查分进程，避免本机DLL顺序冲突。`docs/run_legacy_qt_smoke.py`依赖仓库**父目录**会话资产 `smoke_qt.py`，非新clone自带独立测试；实机环境/数据冒烟也可能依赖指定编辑器、权重或数据。记录见 [CHANGELOG](CHANGELOG.md) 和各功能指南。

合成样本/随机SEG模型只验证管线格式，非真实目标精度。真实USB、编辑器人工拖框保存、真实数据分类定位仍需现场验收。无网络推理、目标跟踪、自动超参或通用未知类识别，不声称所有硬件/版本组合均验证。

## 12. 版本与维护

版本变更验证后在本地提交。保留 `v4.1`，`v4.0` 仍指向 `259fa87`，不移动旧标签、不创建 GitHub Release 页面。程序版本、README 徽标、双语文档、CHANGELOG 同步，递增边界不清楚先确认。

验证后先本地提交，远程需明确授权；保留无关用户改动、原标签、冻结资料。修改任务入口同时复核互斥/停止/失败输出、类别编号、坐标及备份。

维护入口：[主窗口](yolo_tool.py)、[YOLO作业](task_jobs.py)、[标签](annotation_io.py)、[实时进程](live_worker.py)、[SVM](classic_ml.py)、[版本测试](tests/test_release_version.py)。
