# 外部标注与检测 / SEG 训练指南

更新：2026-11-22。适用于当前 v4.0 Qt 版（标注流程自 2026-11-18 引入）；旧 tkinter 留档和软著材料不变。

## 外部标注

③/⑥现在也可切换到「外部已标注数据 · 修改原标签（自动备份）」，独立选择图片、标签及类别文件，直接载入已有标注微调，详见 [外部标注微调指南](external-annotation.md)。这里选具体子目录/平铺目录，与④/⑦训练选择父目录的规则不同。

③页签选择 labelImg 或 Labelme，两套路径分别记忆。④和⑦的训练任务可独立选择，且各自记住检测与 SEG 的模型选择。

- labelImg：用于矩形检测框，可保存 YOLO TXT 或 VOC XML。若已有多边形，工具拒绝用 labelImg 打开该批标注，避免丢失轮廓。
- Labelme：用于矩形或多边形，JSON 存到对应 labels 目录；既有 YOLO 框会显示为矩形，既有 SEG 标签会显示为多边形。
- 保存并关闭外部软件后自动读取最新标注。外部标注期间训练/划分互斥；请先保存关闭，再退出工具箱。
- 若是在工具外单独打开标注软件，可在③点击「读取外部标注结果」。
- ⑥使用③所选软件微调 images_all 与 rest_labels。SEG 预测请选择 Labelme。

每张图片可能同时有 TXT/XML/JSON。自动读取选择修改时间最新的文件（并在原生 JSON/XML 保留的情况下生成衍生 TXT）。格式转换窗口可以指定源格式，避免误选。不要在多个标注工具中同时编辑同一批图片。

## 格式转换

③点击「标注格式转换…」，选择图片目录、源标注目录、统一类别表与新输出目录。输出必须为空；转换前完整校验。

| 源几何 | YOLO 检测 TXT / VOC XML | YOLO SEG TXT | Labelme JSON |
|---|---|---|---|
| 矩形框 | 支持 | 拒绝，缺少真实轮廓 | rectangle |
| 单轮廓多边形 | 外接矩形，轮廓信息仅在原文件保留 | 保留顶点 | polygon |

YOLO 检测一行是 `class cx cy width height`；SEG 一行是 `class x1 y1 ... xn yn`，坐标为 0~1。
无法从外接矩形恢复原多边形。VOC 导出整数边界，且不保留 difficult/truncated 等附加元数据。

本版不支持圆、线、位图 mask、同一实例的多轮廓/孔洞，遇到这些输入会明确拒绝；不会静默近似或拆成错误实例。
类别编号越界、未知类别、非法尺寸、非有限坐标、退化轮廓、同名不同扩展名等会报出文件名。
源缺标签会列入 `conversion_report.json`，不会偷偷当作背景；背景图片请提供空 TXT 或空 shapes JSON。

## 训练时选择任务

使用他人已标注数据时，④/⑦的「训练数据来源」改为「外部已标注数据集」，可单独选择标签目录及类别文件，详见 [外部数据集指南](external-dataset.md)。项目顶部目录仅作为副本/结果输出；不会改动原数据集或沿用项目旧类别。

④/⑦选择「目标检测」或「实例分割 SEG」。

- 检测：矩形直接使用；多边形仅在训练副本中变成外接矩形，开始前提示数量。
- SEG：每个目标必须有多边形；矩形不能自动补成 mask，须在 Labelme 用 polygon 补画。
- 预设模型切换到对应的 `-seg.pt`；自定义 best.pt 在作业进程内检查真实任务，不仅依赖文件名。
- 检测结果对比读取 `metrics/mAP50(B)` / `mAP50-95(B)`；SEG 读取 `(M)` 轮廓指标。数值来自 results.csv 末轮；best.pt 为训练框架另行选出的最佳权重。
- 所有训练使用 `<项目根>/training_data/<dataset或final_dataset>/<detect或segment>/<时间戳>/data.yaml`，原图片、原生标注和类别表不改动。
- 每次模型训练会复制对应图片与标签，需预留磁盘空间；不自动清理历史副本。
- 未标注图片在提示确认后跳过，背景需有显式空标签。train/val 都必须有配对样本，train 必须包含目标。

第一次用检测模型预标注只能得到矩形。若第二次想切换 SEG，需要先用 Labelme 补画轮廓；第一次使用 SEG 预标注则可直接微调多边形。

## 预测与最终划分

预测根据权重实际任务生成框或多边形，每次使用新的 predict_out 子目录，避免 TXT 追加造成重复标注。
重新预测会先询问，旧的同名 TXT/JSON/XML 归档到 `rest_labels/.prediction_backups/`，可手动恢复；没有检出的图片不再沿用旧标签。
同步外部编辑时被替换的衍生文件备份在标签目录 `.annotation_backups/`。原生 JSON/XML 不删除。
⑥保持原复制划分语义：只使用剩余图片与微调标签，不合并最初的手工 20%。多边形 TXT 能通过原 core 的配对复制到 final_dataset；⑦再按所选任务生成训练副本。

## 客户自备环境

- 启动 GUI 需要 Python + PySide6 + Pillow；双击启动器先检查，缺失时显示下载/安装指引。
- ③配置的训练 Python 需要匹配硬件的 PyTorch、ultralytics、Pillow。GUI 环境与训练环境可不同。
- labelImg / Labelme 建议各自安装在独立环境，配置 Scripts 下的 exe。
- ③「环境自动识别与体检…」可发现不同盘的 Python / Conda / venv，选择后检查训练依赖、CUDA 运算和④/⑦权重；只有点击应用才保存路径，见 [体检指南](environment-check.md)。
- 不自动安装依赖、不自动下载模型。缺少本地权重时显示官方资源页。GPU AMP 检查需要本地完整 yolo26n.pt。
- 官网链接只在用户点击时访问。运行资源需提前准备；不能把已有在线链接当作离线安装包。
- 旧 `tool_core.py` 的独立 CLI 保留原行为；当前 GUI 训练/预测走新增 `task_jobs.py` 的离线策略。
- 商用前仍须核实 Ultralytics 等依赖许可；本次功能不等同于商业授权已解决。

## 验证与边界

```powershell
python -m unittest discover -s tests -v
python docs/smoke_annotation_tasks.py
python docs/smoke_external_annotation.py
python docs/run_legacy_qt_smoke.py
python docs/e2e_task_training.py
pwsh -NoProfile -File launch_tool.ps1 -CheckOnly
```

Qt 冒烟使用隔离配置和合成数据，不改客户 config.json。真实 E2E 使用本地架构创建的随机初始模型、CPU、1 epoch 合成数据，不下载预训练权重，不用于证明模型效果。
2026-11-18 已在 E:\labelme-env 发现 Labelme 7.11.0，并完成真实启动参数检查；本机 labelImg CLI 与训练 GPU 运算也通过。保存/关闭/同步闭环目前仍使用模拟外部进程验证，真实 Labelme 窗口标注与保存仍需人工现场验收，不需要重新安装。
