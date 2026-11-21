# 纯 OpenCV 图片标注：GitHub 选型与试验版建议

核验日期：2026-11-21（Asia/Shanghai）。本轮仅调研：查阅公开 GitHub README、源码、许可证和 API 元数据；没有安装、运行第三方项目，没有修改程序或数据集。源码引用固定到核验的 commit。调研代理启动遇到服务错误，后续由主代理直接完成查证。

## 结论

适合增加，但应分清三种能力：

- **自动生成候选标注**：按颜色、灰度、大小和形状找区域，不加载 YOLO/SAM。建议先用 OpenCV 官方算法在现有工具内做一个小模块。
- **半自动分割**：先框住对象，再由 GrabCut 提议轮廓，用户补前景/背景笔画。最贴题的完整参考项目是 **GrabCut-Annotation-Tool**；需要逐个实例管理时可研究 **LabelGrab** 的交互设计。
- **人工画框**：OpenLabeling、Yolo_mark 用 OpenCV 做显示和编辑，不代表它们能靠 OpenCV 自动理解图片。两者适合借鉴框选/导出，不优先整套接入。

建议第一版做 **“OpenCV 候选框标注：HSV / 灰度阈值 → 清理噪点 → 轮廓 → 检测框 → 人工复核”**；第二版再加 GrabCut 半自动轮廓。以上是选型建议，不是已经实现的功能。

## 项目对比

| 项目 | 核实的能力 | 原生输出 | 许可证 | 对当前软件的建议 |
| --- | --- | --- | --- | --- |
| [OpenCV 官方](https://github.com/opencv/opencv) | HSV、阈值、形态学、轮廓、GrabCut、Watershed；是算法/样例，不是完整数据集标注产品 | 算法产生 mask/轮廓；样例不直接导出 YOLO TXT | Apache-2.0（核验的 4.x 源码） | **首选算法基础**，在现有 PySide6 界面中组合并调用已有标签导出器。[1–7] |
| [GrabCut-Annotation-Tool](https://github.com/Kazuhito00/GrabCut-Annotation-Tool) | 画 ROI 后 GrabCut 分割，笔画修正前景/背景，手动选择类别，预览/保存 | 调色板 PNG 语义标签及缩放后的图片；不是 YOLO 框/SEG TXT | Apache-2.0 | **首选半自动交互参考**；借鉴核心，重新接当前 Qt 界面及 YOLO 导出。[8–10] |
| [LabelGrab](https://github.com/cvlab-epfl/LabelGrab) | 逐对象创建实例，GrabCut 提议 mask，编辑、选类别、删实例 | semantic PNG、instance PNG、内部状态 | GPL-3.0-or-later（许可证原文；API 标为 NOASSERTION） | 实例交互更完整，但 QtPy/PySide2/QML 需适配，直接合入需先评估 GPL 义务。[11–13] |
| [OpenLabeling](https://github.com/Cartucho/OpenLabeling) | 人工框选、改框、删框、边缘辅助显示；可用传统跟踪器传播视频框 | YOLO darknet TXT、Pascal VOC XML | Apache-2.0 | 借鉴框编辑和格式转换；其自动检测另走深度学习，不应称为纯 OpenCV 自动标注。[14–16] |
| [Yolo_mark](https://github.com/AlexeyAB/Yolo_mark) | C++ OpenCV 人工画/移动/删除框；复制前图标注、光流传播 | YOLO 检测 TXT | Unlicense | 简洁框选逻辑参考；README 面向 OpenCV 2.x/3.x 和旧 VS，整套接入成本较高。[17–19] |

没有把 YOLO、SAM 或 TensorFlow 自动检测计入“纯 OpenCV 自动标注”。“保存为 YOLO 格式”也不意味着标注过程使用 YOLO 模型。

## 维护状态：避免把旧项目当成即装即用

下表是本次 GitHub API 查到的指定分支最新 commit 日期，不等同于作者维护承诺，也不等同于 `pushed_at`。本次五个候选都未被 GitHub 标记为 archived。[20–24]

| 项目/核验分支 | commit 日期（UTC） | 固定源码版本 |
| --- | --- | --- |
| opencv/opencv，4.x | 2026-11-21 | `9ab3c8cd13c9c2617a45689f12b7fcd4c7473ec7` |
| Kazuhito00/GrabCut-Annotation-Tool，main | 2021-12-13 | `181869aa6fb0a9d334ed3a3793e0d9fb5d984693` |
| cvlab-epfl/LabelGrab，master | 2020-10-19 | `4a99debaed6dceb4aff1219171f37b1d81321073` |
| Cartucho/OpenLabeling，master | 2020-05-07 | `d46c62a319b5d2be7374a90b937840e011945739` |
| AlexeyAB/Yolo_mark，master | 2019-04-24 | `ea049f3f1a4812500526db409e61e34c7bdcd4da` |

重要接入风险：

- GrabCut-Annotation-Tool 的代码先缩放到 512×512；mask 输出也做缩放，源码中的 `cv.resize(debug_mask, output_size)` 未指定最近邻。直接照搬可能影响比例和离散类别边界。我们应保持原图尺寸/比例，mask 缩放用最近邻，再把坐标映射回原图。[9]
- 该项目按语义类别保存 mask，没有独立实例 ID；同类相接对象不能仅凭一个语义 mask 就可靠分成多个 YOLO 实例。[8–9]
- LabelGrab 的 README 使用 QtPy、PySide2、qimage2ndarray，并明确提醒 conda Qt 冲突；源码还有 `np.int` 等旧接口。不能承诺在当前 PySide6/NumPy 环境直接运行。也不应照抄 README 中强制移除 conda Qt 的做法。[11–12]
- OpenLabeling 的 requirements 固定 NumPy 1.16.0、OpenCV contrib 3.4.9.33 等旧版本，跟踪器直接调用旧构造接口。只取交互思路较稳妥；不要为了它降级本机环境。[15–16]
- 示例照片和第三方依赖可能另有许可。直接复制/分发代码时保留适用许可证、版权/NOTICE 并评估义务；本报告不是法律意见。[10,13,16,19]

## 推荐的第一版：纯 OpenCV 自动候选框

这是为现有工具设计的组合方案，**不是声称某个仓库已经完整提供这些功能**。

### 处理与交互

1. 选择单张图片或平铺图片文件夹；手动设定本批次类别，例如 `pill`，不读取模型、不要求 `.pt`。
2. 两条分割路径二选一：颜色相对稳定时用 **HSV 范围**；灰度对比明显时用 **固定阈值 / Otsu**。可先轻度去噪。官方资料说明 HSV 取色和 Otsu 的机制，但均不提供语义识别。[1–2]
3. 开/闭运算去小噪点、填小洞，保留可调整核大小；不默认强腐蚀，否则可能让框偏小或丢目标。[3]
4. 提取轮廓，按最小/最大面积、长宽比过滤，使用 `boundingRect` 生成轴对齐候选框。过滤条件是规则，不是模型置信度。[4]
5. 显示“原图 / 二值 mask / 候选框”，支持调整参数后重新预览；用户确认后导出。误框和漏框仍可进入③/⑥修改。
6. 每次另建输出会话，保存原图副本、YOLO 检测 TXT、`classes.txt`、预览和参数报告。没有候选框标为待复核；不把它自动判定为真实背景。

第一版优先解决“这套颜色/阈值规则能否帮忙生成框”，不加入视频跟踪、无规则多类别识别或完整内置绘图编辑器。若颜色区域只覆盖药片的一部分，生成框也会偏小，不能用简单扩大框作为准确性保证。

### 后续选择

- **GrabCut**：框住单个目标，再补前景/背景笔画；适合希望得到可编辑轮廓的场景。可参考 GrabCut-Annotation-Tool，但新增实例 ID 管理和 YOLO 输出。[5,8–9]
- **Watershed**：已有较可靠的前景 mask，仍有粘连对象时，用距离变换/标记分割；不是复杂背景、遮挡和反光的通用解法。官方硬币示例也指出并非所有粘连都分开。[6]
- **SEG 导出**：从真实 mask 提取轮廓，不能把矩形包装成“真实 SEG”。语义 class ID 与实例 ID 分开；多连通区域、孔洞和轮廓简化需明确规则。当前标签模块本就不支持同一实例多轮廓/孔洞的无损转换，应先解决格式策略再上线。

## 对你的药片数据的判断

本次只读目检了 `D:/medical-pills/images/train/Frame_0.jpg`、`Frame_100.jpg`，没有运行分割或评估准确率。

两图为黄色药片与银色铝箔泡罩，存在反光、密集背景纹理、模糊及视角差异。因此：

- HSV 黄色区域是值得试的起点，但黄色/饱和度会随反光变化；背景也可能进入候选区域。
- 单纯 Canny 可能检出大量铝箔纹理边缘，不建议把“每条边缘一个框”当成自动标注。
- 分割到药片颜色不一定等于现有人工框的完整目标范围；泡罩边缘、药片轮廓和可见区域之间需要人工核对。
- 这两张不能代表全部115张；不能据此给准确率承诺。正式试验应挑选不同清晰度、反光程度和视角的代表图，而不是只调连续相似帧。

## 与当前工具怎样接

以下依据本地现有代码阅读，不涉及本轮实现：

- `live_page.py` 已有图片选择、预览、进度及③/⑥微调跳转，可新增“标注方式：模型 / OpenCV”，避免纯 CV 模式仍强制“读取模型类别”。
- `image_annotations.py` 当前校验要求本地权重与模型类别，不能直接把 YOLO predict 换成轮廓查找就算接好了。建议纯 CV 使用独立轻量校验/worker，类别由用户明确提供。
- `annotation_io.py` 的 `Shape` 和 `annotation_text(..., 'yolo_detect', ...)` 可复用生成/校验标签；`editor_sources.py` 与 `review_image_annotations` 可接输出目录。
- 原始尺寸/坐标、中文路径、重名检查、独立会话、停止后部分结果、失败不混入成功配对等约束继续保留。
- 本机指定 yolo Python 已只读核验 `cv2.__version__ == 4.11.0`。上述基础算法无需新权重；本轮没有升级/安装依赖，未做运行兼容性测试。

建议试验顺序：先选5张调参，再冻结参数检查另外10–15张；记录漏框、误框、框边界偏差和人工修正时间。有现成标签时可按一对一匹配、IoU 阈值计算 precision/recall，但阈值和目标定义需在试验前约定。帮助节省人工时间后，再加入批量与 GrabCut，而不是先承诺全自动取代人工标注。

## 可追溯来源

### OpenCV 官方（已读取 GitHub 原始文档/源码；在线文档站返回防机器人页面，未绕过）

1. [HSV / cvtColor / inRange](https://github.com/opencv/opencv/blob/9ab3c8cd13c9c2617a45689f12b7fcd4c7473ec7/doc/py_tutorials/py_imgproc/py_colorspaces/py_colorspaces.markdown)
2. [固定阈值、自适应阈值、Otsu](https://github.com/opencv/opencv/blob/9ab3c8cd13c9c2617a45689f12b7fcd4c7473ec7/doc/py_tutorials/py_imgproc/py_thresholding/py_thresholding.markdown)
3. [形态学操作](https://github.com/opencv/opencv/blob/9ab3c8cd13c9c2617a45689f12b7fcd4c7473ec7/doc/py_tutorials/py_imgproc/py_morphological_ops/py_morphological_ops.markdown)
4. [轮廓特征、boundingRect、approxPolyDP](https://github.com/opencv/opencv/blob/9ab3c8cd13c9c2617a45689f12b7fcd4c7473ec7/doc/py_tutorials/py_imgproc/py_contours/py_contour_features/py_contour_features.markdown)
5. [GrabCut 原理/交互](https://github.com/opencv/opencv/blob/9ab3c8cd13c9c2617a45689f12b7fcd4c7473ec7/doc/py_tutorials/py_imgproc/py_grabcut/py_grabcut.markdown)；[交互样例](https://github.com/opencv/opencv/blob/9ab3c8cd13c9c2617a45689f12b7fcd4c7473ec7/samples/python/grabcut.py)
6. [Watershed 与距离变换](https://github.com/opencv/opencv/blob/9ab3c8cd13c9c2617a45689f12b7fcd4c7473ec7/doc/py_tutorials/py_imgproc/py_watershed/py_watershed.markdown)；[交互样例](https://github.com/opencv/opencv/blob/9ab3c8cd13c9c2617a45689f12b7fcd4c7473ec7/samples/python/watershed.py)
7. [OpenCV LICENSE](https://github.com/opencv/opencv/blob/9ab3c8cd13c9c2617a45689f12b7fcd4c7473ec7/LICENSE)

### 完整标注工具

8. [GrabCut-Annotation-Tool 英文 README](https://github.com/Kazuhito00/GrabCut-Annotation-Tool/blob/181869aa6fb0a9d334ed3a3793e0d9fb5d984693/README_EN.md)
9. [其算法和 PNG 保存源码](https://github.com/Kazuhito00/GrabCut-Annotation-Tool/blob/181869aa6fb0a9d334ed3a3793e0d9fb5d984693/core/util.py)；[512×512 处理与类别流程](https://github.com/Kazuhito00/GrabCut-Annotation-Tool/blob/181869aa6fb0a9d334ed3a3793e0d9fb5d984693/app.py)
10. [其 Apache-2.0 LICENSE](https://github.com/Kazuhito00/GrabCut-Annotation-Tool/blob/181869aa6fb0a9d334ed3a3793e0d9fb5d984693/LICENSE)
11. [LabelGrab README：实例交互、依赖、输出](https://github.com/cvlab-epfl/LabelGrab/blob/4a99debaed6dceb4aff1219171f37b1d81321073/README.md)
12. [LabelGrab 算法/实例/输出源码](https://github.com/cvlab-epfl/LabelGrab/blob/4a99debaed6dceb4aff1219171f37b1d81321073/label_grab/label_backend.py)
13. [LabelGrab LICENSE.md](https://github.com/cvlab-epfl/LabelGrab/blob/4a99debaed6dceb4aff1219171f37b1d81321073/LICENSE.md)
14. [OpenLabeling README：区分手动和深度学习自动标注](https://github.com/Cartucho/OpenLabeling/blob/d46c62a319b5d2be7374a90b937840e011945739/README.md)
15. [OpenLabeling main.py：框编辑、TXT/XML、跟踪器](https://github.com/Cartucho/OpenLabeling/blob/d46c62a319b5d2be7374a90b937840e011945739/main/main.py)
16. [OpenLabeling requirements](https://github.com/Cartucho/OpenLabeling/blob/d46c62a319b5d2be7374a90b937840e011945739/requirements.txt)；[LICENSE](https://github.com/Cartucho/OpenLabeling/blob/d46c62a319b5d2be7374a90b937840e011945739/LICENSE)
17. [Yolo_mark README](https://github.com/AlexeyAB/Yolo_mark/blob/ea049f3f1a4812500526db409e61e34c7bdcd4da/README.md)
18. [Yolo_mark main.cpp：OpenCV 光流、鼠标框选、标准 YOLO 检测坐标](https://github.com/AlexeyAB/Yolo_mark/blob/ea049f3f1a4812500526db409e61e34c7bdcd4da/main.cpp)
19. [Yolo_mark LICENSE](https://github.com/AlexeyAB/Yolo_mark/blob/ea049f3f1a4812500526db409e61e34c7bdcd4da/LICENSE)

### 核验元数据与搜索

20. [OpenCV 仓库 API](https://api.github.com/repos/opencv/opencv)；[4.x commit API](https://api.github.com/repos/opencv/opencv/commits/4.x)
21. [GrabCut-Annotation-Tool 仓库 API](https://api.github.com/repos/Kazuhito00/GrabCut-Annotation-Tool)；[main commit API](https://api.github.com/repos/Kazuhito00/GrabCut-Annotation-Tool/commits/main)
22. [LabelGrab 仓库 API](https://api.github.com/repos/cvlab-epfl/LabelGrab)；[master commit API](https://api.github.com/repos/cvlab-epfl/LabelGrab/commits/master)
23. [OpenLabeling 仓库 API](https://api.github.com/repos/Cartucho/OpenLabeling)；[master commit API](https://api.github.com/repos/Cartucho/OpenLabeling/commits/master)
24. [Yolo_mark 仓库 API](https://api.github.com/repos/AlexeyAB/Yolo_mark)；[master commit API](https://api.github.com/repos/AlexeyAB/Yolo_mark/commits/master)

通过 GitHub 仓库搜索 `opencv annotation grabcut language:Python` 找到并核实两个 GrabCut 工具；`opencv automatic annotation contour language:Python` 本次返回0条。这只是关键词搜索快照，不是“全 GitHub 没有其他项目”的证明。另核对 OpenCV contrib 官方仓库说明：它是扩展算法集合，不是标注产品，因此未作为完整工具推荐。
