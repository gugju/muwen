# 使用外部已标注数据集

适用于④「第一次训练」和⑦「第二次训练」。两个页面分别记住数据来源和路径，原项目的七步工作流不变。

已有框需要修正时，可先在③或⑥选择外部目录微调；详见 [外部标注微调指南](external-annotation.md)。训练选择包含 train/val 的父目录，微调选择某个具体子目录，勿混淆。

## medical-pills 示例

1. 顶部「项目根目录」选择训练输出文件夹；可以与数据集分开放置。
2. 进入④或⑦，把「训练数据来源」改为「外部已标注数据集」。
3. 浏览选择 `D:\medical-pills`，会自动填入：

   - 图片目录：`D:\medical-pills\images`
   - 标签目录：`D:\medical-pills\labels`
   - 类别文件：`D:\medical-pills\medical-pills.yaml`

4. 若标签在其他位置，单独点击「标签目录」右侧的「浏览…」改为相应父目录，不需要搬动原文件。手动修改路径后不会自动覆盖；点击「按根目录自动识别」才会重新填写所有路径。
5. 点击「检查配对与类别」，本例应显示 train 92 张 / val 23 张、缺标签 0 张、类别 1 个：pill。
6. 选择「目标检测」、本地检测模型及参数，然后点击「开始训练」。确认框会列出图片、标签、类别和输出位置。

本例是矩形框数据，不可直接用于 SEG。顶部项目原有类别文本不参与外部数据集训练。

## 目录和类别要求

图片目录与标签目录各自必须包含 `train`、`val` 子目录，可以在不同磁盘；可选 `test`。每个划分内图片为 JPG/JPEG/PNG，按文件主名与 TXT/XML/JSON 配对。

```text
图片父目录/             标签父目录/
├── train/a.jpg         ├── train/a.txt
└── val/b.jpg           └── val/b.txt
```

请选择父目录，不要直接选择 `train`。本版不自动划分未分组的平铺数据，也不支持递归图片子目录、任意逐划分路径列表、YAML 中的 train/val 路径映射；此类数据需先整理为上述结构。

类别文件支持：

- TXT：每行一个类别，行号对应从 0 开始的标签编号，不得重复或留空行。
- YAML/YML：`names: [pill, bottle]` 或 `names: {0: pill, 1: bottle}`，编号必须连续、名称非空且不重复。
- 只读取 YAML 的 names，忽略 path/train/val/download；不下载、不执行脚本。GUI 和训练环境读取 YAML 都需要 PyYAML；可手动安装或使用对应 TXT 类别表。
- 自动识别优先 classes.txt，其次根目录同名 YAML/YML，再次根目录中唯一的 YAML/YML。多个候选不确定时，必须手动选择。
- 类别表必须与标注时的编号顺序一致。只能验证编号范围，不能自动发现“编号合法但类别名称选错”的语义问题。

同张图片同时有 TXT/XML/JSON 时读取修改时间最新的文件，原文件不改动。不要将过期的副本混放在标签目录。

## 输出与安全

开训前检查数据，缺标签图片在确认后跳过；背景图片应提供显式空标签。train/val 均需有配对，train 必须包含目标。矩形不能伪装成 SEG；多边形用于检测时只在副本中转为外接框。

训练副本位于 `<项目根>/training_data/<源数据集名称>/<detect或segment>/<时间戳>/`，训练结果位于 `<项目根>/result/`。原图片、标签和类别文件不修改；每个排队模型有独立副本，需预留磁盘空间，不自动清理历史副本。

切回「当前项目工作流」后恢复原 dataset/final_dataset 来源；外部路径仍会保留，供下次使用。

## 验证

```powershell
python -m unittest discover -s tests -v
python docs/smoke_external_dataset.py D:/medical-pills
python docs/smoke_annotation_tasks.py
python docs/run_legacy_qt_smoke.py
```

外部 Qt 冒烟使用隔离配置/临时输出，拦截正式训练命令；真实读取并复制 115 张图，核对原数据与客户配置不变。包括独立标签目录、类别读取、确认取消、SEG 拒绝、五主题、三档窗口及路径重开记忆。不能将这些检查视作模型训练效果验证。
