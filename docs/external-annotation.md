# 微调外部已标注数据

适用于③「启动标注」和⑥「微调+最终划分」。两个页面可分别记住外部来源，使用③选择的 labelImg / Labelme；不需要先完成抽帧、抽取或预测，也无需填写顶部项目根目录。

## medical-pills 操作

1. 在③选择 labelImg（矩形框）或 Labelme（矩形/多边形），确认对应可执行文件路径正确。
2. 进入③或⑥，把「标注/微调数据来源」改为「外部已标注数据 · 修改原标签（自动备份）」。
3. 选择「自动识别子集」train 或 val，然后浏览选择根目录 `D:\medical-pills`。也可选完根目录后再选择子集并点击「按根目录自动识别」。
4. 自动填写具体图片目录、标签目录和 `medical-pills.yaml`。例如 train 使用：

   - `D:\medical-pills\images\train`
   - `D:\medical-pills\labels\train`
   - `D:\medical-pills\medical-pills.yaml`

5. 标签在别处时，单独浏览选择相应标签文件夹，不需要搬动原文件。只选择平铺图片/标签目录时，根目录可留空。
6. 点击「检查配对与类别」。本例 train 92 张、val 23 张，类别均为 pill。
7. 点击「打开外部标注微调 ▶」（小窗口可能需要向下滚动），核对确认框中的保存目录。准备完成后，已有框会载入标注软件，修改、保存并关闭软件，工具自动读取该目录的结果。

**这里选择具体 train/val/test 子目录或平铺文件夹，不是④/⑦训练所需的父目录。** 每次微调一个目录，切换子集后点击自动识别才重新填路径；只改下拉不会覆盖手动指定的外部标签路径。

## labelImg 兼容修复

labelImg 1.8.6 在中文 Windows 上可能因用 GBK 读 UTF-8 的 YOLO 类别表而闪退；新版 PyQt5 中滚轮、缩放、画框/参考线与绘制标签也可能触发浮点参数错误。仓库提供兼容脚本，无需逐个修改第三方源码。Labelme 用户不用运行。

从工具箱仓库根目录执行，替换为③所选 labelImg **所在环境**的 Python（不一定是工具箱的 Python）。先检查输出的安装目录与③配置一致，再关闭 labelImg 并按需应用：

```powershell
& "F:\Python311\python.exe" .\patch_labelimg_local.py --check
# 仅在提示“待修复”时执行：
& "F:\Python311\python.exe" .\patch_labelimg_local.py --apply
```

- 检查不会写文件：退出码 `0` 表示无需修复，`1` 表示待修复，`2` 表示无法确认安装或源码不匹配。只支持 1.8.6 的已知安装与手工补丁点位，遇到其他版本不要强行修改。
- 应用时先核对所有点位并备份需改动的文件，再修复崩溃及类别表读写（读 UTF-8/UTF-8 BOM，必要时回退 GB18030；写 UTF-8）。不下载或安装依赖，不接触图片、标签或工具箱配置。应用后可再运行 `--check`；重装或升级 labelImg 后需重新检查。
- 若需撤销，关闭 labelImg，把脚本打印的 `labelimg-compat-backup-*` 目录下的文件按相对路径复制回原 `site-packages`。无需撤销时保留备份即可。无权限修改该环境时，可在③换用独立环境或选择 Labelme。

## 保存与备份

微调会修改所选标签目录，与训练的“副本不改原件”行为不同。启动前显示确认框，并完整复制该标签文件夹中已有 TXT/XML/JSON（包括 classes.txt、未配对标签）到：

```text
<所选标签目录>/.annotation_backups/external-<时间戳>-<随机编号>/
├── originals/        # 修改前原标签，保留文件名和内容
└── manifest.json     # 来源目录、类别及检查结果
```

备份失败则不准备、不启动编辑器。后续准备失败时日志会给出已有备份位置。图片不移动、不修改；工具不改写所选类别文件。为编辑器兼容性，可能在标签目录生成/更新独立 classes.txt；已有文件同样先备份。如果所选类别文件就是该 classes.txt，工具保留它的原始内容。

需要恢复时，先关闭标注软件，保存当前修改，再将对应 `originals` 中的文件复制回所选标签目录。这会替换同名文件；备份之后新建的标签不会自动删除，请按需核对。工具不自动清理备份，需预留磁盘空间。

## 类别、几何和读取规则

- 使用外部 YAML/YML 的 names 或外部 TXT 类别表，绝不回退到顶部项目类别。编号顺序必须与原标注一致；不要在编辑器里重新排序类别。
- YAML 仅读取 names，不执行 download，也不按其中 train/val 列表重定向目录。读取 YAML 需要 PyYAML。
- 同名图片/标签配对；JPG/JPEG/PNG、YOLO TXT、VOC XML、Labelme JSON 均支持，未标注图片可人工补标。
- 同一图片同时有 TXT/XML/JSON 时按修改时间读取最新文件。不要在多个软件中同时编辑该目录；避免把过期标签与最新版本混放。
- labelImg 只支持矩形。如果选中目录包含多边形，会拒绝打开；请在③切换 Labelme，以免真实轮廓丢失。
- Labelme 准备阶段把已有框/轮廓载入 JSON；原 JSON 元信息尽量保留。编辑器正常退出后自动生成该目录的最新 YOLO TXT；同步替换前的衍生 TXT 也保留备份。
- 工具外编辑结束后，可点「读取此目录微调结果」。③的原「读取外部标注结果」按钮在外部来源模式下也只同步选中目录，③「标注格式转换」使用同一来源及类别表，转换输出另存。

## 与最终划分、训练的关系

⑥的外部微调模式不会把该目录混入当前项目，项目「最终划分」暂时禁用。要继续原项目的 images_all + rest_labels 划分，切回「当前项目工作流」即可；外部路径仍保留。

外部框修改好后，在④/⑦选择外部数据集训练；平铺数据可在那里另存划分副本，见 [外部训练指南](external-dataset.md)。微调本身不重新划分数据。

## 验证边界

```powershell
python -m unittest discover -s tests -v
python docs/smoke_external_annotation.py
python docs/smoke_annotation_tasks.py
python docs/smoke_external_dataset.py
python docs/run_legacy_qt_smoke.py
python tests/qt_live_page_checks.py -v
```

真实 medical-pills 用于只读配对/类别检查；标签编辑使用临时合成数据与模拟保存子进程，验证载入框、保存目录、自动同步、修改前快照、取消/错误阻断、独立路径记忆、五主题及三档窗口。不改客户配置或真实样本。实际 labelImg / Labelme 窗口中人工拖框、保存操作仍需现场验收。
