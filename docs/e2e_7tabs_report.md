# 7 页签流程 E2E 报告

- 日期：2026-09-18
- 分支：`mimo/takeover`
- 驱动：`docs/e2e_run_7tabs.py`（直接调用 `tool_core`，无 GUI）
- 项目根：`D:\00software\mimo\yolo train\e2e-runs\proj_e2e`
- 结果：**7/7 PASS**（exit 0）
- 机器报告：`docs/e2e_7tabs_report.json`

## 与 GUI 的差异

| 步骤 | GUI | 本次 E2E |
|------|-----|----------|
| ③ 标注 | 人工 labelImg | 用已有 `gangzhu` best.pt 自动打标；无检出时写中心伪标签（保证链路可训） |
| ④⑦ 训练 | 用户配置 epochs 等 | 微型：epochs=3, imgsz=64, batch=4, device=0（只为跑通，不追求 mAP） |
| ⑤ 预测 | 微调后的模型 | 使用步骤④刚训出的 weights；0 检出时回填伪标签，保证⑥可划分 |

真实作业请在 GUI 中用人工标注 + 足够 epoch。

## 各页签结果

| 页签 | 步骤 | 结果 | 关键数据 |
|------|------|------|----------|
| ① | 视频抽帧 | PASS | 2 个 gangzhu 视频 → **203** 张（fps=5） |
| ② | 抽取 20% | PASS | 抽中 40（train 28 / val 12），剩余 **163** 留 images_all |
| ③ | 标注 | PASS | dataset labels train/val 已写入（auto-label + fallback） |
| ④ | 第一次训练 | PASS | `result/yolov8n/weights/best.pt`（~53s，mAP≈0 属微型训练预期） |
| ⑤ | 预测剩余 80% | PASS | predict1 处理 163 张；rest_labels 补齐后 163 个 txt |
| ⑥ | 最终划分 70/20/10 | PASS | 配对 163 → train **114** / val **32** / test **17** |
| ⑦ | 第二次训练 | PASS | `result/yolov8n-2/weights/best.pt`（~14s） |

## 产物目录（符合 TECH_DOC 约定）

```
proj_e2e/
├── images_all/          # ① 抽帧 + ② 移走 20% 后的剩余
├── dataset/             # ②③ 手工集 + classes.txt + dataset.yaml
├── rest_labels/         # ⑤ 预测/回填标签
├── predict_out/predict1/
├── final_dataset/       # ⑥ 70/20/10 复制划分
└── result/
    ├── yolov8n/         # ④ 第一次训练
    └── yolov8n-2/       # ⑦ 第二次训练
```

## 结论

- `tool_core` 的 extract / move20 / build_yaml / train / predict / post_predict_copy / run_split **全链路可跑通**。
- 抽帧命名、20% 移动防呆、yaml 生成、训练 SAVE_DIR、最终划分复制语义与 TECH_DOC 一致。
- 微型训练 mAP 为 0 是超参/数据量导致，**不是流程失败**；权重文件正常落盘。
- 原项目 `D:\00software\新建文件夹 (2)` 未被修改。

## 复现

```bat
D:\00software\anaconda\envs\yolo\python.exe ^
  "D:\00software\mimo\yolo train\yolo-dataset-toolkit\docs\e2e_run_7tabs.py"
```
