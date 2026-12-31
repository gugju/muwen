# 视觉数据标注与模型训练部署软件 V8.1.1 — Technical Documentation (English)

Application version: **8.1.1**; document date: 2026-12-31. The historical `v4.1` and `v4.0` tags remain unchanged.

For deployment, maintenance, and extension. Describes the current Qt implementation, not the archived tkinter architecture. [中文](TECH_DOC.zh-CN.md) · [Usage](README.md) · [Changelog](CHANGELOG.md).

The desktop window, training console and generated training configurations use the name and version from product_info.py. The About dialog copies only the product name and version.

## 1. Product Scope

| Workspace | Functions | Boundaries |
|---|---|---|
| Training workflow | Extraction, sampling, annotation, YOLO detect/SEG training, pre-labeling, refinement, splitting, second training | Preserves seven-step semantics; external datasets can train directly |
| Model applications | Trusted local `.pt` or exported ONNX bundle, USB/video inference, class events, image auto-labeling, in-memory box editing | No identity tracking or network streams |
| Traditional ML | Class-folder classification; VOC XML localization/classification; HOG + HSV + SVM | Separate classifier/localizer; not a universal recognizer |

The GUI thread updates Qt widgets. Training and PT inference run in Python subprocesses. Dataset workers can load the PyO3 extension. A separate Rust process handles streaming ONNX inference. Task launchers enforce mutual exclusion. Multi-model training queues run sequentially, not concurrently with inference or annotation.

**v5.0** studio.py adds the project home, project creation, recent folders, progress and collapsible workspace navigation.

**v5.1** The dataset browser inspects and filters labels, renders paged previews and saves independent library copies or read-only snapshots under versions/.

**v5.2** epoch_metrics.py publishes per-epoch metrics from the worker. monitor_page.py compares curves and parameters without ranking different datasets.

**v5.3** Review working copies in the native Qt box and polygon editor. Pending items are sorted by minimum confidence. Saving marks a revision reviewed and backs up previous labels. Empty labels represent background.

**v6.0** The deployment page exports local .pt models to ONNX or TorchScript with a verified CPU forward pass, manifest and prediction script. The optional loopback console can repeat one desktop-approved training configuration, track progress and stop its own run. Use SSH port forwarding across hosts.

**v6.1** Shared semantic colors, system preference support, focus indicators and legacy theme IDs.

**v6.2** Compact project bar, grouped SVG navigation, project covers, pending counts and searchable logs.

**v6.3** Reorganized training setup and progress, adaptive masonry thumbnails, selection counts and a sample inspector.

**v6.4** Native fullscreen review, tool shortcuts, coordinated object selection, and focus mode in both model workspaces.

**v6.5** Metric cards, hover readouts, dashed comparison curves, export specifications and a theme-aware web dashboard.

**v7.0** Unified desktop and web themes across project navigation, data review, training, deployment, history and charts. Remote runs are identified separately.

**v7.1** Defer JPEG preview encoding until publication, reuse verified image dimensions and add a synthetic benchmark.

**v7.4** Optional PyO3 backend for parallel file hashing, YOLO parsing and cached thumbnails with Python fallback.

**v7.8** Rust ONNX detection and segmentation, streaming video inference, standalone Windows bundles and device benchmarks.

**v8.0** Python retains Qt, training and annotation. Rust accelerates dataset inspection and runs ONNX inference. See [native guide](docs/native.md).

**v8.1** Select Auto, CPU, CUDA or TensorRT for live ONNX inference. The page shows the active engine and cache status. TensorRT caches are scoped by model, GPU, driver API and runtime versions.

## 2. Environment and Deployment

Windows 10/11; Python 3.11 recommended. CPU execution is available for YOLO and traditional ML; larger YOLO training benefits from a compatible NVIDIA GPU/PyTorch installation. A recommended baseline does not imply acceptance of all Python/dependency combinations.

[requirements.txt](requirements.txt) lower bounds: ultralytics≥8.4.0, opencv-python≥4.8.0, numpy≥1.24, PySide6≥6.6, Pillow≥9.0, PyYAML≥6.0. These are ranges, not a locked environment.

Prepare and run manually from the repository root:

```powershell
conda create -n yolo python=3.11 -y
conda activate yolo
python -m pip install -r requirements.txt
pwsh -NoProfile -File launch_tool.ps1 -CheckOnly
python yolo_tool.py
```

GUI Python needs PySide6/Pillow; YOLO compute Python must actually import torch/ultralytics; SVM needs OpenCV/NumPy/Pillow. GUI and compute interpreters may differ. Separate labelImg/Labelme environments are recommended.

For labelImg 1.8.6, `patch_labelimg_local.py` addresses Chinese YOLO class lists and PyQt5 crashes. Run the script with the labelImg environment's Python. The default is a read-only check; explicit `--apply` validates source anchors, backs up files and patches them. The toolkit never runs it automatically. See the [external annotation guide](docs/external-annotation.md#labelimg-兼容修复).

Double-click `启动工具.bat` to invoke `launch_tool.ps1` for checking and launching. Step ③/model applications configure compute environments. Environment discovery is bounded; paths are saved only after applying the selection. Deep custom locations may need manual addition.

GUI jobs do not automatically install/download dependencies or weights. Prepare trusted local `.pt` files; GPU AMP checks also require complete `yolo26n.pt` in the working directory. Once resources are present, processing requires no network. The old standalone `tool_core.py` CLI retains its original behavior and is not covered by this GUI offline-policy claim.

## 3. Module Architecture

```mermaid
flowchart TD
    A["yolo_tool.py: App / Qt GUI thread"] --> B["JobRunner: Popen / queue / QTimer"]
    B --> C["tool_core.py: data primitives"]
    B --> D["task_jobs.py: detect / SEG"]
    A --> E["live_page.py: QProcess"]
    E --> F["live_worker.py: models / video / images"]
    F --> G["live_events.py / image_annotations.py"]
    A --> H["classic_page.py: QProcess"]
    H --> I["classic_worker.py / classic_ml.py: SVM"]
    E --> J["opencv_annotations.py: in-memory boxes"]
    H --> K["opencv_annotations.py: VOC saving"]
```

| Module | Responsibility |
|---|---|
| `workflow_status.py` | Read-only project inventory and per-split annotation coverage, delivered through the UI queue |
| `yolo_tool.py` / `studio.py` | Project home, navigation and shared training entry point |
| `library_page.py` / `dataset_library.py` / `native_editor.py` | Background scans, dataset copies, annotation and review |
| `monitor_page.py` / `epoch_metrics.py` | Epoch events, charts and comparisons |
| `deployment_page.py` / `deploy_worker.py` / `deploy_predict.py` | Desktop controls, isolated export verification and inference script |
| `remote_server.py` / `web_console/` | Loopback HTTP and browser UI. Qt polls a bounded command queue and publishes state snapshots. |
| `app_config.py` | JSON settings and legacy migration |
| `task_manager.py` | TaskManager owns exclusion and stop routing. JobRunner schedules serial subprocesses. |
| `training_batch.py` | Frozen parameters, ordered output correlation, final-epoch metrics and CSV |
| `project_store.py` / `history_dialog.py` | SQLite project registry, training history and reuse |
| `tool_core.py` / `task_jobs.py` | Original extraction/sampling/pairing/splitting; new detect/SEG entry points and offline guards |
| `annotation_io.py` | Annotation validation, conversion, common geometry, training copies |
| `dataset_sources.py` / `editor_sources.py` | External training resolution; editor snapshots, preparation, synchronization |
| `annotation_tools.py` / `annotation_dialogs.py` | Editor adapters, conversion UI, installation guidance |
| `environment_check.py` / `environment_probe.py` / `environment_dialog.py` | Bounded discovery, isolated dependency/GPU checks, Qt reports |
| `live_page.py` / `live_worker.py` / `live_events.py` | Active inference UI/process, appearance rules, event storage |
| `image_annotations.py` / `opencv_annotations.py` | Image auto-labeling; HighGUI manual boxes |
| `classic_page.py` / `classic_worker.py` / `classic_ml.py` | SVM workspace, protocol, algorithms |
| `classic_preprocessing.py` | Lightweight parameter contract, color/grayscale branches and localization contour filtering; lazy heavy imports |
| `qt_theme.py` / `qt_charts.py` | Five palettes plus system mode, icons and detect/SEG comparisons. Keep web_console/themes.json with the desktop application. |

`realtime_panel.py`, `realtime_job.py`, and `realtime_core.py` are early implementations not connected to the current GUI. Their rules/storage do not describe active live inference. `yolo_tool_tk.py` and old `ui_*` modules are archives.

### Local training history and task lifecycle

Each window uses TaskManager for one foreground task. The queue advances after launch failures and nonzero exits. Stopping marks the active job stopped and pending jobs cancelled in one transaction. Closing waits for exit and persistence. Read-only project scans run independently.

`projects.sqlite3` sits next to `config.json` and uses SQLite user_version 1. Normalized absolute paths identify projects. Each batch has an ID and each model records its own ID, stage, dataset path, submitted parameters, timestamps, status, error, exit code, output and final metrics (B for boxes, M for masks). Changing the selected project leaves batch ownership intact. Locked, corrupt or newer databases produce a warning and allow training to proceed. Back up datasets and weights separately.

The dialog shows up to 200 recent records for the selected project. Unfinished jobs from other sessions remain unconfirmed. Older runs remain available through manual CSV analysis. Selecting a weight fills step ⑤ without starting inference.

## 4. Seven-Step Workflow and Sources

1. ① Extract frames into `images_all/` at the selected rate, with optional similar-frame filtering.
2. ② Randomly **move** 20% into `dataset/` by default; split that manual subset 70/30 into train/val and create the class table.
3. ③ labelImg edits boxes; Labelme edits boxes/polygons. Read results after saving/closing.
4. ④ Select detect/SEG and a trusted local model; validate labels, create a training copy, train.
5. ⑤ Predict remaining images with `best.pt` in a new directory; synchronize labels into `rest_labels/`. Re-prediction confirms and backs up replaced labels.
6. ⑥ Refine remaining labels, then **copy** into `final_dataset/` using default 70/20/10 splitting. The initial manual 20% is not automatically merged.
7. ⑦ Train again on the final dataset.

After 200 ms without further path edits, a single background scan collects file counts. Only the most recent request can update the UI. Tab, theme and ratio changes reuse the snapshot. Refresh manually after external edits. Step ③ counts matching TXT/XML/JSON files including empty labels. Content validation runs separately before training. Steps ④/⑦ keep actions visible. The log expands on errors.

Step ⑥ checks annotations in the background, retaining JSON/XML to TXT synchronization. Preview, confirmation and execution share `split_counts` with rounding remainders assigned to test. Missing labels are skipped by default. Background mode creates empty TXT files only in the output copy. Changes in paired or missing counts abort the operation before copying.

Existing YOLO defaults: epochs=300, imgsz=224, batch=32, patience=50, workers=2. They are not universally optimal. Larger imgsz may help small targets; lower batch for insufficient VRAM. Blank advanced fields do not force framework-default overrides.

External training accepts image/label **parent directories** containing train/val (optional test), or ④/⑦ can create and select a split copy from flat, paired directories. Existing splits are not reshuffled; arbitrary YAML split-path lists are not resolved. Editing uses a **specific subset or flat directory**. Step ⑥ external mode disables project final splitting. See [External training](docs/external-dataset.md) / [External refinement](docs/external-annotation.md).

④/⑤/⑦ accept trusted weights outside the project and pass resolved paths to the worker. Each successful YOLO run can save `training_analysis.md` alongside metrics, using offline rules to suggest parameter experiments. No suggestions are applied automatically. See the [training analysis guide](docs/training-analysis.md).

## 5. Annotation and Geometry Contracts

| Context | Format |
|---|---|
| YOLO detection | `class cx cy width height`, coordinates normalized to 0–1 |
| YOLO SEG | `class x1 y1 ... xn yn`, real normalized polygon vertices |
| Pascal VOC | Same-stem XML, class names and pixel boxes; SVM localization and conversion |
| Labelme | JSON rectangle/polygon |
| SVM image classification | Folder names are labels; no per-image TXT/XML |

The class-list TXT file (for example, `classes.txt`) has one class name per line; this is distinct from per-image YOLO annotation TXT. YAML contributes only `names`; `download` is not executed and path/train/val do not redirect directories. IDs are contiguous from 0, names nonempty/unique. External sources do not fall back to project classes.

Pair by stem, process current-level JPG/JPEG/PNG without recursion; relevant entry points reject same stems with different extensions. Coordinates follow original pixel orientation without implicit EXIF autorotation. Coexisting TXT/XML/JSON generally selects the newest modification; conversion allows an explicit source format.

Boxes cannot generate real masks. Polygon bounding boxes are produced only in separate outputs/training copies. Circles, lines, bitmap masks, holes/multi-contour instances are not silently approximated. VOC export does not guarantee extra difficult/truncated metadata. YOLO may skip missing labels after warning; SVM localization **rejects missing XML**. Zero-object predictions are not human-confirmed background. See [Annotation/training contracts](docs/annotation-workflow.md).

## 6. Model Applications and Events

Actual `task` determines detect/segment, not filenames. Classification/pose/OBB are unsupported. Live SEG counts/displays boxes, not masks or mask areas. Inputs are USB/local video, not RTSP/network streams.

Counts are **current-frame boxes**, not cumulative counts or identity IDs. Selected classes trigger on first appearance, not continuous presence. Observed absence for at least 1 second re-arms a class, subject to its cooldown. Long gaps between positive detections due to slow inference are not disappearance. Video reads sequentially without skipping using source time; USB uses runtime. Stopped counts represent the last frame.

Events stage in `.pending-*`; complete snapshot/JSON precedes directory commit and JSONL append. `event.json` is the primary record; the UI keeps the latest 200 rows. No whole-video recording, upload, or external notification.

Image auto-labeling exports original IDs in YOLO detect/SEG labels, image copies, and previews; filtering does not renumber. Empty TXT counts as saved but needs review; failed images are not successful pairs. `processed = saved + failed`, empty is a subset of saved, and stopping may leave processed below total. Transfer to ③/⑥ only fills paths, without automatic editing/splitting. See [Live inference](docs/live-detection.md) / [Image labeling](docs/image-annotations.md).

## 7. Traditional Machine Learning

Classification/localization train separately; prediction tasks must match models.

- Default features: 64×64 images/crops; **1764-dimensional** HOG + 8×4×4=**128-dimensional** HSV; L2-normalize separately, concatenate, normalize again: **1892 dimensions**, bit-identical to 4.0. In 4.1, width/height range from 32 to 128 in multiples of 16; dimensions are `36×((width−16)/8+1)×((height−16)/8+1)+128`. Disabling color zeroes the 128-dimensional branch.
- SVM: OpenCV `C_SVC`, linear kernel, C=2; CPU, up to 10000 feature samples, no automatic hyperparameter search; each XML is capped at 64 MB. Oversize training fails without a completion index; reduce canvas size or samples.
- Classification: 2–50 classes, ≥3 distinct images/class; seed=42, about 20% per-class validation, ≥2 training/1 validation images. Always chooses a learned class; no reliable unknown-object rejection.
- Localization: ≥4 images, 1–50 classes, each in ≥3 images, same-stem VOC XML for every image. Split by **original image** with ≥2 training/1 validation images per class; crops come only from training images. One-vs-rest per class, other objects and low-overlap background regions as negatives, ≥3 background crops.
- Search: 0.75/1/1.25 templates from median relative training-box sizes; longest side ≤960, separate-axis mapping back. Default cap 3000 candidates (allowed 200–20000); overflow increases stride and can miss small objects.
- Postprocessing: default signed SVM margin threshold 0, **not probability**; same-class IoU>0.35 NMS, ≤100 boxes in total.
- Metrics: classification accuracy/confusion matrix (true rows/predicted columns); full-image localization matches at IoU≥0.5 for P/R, **not mAP**.

4.1 preprocessing: resize → brightness/contrast → Gaussian/median denoising → Lab-lightness CLAHE → color/grayscale branches. HSV histograms optionally use a range mask; H lower>upper wraps across zero for red. The grayscale branch applies fixed/Otsu/adaptive thresholding (optional inverse) → HSV mask → morphology → Canny → HOG. Morphology may expand mask boundaries; color histograms still use the original HSV mask. Kernels/adaptive neighborhoods use feature-canvas pixels. S/V bounds, odd kernels and other parameters are validated.

Optional localization contour filtering finds external nonzero contours in the final HOG input. A positive SVM candidate survives only if at least one contour meets every area/aspect/circularity/fill condition, before NMS. Geometry maps back to the original image (area in pixel²). It filters existing boxes, cannot recover misses or tighten boxes, requires thresholding/HSV/Canny, and is ignored for classification. The read-only, stretched three-panel preview is not an accuracy evaluation; actual localization processes crops. Parameter ranges and usage: [SVM guide](docs/classic-ml.md).

New format: `opencv-classic-v2`, feature ID `hog-hsv128-preprocess-l2-v2`. `model.json` is written only on complete training with `preprocessing` / `feature_size`; training/prediction reports also record parameters. Prediction **only uses saved model values**, never current training controls; changed parameters require retraining. Reading model parameters is read-only and does not import OpenCV. Legacy `opencv-classic-v1` / `hog64-hsv128-l2-v1` models retain defaults; 4.0 cannot read v2. Missing parameters or mismatched SVM dimensions are rejected. Indexes are **not labels**, and SVM XML is not VOC. In-memory FileStorage handles Unicode paths without pickle/joblib; load trusted models only.

Exact duplicate images are rejected, but same-scene/consecutive frames can still leak. Fixed features are sensitive to clutter, occlusion, and scale changes. No real-time/general-accuracy guarantee; accept real performance using independently captured scenes. See [SVM guide](docs/classic-ml.md).

## 8. Subprocess Protocols and Lifecycle

| Path | Protocol | Lifecycle |
|---|---|---|
| JobRunner / task_jobs | UTF-8 logs, `SAVE_DIR:` and `JOB_ERROR:`. At most 200 events per poll, with a 50 ms idle delay | The reader thread waits for exit. Stop cancels pending jobs and targets the owned process tree on Windows. |
| live_worker / HighGUI | First stdin JSON line; stdout `YOLO_LIVE:` JSON with type; subsequent stdin `stop` | Prefer graceful stop, kill owned process after 5 seconds if needed; live/image loading 90 seconds or no processing messages for 60 seconds requests stop |
| classic_worker | First stdin JSON; stdout `CV_ML:` JSON; action inspect/train/predict/preprocess; subsequent stop | Heartbeat every 2 seconds; 90 seconds inactive requests stop, kill after 5 seconds if needed; distinguish ended/error/stopped |

Windows uses `PeekNamedPipe` for readable-only stdin consumption, avoiding blocking/native-library loading conflicts. Raw first-line reads prevent text-buffer prefetch of control commands. GUI validates size/JSON/images and preserves newest throttled previews. Arbitrary stdout text does not prove success. Worker/page source defines exact fields, not a separately stable public API.

## 9. Output and Configuration

```text
project-root/
  images_all/                 Extracted/remaining images
  dataset/                   Initial manual subset/classes
  rest_labels/               Remaining labels, .prediction_backups/
  final_dataset/             Final copied split of remaining images
  training_data/             Training copies per task/model
  predict_out/               New directory per prediction
  annotation_exports/        Separate conversion output
  result/                    YOLO runs, weights/best.pt, results.csv
```

Independent output locations:

```text
events/time-ID/              session.json, events.jsonl, eventID/{snapshot.jpg,event.json}
images/auto-label-time-ID/   images/, labels/, previews/, classes.txt, report.json
svm/svm-classify-time-ID/    classifier.xml, report.json, model.json
svm/svm-detect-time-ID/      detector-N.xml, report.json, model.json
results/svm-predict-time-ID/ previews/, report.json, predictions.csv (classification) or Annotations/ (localization)
```

GUI-side `config.json` remembers paths/themes/tasks and traditional-mode parameters and is Git-ignored. **Schema `version: 2` is not application 4.1**; display uses `APP_VERSION`. Legacy model values migrate to models lists; corrupt configuration is backed up to `.bak` where possible. Missing preprocessing uses defaults; invalid saved preprocessing shows a warning and resets to defaults. Config backup does not recover deleted datasets/models/runtime output.

## 10. Safety, Recovery, and Licensing

Training copies/conversion/model applications generally read and write separately. Step ② moves images; confirmed external editing modifies selected labels. “All operations preserve originals” would be false.

External editing snapshots TXT/XML/JSON with a manifest under `.annotation_backups/external-time-ID/originals/`. Failure prevents editor launch; source images do not move. Preparation can generate derived classes.txt/JSON/TXT while preserving the selected class file and backing up replacements. Close the editor and preserve current edits before inspecting/copying backups back. Same-name files are overwritten; post-backup additions are not automatically removed.

Two OpenCV entry points: the model-application **in-memory experiment never saves**; traditional-workspace **VOC mode** uses S/Ctrl+S for the current image, `.xml.bak-*` before overwrite, no overwrite on backup failure, and confirmation for empty-background XML. Closing/stopping discards unsaved edits.

Failures/stops can leave reports/staging; missing completion markers do not mean success, and automatic empty labels are not verified background. Historical copies/events/backups are not purged automatically; manage disk capacity.

Untrusted `.pt` deserialization may execute content; use trusted weights. Reports expose paths/hardware; snapshots contain source imagery. Review privacy before sharing. The repository [MIT license](LICENSE) does not replace Ultralytics/editor/dependency licenses; review commercial terms separately. Frozen copyright materials and archives are unchanged by this documentation.

## 11. Verification and Gaps

4.1 verification passed: **155** ordinary tests, **37** separate Qt tests (16 traditional + 21 model applications), compile/diff checks, real Qt→subprocess preprocessing previews/nondefault classification and localization/reload/prediction/VOC saving. Legacy seven-step/five-theme/three-size and traditional-mode five-theme/two-size smoke passed. Parameter tabs and the `v4.1` badge were visually checked; customer config/synthetic sources remained unchanged. Tests cover bit-identical defaults, invalid parameters/dimensions, and the 64 MB model guard. All training used isolated synthetic data, not real-object accuracy acceptance. Reproduction commands below and in [CHANGELOG](CHANGELOG.md).

4.0 release evidence: **139** ordinary tests, **31** separate Qt tests, original seven-step/five-theme/three-size smoke, real Qt→SVM classification/localization, reload, VOC save/backup passed. Screenshots were inspected for `v4.0`; isolated configs preserved customer settings. Future tests can change counts.

From repository root in an appropriate environment:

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

Run Qt/torch checks in separate processes to avoid machine-specific DLL ordering. `docs/run_legacy_qt_smoke.py` requires **parent-directory** session asset `smoke_qt.py`; it is not a standalone fresh-clone test. Machine/dataset smoke tests may also require specified editors, weights, or data. See [CHANGELOG](CHANGELOG.md) and feature guides.

Synthetic samples/random SEG models test pipelines/formats, not real-object accuracy. Actual USB, human editor drag/save, and real-data classification/localization still require on-site acceptance. No network inference, identity tracking, automatic hyperparameter search, or universal unknown-class recognition; not all hardware/version combinations are tested.

## 12. Versioning and Maintenance

Validate each release before committing locally. Keep `v4.1` and `v4.0` (at `259fa87`) unchanged; no GitHub Release page is created. Keep application version, README badge, bilingual docs and CHANGELOG synchronized; clarify ambiguous increments first.

Verified changes commit locally first; remote pushes need explicit authorization. Preserve unrelated edits, tags, and frozen materials. Recheck task exclusion/stopping/failed outputs, class IDs, coordinates, and backups when modifying task entry points.

Entry points: [GUI](yolo_tool.py), [YOLO jobs](task_jobs.py), [Annotations](annotation_io.py), [Live worker](live_worker.py), [SVM](classic_ml.py), [Version tests](tests/test_release_version.py).
