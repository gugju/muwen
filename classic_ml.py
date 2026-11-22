"""传统视觉：HOG + HSV 颜色直方图 + OpenCV 线性 SVM。重型依赖延迟加载。"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random
import time
import uuid
import xml.etree.ElementTree as ET

from annotation_io import Shape, annotation_text, images_in, read_annotation
from classic_preprocessing import DEFAULTS, Preprocessor, feature_size, validate_preprocessing

FORMAT = "opencv-classic-v1"
FEATURE = "hog64-hsv128-l2-v1"
FEATURE_SIZE = 1892
FORMAT_V2 = "opencv-classic-v2"
FEATURE_V2 = "hog-hsv128-preprocess-l2-v2"
MAX_SVM_BYTES = 64 * 1024 * 1024


class Stopped(Exception):
    pass


def check_stop(stop):
    if stop.is_set():
        raise Stopped("任务已停止")


def required_dir(text, title):
    if not text or not str(text).strip():
        raise ValueError(f"请选择{title}")
    path = Path(text).resolve()
    if not path.is_dir():
        raise ValueError(f"{title}不存在：{path}")
    return path


def output_dir(text, sources=()):
    if not text or not str(text).strip():
        raise ValueError("请选择独立输出目录")
    path = Path(text).resolve()
    if path.exists() and not path.is_dir():
        raise ValueError("输出位置不是目录")
    if any(path == source or source in path.parents for source in sources):
        raise ValueError("输出目录不能放在训练图片、类别文件夹或原标签目录内")
    return path


def scan_dataset(options, stop=None):
    task = options.get("task")
    records, names = [], []
    if task == "classify":
        root = required_dir(options.get("data_dir"), "分类数据根目录")
        directories = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
        if not 2 <= len(directories) <= 50:
            raise ValueError("整图分类需要 2–50 个类别文件夹；不要选 train / val 的父目录")
        names = [p.name for p in directories]
        for class_id, directory in enumerate(directories):
            images = images_in(directory)
            if len(images) < 3:
                raise ValueError(f"类别 {directory.name} 至少需要 3 张不同图片，才能分开训练和验证")
            records.extend(dict(image=p, class_id=class_id) for p in images)
        sources = [root]
    elif task == "detect":
        root = required_dir(options.get("data_dir"), "检测图片目录")
        labels = required_dir(options.get("labels_dir"), "Pascal VOC XML 目录")
        images = images_in(root)
        if len(images) < 4:
            raise ValueError("检测训练至少需要 4 张已标注图片；背景图也需要明确保存空 XML")
        class_set = set()
        for image in images:
            if stop is not None:
                check_stop(stop)
            source = labels / (image.stem + ".xml")
            if not source.is_file():
                raise ValueError(f"缺少 {source.name}；缺标签不等于已确认背景")
            if source.stat().st_size > 4 * 1024 * 1024:
                raise ValueError(f"VOC XML 过大：{source.name}")
            try:
                tree = ET.parse(source)
                classes = [obj.findtext("name", "").strip() for obj in tree.findall("object")]
            except ET.ParseError as exc:
                raise ValueError(f"VOC XML 无法解析：{source.name}") from exc
            if any(not name for name in classes):
                raise ValueError(f"类别名为空：{source.name}")
            class_set.update(classes)
            records.append(dict(image=image, source=source))
        names = sorted(class_set)
        if not 1 <= len(names) <= 50:
            raise ValueError("检测数据需要 1–50 个实际目标类别，不能全部为空框")
        for record in records:
            shapes, size = read_annotation(record["image"], record["source"], names, "voc")
            record.update(shapes=shapes, size=size)
        for name in names:
            count = sum(any(s.label == name for s in record["shapes"]) for record in records)
            if count < 3:
                raise ValueError(f"类别 {name} 至少需要出现在 3 张不同图片中，才能按原图划分训练/验证")
        sources = [root, labels]
    else:
        raise ValueError("请选择整图分类或目标定位＋分类")
    seen = {}
    for index, record in enumerate(records):
        if stop is not None:
            check_stop(stop)
        digest = hashlib.sha256(record["image"].read_bytes()).hexdigest()
        if digest in seen:
            raise ValueError(f"图片内容重复：{seen[digest].name} / {record['image'].name}；请去重，避免训练/验证泄漏")
        seen[digest] = record["image"]
        record["index"] = index
    return dict(task=task, names=names, records=records, sources=sources)


def split_records(dataset, seed=42):
    records, names = dataset["records"], dataset["names"]
    rng = random.Random(seed)
    if dataset["task"] == "classify":
        train, val = [], []
        for class_id in range(len(names)):
            group = [r for r in records if r["class_id"] == class_id]
            rng.shuffle(group)
            count = max(1, min(len(group) - 2, round(len(group) * .2)))
            val.extend(group[:count])
            train.extend(group[count:])
        return train, val
    count = max(1, round(len(records) * .2))
    for _ in range(500):
        ordered = list(records)
        rng.shuffle(ordered)
        val, train = ordered[:count], ordered[count:]
        if all(sum(any(s.label == name for s in r["shapes"]) for r in train) >= 2
               and any(any(s.label == name for s in r["shapes"]) for r in val) for name in names):
            return train, val
    raise ValueError("无法按原图生成各类别都有样本的训练/验证划分；请增加独立场景样本")


def decode_image(path):
    import cv2
    import numpy as np
    image = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), dtype=np.uint8),
                         cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"图片无法解码：{Path(path).name}")
    return image


class Features(Preprocessor):
    def __init__(self, config=None):
        import cv2
        super().__init__(config)
        self.hog = cv2.HOGDescriptor((self.config["width"], self.config["height"]), (16, 16), (8, 8), (8, 8), 9)

    def extract(self, frame):
        import cv2
        import numpy as np
        pic, gray, mask = self.process(frame)
        hog = self.hog.compute(gray).ravel()
        hist = (cv2.calcHist([cv2.cvtColor(pic, cv2.COLOR_BGR2HSV)], [0, 1, 2], mask,
                            [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
                if self.config["use_color"] else np.zeros(128, dtype=np.float32))
        hog /= max(float(np.linalg.norm(hog)), 1e-12)
        hist /= max(float(np.linalg.norm(hist)), 1e-12)
        feature = np.concatenate((hog, hist)).astype(np.float32)
        feature /= max(float(np.linalg.norm(feature)), 1e-12)
        return feature


def fit_svm(features, labels):
    import cv2
    import numpy as np
    if len(features) > 10000:
        raise ValueError("第一版最多训练 10000 个特征样本，请减少图片或目标数量")
    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_LINEAR)
    svm.setC(2.0)
    svm.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 5000, 1e-6))
    svm.train(np.asarray(features, dtype=np.float32), cv2.ml.ROW_SAMPLE, np.asarray(labels, dtype=np.int32))
    return svm


def save_svm(svm, path):
    import cv2
    storage = cv2.FileStorage("", cv2.FILE_STORAGE_WRITE | cv2.FILE_STORAGE_MEMORY | cv2.FILE_STORAGE_FORMAT_XML)
    svm.write(storage, "svm")
    content = storage.releaseAndGetString().encode("utf-8")
    if len(content) > MAX_SVM_BYTES:
        raise ValueError("SVM 模型超过 64 MB，无法安全重载；请减小特征尺寸或训练样本量")
    Path(path).write_bytes(content)


def load_svm(path, expected_size=FEATURE_SIZE):
    import cv2
    path = Path(path)
    if not path.is_file() or path.stat().st_size > MAX_SVM_BYTES:
        raise ValueError(f"SVM 文件缺失或超过 64 MB：{path.name}")
    storage = cv2.FileStorage(path.read_text(encoding="utf-8"), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
    svm = cv2.ml.SVM_create()
    svm.read(storage.getNode("svm"))
    storage.release()
    if not svm.isTrained() or svm.getVarCount() != expected_size or svm.getKernelType() != cv2.ml.SVM_LINEAR or svm.getType() != cv2.ml.SVM_C_SVC:
        raise ValueError("SVM 特征/核类型不兼容，请选择本工具训练的模型")
    return svm


def intersection(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def iou(a, b):
    overlap = intersection(a, b)
    return overlap / max(1e-12, area(a) + area(b) - overlap)


def nms(detections, threshold=.35, limit=100):
    kept = []
    for det in sorted(detections, key=lambda d: d["score"], reverse=True):
        if not any(det["class_id"] == k["class_id"] and iou(det["box"], k["box"]) > threshold for k in kept):
            kept.append(det)
            if len(kept) >= limit:
                break
    return kept


def crop(frame, box):
    x1, y1, x2, y2 = box
    return frame[max(0, math.floor(y1)):min(frame.shape[0], math.ceil(y2)),
                 max(0, math.floor(x1)):min(frame.shape[1], math.ceil(x2))]


def shape_box(shape):
    (x1, y1), (x2, y2) = shape.points
    return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]


def training_templates(train, names):
    import numpy as np
    templates = []
    for name in names:
        sizes = [(shape_box(s)[2] - shape_box(s)[0], shape_box(s)[3] - shape_box(s)[1], r["size"])
                 for r in train for s in r["shapes"] if s.label == name]
        rw = float(np.median([w / size[0] for w, h, size in sizes]))
        rh = float(np.median([h / size[1] for w, h, size in sizes]))
        for factor in (.75, 1.0, 1.25):
            pair = [min(1.0, rw * factor), min(1.0, rh * factor)]
            if pair not in templates:
                templates.append(pair)
    return templates


def background_boxes(width, height, targets, rng, count=8):
    boxes = []
    for _ in range(400):
        w, h = rng.randint(max(8, width // 12), max(8, width // 2)), rng.randint(max(8, height // 12), max(8, height // 2))
        w, h = min(width, w), min(height, h)
        x, y = rng.randint(0, width - w), rng.randint(0, height - h)
        box = [x, y, x + w, y + h]
        if all(intersection(box, t) <= .02 * min(area(box), area(t)) for t in targets):
            boxes.append(box)
            if len(boxes) == count:
                break
    return boxes


def axis_positions(size, window, stride):
    positions = list(range(0, size - window + 1, stride))
    if not positions or positions[-1] != size - window:
        positions.append(size - window)
    return positions


def sliding_windows(width, height, templates, max_windows):
    sizes = sorted(set((max(8, min(width, round(rw * width))), max(8, min(height, round(rh * height))))
                       for rw, rh in templates))
    factor = 1.0
    while True:
        grids = []
        for w, h in sizes:
            w, h = min(w, width), min(h, height)
            stride = max(4, round(min(w, h) * .4 * factor))
            xs, ys = axis_positions(width, w, stride), axis_positions(height, h, stride)
            grids.append((w, h, xs, ys))
        total = sum(len(xs) * len(ys) for w, h, xs, ys in grids)
        if total <= max_windows:
            return [[x, y, x + w, y + h] for w, h, xs, ys in grids for y in ys for x in xs], factor
        if factor > 10000:
            raise ValueError("候选框上限太小，无法覆盖模型的滑窗尺寸")
        factor *= 1.3


def detect(frame, models, signs, templates, extractor, stop, margin=0., max_windows=3000):
    import cv2
    import numpy as np
    height, width = frame.shape[:2]
    scale = min(1.0, 960 / max(width, height))
    pic = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale)))) if scale < 1 else frame
    boxes, stride_factor = sliding_windows(pic.shape[1], pic.shape[0], templates, max_windows)
    detections = []
    filtered_boxes = {}
    for offset in range(0, len(boxes), 128):
        check_stop(stop)
        batch = boxes[offset:offset + 128]
        matrix = np.asarray([extractor.extract(crop(pic, box)) for box in batch], dtype=np.float32)
        for class_id, model in enumerate(models):
            raw = model.predict(matrix, flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)[1].ravel() * signs[class_id]
            if not np.isfinite(raw).all():
                raise ValueError("SVM 返回非有限分数")
            for index in np.flatnonzero(raw > margin):
                b = batch[index]
                key = tuple(b)
                if extractor.config["filter_enabled"]:
                    if key not in filtered_boxes:
                        filtered_boxes[key] = extractor.accepts(crop(pic, b), (width / pic.shape[1], height / pic.shape[0]))
                    if not filtered_boxes[key]:
                        continue
                # rounded resize 在宽高上的比例略有不同，分别映射，不能只除以 scale。
                original = [b[0] * width / pic.shape[1], b[1] * height / pic.shape[0],
                            b[2] * width / pic.shape[1], b[3] * height / pic.shape[0]]
                detections.append(dict(class_id=class_id, box=original, score=float(raw[index])))
    return nms(detections), dict(searched_windows=len(boxes), stride_factor=stride_factor)


def detection_metrics(records, predictions, names):
    counts = [dict(tp=0, fp=0, fn=0) for _ in names]
    for record, detections in zip(records, predictions):
        remaining = [(names.index(s.label), shape_box(s)) for s in record["shapes"]]
        for det in sorted(detections, key=lambda d: d["score"], reverse=True):
            matches = [(iou(det["box"], b), index) for index, (cls, b) in enumerate(remaining) if cls == det["class_id"]]
            best = max(matches, default=(0., -1))
            if best[0] >= .5:
                counts[det["class_id"]]["tp"] += 1
                remaining.pop(best[1])
            else:
                counts[det["class_id"]]["fp"] += 1
        for cls, _ in remaining:
            counts[cls]["fn"] += 1
    def summary(c):
        return dict(c, precision=c["tp"] / max(1, c["tp"] + c["fp"]), recall=c["tp"] / max(1, c["tp"] + c["fn"]))
    overall = {key: sum(c[key] for c in counts) for key in ("tp", "fp", "fn")}
    return dict(iou_threshold=.5, overall=summary(overall), per_class={name: summary(c) for name, c in zip(names, counts)})


def write_json(path, data):
    path = Path(path)
    pending = path.with_name(path.name + ".pending")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def train(options, stop, publish):
    import cv2
    import numpy as np
    preprocessing = validate_preprocessing(options.get("preprocessing"))
    dataset = scan_dataset(options, stop)
    train_set, val_set = split_records(dataset)
    output = output_dir(options.get("output_dir"), dataset["sources"])
    output.mkdir(parents=True, exist_ok=True)
    bundle = output / ("svm-" + dataset["task"] + "-" + time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8])
    bundle.mkdir()
    publish("session", path=str(bundle))
    report = dict(status="running", task=dataset["task"], names=dataset["names"], feature=FEATURE_V2,
                  preprocessing=preprocessing, feature_size=feature_size(preprocessing),
                  train_images=[str(r["image"]) for r in train_set], validation_images=[str(r["image"]) for r in val_set],
                  split_seed=42, caution="验证按原图随机划分；连续帧/同场景仍可能泄漏，需要另拍独立场景验证。")
    write_json(bundle / "report.json", report)
    try:
        extractor = Features(preprocessing)
        features, labels = [], []
        rng = random.Random(42)
        for index, record in enumerate(train_set):
            check_stop(stop)
            frame = decode_image(record["image"])
            if dataset["task"] == "classify":
                features.append(extractor.extract(frame))
                labels.append(record["class_id"])
            else:
                targets = [shape_box(s) for s in record["shapes"]]
                for shape, box in zip(record["shapes"], targets):
                    check_stop(stop)
                    if len(features) >= 10000:
                        raise ValueError("第一版最多训练 10000 个特征样本，请减少图片或目标数量")
                    features.append(extractor.extract(crop(frame, box)))
                    labels.append(dataset["names"].index(shape.label))
                for box in background_boxes(frame.shape[1], frame.shape[0], targets, rng):
                    features.append(extractor.extract(crop(frame, box)))
                    labels.append(-1)
            if len(features) > 10000:
                raise ValueError("第一版最多训练 10000 个特征样本，请减少图片或目标数量")
            publish("progress", message=f"提取训练特征 {index + 1}/{len(train_set)}", current=index + 1, total=len(train_set))
        check_stop(stop)
        manifest = dict(format=FORMAT_V2, task=dataset["task"], names=dataset["names"], feature=FEATURE_V2,
                        preprocessing=preprocessing, feature_size=feature_size(preprocessing))
        if dataset["task"] == "classify":
            svm = fit_svm(features, labels)
            check_stop(stop)
            save_svm(svm, bundle / "classifier.xml")
            actual, predicted = [], []
            for r in val_set:
                check_stop(stop)
                vector = extractor.extract(decode_image(r["image"]))[None, :]
                predicted.append(int(svm.predict(vector)[1][0, 0]))
                actual.append(r["class_id"])
            confusion = [[0] * len(dataset["names"]) for _ in dataset["names"]]
            for a, p in zip(actual, predicted):
                confusion[a][p] += 1
            report["metrics"] = dict(accuracy=sum(a == p for a, p in zip(actual, predicted)) / len(actual),
                                     validation_images=len(actual), confusion_matrix=confusion)
        else:
            if -1 not in labels or sum(y == -1 for y in labels) < 3:
                raise ValueError("没有足够的已确认背景裁剪；请添加保存了空 VOC XML 的背景图")
            models, signs = [], []
            matrix = np.asarray(features, dtype=np.float32)
            for class_id, name in enumerate(dataset["names"]):
                check_stop(stop)
                binary = np.asarray([1 if y == class_id else -1 for y in labels], dtype=np.int32)
                svm = fit_svm(matrix, binary)
                raw = svm.predict(matrix, flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)[1].ravel()
                sign = 1 if np.median(raw[binary == 1]) > np.median(raw[binary == -1]) else -1
                models.append(svm)
                signs.append(sign)
                save_svm(svm, bundle / f"detector-{class_id}.xml")
                publish("progress", message=f"训练二分类 SVM：{name}", current=class_id + 1, total=len(dataset["names"]))
            templates = training_templates(train_set, dataset["names"])
            manifest.update(signs=signs, templates=templates, default_margin=0., max_windows=3000)
            predictions = []
            for index, record in enumerate(val_set):
                check_stop(stop)
                predictions.append(detect(decode_image(record["image"]), models, signs, templates, extractor, stop)[0])
                publish("progress", message=f"完整滑窗验证 {index + 1}/{len(val_set)}", current=index + 1, total=len(val_set))
            report["metrics"] = detection_metrics(val_set, predictions, dataset["names"])
            report["background_samples"] = sum(y == -1 for y in labels)
        check_stop(stop)
        report.update(status="complete", training_samples=len(features),
                      algorithm="HOG / HSV + linear SVM" if preprocessing["use_color"] else "HOG grayscale + linear SVM")
        write_json(bundle / "report.json", report)
        # model.json 是完成标志；停止/异常留下的目录不可被当成已训练模型。
        write_json(bundle / "model.json", manifest)
        publish("trained", path=str(bundle), report=report)
        return bundle
    except BaseException as exc:
        report.update(status="stopped" if isinstance(exc, Stopped) else "failed", error=str(exc))
        write_json(bundle / "report.json", report)
        raise


def read_manifest(text):
    """轻量读取契约，可在 GUI 读取模型参数而不加载 OpenCV。"""
    root = required_dir(text, "SVM 模型目录")
    path = root / "model.json"
    if not path.is_file() or path.stat().st_size > 1024 * 1024:
        raise ValueError("模型目录缺少完整的 model.json，不能使用未完成训练")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("模型索引必须是对象")
    if manifest.get("format") == FORMAT and manifest.get("feature") == FEATURE:
        # 旧模型只能使用原默认特征，不允许给旧索引塞入新参数改变语义。
        if ("preprocessing" in manifest and manifest["preprocessing"] != DEFAULTS or
                "feature_size" in manifest and manifest["feature_size"] != FEATURE_SIZE):
            raise ValueError("旧版模型不能改变预处理；请重新训练")
        manifest["preprocessing"] = dict(DEFAULTS)
        manifest["feature_size"] = FEATURE_SIZE
    elif manifest.get("format") == FORMAT_V2 and manifest.get("feature") == FEATURE_V2:
        config = manifest.get("preprocessing")
        if not isinstance(config, dict) or set(config) != set(DEFAULTS):
            raise ValueError("新版模型缺少完整预处理配置，请重新训练")
        manifest["preprocessing"] = validate_preprocessing(config)
        if type(manifest.get("feature_size")) is not int or manifest["feature_size"] != feature_size(config):
            raise ValueError("模型特征维数与预处理尺寸不一致")
    else:
        raise ValueError("请选择本工具生成的 HOG / HSV SVM 模型目录，不是 .pt 权重")
    names = manifest.get("names")
    if (not isinstance(names, list) or not 1 <= len(names) <= 50 or
            any(not isinstance(n, str) or not n.strip() for n in names) or len(set(names)) != len(names)):
        raise ValueError("模型类别表无效")
    if manifest.get("task") == "classify":
        if len(names) < 2:
            raise ValueError("分类模型至少需要两个类别")
    elif manifest.get("task") == "detect":
        signs, templates = manifest.get("signs"), manifest.get("templates")
        if not isinstance(signs, list) or len(signs) != len(names) or any(type(v) is not int or v not in (-1, 1) for v in signs):
            raise ValueError("检测模型分数方向无效")
        if not isinstance(templates, list) or not 1 <= len(templates) <= 150 or any(
                not isinstance(t, list) or len(t) != 2 or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 < v <= 1 for v in t) for t in templates):
            raise ValueError("检测模型滑窗尺寸无效")
    else:
        raise ValueError("模型任务无效")
    return manifest


def load_bundle(text):
    manifest = read_manifest(text)
    root = Path(text).resolve()
    files = [root / "classifier.xml"] if manifest["task"] == "classify" else [root / f"detector-{i}.xml" for i in range(len(manifest["names"]))]
    models = [load_svm(path, manifest["feature_size"]) for path in files]
    return manifest, models


def preview(frame, title, detections, names):
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    image.thumbnail((1280, 900))
    if max(image.size) < 640:
        scale = 640 / max(image.size)
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))))
    sx, sy = image.width / frame.shape[1], image.height / frame.shape[0]
    path = Path("C:/Windows/Fonts/msyh.ttc")
    font = ImageFont.truetype(str(path), 18) if path.is_file() else ImageFont.load_default()
    canvas_width = max(400, image.width)
    scratch = ImageDraw.Draw(image)
    lines, line = [], ""
    for char in title:
        if scratch.textlength(line + char, font=font) > canvas_width - 16 and line:
            lines.append(line)
            line = ""
        line += char
    lines.append(line)
    lines = lines[:2]
    header = len(lines) * 26 + 6
    canvas = Image.new("RGB", (canvas_width, image.height + header), "#182D38")
    offset = (canvas_width - image.width) // 2
    canvas.paste(image, (offset, header))
    draw = ImageDraw.Draw(canvas)
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        box = (x1 * sx + offset, y1 * sy + header, x2 * sx + offset, y2 * sy + header)
        draw.rectangle(box, outline="#24BE72", width=3)
        text = names[d["class_id"]]
        pos = (box[0], max(header, box[1] - 24))
        draw.rectangle((pos[0], pos[1], pos[0] + draw.textlength(text, font=font) + 8, pos[1] + 24), fill="#176A48")
        draw.text((pos[0] + 4, pos[1]), text, font=font, fill="white")
    for index, line in enumerate(lines):
        draw.text((8, 2 + 26 * index), line, font=font, fill="white")
    import io
    stream = io.BytesIO()
    canvas.save(stream, format="JPEG", quality=88)
    return stream.getvalue()


def predict(options, stop, publish):
    import base64
    import csv
    manifest, models = load_bundle(options.get("model_dir"))
    if options.get("task") in ("classify", "detect") and options["task"] != manifest["task"]:
        raise ValueError("当前任务与 SVM 模型不一致，请切换任务或选择对应的分类/定位模型目录")
    source_text = options.get("predict_source", "").strip()
    if not source_text:
        raise ValueError("请选择待预测图片或具体图片目录")
    source = Path(source_text).resolve()
    images = images_in(source) if source.is_dir() else [source] if source.is_file() and source.suffix.lower() in (".jpg", ".jpeg", ".png") else []
    if not images:
        raise ValueError("预测来源没有 JPG / JPEG / PNG 图片")
    margin = options.get("margin", 0.)
    max_windows = options.get("max_windows", 3000)
    if type(margin) not in (int, float) or not math.isfinite(margin) or not -10 <= margin <= 10:
        raise ValueError("SVM 分数阈值必须为 -10 到 10 的有限数值，不是概率")
    if type(max_windows) is not int or not 200 <= max_windows <= 20000:
        raise ValueError("候选框上限必须是 200–20000 的整数")
    protected = [Path(options["model_dir"]).resolve()]
    if source.is_dir():
        protected.append(source)
    output = output_dir(options.get("output_dir"), protected)
    output.mkdir(parents=True, exist_ok=True)
    session = output / ("svm-predict-" + time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8])
    session.mkdir()
    (session / "previews").mkdir()
    if manifest["task"] == "detect":
        (session / "Annotations").mkdir()
    publish("session", path=str(session))
    report = dict(status="running", task=manifest["task"], names=manifest["names"], records=[], total=len(images),
                  preprocessing=manifest["preprocessing"], feature=manifest["feature"], feature_size=manifest["feature_size"],
                  model_dir=str(Path(options["model_dir"]).resolve()), margin=margin, max_windows=max_windows)
    # 预测只使用模型内参数，绝不使用当前训练控件或 options 的预处理覆盖模型。
    extractor = Features(manifest["preprocessing"])
    try:
        for index, image in enumerate(images):
            check_stop(stop)
            record = dict(image=str(image), image_name=image.name, status="failed")
            dest = session / "previews" / (image.stem + ".jpg")
            xml_dest = session / "Annotations" / (image.stem + ".xml") if manifest["task"] == "detect" else None
            try:
                frame = decode_image(image)
                if manifest["task"] == "classify":
                    class_id = int(models[0].predict(extractor.extract(frame)[None, :])[1][0, 0])
                    if not 0 <= class_id < len(manifest["names"]):
                        raise ValueError("分类模型返回未知类别")
                    detections = []
                    result = manifest["names"][class_id]
                    record.update(class_id=class_id, label=result)
                else:
                    detections, stats = detect(frame, models, manifest["signs"], manifest["templates"], extractor, stop, margin, max_windows)
                    record.update(detections=detections, **stats)
                    shapes = [Shape(manifest["names"][d["class_id"]], [(d["box"][0], d["box"][1]), (d["box"][2], d["box"][3])], "box") for d in detections]
                    text, _ = annotation_text(image, shapes, (frame.shape[1], frame.shape[0]), manifest["names"], "voc", session / "Annotations")
                    result = f"{len(detections)} 个目标 · SVM 分数非概率，需人工复核"
                check_stop(stop)
                jpeg = preview(frame, result, detections, manifest["names"])
                dest.write_bytes(jpeg)
                if xml_dest is not None:
                    xml_dest.write_text(text, encoding="utf-8")
                record.update(status="predicted", preview=str(dest), result=result)
                publish("preview", jpeg=base64.b64encode(jpeg).decode("ascii"))
            except Stopped:
                raise
            except Exception as exc:
                # 本次独立会话的新文件；失败时不留下缺预览的“成功”XML。
                dest.unlink(missing_ok=True)
                if xml_dest is not None:
                    xml_dest.unlink(missing_ok=True)
                record["error"] = str(exc)
            report["records"].append(record)
            write_json(session / "report.json", report)
            publish("prediction", record=record, current=index + 1, total=len(images))
        report["status"] = "complete"
    except Stopped:
        report["status"] = "stopped"
        raise
    finally:
        write_json(session / "report.json", report)
        if manifest["task"] == "classify":
            with (session / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["image", "class", "status", "error"])
                for r in report["records"]:
                    writer.writerow([r["image"], r.get("label", ""), r["status"], r.get("error", "")])
    publish("predicted", path=str(session), report=report)
    return session
