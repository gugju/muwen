"""仅为传统机器学习回归生成独立合成样本，不能代表真实场景准确率。"""
from pathlib import Path
import random
from PIL import Image, ImageDraw
from annotation_io import Shape, annotation_text


def background(size, seed):
    rng = random.Random(seed)
    image = Image.new("RGB", size)
    image.putdata([(v, v, v) for v in (rng.randint(125, 155) for _ in range(size[0] * size[1]))])
    return image


def classification(root, count=6):
    root = Path(root)
    for class_id, name in enumerate(("红圆", "蓝块")):
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            image = background((96, 96), class_id * 100 + index)
            draw = ImageDraw.Draw(image)
            box = (16 + index, 14 + index, 76 + index, 74 + index)
            if class_id == 0:
                draw.ellipse(box, fill=(220, 30 + index, 25))
            else:
                draw.rectangle(box, fill=(25, 35 + index, 220))
            image.save(folder / f"样本{index}.png")
    return root


def detection(root):
    root = Path(root)
    images, labels = root / "images", root / "Annotations"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    for index in range(6):
        image = background((96, 96), 500 + index)
        shapes = []
        if index < 4:
            x, y = 16 + index * 7, 20 + index * 5
            ImageDraw.Draw(image).rectangle((x, y, x + 23, y + 23), fill=(230, 25, 25))
            shapes = [Shape("红目标", [(x, y), (x + 24, y + 24)], "box")]
        path = images / f"图{index}.png"
        image.save(path)
        text, _ = annotation_text(path, shapes, (96, 96), ["红目标"], "voc", labels)
        (labels / (path.stem + ".xml")).write_text(text, encoding="utf-8")
    return images, labels
