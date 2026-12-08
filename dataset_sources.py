"""外部已标注数据集的只读路径/类别解析；不执行数据 YAML 的下载或脚本。"""
from pathlib import Path

import annotation_io as aio


def discover(dataset_root):
    root = Path(dataset_root).expanduser().resolve()
    if not root.is_dir():
        raise aio.AnnotationError(f"数据集目录不存在: {root}")
    classes = root / "classes.txt"
    if not classes.is_file():
        preferred = [root / (root.name + suffix) for suffix in (".yaml", ".yml")]
        candidates = sorted(set(root.glob("*.yaml")) | set(root.glob("*.yml")))
        classes = next((p for p in preferred if p.is_file()), None)
        if classes is None and len(candidates) == 1:
            classes = candidates[0]
    def find_files(named, extensions):
        subdir = root / named
        if not subdir.is_dir() and any(
            p.is_file() and p.suffix.lower() in extensions and p.name.lower() != "classes.txt"
            for p in root.iterdir()
        ):
            return root
        return subdir

    return dict(dataset_root=str(root), images_root=str(find_files("images", aio.IMAGE_EXTS)),
                labels_root=str(find_files("labels", {".txt", ".xml", ".json"})),
                classes_file=str(classes) if classes else "")


def read_class_file(path):
    source = Path(path).expanduser()
    if not source.is_file():
        raise aio.AnnotationError(f"类别文件不存在，请选择数据集自己的 YAML 或 classes.txt: {source}")
    try:
        if source.stat().st_size > 1024 * 1024:
            raise aio.AnnotationError("类别文件超过 1 MB，请检查选择的文件")
        text = source.read_text(encoding="utf-8-sig")
        if source.suffix.lower() == ".txt":
            values = [line.strip() for line in text.splitlines()]
        elif source.suffix.lower() in (".yaml", ".yml"):
            try:
                import yaml
            except ImportError as exc:
                raise aio.AnnotationError("读取数据集 YAML 需要 PyYAML；请手动安装，或选择 classes.txt") from exc
            class UniqueSafeLoader(yaml.SafeLoader):
                def construct_mapping(self, node, deep=False):
                    # SafeLoader 默认把重复键静默覆盖；类别编号不能如此处理。
                    self.flatten_mapping(node)
                    seen = set()
                    for key_node, _ in node.value:
                        key = self.construct_object(key_node, deep=deep)
                        try:
                            if key in seen:
                                raise aio.AnnotationError("类别 YAML 存在重复字段或类别编号，请检查 names")
                            seen.add(key)
                        except TypeError as exc:
                            raise aio.AnnotationError("类别 YAML 包含不支持的字典键") from exc
                    return super().construct_mapping(node, deep=deep)
            try:
                data = yaml.load(text, Loader=UniqueSafeLoader)
            except yaml.YAMLError as exc:
                raise aio.AnnotationError(f"类别 YAML 无法解析: {source}: {exc}") from exc
            if not isinstance(data, dict):
                raise aio.AnnotationError("数据集 YAML 必须包含 names 类别表")
            values = data.get("names")
            if isinstance(values, dict):
                normalized = {}
                for key, value in values.items():
                    if isinstance(key, bool) or not isinstance(key, (int, str)) or not str(key).isdecimal():
                        raise aio.AnnotationError("names 的类别编号必须是从 0 开始的连续整数")
                    index = int(key)
                    if index in normalized:
                        raise aio.AnnotationError("names 存在重复类别编号")
                    normalized[index] = value
                if set(normalized) != set(range(len(normalized))):
                    raise aio.AnnotationError("names 的类别编号必须是从 0 开始的连续整数")
                values = [normalized[i] for i in range(len(normalized))]
            if not isinstance(values, list):
                raise aio.AnnotationError("数据集 YAML 的 names 必须是类别列表或编号字典")
        else:
            raise aio.AnnotationError("类别文件只支持 .yaml / .yml / .txt")
        if not values or any(not isinstance(v, str) or not v.strip() for v in values):
            raise aio.AnnotationError("类别名称必须是非空字符串，不能删除占位项改变类别编号")
        return aio.class_names(values)
    except (OSError, UnicodeError) as exc:
        raise aio.AnnotationError(f"无法读取类别文件: {source}: {exc}") from exc


def _resolve_paths(dataset_root, images_root, labels_root, classes_file):
    source = discover(dataset_root)
    for key, value in (("images_root", images_root), ("labels_root", labels_root), ("classes_file", classes_file)):
        if value:
            source[key] = str(Path(value).expanduser().resolve())
    for key, title in (("images_root", "图片"), ("labels_root", "标签")):
        directory = Path(source[key])
        if not directory.is_dir():
            raise aio.AnnotationError(f"{title}目录不存在: {directory}")
    return source


def resolve_external(dataset_root, images_root=None, labels_root=None, classes_file=None):
    source = _resolve_paths(dataset_root, images_root, labels_root, classes_file)
    for key, title in (("images_root", "图片"), ("labels_root", "标签")):
        directory = Path(source[key])
        for split in ("train", "val"):
            if not (directory / split).is_dir():
                raise aio.AnnotationError(f"{title}目录需包含 train 和 val 子目录；缺少: {directory / split}")
    source["names"] = read_class_file(source["classes_file"])
    return source


def resolve_flat(dataset_root, images_root=None, labels_root=None, classes_file=None):
    source = _resolve_paths(dataset_root, images_root, labels_root, classes_file)
    for key in ("images_root", "labels_root"):
        directory = Path(source[key])
        if any((directory / split).is_dir() for split in ("train", "val", "test")):
            raise aio.AnnotationError("所选目录已有 train/val/test 划分，请直接训练；一键划分仅用于未划分数据。")
    source["names"] = read_class_file(source["classes_file"])
    if any("\n" in name or "\r" in name for name in source["names"]):
        raise aio.AnnotationError("类别名不能包含换行，无法生成一行一个类别的 classes.txt。")
    return source
