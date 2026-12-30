"""Optional native acceleration. Training and Qt stay independent of Rust."""
import hashlib
import importlib.util
import os
import tempfile
from itertools import islice
from PIL import Image
from pathlib import Path

BIN = Path(__file__).resolve().with_name("native-bin")


def _load():
    if os.getenv("VISION_BACKEND", "auto").lower() == "python":
        return None
    try:
        path = BIN / "vision_native.pyd"
        if path.is_file():
            spec = importlib.util.spec_from_file_location("vision_native", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        else:
            import vision_native as module
        if module.API_VERSION == 2:
            return module
    except (ImportError, OSError, AttributeError):
        pass
    return None


native = _load()


def fingerprint(path):
    if native:
        try:
            return native.fingerprint(path)
        except (OSError, ValueError):
            pass
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scans(paths, cancelled, labels=Path(".")):
    it = iter(paths)
    while batch := list(islice(it, 64)):
        if cancelled():
            raise InterruptedError("扫描已取消")
        rows = native.scan(batch, labels) if native else [(None, None)] * len(batch)
        for path, (digest, source) in zip(batch, rows, strict=True):
            yield path, digest, Path(source) if source else None


def label(line):
    if native and (parsed := native.label(line)) is not None:
        return parsed
    parts = line.split()
    return int(parts[0]), [float(v) for v in parts[1:]]


CACHE = Path(os.getenv("LOCALAPPDATA") or Path.home() / ".cache") / "Muwen" / "thumbs-v1"


def _store(target, image):
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        name = Path(tmp.name)
    try:
        image.save(name, "PNG")
        name.replace(target)
    finally:
        name.unlink(missing_ok=True)
    # Shards avoid listing the entire cache for every new preview.
    entries = list(target.parent.glob("*.png"))
    if len(entries) > 128:
        for old in sorted(entries, key=lambda p: p.stat().st_mtime_ns)[:-112]:
            old.unlink(missing_ok=True)


def thumbnail(path, size):
    path = Path(path)
    stat = path.stat()
    with Image.open(path) as source:
        dims = source.size
        key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size, stat.st_ino, size, bool(native))
        digest = hashlib.sha256(repr(key).encode()).hexdigest()
        target = CACHE / digest[0] / (digest + ".png")
        cacheable = 0 < min(size) and max(size) <= 384
        if cacheable:
            try:
                with Image.open(target) as cached:
                    if cached.format == "PNG" and cached.width <= size[0] and cached.height <= size[1]:
                        return dims, cached.convert("RGB")
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                pass
        result = None
        if native and cacheable and source.mode == "RGB" and source.format in ("PNG", "BMP"):
            try:
                w, h, rgb = native.thumbnail(path, *size)
                result = Image.frombytes("RGB", (w, h), rgb)
            except (OSError, ValueError):
                pass
        if result is None:
            source.thumbnail(size)
            result = source.convert("RGB")
    if cacheable:
        try:
            _store(target, result)
        except OSError:
            pass
    return dims, result
