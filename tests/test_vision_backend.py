import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
import vision_backend as backend
import dataset_library as library


class BackendTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "零件.jpg"
        Image.new("RGB", (120, 60), "red").save(self.path)
        self.enterContext(patch.object(backend, "CACHE", self.root / "cache"))

    def test_scan_parity(self):
        (self.root / "classes.txt").write_text("part\n")
        (self.root / "b.jpg").write_bytes(self.path.read_bytes())
        (self.root / "broken.jpg").write_bytes(b"bad")
        self.path.with_suffix(".txt").write_text("0 .5 .5 .2 .4\n")
        accelerated = library.inspect(self.root)
        with patch.object(backend, "native", None):
            self.assertEqual(accelerated, library.inspect(self.root))
        self.assertEqual(sum(row.duplicate for row in accelerated.samples), 2)
        self.assertEqual(sum(bool(row.problem) for row in accelerated.samples), 1)
        self.assertEqual(backend.fingerprint(self.path), hashlib.sha256(self.path.read_bytes()).hexdigest())
        with self.assertRaises(InterruptedError):
            library.inspect(self.root, cancelled=lambda: True)

    def test_cache_repairs_and_invalidates(self):
        def get():
            return backend.thumbnail(self.path, (64, 64))[1]
        self.assertEqual(get().size, (64, 32))
        cache, = backend.CACHE.rglob("*.png")
        cache.write_bytes(b"bad")
        self.assertGreater(get().getpixel((1, 1))[0], 200)
        Image.new("RGB", (32, 32), "blue").save(self.path)
        self.assertEqual(get().size, (32, 32))
        self.assertGreater(get().getpixel((1, 1))[2], 200)

    def test_png_thumbnail_and_latest_source(self):
        png = self.root / "sample.png"
        Image.new("RGB", (80, 40), "blue").save(png)
        size, small = backend.thumbnail(png, (40, 40))
        self.assertEqual((size, small.size), ((80, 40), (40, 20)))
        self.assertEqual(small.getpixel((1, 1)), (0, 0, 255))
        (self.root / "classes.txt").write_text("part")
        png.with_suffix(".txt").write_text("0 .5 .5 .2 .2")
        png.with_suffix(".json").write_text('{"imageWidth":80,"imageHeight":40,"shapes":[]}')
        accelerated = library.inspect(self.root)
        with patch.object(backend, "native", None):
            self.assertEqual(accelerated, library.inspect(self.root))
        row = next(row for row in accelerated.samples if row.image == png)
        self.assertEqual(row.source.suffix, ".json")

    def test_python_override(self):
        with patch.dict("os.environ", VISION_BACKEND="python"):
            self.assertIsNone(backend._load())

    def test_missing_file(self):
        self.assertEqual(list(backend.scans([self.root / "missing"], lambda: False))[0][1], None)
