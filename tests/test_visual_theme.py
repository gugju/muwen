"""Keep shared desktop and browser state colors legible on each surface."""
import unittest
import qt_theme
from app_config import DEFAULT_CONFIG


def luminance(color):
    channels = [int(color[pos:pos+2], 16)/255 for pos in (1, 3, 5)]
    linear = [n/12.92 if n <= .04045 else ((n+.055)/1.055)**2.4 for n in channels]
    return sum(n*k for n, k in zip(linear, (.2126, .7152, .0722)))


class VisualThemeTests(unittest.TestCase):
    def test_default_and_legacy_ids(self):
        self.assertEqual(DEFAULT_CONFIG["ui"]["theme"], "dark")
        for key in ("dark", "light", "midnight", "paper", "contrast", "system"):
            self.assertEqual(qt_theme.label_to_mode(qt_theme.THEMES[key]["label"]), key)
        self.assertEqual(qt_theme.label_to_mode("浅色简洁 (light)"), "light")

    def test_text_contrast(self):
        pairs = [(fg, bg) for fg in ("foreground", "muted", "focus", "warning", "error", "success", "compare")
                 for bg in ("background", "surface", "elevated")]
        pairs += [("focus", "tint"), ("accent_on", "accent"), ("danger_on", "danger")]
        for key in qt_theme.THEME_ORDER:
            if key == "system":
                continue
            palette = qt_theme.get_palette(key)
            for fg, bg in pairs:
                with self.subTest(theme=key, fg=fg, bg=bg):
                    low, high = sorted([luminance(palette[fg]), luminance(palette[bg])])
                    self.assertGreaterEqual((high+.05)/(low+.05), 4.5)
