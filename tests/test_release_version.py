"""不加载 Qt/torch，检查当前程序版本与发布文档一致。"""
import ast
from pathlib import Path
import re
import unittest


REPO = Path(__file__).resolve().parents[1]


class ReleaseVersionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = ast.parse((REPO / "yolo_tool.py").read_text(encoding="utf-8"))
        cls.version = next(
            ast.literal_eval(node.value)
            for node in cls.source.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "APP_VERSION"
                    for target in node.targets)
        )
        cls.number = cls.version.removeprefix("v")

    def test_version_follows_existing_tag_format(self):
        self.assertRegex(self.version, r"^v\d+\.\d+(?:\.\d+)?$")

    def test_source_header_matches_program_version(self):
        self.assertIn(f"版本: {self.version} (", ast.get_docstring(self.source))

    def test_readme_badge_matches_program_version(self):
        readme = (REPO / "README.md").read_text(encoding="utf-8")
        self.assertIn(f"/badge/Version-{self.number}-brightgreen", readme)

    def test_technical_doc_matches_program_version(self):
        technical = (REPO / "TECH_DOC.md").read_text(encoding="utf-8")
        self.assertRegex(technical, r"\| \*\*版本\*\* \| " + re.escape(self.number) + r" Qt")

    def test_latest_release_matches_program_version(self):
        changelog = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
        versions = re.findall(r"^## \[(\d+\.\d+(?:\.\d+)?)\]", changelog, re.MULTILINE)
        self.assertTrue(versions, "CHANGELOG must contain a versioned release")
        self.assertEqual(versions[0], self.number)


if __name__ == "__main__":
    unittest.main()
