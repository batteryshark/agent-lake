"""Exercise the publish gate against isolated synthetic distributions."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools import check_publish_clean as scanner


class PublishTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "export"
        for name in scanner.MUST_SCAN:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if name == scanner.LOGO:
                path.write_bytes((scanner.REPO_ROOT / name).read_bytes())
            else:
                path.write_text("fixture\n")

    def test_only_the_reviewed_logo_is_allowed(self):
        logo = self.root / scanner.LOGO
        logo.with_name("other.png").write_bytes(logo.read_bytes())
        logo.write_bytes(logo.read_bytes() + b"extra data")
        report = self.check(1)
        self.assertEqual(report["missing"], [scanner.LOGO])
        self.assertEqual(len(report["errors"]), 2)

    def check(self, status, *arguments, **env):
        result = subprocess.run(
            [sys.executable, "-IB", scanner.__file__, "--json", "--root", self.root, *arguments],
            capture_output=True, text=True, env={"HOME": str(self.root.parent), **env},
        )
        self.assertEqual(result.returncode, status, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["ok"], status == 0)
        return report

    def test_exact_manifest_and_leaks(self):
        extras = {".gitignore", "STATUS.md", "odd\nname", "anything.data", "eval/ab_foo"}
        for name in extras:
            (self.root / name).touch()
        self.assertEqual(self.check(0)["scanned"], sorted(scanner.MUST_SCAN | extras))
        (self.root / "demo").write_text("192." + "168.1.42")
        (self.root / "LICENSE").write_text("Sensitive.Token")
        private = self.root.parent / "list"
        private.write_text("# comment\nsensitive.token\n")
        report = self.check(1, "--blocklist", private)
        self.assertEqual({(h["path"], h["rule"]) for h in report["hits"]},
                         {("LICENSE", "site_blocklist"), ("demo", "private_ip")})
        self.assertNotIn("Sensitive.Token", str(report))

    def test_missing_and_invalid_inputs(self):
        path = self.root.parent / "list"
        self.assertTrue(self.check(1, "--blocklist", path)["errors"])
        self.assertTrue(self.check(1, SESSION_LAKE_PUBLISH_BLOCKLIST=str(path))["errors"])
        path.write_text("# no entries\n")
        self.assertTrue(self.check(1, "--blocklist", path)["errors"])
        (self.root / "bin/lake").unlink()
        (self.root / "demo").write_bytes(b"\xff")
        (self.root / "untrusted").symlink_to(path)
        report = self.check(1)
        self.assertEqual(report["missing"], ["bin/lake", "demo"])
        self.assertEqual(len(report["errors"]), 2)


if __name__ == "__main__":
    unittest.main()
