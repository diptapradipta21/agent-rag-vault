import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vault_rag import MarkdownRAGVault

REPO = Path(__file__).resolve().parent.parent


class TestMaxFilesCap(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.vault = Path(self.tmp.name)
        for i in range(3):
            (self.vault / f"note{i}.md").write_text(f"deployment checklist {i}", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_index_caps_documents_and_warns(self):
        vault = MarkdownRAGVault(str(self.vault))
        err = io.StringIO()
        with redirect_stderr(err):
            vault.index(max_files=2, quiet=True)
        self.assertEqual(vault.total_docs, 2)
        self.assertIn("--max-files cap (2)", err.getvalue())

    def test_cli_rejects_non_positive_cap(self):
        res = subprocess.run([sys.executable, str(REPO / "vault_rag.py"), str(self.vault), "--max-files", "0", "-q", "x"], capture_output=True, text=True)
        self.assertEqual(res.returncode, 2)
        self.assertIn("positive integer", res.stderr)

    def test_cli_cap_limits_json_stats(self):
        res = subprocess.run([sys.executable, str(REPO / "vault_rag.py"), str(self.vault), "--max-files", "1", "--stats", "--json"], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0)
        self.assertEqual(json.loads(res.stdout)["total_notes"], 1)


if __name__ == "__main__":
    unittest.main()
