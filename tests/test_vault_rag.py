import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

# Ensure repo root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vault_rag import MarkdownRAGVault


class TestMarkdownRAGVault(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.vault_path = Path(self.test_dir) / "vault"
        self.vault_path.mkdir()

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_tokenize_none_or_empty(self):
        vault = MarkdownRAGVault(str(self.vault_path))
        self.assertEqual(vault.tokenize(None), [])
        self.assertEqual(vault.tokenize(""), [])
        self.assertEqual(vault.query(None), [])

    def test_index_prunes_dependency_and_hidden_dirs(self):
        (self.vault_path / "real-note.md").write_text("Deployment checklist for docker.", encoding="utf-8")
        dep_dir = self.vault_path / "node_modules" / "pkg"
        dep_dir.mkdir(parents=True)
        (dep_dir / "readme.md").write_text("Bundled dependency docs.", encoding="utf-8")
        hidden_dir = self.vault_path / ".obsidian"
        hidden_dir.mkdir()
        (hidden_dir / "workspace.md").write_text("Editor workspace note.", encoding="utf-8")

        vault = MarkdownRAGVault(str(self.vault_path))
        vault.index(quiet=True)

        self.assertEqual(vault.total_docs, 1)
        self.assertEqual(vault.documents[0]["rel_path"], "real-note.md")

    def test_tokenize(self):
        vault = MarkdownRAGVault(str(self.vault_path))
        tokens = vault.tokenize("Hello World! Quick brown fox 123_456.")
        self.assertIn("hello", tokens)
        self.assertIn("world", tokens)
        self.assertIn("123_456", tokens)

    def test_indexing_and_query(self):
        doc1 = self.vault_path / "sop-deployment.md"
        doc1.write_text("# Deployment SOP\nFollow these steps to deploy production docker swarm.", encoding="utf-8")

        doc2 = self.vault_path / "marketing-playbook.md"
        doc2.write_text("# Meta Ads Playbook\nOptimizing ROAS, CTR, and lookalike audiences.", encoding="utf-8")

        vault = MarkdownRAGVault(str(self.vault_path))
        vault.index(quiet=True)
        self.assertEqual(vault.total_docs, 2)

        results = vault.query("docker deployment", top_k=2)
        self.assertTrue(len(results) >= 1)
        self.assertEqual(results[0]["title"], "Sop Deployment")
        self.assertIn("sop-deployment.md", results[0]["path"])

    def test_title_boost_and_score_cutoff(self):
        doc1 = self.vault_path / "kubernetes.md"
        doc1.write_text("General guide on cluster setup.", encoding="utf-8")

        doc2 = self.vault_path / "general.md"
        doc2.write_text("Mentioning kubernetes once here.", encoding="utf-8")

        vault = MarkdownRAGVault(str(self.vault_path))
        vault.index(quiet=True)

        results = vault.query("kubernetes", top_k=5)
        self.assertTrue(len(results) >= 2)
        self.assertEqual(results[0]["title"], "Kubernetes")

        strict_results = vault.query("kubernetes", top_k=5, min_score=999.0)
        self.assertEqual(len(strict_results), 0)

    def test_tag_extraction_and_filtering(self):
        doc1 = self.vault_path / "backend-ops.md"
        doc1.write_text("---\ntags: [devops, infra]\n---\n# Server Setup\nManaging docker containers.", encoding="utf-8")

        doc2 = self.vault_path / "billing-guide.md"
        doc2.write_text("# Stripe Billing\nHandling recurring payments #finance #ops", encoding="utf-8")

        vault = MarkdownRAGVault(str(self.vault_path))
        vault.index(quiet=True)

        # Both match generic query
        all_results = vault.query("setup payments", top_k=5)
        self.assertEqual(len(all_results), 2)

        # Filter by tag
        devops_results = vault.query("setup", tag="devops")
        self.assertEqual(len(devops_results), 1)
        self.assertEqual(devops_results[0]["title"], "Backend Ops")
        self.assertIn("devops", devops_results[0]["tags"])

        finance_results = vault.query("payments", tag="#finance")
        self.assertEqual(len(finance_results), 1)
        self.assertEqual(finance_results[0]["title"], "Billing Guide")
        self.assertIn("finance", finance_results[0]["tags"])



    def test_list_tags(self):
        doc1 = self.vault_path / "doc1.md"
        doc1.write_text("---\ntags: [devops, infra]\n---\n# Content 1", encoding="utf-8")
        doc2 = self.vault_path / "doc2.md"
        doc2.write_text("# Content 2\nTracking #devops and #monitoring", encoding="utf-8")

        vault = MarkdownRAGVault(str(self.vault_path))
        vault.index(quiet=True)
        tags = vault.list_tags()

        self.assertEqual(tags.get("devops"), 2)
        self.assertEqual(tags.get("infra"), 1)
        self.assertEqual(tags.get("monitoring"), 1)

    def test_query_include_content(self):
        doc1 = self.vault_path / "doc1.md"
        body = "# Title 1\nThis is very special documentation body text."
        doc1.write_text(body, encoding="utf-8")

        vault = MarkdownRAGVault(str(self.vault_path))
        vault.index(quiet=True)

        res_no_content = vault.query("special documentation", top_k=1, include_content=False)
        self.assertNotIn("content", res_no_content[0])

        res_with_content = vault.query("special documentation", top_k=1, include_content=True)
        self.assertIn("content", res_with_content[0])
        self.assertEqual(res_with_content[0]["content"], body)


    def test_get_vault_stats(self):
        doc1 = self.vault_path / "doc1.md"
        doc1.write_text("---\ntags: [devops, infra]\n---\n# Deployment\nKubernetes swarm docker orchestration.", encoding="utf-8")
        doc2 = self.vault_path / "doc2.md"
        doc2.write_text("# Monitoring\nPrometheus grafana metrics alert #devops", encoding="utf-8")

        vault = MarkdownRAGVault(str(self.vault_path))
        vault.index(quiet=True)
        stats = vault.get_vault_stats()

        self.assertEqual(stats["total_notes"], 2)
        self.assertGreater(stats["total_tokens"], 0)
        self.assertEqual(stats["unique_tags_count"], 2)
        self.assertEqual(stats["top_tags"].get("devops"), 2)



class TestCLI(unittest.TestCase):
    script = Path(__file__).resolve().parent.parent / "vault_rag.py"

    def test_version_flag(self):
        proc = subprocess.run([sys.executable, str(self.script), "--version"], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0)
        self.assertIn("agent-rag-vault 1.2.1", proc.stdout)

    def test_missing_vault_path_fails_fast(self):
        proc = subprocess.run(
            [sys.executable, str(self.script), "/nonexistent/vault-xyz", "-q", "deploy"],
            capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("does not exist", proc.stderr)
        self.assertEqual(proc.stdout, "")

    def test_non_positive_limit_fails_fast(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a.md").write_text("# A\nhello world\n", encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(self.script), tmp, "-q", "hello", "--limit", "0"],
                capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertIn("--limit", proc.stderr)

    def test_bare_extension_names_are_normalised(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a.md").write_text("# A\nhello world\n", encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(self.script), tmp, "--stats", "--json", "--extensions", "md"],
                capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["total_notes"], 1)


if __name__ == "__main__":
    unittest.main()
