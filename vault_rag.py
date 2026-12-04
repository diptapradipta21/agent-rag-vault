#!/usr/bin/env python3
"""
agent-rag-vault — Local Zero-Token RAG & Semantic Markdown Knowledge Vault for AI Agents.
Indexes local Obsidian vaults, Markdown notes, SOPs, and documentation using lightweight BM25 + n-gram keyword ranker.
Provides instant retrieval for Claude Code, Hermes, and local agents with 0 LLM token cost on queries.
"""

from __future__ import annotations

import argparse
import fnmatch
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Set


__version__ = "1.2.1"


SKIP_DIRS = frozenset({"node_modules", "venv", "env", "dist", "build", "__pycache__", "site-packages"})


class MarkdownRAGVault:
    def __init__(self, vault_path: str, extensions: Optional[List[str]] = None, exclude: Optional[List[str]] = None):
        self.vault_path = Path(vault_path).resolve()
        self.exclude = [pat.strip() for pat in (exclude or []) if pat.strip()]
        self.extensions = set(ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in (extensions or [".md", ".markdown"]))
        self.documents: List[Dict[str, Any]] = []
        self.doc_freqs: Counter = Counter()
        self.avg_doc_len = 0.0
        self.total_docs = 0

    def tokenize(self, text: Optional[str]) -> List[str]:
        """Clean and extract alphanumeric search tokens."""
        if not text:
            return []
        return re.findall(r'\b[a-zA-Z0-9_-]{2,}\b', text.lower())

    def extract_tags(self, content: str) -> Set[str]:
        """Extract tags from YAML frontmatter and inline markdown #hashtags."""
        tags: Set[str] = set()

        # Frontmatter tags: YAML block between first pair of ---
        if content.startswith("---"):
            parts = content.split("---", 2)
            if len(parts) >= 3:
                fm = parts[1]
                # Look for 'tags: [a, b]' or 'tags: \n - a'
                fm_match = re.search(r'(?m)^tags:\s*(.*)$', fm)
                if fm_match:
                    inline_tags = fm_match.group(1).strip()
                    if inline_tags.startswith("[") and inline_tags.endswith("]"):
                        raw_list = inline_tags[1:-1].split(",")
                        for t in raw_list:
                            clean = t.strip().strip("'\"").lstrip("#").lower()
                            if clean:
                                tags.add(clean)
                    elif not inline_tags:
                        # Multi-line list items
                        for line in fm[fm_match.end():].splitlines():
                            line_stripped = line.strip()
                            if line_stripped.startswith("- "):
                                val = line_stripped[2:].strip().strip("'\"").lstrip("#").lower()
                                if val:
                                    tags.add(val)
                            elif line.startswith(" ") or line.startswith("\t"):
                                continue
                            else:
                                break

        # Inline hashtags: #tag (must not be markdown header like '# Header')
        # Matches #tag, #sub_tag, #sub-tag where preceded by start or whitespace
        for match in re.finditer(r'(?:^|\s)#([a-zA-Z0-9_\-\/]{2,})', content):
            tag_name = match.group(1).strip().lower()
            if not tag_name.isdigit():
                tags.add(tag_name)

        return tags

    def index(self, max_files: int = 2000, quiet: bool = False) -> None:
        if not quiet:
            print(f"[*] Indexing Markdown vault: {self.vault_path}", file=sys.stderr)
        total_len = 0
        count = 0
        truncated = False

        for p in self.vault_path.rglob("*"):
            if not p.is_file():
                continue
            if p.suffix.lower() not in self.extensions:
                continue
            # Exclude hidden dirs, git internals, and dependency trees
            rel_path = p.relative_to(self.vault_path)
            parts = rel_path.parts[:-1]
            if self.exclude and any(
                fnmatch.fnmatch(rel_path.as_posix(), pat)
                or any(fnmatch.fnmatch(segment, pat) for segment in rel_path.parts)
                for pat in self.exclude
            ):
                continue
            if any(part.startswith(".") or part in SKIP_DIRS for part in parts):
                continue
            if count >= max_files:
                truncated = True
                break

            try:
                content = p.read_text(encoding="utf-8", errors="ignore")
                if not content.strip():
                    continue
                title_tokens = self.tokenize(p.stem)
                content_tokens = self.tokenize(content)
                tokens = title_tokens + content_tokens
                if not tokens:
                    continue

                tags = self.extract_tags(content)

                doc_entry: Dict[str, Any] = {
                    "rel_path": str(p.relative_to(self.vault_path)),
                    "abs_path": str(p),
                    "title": p.stem.replace("-", " ").replace("_", " ").title(),
                    "title_tokens": set(title_tokens),
                    "tags": tags,
                    "content": content,
                    "tokens": tokens,
                    "length": len(tokens)
                }

                # Update document frequencies (unique terms per doc)
                unique_terms = set(tokens)
                for term in unique_terms:
                    self.doc_freqs[term] += 1

                total_len += len(tokens)
                self.documents.append(doc_entry)
                count += 1
            except Exception:
                continue

        self.total_docs = len(self.documents)
        self.avg_doc_len = (total_len / self.total_docs) if self.total_docs > 0 else 0.0
        if truncated:
            print(f"[!] Reached --max-files cap ({max_files}); remaining notes were not indexed.", file=sys.stderr)
        if not quiet:
            print(f"[✓] Indexed {self.total_docs} notes (Avg tokens: {self.avg_doc_len:.1f}).", file=sys.stderr)

    def get_vault_stats(self) -> Dict[str, Any]:
        """Return diagnostic metrics: total docs, total tokens, average length, unique tags."""
        tags = self.list_tags()
        total_tokens = sum(doc.get("length", 0) for doc in self.documents)
        return {
            "total_notes": self.total_docs,
            "total_tokens": total_tokens,
            "avg_tokens_per_note": round(self.avg_doc_len, 1),
            "unique_tags_count": len(tags),
            "top_tags": dict(list(tags.items())[:10]),
        }

    def list_tags(self) -> Dict[str, int]:
        """Aggregate and count frequency of all tags across indexed documents."""
        tag_counts: Counter = Counter()
        for doc in self.documents:
            for t in doc.get("tags", set()):
                tag_counts[t] += 1
        return dict(sorted(tag_counts.items(), key=lambda x: (-x[1], x[0])))

    def query(
        self,
        query_text: str,
        top_k: int = 5,
        k1: float = 1.5,
        b: float = 0.75,
        min_score: float = 0.0,
        tag: Optional[str] = None,
        include_content: bool = False
    ) -> List[Dict[str, Any]]:
        """BM25 ranking query with title-match boost, tag filtering, and 0 token cost."""
        q_tokens = self.tokenize(query_text)
        if not q_tokens or self.total_docs == 0:
            return []

        clean_tag = tag.lstrip("#").lower() if tag else None

        scores = []
        for doc in self.documents:
            if clean_tag and clean_tag not in doc.get("tags", set()):
                continue

            score = 0.0
            doc_len = doc["length"]
            term_counts = Counter(doc["tokens"])
            title_tokens = doc.get("title_tokens", set())

            for term in q_tokens:
                if term not in self.doc_freqs:
                    continue
                df = self.doc_freqs[term]
                # Standard BM25 IDF
                idf = math.log((self.total_docs - df + 0.5) / (df + 0.5) + 1.0)
                tf = term_counts.get(term, 0)
                # BM25 TF weight
                numerator = tf * (k1 + 1)
                denominator = tf + k1 * (1 - b + b * (doc_len / self.avg_doc_len))
                term_score = idf * (numerator / denominator)

                # Title-match boost: 1.5x bonus if query term is in doc title
                if term in title_tokens:
                    term_score *= 1.5

                score += term_score

            if score > min_score:
                scores.append((doc, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        results = []
        for doc, sc in scores[:top_k]:
            # Extract high-relevance excerpt
            lines = [l.strip() for l in doc["content"].split("\n") if l.strip() and not l.startswith("#")]
            excerpt = " ".join(lines[:3])[:280] + "..." if lines else doc["content"][:280]
            entry: Dict[str, Any] = {
                "score": round(sc, 3),
                "title": doc["title"],
                "path": doc["rel_path"],
                "tags": sorted(list(doc.get("tags", set()))),
                "excerpt": excerpt
            }
            if include_content:
                entry["content"] = doc["content"]
            results.append(entry)
        return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-Token Markdown Knowledge RAG Vault for AI Agents.")
    parser.add_argument("--version", action="version", version=f"agent-rag-vault {__version__}")
    parser.add_argument("vault", help="Path to local Markdown or Obsidian vault directory")
    parser.add_argument("--query", "-q", default=None, help="Search query to retrieve relevant context notes")
    parser.add_argument("--list-tags", action="store_true", help="List all unique tags indexed across the vault with note counts")
    parser.add_argument("--stats", action="store_true", help="Display diagnostic summary statistics of the indexed vault")

    parser.add_argument("--full", action="store_true", help="Include complete note markdown content in output")
    parser.add_argument("--limit", "-k", type=int, default=5, help="Number of matching documents to return (default: 5)")
    parser.add_argument("--min-score", "-m", type=float, default=0.0, help="Minimum BM25 score cutoff threshold (default: 0.0)")
    parser.add_argument("--tag", "-t", help="Filter results by tag (e.g. 'sop' or '#finance')")
    parser.add_argument("--extensions", default=".md,.markdown", help="Comma-separated file extensions to index (default: .md,.markdown)")
    parser.add_argument("--exclude", default="", help="Comma-separated glob patterns to skip (e.g. \"archive/*,*.tmp\")")
    parser.add_argument("--max-files", type=int, default=2000, help="Maximum number of notes to index (default: 2000)")
    parser.add_argument("--json", action="store_true", help="Output results in clean JSON format for agent tool ingestion")
    parser.add_argument("--quiet", action="store_true", help="Suppress indexing progress output")

    args = parser.parse_args()

    vault_path = Path(args.vault).expanduser()
    if not vault_path.is_dir():
        print(f"[!] Error: vault path does not exist or is not a directory: {vault_path}", file=sys.stderr)
        sys.exit(2)

    if args.max_files < 1:
        print("[!] Error: --max-files must be a positive integer.", file=sys.stderr)
        sys.exit(2)

    if args.limit < 1:
        print("[!] Error: --limit must be a positive integer.", file=sys.stderr)
        sys.exit(2)

    # Accept "md", "*.md" and ".md" alike; a bare name would otherwise match nothing.
    ext_list = []
    for raw in args.extensions.split(","):
        raw = raw.strip().lstrip("*")
        if not raw:
            continue
        ext_list.append(raw if raw.startswith(".") else "." + raw)
    if not ext_list:
        print("[!] Error: --extensions must list at least one extension.", file=sys.stderr)
        sys.exit(2)
    exclude_list = [e.strip() for e in args.exclude.split(",") if e.strip()]
    vault = MarkdownRAGVault(str(vault_path), extensions=ext_list, exclude=exclude_list)
    vault.index(max_files=args.max_files, quiet=(args.json or args.quiet))
    if args.stats:
        stats = vault.get_vault_stats()
        if args.json:
            print(json.dumps(stats, indent=2))
        else:
            print(f"\n📊 Vault Summary Statistics ({args.vault}):\n")
            print(f"  • Total Notes: {stats['total_notes']}")
            print(f"  • Total Tokens: {stats['total_tokens']:,}")
            print(f"  • Avg Tokens/Note: {stats['avg_tokens_per_note']}")
            print(f"  • Unique Tags: {stats['unique_tags_count']}")
            if stats["top_tags"]:
                print("  • Top Tags:")
                for t, cnt in stats["top_tags"].items():
                    print(f"      #{t}: {cnt}")
            print()
        sys.exit(0)

    if args.list_tags:
        tags = vault.list_tags()
        if args.json:
            print(json.dumps(tags, indent=2))
        else:
            print(f"\n🏷️  Indexed Tags ({len(tags)} unique):\n")
            for t, count in tags.items():
                print(f"  • #{t}: {count} note(s)")
            print()
        sys.exit(0)

    if not args.query and not args.stats and not args.list_tags:
        print("[!] Error: Either --query, --list-tags, or --stats is required.", file=sys.stderr)
        sys.exit(1)

    results = vault.query(
        args.query,
        top_k=args.limit,
        min_score=args.min_score,
        tag=args.tag,
        include_content=args.full
    )

    if args.json:
        print(json.dumps(results, indent=2))
        sys.exit(0)

    print(f"\n🔍 Top {len(results)} relevant notes for query: '{args.query}'\n")
    for idx, r in enumerate(results, 1):
        tag_str = f" [{', '.join(r['tags'])}]" if r.get("tags") else ""
        print(f"{idx}. [{r['score']}] {r['title']} ({r['path']}){tag_str}")
        print(f"   Excerpt: {r['excerpt']}")
        if args.full and "content" in r:
            print(f"\n--- Content ---\n{r['content']}\n---------------")
        print()
if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(0)
