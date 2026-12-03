#!/usr/bin/env python3
"""Lightweight template and pre-submission integrity checker.

Usage:
  python experiments/scripts/check_template.py           # Workspace hygiene & structural checks
  python experiments/scripts/check_template.py --strict  # Also fail on XXX / [TO VERIFY] / TBD placeholders
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

BUILD_ARTIFACTS = {
    ".aux", ".bbl", ".blg", ".fdb_latexmk", ".fls", ".log", ".out",
    ".synctex", ".toc", ".lof", ".lot", ".bcf", ".xdv",
}


def find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "manuscript" / "main.tex").exists():
            return parent
    return Path.cwd()


def check_boms(root: Path) -> list[str]:
    issues: list[str] = []
    exts = {".tex", ".bib", ".md", ".cls", ".yaml", ".yml", ".json", ".py"}
    for path in root.rglob("*"):
        if path.is_file() and path.suffix in exts:
            head = path.read_bytes()[:12]
            if head.startswith(b"\xef\xbb\xbf"):
                issues.append(f"UTF-8 BOM detected: {path.relative_to(root)}")
    return issues


def check_build_artifacts(root: Path) -> list[str]:
    issues: list[str] = []
    manuscript = root / "manuscript"
    for path in manuscript.rglob("*"):
        if path.is_file() and (
            path.suffix in BUILD_ARTIFACTS or path.name.endswith(".synctex.gz")
        ):
            issues.append(f"Leftover LaTeX build artifact: {path.relative_to(root)}")
    screenshots = root / ".screenshots"
    if screenshots.exists():
        issues.append(f"Leftover temporary directory: {screenshots.relative_to(root)}")
    return issues


def check_markdown_links(root: Path) -> list[str]:
    issues: list[str] = []
    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    for path in root.rglob("*.md"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        for match in link_re.finditer(text):
            target = match.group(1).split("#", 1)[0].strip()
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (path.parent / target).resolve()
            if not resolved.exists():
                issues.append(
                    f"Broken Markdown link in {path.relative_to(root)}: {target}"
                )
    return issues


def check_latex_refs_and_cites(root: Path) -> list[str]:
    issues: list[str] = []
    manuscript = root / "manuscript"
    tex_files = list(manuscript.rglob("*.tex"))
    bib_path = manuscript / "references.bib"

    bib_keys: set[str] = set()
    if bib_path.exists():
        bib_text = bib_path.read_text(encoding="utf-8", errors="ignore")
        bib_keys = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib_text))

    hardcoded_sec_re = re.compile(r"\bSection[~ ](?:I|II|III|IV|V|VI)(?:-[A-Z])?\b")
    cite_re = re.compile(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}")

    for tex in tex_files:
        lines = tex.read_text(encoding="utf-8", errors="ignore").splitlines()
        for lineno, line in enumerate(lines, 1):
            code = line.split("%", 1)[0]
            if hardcoded_sec_re.search(code):
                issues.append(
                    f"Hardcoded section number in {tex.relative_to(root)}:{lineno}: {code.strip()}"
                )
            for m in cite_re.finditer(code):
                for key in (k.strip() for k in m.group(1).split(",")):
                    if key and key not in bib_keys:
                        issues.append(
                            f"Missing BibTeX key '{key}' cited in {tex.relative_to(root)}:{lineno}"
                        )
    return issues


def check_placeholders(root: Path) -> list[str]:
    issues: list[str] = []
    manuscript = root / "manuscript"
    marker_re = re.compile(r"\bXXX\b|\[TO VERIFY\]|\bTBD\b")
    for tex in manuscript.rglob("*.tex"):
        lines = tex.read_text(encoding="utf-8", errors="ignore").splitlines()
        for lineno, line in enumerate(lines, 1):
            code = line.split("%", 1)[0]
            if marker_re.search(code):
                issues.append(
                    f"Placeholder marker in {tex.relative_to(root)}:{lineno}"
                )
    return issues


def check_pdf_page_count(root: Path, max_pages: int = 10) -> tuple[int | None, list[str]]:
    pdf_path = root / "manuscript" / "main.pdf"
    if not pdf_path.exists():
        return None, []
    import shutil
    import subprocess
    import zlib

    pages: int | None = None
    if shutil.which("pdfinfo"):
        res = subprocess.run(
            ["pdfinfo", str(pdf_path)], capture_output=True, check=False
        )
        stdout = res.stdout.decode("utf-8", errors="ignore")
        m = re.search(r"^Pages:\s+(\d+)", stdout, re.MULTILINE)
        if m:
            pages = int(m.group(1))

    if pages is None:
        data = pdf_path.read_bytes()
        counts = [int(x) for x in re.findall(rb"/Type\s*/Pages\b[^>]*/Count\s+(\d+)", data)]
        if counts:
            pages = max(counts)
        else:
            # Decompress FlateDecode object streams (used by modern pdfTeX).
            for stream in re.findall(rb"stream\r?\n(.*?)\r?\nendstream", data, re.DOTALL):
                try:
                    dec = zlib.decompress(stream)
                except zlib.error:
                    continue
                for x in re.findall(rb"/Type\s*/Pages\b[^>]*/Count\s+(\d+)", dec):
                    counts.append(int(x))
            if counts:
                pages = max(counts)

    issues: list[str] = []
    if pages is not None and pages > max_pages:
        issues.append(
            f"manuscript/main.pdf has {pages} pages (exceeds {max_pages}-page team target)"
        )
    return pages, issues


def main() -> int:
    parser = argparse.ArgumentParser(description="Check TAES research workspace template.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if XXX, [TO VERIFY], or TBD placeholders remain in manuscript/*.tex",
    )
    args = parser.parse_args()

    root = find_repo_root()
    errors: list[str] = []
    warnings: list[str] = []

    errors.extend(check_boms(root))
    errors.extend(check_build_artifacts(root))
    errors.extend(check_markdown_links(root))
    errors.extend(check_latex_refs_and_cites(root))

    placeholders = check_placeholders(root)
    if args.strict:
        errors.extend(placeholders)
    elif placeholders:
        warnings.append(
            f"{len(placeholders)} placeholder line(s) in manuscript/*.tex (expected in draft; run with --strict before submission)."
        )

    pages, page_issues = check_pdf_page_count(root)
    errors.extend(page_issues)

    print(f"Checked workspace: {root}")
    if pages is not None:
        print(f"Compiled PDF page count (estimated): {pages}")
    for w in warnings:
        print(f"[WARN]  {w}")
    for e in errors:
        print(f"[ERROR] {e}")

    if errors:
        print(f"\nFAILED with {len(errors)} error(s).")
        return 1
    print("\nPASSED all structural checks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
