#!/usr/bin/env python3
"""Zero-dependency CLI for sub-repository Research Knowledge Wiki."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

WIKI_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = WIKI_DIR.parent
PAGES_DIR = WIKI_DIR / "pages"
NOTES_DIR = WIKI_DIR / "notes"

FORBIDDEN_PATTERNS = re.compile(r"(/home/[A-Za-z0-9_-]+|/root/autodl|SSH_PASSWORD|/mnt/deepflow)")
LINK_PATTERN = re.compile(r"\[[^\]]+\]\(([^)#]+)(?:#[^)]+)?\)")
NOTE_META = re.compile(r"^<!-- wiki-note (.+) -->$")


def sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def cmd_show(page_name: str) -> int:
    target = PAGES_DIR / f"{page_name}.md"
    if not target.exists():
        print(f"[wiki] Page not found: {target}", file=sys.stderr)
        return 1
    print(target.read_text(encoding="utf-8").rstrip())
    return 0


def cmd_notes(slug: str | None = None) -> int:
    if not NOTES_DIR.exists():
        print("[wiki] No notes directory in this wiki.")
        return 0
    if slug:
        target = NOTES_DIR / (slug if slug.endswith(".md") else f"{slug}.md")
        if not target.exists():
            print(f"[wiki] Note not found: {target}", file=sys.stderr)
            return 1
        print(target.read_text(encoding="utf-8").rstrip())
        return 0
    for path in sorted(NOTES_DIR.glob("*.md")):
        lines = path.read_text(encoding="utf-8").splitlines()
        title = next((ln[2:].strip() for ln in lines if ln.startswith("# ")), path.stem)
        verdict = next((ln.strip() for ln in lines if ln.startswith("**主线判断**")), "")
        print(f"- {path.stem}: {title}")
        if verdict:
            print(f"    {verdict}")
    return 0


def cmd_search(terms: list[str]) -> int:
    if not terms:
        print("Usage: python3 -IB wiki/tools/wiki.py search <term1> [term2 ...]", file=sys.stderr)
        return 1
    low_terms = [t.lower() for t in terms]
    md_files = sorted([WIKI_DIR / "README.md", *PAGES_DIR.glob("*.md")])
    if NOTES_DIR.exists():
        md_files.extend(sorted(NOTES_DIR.glob("*.md")))

    hits = 0
    for path in md_files:
        rel = path.relative_to(REPO_DIR)
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            ll = line.lower()
            if all(t in ll for t in low_terms):
                print(f"{rel}:{lineno}: {line.strip()}")
                hits += 1
    if hits == 0:
        print(f"[wiki] No lines matched all terms: {terms}")
    return 0


def cmd_check() -> int:
    tracked_md = sorted([WIKI_DIR / "README.md", *PAGES_DIR.glob("*.md")])
    if NOTES_DIR.exists():
        tracked_md.extend(sorted(NOTES_DIR.glob("*.md")))
    errors: list[str] = []
    verified_sources = 0

    for path in tracked_md:
        rel = path.relative_to(REPO_DIR)
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()

        if path.parent == NOTES_DIR:
            if not lines or not NOTE_META.fullmatch(lines[0].strip()):
                errors.append(f"{rel}: missing top <!-- wiki-note {{...}} --> metadata")
            else:
                cfg = json.loads(NOTE_META.fullmatch(lines[0].strip()).group(1))
                if cfg.get("id") != path.stem:
                    errors.append(f"{rel}: wiki-note id '{cfg.get('id')}' != '{path.stem}'")
                for src in cfg.get("sources", []):
                    sp = (REPO_DIR / src["path"]).resolve()
                    if not sp.is_relative_to(REPO_DIR) or not sp.is_file():
                        errors.append(f"{rel}: missing registered source '{src['path']}'")
                    elif sha256_file(sp) != src["sha256"]:
                        errors.append(f"{rel}: SHA-256 drift on '{src['path']}'")
                    else:
                        verified_sources += 1

        in_fence = False
        h1_real = 0
        for ln in lines:
            if ln.strip().startswith("```"):
                in_fence = not in_fence
            elif not in_fence and ln.startswith("# "):
                h1_real += 1
        if h1_real != 1:
            errors.append(f"{rel}: expected exactly 1 H1 heading, found {h1_real}")

        for lineno, ln in enumerate(lines, start=1):
            if FORBIDDEN_PATTERNS.search(ln):
                errors.append(f"{rel}:{lineno}: forbidden local path/secret pattern in tracked wiki file")

        for m in LINK_PATTERN.finditer(text):
            href = m.group(1).strip()
            if href.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (path.parent / href).resolve()
            if not resolved.exists():
                errors.append(f"{rel}: broken relative link '{href}'")

    if errors:
        for e in errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    print(
        f"[OK] Verified {len(tracked_md)} wiki files & {verified_sources} SHA-256 source fingerprints "
        "(links valid, 1 H1 each, 0 local path leaks)."
    )
    return 0


def main() -> int:
    args = sys.argv[1:]
    cmd = args[0] if args else "focus"
    if cmd in ("focus", "stages", "boundaries"):
        return cmd_show(cmd)
    if cmd == "notes":
        return cmd_notes(args[1] if len(args) > 1 else None)
    if cmd == "search":
        return cmd_search(args[1:])
    if cmd == "check":
        return cmd_check()
    print("Commands: focus | stages | [boundaries] | notes [slug] | search <kw...> | check", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
