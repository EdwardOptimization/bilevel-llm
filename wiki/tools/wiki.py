#!/usr/bin/env python3
"""Zero-dependency CLI for sub-repository Research Knowledge Wiki (with 4-repo federated `prior`)."""

from __future__ import annotations

import hashlib
import json
import os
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


def discover_federated_wikis() -> list[tuple[str, Path]]:
    """Auto-discover local sibling wikis across the 4-repo program without hardcoded user paths."""
    candidates: list[Path] = [REPO_DIR]
    env_roots = os.environ.get("FEDERATED_WIKI_ROOTS", "")
    if env_roots:
        for raw in env_roots.split(os.pathsep):
            if raw.strip():
                candidates.append(Path(raw.strip()))

    search_parents = [REPO_DIR.parent, Path.home() / "workspace"]
    for parent in search_parents:
        if parent.is_dir():
            for name in (
                "scaling-local-optimizers-up",
                "basic_mind",
                "basic-mind",
                "streamdna",
                "bilevel-llm",
                "bilevel-llm-repo",
            ):
                candidates.append(parent / name)
            ift_wt = parent / "bilevel_llm" / "ift1_worktree"
            if ift_wt.is_dir():
                candidates.append(ift_wt)

    found: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    for root in candidates:
        wdir = (root / "wiki") if (root / "wiki").is_dir() else root
        if not (wdir / "pages").is_dir():
            continue
        real_w = wdir.resolve()
        if real_w in seen:
            continue
        seen.add(real_w)
        found.append((real_w.parent.name, real_w))
    return found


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


def cmd_prior(terms: list[str], limit: int = 12) -> int:
    """Federated cross-repository prior lookup across all 4 wikis (scaling-local-optimizers-up, basic_mind, streamdna, bilevel-llm)."""
    if not terms:
        print("Usage: python3 -IB wiki/tools/wiki.py prior <term1> [term2 ...]", file=sys.stderr)
        return 1
    low_terms = [t.lower() for t in terms]
    wikis = discover_federated_wikis()
    print(f"[Federated Prior Lookup] terms={terms} across {len(wikis)} wikis: {[n for n, _ in wikis]}")

    scored_docs: list[tuple[int, int, str, str, str, str, list[str]]] = []
    for repo_name, wdir in wikis:
        doc_paths: list[Path] = []
        pdir = wdir / "pages"
        ndir = wdir / "notes"
        if pdir.is_dir():
            doc_paths.extend(sorted(pdir.glob("*.md")))
        if ndir.is_dir():
            doc_paths.extend(sorted(ndir.glob("*.md")))

        for path in doc_paths:
            text = path.read_text(encoding="utf-8", errors="replace")
            low_text = text.lower()
            matched_terms = sum(1 for t in low_terms if t in low_text)
            if matched_terms == 0:
                continue
            lines = text.splitlines()
            title = next((ln[2:].strip() for ln in lines if ln.startswith("# ")), path.stem)
            verdict = next(
                (ln.strip() for ln in lines if ln.startswith(("**主线判断**", "**结论**"))),
                "",
            )
            line_hits: list[str] = []
            total_occ = 0
            for lineno, ln in enumerate(lines, start=1):
                if ln.startswith("<!-- wiki-note"):
                    continue
                ll = ln.lower()
                c = sum(1 for t in low_terms if t in ll)
                if c > 0:
                    total_occ += c
                    if len(line_hits) < 3 and (c == len(low_terms) or len(low_terms) == 1 or c >= 2):
                        snippet = ln.strip()
                        if len(snippet) > 180:
                            snippet = snippet[:177] + "..."
                        line_hits.append(f"L{lineno}: {snippet}")
            mech_boost = 2 if path.name in ("mechanisms.md", "critique.md") else 0
            rel_w = path.relative_to(wdir.parent).as_posix()
            scored_docs.append(
                (matched_terms + mech_boost, total_occ, repo_name, rel_w, title, verdict, line_hits)
            )

    scored_docs.sort(key=lambda x: (x[0], x[1]), reverse=True)
    if not scored_docs:
        print(f"[prior] No federated wiki documents matched: {terms}")
        return 0

    for _, _, repo_name, rel_w, title, verdict, line_hits in scored_docs[:limit]:
        print(f"\n- [{repo_name}] {rel_w} :: {title}")
        if verdict:
            v_clean = verdict if len(verdict) <= 220 else (verdict[:217] + "...")
            print(f"    {v_clean}")
        for lh in line_hits:
            print(f"    {lh}")
    if len(scored_docs) > limit:
        print(f"\n... ({len(scored_docs) - limit} more matching documents across federated wikis)")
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
    if cmd == "prior":
        return cmd_prior(args[1:])
    if cmd == "search":
        return cmd_search(args[1:])
    if cmd == "check":
        return cmd_check()
    print("Commands: focus | stages | [boundaries] | notes [slug] | prior <kw...> | search <kw...> | check", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
