#!/usr/bin/env python3
"""Pre-session KB build (optional): compile a sources/ folder into clean notes.

Drop your prep material into sources/ before a session:
  - documents (pdf, docx, txt, md, csv, html) — parsed losslessly
  - a urls.txt file, one URL per line (# comments allowed) — each page is fetched
    and reduced to its main article text (ads / nav / boilerplate stripped, the
    actual content kept) via trafilatura

It writes clean .md notes into kb_files/, which the live assistant already reads:

    python build_kb.py        # sources/ -> kb_files/
    python m3.py              # then run the session

Fully local — nothing is sent to any LLM during the build. Re-running re-fetches
URLs and overwrites its own outputs (it never deletes your other kb_files).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from app.kb import ingest


def slugify(text: str, fallback: str) -> str:
    s = re.sub(r"[^\w\s-]", "", text).strip()
    s = re.sub(r"[\s_-]+", "-", s).strip("-").lower()
    return s[:60] or fallback


def fetch_url(url: str) -> tuple[str | None, str | None]:
    """Return (title, main-article-text) for a web page, or (None, None)."""
    import trafilatura
    downloaded = trafilatura.fetch_url(url)
    if not downloaded:
        return None, None
    text = trafilatura.extract(downloaded, include_comments=False, include_tables=True)
    if not text:
        return None, None
    title = None
    try:
        md = trafilatura.extract_metadata(downloaded)
        title = md.title if md and md.title else None
    except Exception:
        pass
    return title, text


def main() -> int:
    ap = argparse.ArgumentParser(description="Noisy Memo - compile sources/ into kb_files/")
    ap.add_argument("--sources", default="sources", help="raw inputs folder (default: sources)")
    ap.add_argument("--out", default="kb_files", help="compiled KB folder (default: kb_files)")
    args = ap.parse_args()

    src = Path(args.sources)
    out = Path(args.out)
    if not src.is_dir():
        print(f"no sources folder: {src}/ — create it and drop documents + a urls.txt",
              file=sys.stderr)
        return 1
    out.mkdir(exist_ok=True)

    n = 0
    for path in sorted(src.rglob("*")):
        if path.is_file() and path.name != "urls.txt":
            text = ingest.load_file(path)
            if text:
                dest = out / f"{path.stem}.md"
                dest.write_text(f"# {path.stem}\n\n{text}\n", encoding="utf-8")
                print(f"  file  {path.name} -> {dest.name}")
                n += 1

    urls_file = src / "urls.txt"
    if urls_file.exists():
        for line in urls_file.read_text(encoding="utf-8").splitlines():
            url = line.strip()
            if not url or url.startswith("#"):
                continue
            title, text = fetch_url(url)
            if not text:
                print(f"  url   SKIP (no content / blocked): {url}", file=sys.stderr)
                continue
            name = slugify(title or url.split("//")[-1], "page")
            dest = out / f"{name}.md"
            dest.write_text(f"# {title or url}\n\nSource: {url}\n\n{text}\n", encoding="utf-8")
            print(f"  url   {url} -> {dest.name}  ({len(text.split())} words)")
            n += 1

    print(f"[build] {n} source(s) compiled into {out}/")
    return 0 if n else 1


if __name__ == "__main__":
    raise SystemExit(main())
