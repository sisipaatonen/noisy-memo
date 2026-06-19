#!/usr/bin/env python3
"""M1 - knowledge-base pipeline. Ingest a folder of docs, then query it.

    python m1.py                    # ingest ./kb_files, then ask questions
    python m1.py --kb path/to/dir   # ingest a different folder
    python m1.py --k 5              # snippets per query (default 3)

Type a question; get the top-k matching snippets with source + score.
Empty line or Ctrl-D quits.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.kb import chunk, index, ingest


def main() -> int:
    ap = argparse.ArgumentParser(description="Noisy Memo M1 - KB ingest + query")
    ap.add_argument("--kb", default="kb_files", help="folder of documents (default: kb_files)")
    ap.add_argument("--k", type=int, default=3, help="snippets per query (default 3)")
    args = ap.parse_args()

    folder = Path(args.kb)
    if not folder.is_dir():
        print(f"no such folder: {folder}", file=sys.stderr)
        return 1

    docs = ingest.load_folder(folder)
    chunks = chunk.chunk_docs(docs)
    print(f"[kb] {len(docs)} files -> {len(chunks)} chunks; loading embedder "
          "(first run downloads ~130 MB) ...", file=sys.stderr)
    if not chunks:
        print(f"[kb] nothing to index. Drop documents into {folder}/ and rerun.", file=sys.stderr)
        return 1

    kb = index.KBIndex()
    kb.build(chunks)
    print("[kb] ready. Ask a question (empty line / Ctrl-D to quit).\n", file=sys.stderr)

    while True:
        try:
            question = input("> ").strip()
        except EOFError:
            break
        if not question:
            break
        hits = kb.query(question, k=args.k)
        for ch, score in hits:
            snippet = " ".join(ch.text.split())[:240]
            print(f"  [{score:.2f}] {ch.source}: {snippet}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
