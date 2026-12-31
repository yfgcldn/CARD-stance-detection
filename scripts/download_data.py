#!/usr/bin/env python3
"""Check raw dataset layout or write SHA-256 checksums.

Raw datasets are not redistributed with this repository. Place files from the
official sources under ``<data-root>/raw/`` as described in README.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from card.data.raw import expected_raw_files, sha256_file, verify_raw  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--write-checksums", action="store_true")
    args = parser.parse_args()
    root = Path(args.data_root)

    if args.write_checksums:
        raw_root = root / "raw"
        lines = []
        for rels in expected_raw_files().values():
            for rel in rels:
                path = raw_root / rel
                if path.exists():
                    lines.append(f"{sha256_file(path)}  raw/{rel.as_posix()}")
        if not lines:
            print(f"No raw dataset files found under {raw_root}; checksums not written", file=sys.stderr)
            return 1
        out = root / "checksums.sha256"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Wrote {out} ({len(lines)} files)")
        return 0

    report = verify_raw(root)
    if args.check:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["ok"] else 1

    print("Expected raw files under", root / "raw")
    for name, rels in expected_raw_files().items():
        print(f"- {name}:")
        for rel in rels:
            print(f"    {rel.as_posix()}")
    print("\nSee README.md (Data section) for official sources and manual-download instructions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
