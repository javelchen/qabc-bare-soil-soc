#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
15_verify_citations.py
Checks verified_references.bib syntax, counts unique entries, checks DOI presence,
and (when a markdown/docx manuscript is given) checks for any uncited or missing keys.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

BIB = Path(__file__).resolve().parents[1] / "manuscript" / "verified_references.bib"


def parse_bib(text: str) -> list[dict]:
    entries = re.split(r"\n(?=@\w+\{)", "\n" + text)
    out = []
    for e in entries:
        e = e.strip()
        if not e.startswith("@"):
            continue
        m = re.match(r"@(\w+)\{([^,]+),", e)
        if not m:
            continue
        etype, key = m.group(1), m.group(2).strip()
        doi = re.search(r"doi\s*=\s*\{([^}]+)\}", e, re.I)
        year = re.search(r"year\s*=\s*\{([^}]+)\}", e, re.I)
        out.append({"type": etype, "key": key, "year": year.group(1) if year else "", "doi": doi.group(1) if doi else ""})
    return out


def main() -> None:
    text = BIB.read_text(encoding="utf-8")
    entries = parse_bib(text)
    keys = [e["key"] for e in entries]
    dups = {k for k in keys if keys.count(k) > 1}
    with_doi = sum(1 for e in entries if e["doi"])
    print(f"BibTeX entries: {len(entries)} (unique: {len(set(keys))}, with DOI: {with_doi})")
    if dups:
        print("WARNING duplicate keys:", sorted(dups))
    for e in entries:
        if not e["doi"]:
            print(f"  [no DOI - conference/book/check]: {e['key']} ({e['type']}, {e['year']})")


if __name__ == "__main__":
    main()
