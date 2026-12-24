#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
20_build_merged_pdf.py
Exports the 8 Elsevier/Geoderma submission Word documents via Word/WPS COM to
./cache/pdf_merge/, merges them into a single bookmarked review PDF
(Geoderma_最终投稿合并审阅版.pdf), asserts ZERO blank pages, and refreshes SHA-256 manifest.
"""
from __future__ import annotations


import os
import csv
import hashlib
import subprocess
from pathlib import Path

import fitz

ROOT_DIR = Path(__file__).resolve().parents[2]
PKG_DIR = ROOT_DIR / "Geoderma_最终投稿完整包"
TMP_DIR = Path(os.environ.get("QABC_CACHE_DIR", "./cache")) / "pdf_merge"
TMP_DIR.mkdir(parents=True, exist_ok=True)

ORDER = [
    ("Manuscript.docx", "1. Manuscript"),
    ("Figures.docx", "2. Figures (Figs. 1–8)"),
    ("Tables.docx", "3. Tables (Tables 1–5)"),
    ("Supplementary_Material.docx", "4. Supplementary Material (S1–S2, Figs. S1–S6, Tables S1–S9)"),
    ("Highlights.docx", "5. Highlights"),
    ("Cover_letter.docx", "6. Cover Letter"),
    ("Declaration_of_competing_interest.docx", "7. Declaration of Competing Interest"),
    ("Graphical_Abstract.docx", "8. Graphical Abstract"),
]


def export_docx_to_pdf_com(pairs: list[tuple[Path, Path]]) -> None:
    ps_lines = [
        "$ErrorActionPreference = 'Stop'",
        "$app = $null",
        "try { $app = New-Object -ComObject Kwps.Application } catch { $app = New-Object -ComObject Word.Application }",
        "try { $app.Visible = $false } catch {}",
        "try { $app.DisplayAlerts = 0 } catch {}",
    ]
    for src, dst in pairs:
        s_esc = str(src).replace("'", "''")
        d_esc = str(dst).replace("'", "''")
        ps_lines.append(f"$doc = $app.Documents.Open('{s_esc}', $false, $true)")
        ps_lines.append(f"if ($null -eq $doc) {{ throw 'Failed to open {src.name}' }}")
        ps_lines.append(f"$doc.ExportAsFixedFormat('{d_esc}', 17)")
        ps_lines.append("try { $doc.Close(0) } catch {}")
        ps_lines.append("Start-Sleep -Milliseconds 350")
        ps_lines.append(f"Write-Output 'Exported: {dst.name}'")
    ps_lines.append("try { $app.Quit() } catch {}")
    ps_script = TMP_DIR / "export_batch.ps1"
    ps_script.write_text("\n".join(ps_lines), encoding="utf-8-sig")
    res = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_script)],
        capture_output=True, text=True, check=False,
    )
    print(res.stdout)
    if res.returncode != 0:
        print(res.stderr)
        raise RuntimeError(f"COM PDF export failed with code {res.returncode}")


def main() -> None:
    pairs = [(PKG_DIR / fn, TMP_DIR / (Path(fn).stem + ".pdf")) for fn, _ in ORDER]
    for _, pdf in pairs:
        if pdf.exists():
            pdf.unlink()
    export_docx_to_pdf_com(pairs)

    merged = fitz.open()
    toc = []
    page_ranges = []
    cur_page = 1
    blank_pages = []

    for (fn, bm), (_, pdf_path) in zip(ORDER, pairs):
        sub = fitz.open(pdf_path)
        n_pg = len(sub)
        toc.append([1, bm, cur_page])
        page_ranges.append((fn, cur_page, cur_page + n_pg - 1, n_pg))
        for i, pg in enumerate(sub):
            txt = pg.get_text("text").strip()
            imgs = pg.get_images(full=True)
            drawings = pg.get_drawings()
            # Blank check: only page number (<= 3 digits) and no images/drawings
            is_only_pgnum = txt.isdigit() and len(txt) <= 3
            if (not txt or is_only_pgnum) and len(imgs) == 0 and len(drawings) < 3:
                blank_pages.append((fn, i + 1, cur_page + i))
        merged.insert_pdf(sub)
        sub.close()
        cur_page += n_pg

    merged.set_toc(toc)
    out_pdf = PKG_DIR / "Geoderma_最终投稿合并审阅版.pdf"
    try:
        merged.save(out_pdf, garbage=4, deflate=True)
        alt_pdf = PKG_DIR / "Geoderma_最终投稿合并审阅版_更新版.pdf"
        if alt_pdf.exists():
            alt_pdf.unlink()
    except Exception:
        out_pdf = PKG_DIR / "Geoderma_最终投稿合并审阅版_更新版.pdf"
        merged.save(out_pdf, garbage=4, deflate=True)
        print(f"WARNING: Geoderma_最终投稿合并审阅版.pdf is locked; saved updated PDF to {out_pdf}")
    total_pages = len(merged)
    merged.close()

    print(f"\nMerged PDF saved: {out_pdf} ({total_pages} pages)")
    for fn, p0, p1, n_pg in page_ranges:
        print(f"  {fn:40s} pp. {p0:2d}–{p1:2d} ({n_pg:2d} pages)")
    print(f"Blank pages detected: {blank_pages}")
    assert not blank_pages, f"Blank pages detected in merged PDF: {blank_pages}"

    # Refresh SHA-256 manifest to include freshly built PDF & updated docs
    pkg_rel = PKG_DIR / "Reproducibility"
    sha_rows = []
    for p in sorted(PKG_DIR.rglob("*")):
        if p.is_file() and p.name != "交付文件SHA256.csv":
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            sha_rows.append({"file": str(p.relative_to(PKG_DIR)).replace("\\", "/"), "bytes": p.stat().st_size, "sha256": h})
    with open(pkg_rel / "交付文件SHA256.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "bytes", "sha256"])
        w.writeheader()
        w.writerows(sha_rows)
    print(f"Refreshed SHA-256 manifest: {len(sha_rows)} files hashed.")


if __name__ == "__main__":
    main()
