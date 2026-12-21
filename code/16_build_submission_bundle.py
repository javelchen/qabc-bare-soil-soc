#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
16_build_submission_bundle.py
Builds the COMPLETE, standard Elsevier / Geoderma multi-file submission package
strictly matching the user's reference submission structure (CEA_英文投稿完整终稿):

  Deliverable root: ./submission_package/
    1. Manuscript.docx                       (Clean text-only double-spaced manuscript + OMML equations + References; 0 embedded tables/figs!)
    2. Tables.docx                           (Dedicated Main Tables 1–5 on A4 Landscape with three-line formatting & Notes)
    3. Figures.docx                          (Dedicated Main Figures 1–8 on A4 Portrait, 1 figure + caption per page, 100% TNR Bold)
    4. Graphical_Abstract.docx               (1-page A4 Landscape Graphical Abstract + standalone Graphical_Abstract.png)
    5. Highlights.docx                       (5 bullets strictly <= 85 chars incl. spaces)
    6. Cover_letter.docx                     (Formal Geoderma Cover Letter)
    7. Declaration_of_competing_interest.docx(Standard Elsevier Competing Interest Declaration)
    8. Supplementary_Material.docx           (Combined S1–S2 Methods + S3 Figs S1–S5 Portrait + S4 Tables S1–S19 Landscape)
    9. Supplementary_Figures.docx            (Split option: Figs. S1–S5, 1 figure + caption per page)
   10. Supplementary_Tables.docx             (Split option: Methods S1–S2 Portrait + Tables S1–S19 Landscape)
   11. 投稿前作者核对单.docx                  (12-author sign-off & pre-submission confirmation checklist)
   12. Manuscript_中文审阅版.docx             (Chinese review summary)
   13. Figures/                              (All 14 standalone PNG + PDF + SVG files, 100% Times New Roman Bold)
   14. Reproducibility/                      (Sanitized MIT release bundle + SHA256 manifest)
   15. 最终投稿包核验清单.md                  (Submission upload guide & verification report)
"""
from __future__ import annotations


import os
import csv
import hashlib
import json
import re
import shutil
from pathlib import Path

from PIL import Image
from docx import Document
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT_DIR = Path(__file__).resolve().parents[2]
WORK_DIR = Path(__file__).resolve().parents[1]
MS_DIR = WORK_DIR / "manuscript"
FIG_DIR = WORK_DIR / "figures"
TAB_DIR = WORK_DIR / "tables"
REL_DIR = WORK_DIR / "release"
CODE_DIR = WORK_DIR / "code"
PKG_DIR = ROOT_DIR / "Geoderma_最终投稿完整包"


# ==============================================================================
# 1. BibTeX Parser & Geoderma Harvard Formatter
# ==============================================================================
TEX_MAP = [
    (r"\\v\{Z\}", "Ž"), (r"\\v\{z\}", "ž"), (r"\\v\{c\}", "č"), (r"\\v\{C\}", "Č"),
    (r"\\v\{s\}", "š"), (r"\\v\{S\}", "Š"), (r"\\v\{r\}", "ř"), (r"\\v\{e\}", "ě"),
    (r"\\'\{a\}", "á"), (r"\\'a", "á"), (r"\\'\{e\}", "é"), (r"\\'e", "é"),
    (r"\\'\{i\}", "í"), (r"\\'i", "í"), (r"\\'\{\\i\}", "í"), (r"\\'\\i", "í"),
    (r"\\'\{o\}", "ó"), (r"\\'o", "ó"), (r"\\'\{u\}", "ú"), (r"\\'u", "ú"),
    (r"\\'\{c\}", "ć"), (r"\\'c", "ć"), (r"\\'\{A\}", "Á"),
    (r'\\"\{a\}', "ä"), (r'\\"a', "ä"), (r'\\"\{e\}', "ë"), (r'\\"e', "ë"),
    (r'\\"\{i\}', "ï"), (r'\\"i', "ï"), (r'\\"\{o\}', "ö"), (r'\\"o', "ö"),
    (r'\\"\{u\}', "ü"), (r'\\"u', "ü"), (r'\\"\{O\}', "Ö"), (r'\\"O', "Ö"),
    (r"\\\^\{e\}", "ê"), (r"\\\^e", "ê"), (r"\\\^\{a\}", "â"), (r"\\\^a", "â"),
    (r"\\~\{n\}", "ñ"), (r"\\~n", "ñ"), (r"\\~\{a\}", "ã"), (r"\\~a", "ã"),
    (r"\\c\{c\}", "ç"), (r"\\c\{s\}", "ş"), (r"\\r\{u\}", "ů"),
    (r"\{\\o\}", "ø"), (r"\\o\b", "ø"), (r"\\&", "&"),
    (r"---", "—"), (r"--", "–"),
]


def clean_tex(s: str) -> str:
    s = re.sub(r"\s+", " ", s.strip())
    for pat, rep in TEX_MAP:
        s = re.sub(pat, rep, s)
    return s.replace("{", "").replace("}", "").strip()


def parse_bib(bib_path: Path) -> dict[str, dict]:
    raw = bib_path.read_text(encoding="utf-8")
    entries: dict[str, dict] = {}
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", raw):
        etype, key = m.group(1).lower(), m.group(2).strip()
        start = m.end()
        depth, i = 1, start
        while i < len(raw) and depth > 0:
            if raw[i] == "{": depth += 1
            elif raw[i] == "}": depth -= 1
            i += 1
        body = raw[start:i - 1]
        fields: dict[str, str] = {"_type": etype, "_key": key}
        pos = 0
        while pos < len(body):
            fm = re.search(r"(\w+)\s*=\s*", body[pos:])
            if not fm: break
            fname = fm.group(1).lower()
            vstart = pos + fm.end()
            if vstart >= len(body): break
            if body[vstart] == "{":
                d, j = 1, vstart + 1
                while j < len(body) and d > 0:
                    if body[j] == "{": d += 1
                    elif body[j] == "}": d -= 1
                    j += 1
                val, pos = body[vstart + 1:j - 1], j
            elif body[vstart] == '"':
                j = vstart + 1
                while j < len(body) and body[j] != '"': j += 1
                val, pos = body[vstart + 1:j], j + 1
            else:
                j = vstart
                while j < len(body) and body[j] not in ",\n}": j += 1
                val, pos = body[vstart:j], j
            fields[fname] = clean_tex(val)
        entries[key] = fields
    return entries


def split_authors(auth_str: str) -> list[tuple[str, str]]:
    out = []
    for p in [x.strip() for x in re.split(r"\s+and\s+", auth_str) if x.strip()]:
        if p.lower() == "others": out.append(("others", ""))
        elif "," in p:
            fam, giv = [x.strip() for x in p.split(",", 1)]
            out.append((fam, giv))
        else:
            toks = p.split()
            out.append((toks[-1], " ".join(toks[:-1])))
    return out


def format_initials(given: str) -> str:
    if not given: return ""
    res = []
    for t in re.split(r"\s+", given.strip()):
        if "-" in t: res.append("-".join(f"{s[0]}." for s in t.split("-") if s))
        elif t: res.append(f"{t[0]}." if not t.endswith(".") else t)
    return "".join(res)


def intxt_cite(entry: dict) -> str:
    auths, yr = split_authors(entry.get("author", "")), entry.get("year", "")
    if not auths: return f"{entry['_key']}, {yr}"
    if len(auths) == 1: return f"{auths[0][0]}, {yr}"
    if len(auths) == 2 and auths[1][0] != "others": return f"{auths[0][0]} and {auths[1][0]}, {yr}"
    return f"{auths[0][0]} et al., {yr}"


def format_ref_harvard(entry: dict) -> str:
    auths = split_authors(entry.get("author", ""))
    a_strs, has_others = [], False
    for fam, giv in auths:
        if fam == "others": has_others = True; continue
        ini = format_initials(giv)
        a_strs.append(f"{fam}, {ini}" if ini else fam)
    if has_others: auth_fmt = ", ".join(a_strs) + ", et al."
    elif len(a_strs) == 1: auth_fmt = a_strs[0]
    elif len(a_strs) <= 12: auth_fmt = ", ".join(a_strs[:-1]) + ", " + a_strs[-1]
    else: auth_fmt = ", ".join(a_strs[:10]) + ", et al."

    yr, title, etype, doi = entry.get("year", ""), entry.get("title", "").rstrip("."), entry.get("_type", "article"), entry.get("doi", "")
    if etype == "book":
        pub, addr = entry.get("publisher", ""), entry.get("address", "")
        body = f"{auth_fmt}, {yr}. {title}. {pub}, {addr}." if addr else f"{auth_fmt}, {yr}. {title}. {pub}."
    elif etype == "inproceedings":
        bk, vol, pg = entry.get("booktitle", ""), entry.get("volume", ""), entry.get("pages", "")
        body = f"{auth_fmt}, {yr}. {title}. In: {bk}," + (f" {vol}," if vol else "") + (f" pp. {pg}." if pg else ".")
    else:
        jour, vol, num, pg = entry.get("journal", ""), entry.get("volume", ""), entry.get("number", ""), entry.get("pages", "")
        vn = (f" {vol}" if vol else "") + (f"({num})" if num else "")
        body = f"{auth_fmt}, {yr}. {title}. {jour}{vn}" + (f", {pg}." if pg else ".")
    return body


def resolve_citations(text: str, bib: dict[str, dict]) -> tuple[str, set[str]]:
    cited: set[str] = set()
    missing: set[str] = set()

    def repl(m: re.Match) -> str:
        keys = [k.strip() for k in m.group(1).split(",") if k.strip()]
        items = []
        for k in keys:
            if k in bib:
                cited.add(k)
                items.append((int(bib[k].get("year", "9999")), intxt_cite(bib[k])))
            else:
                missing.add(k)
                items.append((9999, f"MISSING:{k}"))
        items.sort(key=lambda x: (x[0], x[1]))
        return "(" + "; ".join(x[1] for x in items) + ")"

    resolved = re.sub(r"\[cite:([^\]]+)\]", repl, text)
    if missing:
        raise ValueError(f"Unresolved BibTeX keys: {sorted(missing)}")
    return resolved, cited


# ==============================================================================
# 2. Native Word OMML Equations & Typography Helpers
# ==============================================================================
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def _omml_r(txt: str, italic: bool = True, bold: bool = False) -> str:
    sty = "bi" if (bold and italic) else ("b" if bold else ("i" if italic else "p"))
    esc = txt.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f'<m:r><m:rPr><m:sty m:val="{sty}"/></m:rPr><m:t xml:space="preserve">{esc}</m:t></m:r>'


def _omml_sub(base_xml: str, sub_xml: str) -> str:
    return f"<m:sSub><m:e>{base_xml}</m:e><m:sub>{sub_xml}</m:sub></m:sSub>"


def _omml_frac(num_xml: str, den_xml: str) -> str:
    return f"<m:f><m:num>{num_xml}</m:num><m:den>{den_xml}</m:den></m:f>"


def _omml_delim(inner_xml: str, beg: str = "(", end: str = ")") -> str:
    return f'<m:d><m:dPr><m:begChr m:val="{beg}"/><m:endChr m:val="{end}"/></m:dPr><m:e>{inner_xml}</m:e></m:d>'


def build_eq1_omml() -> str:
    lhs = _omml_sub(_omml_r("z"), _omml_r("t,m"))
    num = _omml_sub(_omml_r("x"), _omml_r("t,m")) + _omml_r(" − ", False) + _omml_sub(_omml_r("q"), _omml_r("0.01,m"))
    den = _omml_sub(_omml_r("q"), _omml_r("0.99,m")) + _omml_r(" − ", False) + _omml_sub(_omml_r("q"), _omml_r("0.01,m"))
    arg = _omml_frac(num, den) + _omml_r(", 0, 1", False)
    rhs = _omml_r("clip", False) + _omml_delim(arg)
    return f'<m:oMathPara xmlns:m="{M_NS}" xmlns:w="{W_NS}"><m:oMath>{lhs}{_omml_r(" = ", False)}{rhs}</m:oMath></m:oMathPara>'


def build_eq2_omml() -> str:
    r_hat = f'<m:acc><m:accPr><m:chr m:val="^"/></m:accPr><m:e>{_omml_r("R", italic=False, bold=True)}</m:e></m:acc>'
    lhs = _omml_sub(r_hat, _omml_r("i"))
    nary = (
        f'<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/></m:naryPr>'
        f'<m:sub>{_omml_r("t")}{_omml_r("=", False)}{_omml_r("1", False)}</m:sub>'
        f'<m:sup>{_omml_sub(_omml_r("T"), _omml_r("i"))}</m:sup>'
        f'<m:e>{_omml_sub(_omml_r("w"), _omml_r("i,t"))}{_omml_sub(_omml_r("R", italic=False, bold=True), _omml_r("i,t"))}</m:e></m:nary>'
    )
    w_it = _omml_sub(_omml_r("w"), _omml_r("i,t"))
    exp_num = _omml_r("exp", False) + _omml_delim(_omml_frac(_omml_sub(_omml_r("S"), _omml_r("i,t")), _omml_r("τ")))
    exp_den_term = _omml_r("exp", False) + _omml_delim(_omml_frac(_omml_sub(_omml_r("S"), _omml_r("i,k")), _omml_r("τ")))
    sum_den = (
        f'<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/></m:naryPr>'
        f'<m:sub>{_omml_r("k")}{_omml_r("=", False)}{_omml_r("1", False)}</m:sub>'
        f'<m:sup>{_omml_sub(_omml_r("T"), _omml_r("i"))}</m:sup>'
        f'<m:e>{exp_den_term}</m:e></m:nary>'
    )
    w_eq = w_it + _omml_r(" = ", False) + _omml_frac(exp_num, sum_den)
    return (
        f'<m:oMathPara xmlns:m="{M_NS}" xmlns:w="{W_NS}"><m:oMath>'
        f'{lhs}{_omml_r(" = ", False)}{nary}{_omml_r(",   ", False)}{w_eq}'
        f'</m:oMath></m:oMathPara>'
    )


def set_cell_border(cell, **kwargs):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.first_child_found_in("w:tcBorders")
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)
    for edge in ("top", "left", "bottom", "right"):
        if edge in kwargs:
            tag = f"w:{edge}"
            el = tcBorders.find(qn(tag))
            if el is None:
                el = OxmlElement(tag)
                tcBorders.append(el)
            for k, v in kwargs[edge].items():
                el.set(qn(f"w:{k}"), str(v))


def set_cell_shading(cell, fill_hex: str):
    cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))


def add_omml_equation(doc: Document, eq_key: str, eq_num: str):
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    none_b = {"val": "none", "sz": "0", "color": "auto"}
    c0, c1 = tbl.rows[0].cells[0], tbl.rows[0].cells[1]
    c0.width = Inches(5.65); c1.width = Inches(0.65)
    for c in (c0, c1):
        set_cell_border(c, top=none_b, bottom=none_b, left=none_b, right=none_b)
    p0 = c0.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_before = Pt(4); p0.paragraph_format.space_after = Pt(4); p0.paragraph_format.line_spacing = 1.0
    p0._p.append(parse_xml(build_eq1_omml() if eq_key == "EQ1_NORM" else build_eq2_omml()))
    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.space_before = Pt(4); p1.paragraph_format.space_after = Pt(4); p1.paragraph_format.line_spacing = 1.0
    r = p1.add_run(f"({eq_num})")
    r.font.name = "Times New Roman"; r.font.size = Pt(12.0)


def add_formatted_runs(p, text: str, base_font: str = "Times New Roman", base_size: float = 12.0,
                       base_bold: bool = False, base_italic: bool = False, color: RGBColor | None = None):
    """Render **bold**, *italic*, ^{sup}, and _{sub} into native Word formatting cleanly."""
    text = text.replace("`", "")
    tok_pat = re.compile(r"(\*\*(?:(?!\*\*).)+\*\*|\^\{[^}]+\}|_\{[^}]+\}|\*[^*]+\*)")
    pos = 0

    def _add(txt: str, bold: bool, italic: bool, sup: bool = False, sub: bool = False):
        if not txt: return
        r = p.add_run(txt)
        r.font.name = base_font
        r.font.size = Pt(base_size)
        r.bold = bold
        r.italic = italic
        r.font.superscript = sup
        r.font.subscript = sub
        if color:
            r.font.color.rgb = color

    for m in tok_pat.finditer(text):
        if m.start() > pos:
            _add(text[pos:m.start()], base_bold, base_italic)
        tok = m.group(0)
        if tok.startswith("**"):
            add_formatted_runs(p, tok[2:-2], base_font=base_font, base_size=base_size,
                               base_bold=True, base_italic=base_italic, color=color)
        elif tok.startswith("*"):
            add_formatted_runs(p, tok[1:-1], base_font=base_font, base_size=base_size,
                               base_bold=base_bold, base_italic=True, color=color)
        elif tok.startswith("^{"):
            _add(tok[2:-1], base_bold, base_italic, sup=True)
        elif tok.startswith("_{"):
            _add(tok[2:-1], base_bold, base_italic, sub=True)
        pos = m.end()
    if pos < len(text):
        _add(text[pos:], base_bold, base_italic)


def configure_section(sec, landscape: bool = False, margin_in: float = 0.98, line_numbers: bool = False):
    """Configure A4 portrait or landscape page with optional continuous line numbering & centered page footer."""
    if landscape:
        sec.orientation = WD_ORIENT.LANDSCAPE
        sec.page_width = Inches(11.69)
        sec.page_height = Inches(8.27)
    else:
        sec.orientation = WD_ORIENT.PORTRAIT
        sec.page_width = Inches(8.27)
        sec.page_height = Inches(11.69)
    sec.top_margin = Inches(margin_in); sec.bottom_margin = Inches(margin_in)
    sec.left_margin = Inches(margin_in); sec.right_margin = Inches(margin_in)

    if line_numbers:
        sectPr = sec._sectPr
        if sectPr.find(qn("w:lnNumType")) is None:
            ln = OxmlElement("w:lnNumType")
            ln.set(qn("w:countBy"), "1")
            ln.set(qn("w:restart"), "continuous")
            sectPr.append(ln)

    sec.footer.is_linked_to_previous = False
    fp = sec.footer.paragraphs[0]
    fp.text = ""
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = fp.add_run()
    r1.font.name = "Times New Roman"; r1.font.size = Pt(9.5)
    fld1 = OxmlElement("w:fldChar"); fld1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = " PAGE "
    fld2 = OxmlElement("w:fldChar"); fld2.set(qn("w:fldCharType"), "separate")
    fld3 = OxmlElement("w:fldChar"); fld3.set(qn("w:fldCharType"), "end")
    r1._r.extend([fld1, instr, fld2, fld3])


def setup_doc_base(font_name: str = "Times New Roman", font_size: float = 12.0,
                   margin_in: float = 0.98, line_spacing: float = 2.0,
                   landscape: bool = False, line_numbers: bool = False) -> Document:
    doc = Document()
    configure_section(doc.sections[0], landscape=landscape, margin_in=margin_in, line_numbers=line_numbers)
    normal = doc.styles["Normal"]
    normal.font.name = font_name; normal.font.size = Pt(font_size)
    normal.paragraph_format.line_spacing = line_spacing
    normal.paragraph_format.space_after = Pt(6)
    rPr = normal.element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:eastAsia"), "SimSun")
    return doc


CENTER_HEADERS = {
    "Depth (cm)", "Uses Q", "LUCAS Code", "Country", "p", "p dropped", "p (mean)",
}

TABLE_STYLE_CFG: dict[str, dict] = {
    "Table1_datasets_cohorts.csv": {
        "col_widths": [1.75, 1.55, 0.56, 0.52, 0.98, 1.55, 0.52, 0.48, 0.54, 0.72, 0.72],
        "font_size": 8.0, "pad_pt": 1.6,
    },
    "Table2_compositing_methods.csv": {
        "col_widths": [0.76, 1.54, 5.88, 0.92, 0.74],
        "font_size": 8.1, "pad_pt": 1.35, "line_spacing": 1.03,
    },
    "Table3_main_results_cohortB.csv": {
        "group_cols": (0,),
        "col_widths": [2.25, 0.76, 1.32, 0.74, 0.78, 0.68, 0.68, 2.28],
        "font_size": 8.1, "pad_pt": 1.5,
    },
    "Table4_model_benchmark.csv": {
        "group_cols": (0,),
        "col_widths": [1.72, 1.24, 0.68, 0.72, 0.66, 0.68, 0.64, 0.66, 0.66, 0.88, 1.18],
        "font_size": 7.9, "pad_pt": 1.35, "line_spacing": 1.03,
    },
    "Table5_literature_comparison.csv": {
        "col_widths": [1.55, 1.92, 2.25, 1.50, 2.65],
        "font_size": 8.2, "pad_pt": 1.8,
    },
    "TableS01_selection_bias.csv": {
        "font_size": 7.6, "pad_pt": 1.6,
    },
    "TableS05_cohortA_and_C_IPW.csv": {
        "group_cols": (0, 1), "font_size": 7.7, "pad_pt": 1.4,
    },
    "TableS06_fdr_statistical_tests.csv": {
        "group_cols": (0, 1),
        "col_widths": [1.22, 1.82, 1.34, 0.86, 1.82, 0.68, 0.78, 0.62, 0.88],
        "font_size": 7.5, "pad_pt": 1.35,
    },
    "TableS08_enriched_head2head.csv": {
        "group_cols": (0,), "font_size": 7.8, "pad_pt": 1.6,
    },
    "TableS09_feature_ablation.csv": {
        "group_cols": (0,),
        "col_widths": [1.50, 2.65, 0.48, 0.78, 0.80, 0.78, 0.75, 0.78, 1.08],
        "font_size": 7.8, "pad_pt": 1.5,
    },
    "TableS10_drop_one_modality.csv": {
        "group_cols": (0,),
        "col_widths": [1.48, 2.95, 0.65, 0.82, 1.02, 1.02, 0.82, 1.02],
        "font_size": 7.6, "pad_pt": 1.35,
    },
    "TableS11_all_model_variants.csv": {
        "group_cols": (0,),
        "col_widths": [1.72, 1.28, 0.68, 0.72, 0.66, 0.68, 0.64, 0.66, 0.66, 0.88, 1.22],
        "font_size": 7.6, "pad_pt": 1.25,
    },
    "TableS13_sensitivity_7335_and_repeats.csv": {
        "group_cols": (0, 1),
        "col_widths": [2.25, 1.40, 1.80, 0.88, 0.88, 0.76, 0.76, 0.90],
        "font_size": 7.7, "pad_pt": 1.4,
    },
    "TableS14_five_weight_schemes.csv": {
        "group_cols": (0,), "font_size": 7.2, "pad_pt": 1.4,
    },
    "TableS16_vif_ablation.csv": {
        "group_cols": (0,),
        "col_widths": [1.72, 0.72, 0.62, 1.34, 1.05, 0.62, 1.72, 1.08, 0.88],
        "font_size": 7.7, "pad_pt": 1.6,
    },
    "TableS17_leave_bioregion_out.csv": {
        "group_cols": (0, 1, 2),
        "col_widths": [1.38, 1.18, 0.54, 1.44, 0.58, 0.60, 0.64, 0.60, 0.88, 0.78, 1.28],
        "font_size": 7.4, "pad_pt": 1.25,
    },
    "TableS18_suining_baima_cv.csv": {
        "group_cols": (0, 1),
        "col_widths": [2.45, 0.82, 0.92, 1.06, 1.12, 0.78, 1.06, 0.78],
        "font_size": 7.8, "pad_pt": 1.4,
    },
    "TableS19_suining_multiseason.csv": {
        "group_cols": (0,),
        "col_widths": [2.62, 1.02, 0.62, 0.62, 0.82, 0.68, 0.82, 1.05, 1.05, 0.74],
        "font_size": 7.6, "pad_pt": 1.4,
    },
}

_NUM_CELL_RE = re.compile(
    r"^(?:—|Reference|[+\-\u2212<>≤≥≈]?\s*[\d,.]+(?:\s*(?:%|±|–|-|/|×|\(|\[)[\d\s,+\-\u2212.%^×{}\[\]\(\)a-zA-Z]*)?)$"
)


def _detect_col_alignment(header: str, data_vals: list[str], c_idx: int) -> WD_ALIGN_PARAGRAPH:
    h = header.strip()
    if h in CENTER_HEADERS:
        return WD_ALIGN_PARAGRAPH.CENTER
    if c_idx == 0:
        return WD_ALIGN_PARAGRAPH.LEFT
    non_empty = [v.strip() for v in data_vals if v.strip() and v.strip() not in ("—", "Reference")]
    if not non_empty:
        return WD_ALIGN_PARAGRAPH.LEFT
    # Any cell containing multi-word prose / alphabetic sentences -> LEFT aligned
    alpha_word_cells = sum(1 for v in non_empty if re.search(r"[A-Za-z]{2,}", v) and not re.search(r"^[\d,.+\-\u2212\s<>≤≥]+$", v) and not re.match(r"^\d[\d,]*\s*\(\d[\d,]*\)$", v))
    # Exceptions: KS p scientific notation (10^{−32}), Median max VIF ("∞ (BIO7 = BIO5 − BIO6)")
    if h == "KS p":
        return WD_ALIGN_PARAGRAPH.RIGHT
    if h == "Median max VIF":
        return WD_ALIGN_PARAGRAPH.RIGHT
    if alpha_word_cells > 0:
        return WD_ALIGN_PARAGRAPH.LEFT
    num_hits = sum(1 for v in non_empty if _NUM_CELL_RE.match(v))
    if num_hits / len(non_empty) >= 0.80:
        return WD_ALIGN_PARAGRAPH.RIGHT
    return WD_ALIGN_PARAGRAPH.LEFT


def _set_cell_width(cell, width_in: float):
    tcPr = cell._tc.get_or_add_tcPr()
    tcW = tcPr.find(qn("w:tcW"))
    if tcW is None:
        tcW = OxmlElement("w:tcW")
        tcPr.append(tcW)
    tcW.set(qn("w:w"), str(int(round(width_in * 1440))))
    tcW.set(qn("w:type"), "dxa")


def add_three_line_csv_table(doc: Document, csv_path: Path, caption: str, note: str = "",
                             font_size: float = 8.5, font_name: str = "Times New Roman",
                             page_break_before: bool = False):
    p_cap = doc.add_paragraph()
    if page_break_before:
        p_cap.paragraph_format.page_break_before = True
    p_cap.paragraph_format.space_before = Pt(2); p_cap.paragraph_format.space_after = Pt(4)
    p_cap.paragraph_format.line_spacing = 1.12; p_cap.paragraph_format.keep_with_next = True
    add_formatted_runs(p_cap, caption, base_font=font_name, base_size=10.2)

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return
    n_cols = len(rows[0])
    cfg = TABLE_STYLE_CFG.get(csv_path.name, {})
    if "font_size" in cfg:
        font_size = cfg["font_size"]
    else:
        if n_cols >= 16: font_size = min(font_size, 6.8)
        elif n_cols >= 12: font_size = min(font_size, 7.6)
        elif n_cols >= 9: font_size = min(font_size, 8.2)
    pad_pt = cfg.get("pad_pt", 1.7)
    cell_ls = cfg.get("line_spacing", 1.05)
    group_cols = tuple(cfg.get("group_cols", ()))
    col_widths = cfg.get("col_widths")

    # Determine semantic alignment per column (fixes right-aligned prose text!)
    col_aligns = [
        _detect_col_alignment(rows[0][ci], [r[ci] for r in rows[1:]], ci)
        for ci in range(n_cols)
    ]

    tbl = doc.add_table(rows=len(rows), cols=n_cols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    if col_widths and len(col_widths) == n_cols:
        tbl.autofit = False
        tblPr = tbl._tbl.tblPr
        tblLayout = OxmlElement("w:tblLayout")
        tblLayout.set(qn("w:type"), "fixed")
        tblPr.append(tblLayout)
        tblW = tblPr.find(qn("w:tblW"))
        if tblW is None:
            tblW = OxmlElement("w:tblW")
            tblPr.append(tblW)
        tblW.set(qn("w:w"), str(int(round(sum(col_widths) * 1440))))
        tblW.set(qn("w:type"), "dxa")
        # Explicitly update <w:tblGrid><w:gridCol> so Word AND WPS honor exact fixed column widths!
        tblGrid = tbl._tbl.tblGrid
        if tblGrid is not None:
            for gcol, w_in in zip(tblGrid.findall(qn("w:gridCol")), col_widths):
                gcol.set(qn("w:w"), str(int(round(w_in * 1440))))
    else:
        tbl.autofit = True

    none_b = {"val": "none", "sz": "0", "color": "auto"}
    top_thick = {"val": "single", "sz": "12", "color": "1E293B"}
    mid_thin = {"val": "single", "sz": "6", "color": "475569"}
    grp_sep = {"val": "single", "sz": "4", "color": "CBD5E1"}
    bot_thick = {"val": "single", "sz": "12", "color": "1E293B"}

    HI_EXACT = {"Full stack", "QABC+Q", "QABC+Q (10 m)", "QABC+Q (pre-samp.)", "Enriched stack (p = 843)"}

    for r_idx, row_vals in enumerate(rows):
        row = tbl.rows[r_idx]
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if r_idx == 0:
            trPr.append(OxmlElement("w:tblHeader"))

        is_new_primary_group = (
            r_idx > 1 and len(group_cols) > 0 and row_vals[group_cols[0]] != rows[r_idx - 1][group_cols[0]]
        )
        is_new_sub_group = (
            r_idx > 1 and len(group_cols) > 1 and not is_new_primary_group
            and row_vals[group_cols[1]] != rows[r_idx - 1][group_cols[1]]
        )
        is_hi = (r_idx > 0 and any(
            (row_vals[ci].strip() in HI_EXACT
             or row_vals[ci].strip().startswith("This study (Full stack")
             or row_vals[ci].strip().startswith("QABC + 6 seasonal windows + OGC"))
            for ci in range(min(4, len(row_vals)))
        ))

        for c_idx, raw_val in enumerate(row_vals):
            # Suppress redundant repeated labels in grouped leading columns while keeping CSVs 100% tidy
            val = raw_val
            if r_idx > 1 and c_idx in group_cols:
                g_pos = group_cols.index(c_idx)
                same_prefix = all(row_vals[group_cols[k]] == rows[r_idx - 1][group_cols[k]] for k in range(g_pos + 1))
                if same_prefix:
                    val = ""

            cell = row.cells[c_idx]; cell.text = ""
            if col_widths and len(col_widths) == n_cols:
                _set_cell_width(cell, col_widths[c_idx])
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(pad_pt); p.paragraph_format.space_after = Pt(pad_pt)
            p.paragraph_format.line_spacing = cell_ls
            p.alignment = col_aligns[c_idx]
            if r_idx == 0:
                set_cell_shading(cell, "F1F5F9")
                set_cell_border(cell, top=top_thick, bottom=mid_thin, left=none_b, right=none_b)
            elif r_idx == len(rows) - 1:
                top_b = grp_sep if (is_new_primary_group or (is_new_sub_group and c_idx >= 1)) else none_b
                set_cell_border(cell, top=top_b, bottom=bot_thick, left=none_b, right=none_b)
            else:
                top_b = grp_sep if (is_new_primary_group or (is_new_sub_group and c_idx >= 1)) else none_b
                set_cell_border(cell, top=top_b, bottom=none_b, left=none_b, right=none_b)
            add_formatted_runs(p, val, base_font=font_name, base_size=font_size, base_bold=(r_idx == 0 or is_hi))

    if note:
        p_n = doc.add_paragraph()
        p_n.paragraph_format.space_before = Pt(3.5); p_n.paragraph_format.space_after = Pt(2); p_n.paragraph_format.line_spacing = 1.10
        p_n.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        add_formatted_runs(p_n, note, base_font=font_name, base_size=8.6)


def fit_figure_width(img_path: Path, max_w: float = 6.25, max_h: float = 7.35) -> float:
    """Compute exact width so image + caption ALWAYS fit on one A4 Portrait page with zero orphan captions."""
    with Image.open(img_path) as im:
        w, h = im.size
    return min(max_w, max_h * (w / max(h, 1)))


def add_figure_page(doc: Document, img_path: Path, caption: str, own_page: bool = True,
                    max_w: float = 6.25, max_h: float = 7.35, font_name: str = "Times New Roman",
                    cap_size: float = 10.5, cap_spacing: float = 1.45):
    if own_page:
        doc.add_page_break()
    w_in = fit_figure_width(img_path, max_w=max_w, max_h=max_h)
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4); p_img.paragraph_format.space_after = Pt(8); p_img.paragraph_format.line_spacing = 1.0
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(w_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_cap.paragraph_format.space_before = Pt(2); p_cap.paragraph_format.space_after = Pt(4); p_cap.paragraph_format.line_spacing = cap_spacing
    add_formatted_runs(p_cap, caption, base_font=font_name, base_size=cap_size)


def render_md_paragraphs(doc: Document, md_text: str, font_name: str = "Times New Roman",
                         base_size: float = 12.0, body_spacing: float = 2.0, is_cn: bool = False,
                         cea_manuscript_mode: bool = False):
    """Render Markdown paragraphs into Word.
    When cea_manuscript_mode=True, strictly matches the user's CEA_英文投稿完整终稿 Manuscript template:
      - Page 1: Dedicated Title Page (Title, Authors, Affiliations, Correspondence) filling Page 1 cleanly
      - Page 2: Dedicated Abstract + Keywords (Abstract starts on new page with page_break_before=True)
      - Page 3+: Main text starting with '1. Introduction' on a new page
      - Uniform EXACT 24 pt line spacing (WD_LINE_SPACING.EXACTLY) with 0 pt before/after across ALL body lines
        and headings so superscripts (g kg^-1, km^2, R^2) NEVER stretch line height unevenly
      - Standard 0.333 in first-line indentation on EVERY prose paragraph (Abstract through Data availability).
    """
    lines = md_text.splitlines()
    last_affil_idx = -1
    if cea_manuscript_mode:
        for i_ln, raw_l in enumerate(lines):
            if raw_l.strip().startswith("^{"):
                last_affil_idx = i_ln

    def _set_exact_24(pf):
        pf.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        pf.line_spacing = Pt(24)
        pf.space_before = Pt(0)
        pf.space_after = Pt(0)

    for idx_ln, ln_raw in enumerate(lines):
        ln = ln_raw.rstrip()
        if not ln.strip() or ln.strip() == "---":
            continue
        if ln.strip() == "[[EQ1_NORM]]":
            add_omml_equation(doc, "EQ1_NORM", "1")
            continue
        if ln.strip() == "[[EQ2_QABC]]":
            add_omml_equation(doc, "EQ2_QABC", "2")
            continue
        if ln.startswith("# "):
            p = doc.add_paragraph()
            if cea_manuscript_mode:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
                p.paragraph_format.line_spacing = Pt(24)
                p.paragraph_format.space_before = Pt(18)
                p.paragraph_format.space_after = Pt(24)
                add_formatted_runs(p, ln[2:].strip(), base_font=font_name, base_size=14.0,
                                   base_bold=True, color=RGBColor(0x00, 0x00, 0x00))
            else:
                p.paragraph_format.space_before = Pt(2); p.paragraph_format.space_after = Pt(10); p.paragraph_format.line_spacing = 1.25
                add_formatted_runs(p, ln[2:].strip(), base_font=font_name, base_size=14.0 if not is_cn else 14.5,
                                   base_bold=True, color=RGBColor(0x0F, 0x17, 0x2A))
            continue
        if ln.startswith("## "):
            htxt = ln[3:].strip()
            p = doc.add_paragraph()
            p.paragraph_format.keep_with_next = True
            if cea_manuscript_mode:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                _set_exact_24(p.paragraph_format)
                if htxt == "Abstract" or htxt.startswith("1. Introduction"):
                    p.paragraph_format.page_break_before = True
                add_formatted_runs(p, htxt, base_font=font_name, base_size=14.0,
                                   base_bold=True, color=RGBColor(0x00, 0x00, 0x00))
            else:
                p.paragraph_format.space_before = Pt(12); p.paragraph_format.space_after = Pt(6); p.paragraph_format.line_spacing = 1.25
                add_formatted_runs(p, htxt, base_font=font_name, base_size=12.5,
                                   base_bold=True, color=RGBColor(0x1E, 0x29, 0x3B))
            continue
        if ln.startswith("### "):
            htxt = ln[4:].strip()
            p = doc.add_paragraph()
            p.paragraph_format.keep_with_next = True
            if cea_manuscript_mode:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                _set_exact_24(p.paragraph_format)
                add_formatted_runs(p, htxt, base_font=font_name, base_size=13.0,
                                   base_bold=True, color=RGBColor(0x00, 0x00, 0x00))
            else:
                p.paragraph_format.space_before = Pt(10); p.paragraph_format.space_after = Pt(4); p.paragraph_format.line_spacing = 1.25
                add_formatted_runs(p, htxt, base_font=font_name, base_size=11.5,
                                   base_bold=True, base_italic=(not is_cn), color=RGBColor(0x1E, 0x29, 0x3B))
            continue
        if re.match(r"^(\d+\.\s+|-\s+)", ln.strip()):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.28); p.paragraph_format.first_line_indent = Inches(-0.18)
            if cea_manuscript_mode:
                _set_exact_24(p.paragraph_format)
                add_formatted_runs(p, ln.strip(), base_font=font_name, base_size=base_size, color=RGBColor(0x00, 0x00, 0x00))
            else:
                p.paragraph_format.line_spacing = body_spacing; p.paragraph_format.space_after = Pt(4)
                add_formatted_runs(p, ln.strip(), base_font=font_name, base_size=base_size)
            continue

        p = doc.add_paragraph()
        is_author = ln.startswith(("Xionghai", "陈雄海"))
        is_affil = ln.startswith("^{")
        is_corr = ln.startswith(("* Corresponding", "* 通讯作者"))
        is_kw = ln.startswith(("**Keywords:**", "Keywords:"))

        if cea_manuscript_mode:
            if is_author:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
                p.paragraph_format.line_spacing = Pt(24)
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(24)
                add_formatted_runs(p, ln, base_font=font_name, base_size=12.0, base_bold=True, color=RGBColor(0x00, 0x00, 0x00))
            elif is_affil:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
                p.paragraph_format.line_spacing = Pt(22)
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(24 if idx_ln == last_affil_idx else 6)
                add_formatted_runs(p, ln, base_font=font_name, base_size=11.0, color=RGBColor(0x00, 0x00, 0x00))
            elif is_corr:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                _set_exact_24(p.paragraph_format)
                add_formatted_runs(p, ln, base_font=font_name, base_size=11.0, color=RGBColor(0x00, 0x00, 0x00))
            elif is_kw:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                _set_exact_24(p.paragraph_format)
                p.paragraph_format.space_before = Pt(12)
                add_formatted_runs(p, ln, base_font=font_name, base_size=12.0, color=RGBColor(0x00, 0x00, 0x00))
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                _set_exact_24(p.paragraph_format)
                p.paragraph_format.first_line_indent = Inches(0.333)
                add_formatted_runs(p, ln, base_font=font_name, base_size=12.0, color=RGBColor(0x00, 0x00, 0x00))
        else:
            is_front = is_author or is_affil or is_corr
            p.paragraph_format.line_spacing = 1.18 if is_front else body_spacing
            if not is_cn and not is_front:
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            sz = 10.0 if (is_affil or is_corr) else base_size
            add_formatted_runs(p, ln, base_font=font_name, base_size=sz)


def backup_if_has_comments(target_path: Path) -> None:
    """Safety guard: if target_path contains Word comments, archive a timestamped backup before overwriting."""
    if not target_path.exists():
        return
    import zipfile, datetime
    try:
        with zipfile.ZipFile(target_path) as z:
            if "word/comments.xml" in z.namelist():
                bdir = Path(os.environ.get("QABC_CACHE_DIR", "./cache")) / "backups"
                bdir.mkdir(parents=True, exist_ok=True)
                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                shutil.copy2(target_path, bdir / f"{target_path.stem}_comments_{ts}.docx")
    except Exception:
        pass


# ==============================================================================
# 3. Main Submission & Reproducibility Builder
# ==============================================================================
def main():
    PKG_DIR.mkdir(parents=True, exist_ok=True)
    bib = parse_bib(MS_DIR / "verified_references.bib")
    print(f"Loaded {len(bib)} verified BibTeX entries.")

    ms_raw = (MS_DIR / "Manuscript_Master.md").read_text(encoding="utf-8")
    parts = ms_raw.split("## Figure Captions")
    ms_body_raw = parts[0].strip()
    fig_caps_raw = parts[1].strip() if len(parts) > 1 else ""
    ms_title = ms_body_raw.splitlines()[0].lstrip("# ").strip()

    ms_body_res, cited_keys = resolve_citations(ms_body_raw, bib)

    def ref_sort_key(k: str) -> tuple[str, str, str]:
        e = bib[k]
        auths = split_authors(e.get("author", ""))
        return (auths[0][0].lower() if auths else k.lower(), e.get("year", ""), k.lower())

    sorted_keys = sorted(cited_keys, key=ref_sort_key)
    refs_md = "\n\n".join(format_ref_harvard(bib[k]) for k in sorted_keys)
    (MS_DIR / "Manuscript_Resolved.md").write_text(
        ms_body_res + "\n\n## References\n\n" + refs_md + "\n\n## Figure Captions\n\n" + fig_caps_raw,
        encoding="utf-8",
    )

    ab_sec = [s for s in ms_body_res.split("\n## ") if s.startswith("Abstract")][0]
    ab_words = len(ab_sec.split("**Keywords:**")[0].replace("Abstract", "").strip().split())
    body_only = ms_body_res.split("\n## Abstract")[1].split("\n## CRediT")[0]
    body_words = len(re.sub(r"\[\[EQ[^\]]+\]\]|\^\{[^}]+\}|_\{[^}]+\}", "", body_only).split())
    print(f"Manuscript resolved: Abstract = {ab_words} words | Body = {body_words} words | Citations = {len(cited_keys)} unique")

    # --------------------------------------------------------------------------
    # 1. Manuscript.docx — CLEAN TEXT ONLY strictly matching CEA_英文投稿完整终稿 template!
    # --------------------------------------------------------------------------
    doc_ms = setup_doc_base("Times New Roman", 12.0, margin_in=1.0, line_spacing=2.0, landscape=False, line_numbers=True)
    doc_ms.styles["Normal"].paragraph_format.space_after = Pt(0)
    doc_ms.styles["Normal"].paragraph_format.space_before = Pt(0)
    doc_ms.styles["Normal"].paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    doc_ms.styles["Normal"].paragraph_format.line_spacing = Pt(24)
    render_md_paragraphs(doc_ms, ms_body_res, "Times New Roman", 12.0, body_spacing=2.0, is_cn=False, cea_manuscript_mode=True)
    p_rh = doc_ms.add_paragraph()
    p_rh.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_rh.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    p_rh.paragraph_format.line_spacing = Pt(24)
    p_rh.paragraph_format.space_before = Pt(0); p_rh.paragraph_format.space_after = Pt(0)
    p_rh.paragraph_format.keep_with_next = True
    add_formatted_runs(p_rh, "References", base_size=14.0, base_bold=True, color=RGBColor(0x00, 0x00, 0x00))
    for k in sorted_keys:
        p = doc_ms.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Inches(0.333); p.paragraph_format.first_line_indent = Inches(-0.333)
        p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        p.paragraph_format.line_spacing = Pt(24)
        p.paragraph_format.space_before = Pt(0); p.paragraph_format.space_after = Pt(0)
        add_formatted_runs(p, format_ref_harvard(bib[k]), base_size=12.0, color=RGBColor(0x00, 0x00, 0x00))
    doc_ms.save(MS_DIR / "Manuscript.docx")
    backup_if_has_comments(PKG_DIR / "Manuscript.docx")
    try:
        shutil.copy2(MS_DIR / "Manuscript.docx", PKG_DIR / "Manuscript.docx")
        # Clean stale Manuscript_更新版.docx if overwrite succeeded!
        old_alt = PKG_DIR / "Manuscript_更新版.docx"
        if old_alt.exists():
            old_alt.unlink()
        print(f"Saved clean text-only: {PKG_DIR / 'Manuscript.docx'}")
    except PermissionError:
        alt_ms = PKG_DIR / "Manuscript_更新版.docx"
        shutil.copy2(MS_DIR / "Manuscript.docx", alt_ms)
        print(f"WARNING: Manuscript.docx is currently open in WPS/Word; saved updated copy to {alt_ms}")

    # --------------------------------------------------------------------------
    # 2. Tables.docx — DEDICATED MAIN TABLES 1–5 (A4 Landscape, 1 table per page!)
    # --------------------------------------------------------------------------
    main_tables = [
        ("Table1_datasets_cohorts.csv",
         "**Table 1.** Summary of multi-scale cropland topsoil datasets, depth intervals, bulk-density partitioning, and carbon distributions.",
         "**Notes.** European LUCAS 2018 primary mineral modeling uses SOC ≤ 50 g kg^{-1} (*n* = 7,158); all 7,335 sites (including 177 organic/peaty soils) are examined in Table S13. Measured-BD and Local-RFFRFS PTF-BD subsets are matched from Chen et al. (2024). Suining and Baima (both 0–30 cm) convert SOM to SOC equivalents via SOM × 0.58; using 0.50 linearly scales values by 0.8621 without affecting *R*^{2}, CCC, or rankings."),
        ("Table2_compositing_methods.csv",
         "**Table 2.** Standardized symbol definitions for the 16 bare-soil compositing strategies benchmarked across European and Chinese croplands.",
         "**Notes.** Hard-threshold rules (H4–H1, N-rel, N-mod, N-strict, SCMaP) discard sites failing spectral criteria, yielding incomplete European coverage (9.7–87.6%). Discrete fallback strategies (HF, HF-N, HF-mod, HF+Q), barest-pixel selection (BP), unscreened clear-sky medians (C0), and continuous *QABC* / *QABC*+*Q* preserve 100% spatial coverage."),
        ("Table3_main_results_cohortB.csv",
         "**Table 3.** Matched full-population (Cohort B) 5-fold × 5-repeat 100-km spatial-block CV performance on the baseline Spec+Env (*p* = 31–38) and spectral-only (*p* = 18–25) suites.",
         "**Notes.** Rep MAE reports the mean ± SD across five fixed 100-km spatial-block repeats; OOF metrics evaluate ensemble-mean out-of-fold predictions across repeats. Brackets show 2,000-resample spatial-block BCa 95% confidence intervals for paired *Δ*MAE relative to primary hierarchical fallback (HF); negative values indicate lower error than HF."),
        ("Table4_model_benchmark.csv",
         "**Table 4.** Representative 11-model continental benchmark on the SoilGrids-free 843-feature *QABC*+*Q* stack under 100-km spatial-block, 5-fold, and 10-fold CV, including Gaussian training AIC/BIC for Ridge and PLSR.",
         "**Notes.** Complete 23-variant benchmark (including ExtraTrees, LightGBM log1p/Huber, PLR-MLP MSE, GW35-GP, MKGP 3-group, Tree stack, and +RK variants) is reported in Table S11. FLAML AutoML was evaluated under nested 100-km spatial-block CV; PTF-free measured-BD stocks (*n* = 2,189) were evaluated under 100-km spatial-block and 5-fold CV."),
        ("Table5_literature_comparison.csv",
         "**Table 5.** Contextual comparison with published European and regional satellite bare-soil SOC concentration and stock studies, noting protocol, covariate, and validation differences.",
         "**Notes.** Direct numeric comparisons require accounting for spatial extent, temporal compositing span, predictor provenance (SoilGrids-free here), and validation isolation (100-km spatial blocking versus random k-fold CV)."),
    ]
    doc_tbl = setup_doc_base("Times New Roman", 10.5, margin_in=0.90, line_spacing=1.15, landscape=True, line_numbers=True)
    for idx_t, (fn, cap, note) in enumerate(main_tables):
        add_three_line_csv_table(doc_tbl, TAB_DIR / fn, cap, note=note, font_size=8.4, page_break_before=(idx_t > 0))
    doc_tbl.save(PKG_DIR / "Tables.docx")
    shutil.copy2(PKG_DIR / "Tables.docx", MS_DIR / "Tables.docx")
    print(f"Saved dedicated landscape Main Tables: {PKG_DIR / 'Tables.docx'}")

    # --------------------------------------------------------------------------
    # 3. Figures.docx — DEDICATED MAIN FIGURES 1–8 (A4 Portrait, 1 figure per page!)
    # --------------------------------------------------------------------------
    cap_lines = [l.strip() for l in fig_caps_raw.splitlines() if l.strip().startswith("**Fig.")]
    main_figs = [
        "Fig01_study_workflow.png",
        "Fig02_europe_retention_maps.png",
        "Fig03_selection_distributions.png",
        "Fig04_cohort_delta_mae_forest.png",
        "Fig05_scatter_1to1_matrix.png",
        "Fig06_sobol_pawn_sensitivity.png",
        "Fig07_shap_beeswarm.png",
        "Fig08_suining_10m_maps.png",
    ]
    assert len(cap_lines) == len(main_figs), f"Fig caption mismatch: {len(cap_lines)} vs {len(main_figs)}"
    doc_fig = setup_doc_base("Times New Roman", 10.5, margin_in=0.95, line_spacing=1.35, landscape=False, line_numbers=True)
    for idx_f, (fn, cap) in enumerate(zip(main_figs, cap_lines)):
        add_figure_page(doc_fig, FIG_DIR / fn, cap, own_page=(idx_f > 0), max_w=6.25, max_h=7.30, cap_size=10.5, cap_spacing=1.40)
    doc_fig.save(PKG_DIR / "Figures.docx")
    shutil.copy2(PKG_DIR / "Figures.docx", MS_DIR / "Figures.docx")
    print(f"Saved dedicated Main Figures (8 pages, 1/page): {PKG_DIR / 'Figures.docx'}")

    # --------------------------------------------------------------------------
    # 4. Graphical_Abstract.docx + standalone Graphical_Abstract.png
    # --------------------------------------------------------------------------
    doc_ga = setup_doc_base("Times New Roman", 11.0, margin_in=0.75, line_spacing=1.15, landscape=True, line_numbers=False)
    p_gat = doc_ga.add_paragraph()
    p_gat.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_gat.paragraph_format.space_after = Pt(8)
    add_formatted_runs(p_gat, "**Graphical Abstract**", base_size=13.0)
    p_gai = doc_ga.add_paragraph()
    p_gai.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_gai.add_run().add_picture(str(FIG_DIR / "Graphical_Abstract.png"), width=Inches(9.8))
    doc_ga.save(PKG_DIR / "Graphical_Abstract.docx")
    shutil.copy2(FIG_DIR / "Graphical_Abstract.png", PKG_DIR / "Graphical_Abstract.png")
    print(f"Saved Graphical Abstract: {PKG_DIR / 'Graphical_Abstract.docx'} + Graphical_Abstract.png")

    # --------------------------------------------------------------------------
    # 5. Highlights.docx (<= 85 chars incl. spaces!)
    # --------------------------------------------------------------------------
    highlights = [
        "Hard rules omit 12–90% of EU croplands; 92% of N-strict MAE drop is bias.",
        "Continuous QABC+Q keeps 100% coverage and beats discrete fallback (p = 38).",
        "Zero-SoilGrids stacking reaches SOC R² = 0.458 (100-km) and 0.502 (10-fold).",
        "SOC stock R² reaches 0.492 (100-km), 0.533 (10-fold), and 0.525 (measured BD).",
        "Suining 10 m QABC+Q prevents 24–72% pixel loss (R² = 0.469; 90.6% PI90).",
    ]
    print("Highlights character check (Elsevier limit <= 85 chars incl. spaces):")
    for idx, h in enumerate(highlights, 1):
        print(f"  H{idx} ({len(h)} chars): {h}")
        assert len(h) <= 85, f"Highlight {idx} exceeds 85 chars ({len(h)}): {h}"
    doc_h = setup_doc_base("Times New Roman", 11.5, margin_in=0.90, line_spacing=1.35, landscape=False, line_numbers=False)
    p = doc_h.add_paragraph()
    add_formatted_runs(p, "Highlights", base_size=14.0, base_bold=True, color=RGBColor(0x0F, 0x17, 0x2A))
    for h in highlights:
        p = doc_h.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(6)
        add_formatted_runs(p, h, base_size=11.5)
    doc_h.save(PKG_DIR / "Highlights.docx")
    shutil.copy2(PKG_DIR / "Highlights.docx", MS_DIR / "Highlights.docx")
    print(f"Saved: {PKG_DIR / 'Highlights.docx'}")

    # --------------------------------------------------------------------------
    # 6. Cover_letter.docx
    # --------------------------------------------------------------------------
    cl_raw = (MS_DIR / "Cover_Letter_Master.md").read_text(encoding="utf-8")
    doc_cl = setup_doc_base("Times New Roman", 11.0, margin_in=0.98, line_spacing=1.18, landscape=False, line_numbers=False)
    render_md_paragraphs(doc_cl, cl_raw, "Times New Roman", 11.0, body_spacing=1.18, is_cn=False)
    doc_cl.save(PKG_DIR / "Cover_letter.docx")
    shutil.copy2(PKG_DIR / "Cover_letter.docx", MS_DIR / "Cover_Letter.docx")
    print(f"Saved: {PKG_DIR / 'Cover_letter.docx'}")

    # --------------------------------------------------------------------------
    # 7. Declaration_of_competing_interest.docx (Elsevier standard short doc!)
    # --------------------------------------------------------------------------
    doc_dec = setup_doc_base("Times New Roman", 11.5, margin_in=1.0, line_spacing=1.35, landscape=False, line_numbers=False)
    p0 = doc_dec.add_paragraph()
    add_formatted_runs(p0, "Declaration of competing interest", base_size=14.0, base_bold=True, color=RGBColor(0x0F, 0x17, 0x2A))
    p1 = doc_dec.add_paragraph()
    p1.paragraph_format.space_before = Pt(8); p1.paragraph_format.space_after = Pt(10)
    add_formatted_runs(p1, f"**Manuscript title:** {ms_title}", base_size=11.5)
    p2 = doc_dec.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p2.paragraph_format.space_after = Pt(10)
    add_formatted_runs(
        p2,
        "The authors declare that they have no known competing financial interests or personal relationships "
        "that could have appeared to influence the work reported in this paper.",
        base_size=11.5,
    )
    p3 = doc_dec.add_paragraph()
    p3.paragraph_format.space_after = Pt(8)
    add_formatted_runs(
        p3,
        "**Authors:** Xionghai Chen, Fei Yuan, Yuri Konstantinovich Shashko, Igor Stepanovich Kruk, Yan Gao, "
        "Wei Li, Yue Li, Xiaojun Liu, Yongchao Tian, Yan Zhu, Weixing Cao, and Qiang Cao*",
        base_size=11.0,
    )
    p4 = doc_dec.add_paragraph()
    add_formatted_runs(
        p4,
        "* Corresponding author: Qiang Cao (qiangcao@njau.edu.cn), National Engineering and Technology Center "
        "for Information Agriculture, Nanjing Agricultural University, Nanjing 211800, China.",
        base_size=10.5,
    )
    doc_dec.save(PKG_DIR / "Declaration_of_competing_interest.docx")
    print(f"Saved: {PKG_DIR / 'Declaration_of_competing_interest.docx'}")

    # --------------------------------------------------------------------------
    # 8, 9, 10. Supplementary_Figures.docx, Supplementary_Tables.docx, AND combined Supplementary_Material.docx
    # --------------------------------------------------------------------------
    supp_raw = (MS_DIR / "Supplementary_Master.md").read_text(encoding="utf-8")
    s_methods_md = supp_raw.split("## Section S3. Supplementary Figure Captions")[0].strip()
    s_caps = [l.strip() for l in supp_raw.splitlines() if l.strip().startswith("**Fig. S")]
    supp_figs = [
        "FigS1_pearson_corr_38x38.png",
        "FigS2_ablation_and_models.png",
        "FigS3_lro_aoa.png",
        "FigS4_baima_stress_test.png",
        "FigS5_decile_bias_attenuation.png",
    ]
    assert len(s_caps) == len(supp_figs)
    s_tab_caps = [l.strip()[2:].strip() for l in supp_raw.splitlines() if l.strip().startswith("- **Table S")]
    supp_table_files = sorted(p.name for p in TAB_DIR.glob("TableS*.csv"))
    assert len(s_tab_caps) == len(supp_table_files)

    # 8a. Split Supplementary_Figures.docx (A4 Portrait, 1 figure/page, 5 pages!)
    doc_sf = setup_doc_base("Times New Roman", 10.5, margin_in=0.95, line_spacing=1.35, landscape=False, line_numbers=True)
    for idx_sf, (fn, cap) in enumerate(zip(supp_figs, s_caps)):
        add_figure_page(doc_sf, FIG_DIR / fn, cap, own_page=(idx_sf > 0), max_w=6.25, max_h=7.30, cap_size=10.5, cap_spacing=1.38)
    doc_sf.save(PKG_DIR / "Supplementary_Figures.docx")
    print(f"Saved split Supplementary Figures (5 pages): {PKG_DIR / 'Supplementary_Figures.docx'}")

    # 8b. Split Supplementary_Tables.docx (Methods Portrait + Tables S1–S19 Landscape!)
    doc_st = setup_doc_base("Times New Roman", 10.5, margin_in=0.95, line_spacing=1.25, landscape=False, line_numbers=True)
    render_md_paragraphs(doc_st, s_methods_md, "Times New Roman", 10.5, body_spacing=1.25, is_cn=False)
    sec_land = doc_st.add_section(WD_SECTION.NEW_PAGE)
    configure_section(sec_land, landscape=True, margin_in=0.80, line_numbers=True)
    p_sth = doc_st.add_paragraph()
    add_formatted_runs(p_sth, "Supplementary Tables (Tables S1–S19)", base_size=12.5, base_bold=True, color=RGBColor(0x1E, 0x29, 0x3B))
    for idx_st, (fn, cap) in enumerate(zip(supp_table_files, s_tab_caps)):
        add_three_line_csv_table(doc_st, TAB_DIR / fn, cap, font_size=7.8, page_break_before=(idx_st > 0))
    doc_st.save(PKG_DIR / "Supplementary_Tables.docx")
    print(f"Saved split Supplementary Methods & Landscape Tables: {PKG_DIR / 'Supplementary_Tables.docx'}")

    # 8c. Combined Supplementary_Material.docx (Portrait Methods + Portrait Figs S1–S5 + Landscape Tables S1–S19!)
    doc_sm = setup_doc_base("Times New Roman", 10.5, margin_in=0.95, line_spacing=1.25, landscape=False, line_numbers=True)
    render_md_paragraphs(doc_sm, s_methods_md, "Times New Roman", 10.5, body_spacing=1.25, is_cn=False)
    p_sfh = doc_sm.add_paragraph()
    p_sfh.paragraph_format.page_break_before = True
    p_sfh.paragraph_format.space_after = Pt(4); p_sfh.paragraph_format.keep_with_next = True
    add_formatted_runs(p_sfh, "Section S3. Supplementary Figures (Figs. S1–S5)", base_size=12.5, base_bold=True, color=RGBColor(0x1E, 0x29, 0x3B))
    for idx_sf, (fn, cap) in enumerate(zip(supp_figs, s_caps)):
        add_figure_page(doc_sm, FIG_DIR / fn, cap, own_page=(idx_sf > 0), max_w=6.25, max_h=7.00 if idx_sf == 0 else 7.30, cap_size=10.2, cap_spacing=1.35)
    sec_sm_land = doc_sm.add_section(WD_SECTION.NEW_PAGE)
    configure_section(sec_sm_land, landscape=True, margin_in=0.80, line_numbers=True)
    p_sth2 = doc_sm.add_paragraph()
    add_formatted_runs(p_sth2, "Section S4. Supplementary Tables (Tables S1–S19)", base_size=12.5, base_bold=True, color=RGBColor(0x1E, 0x29, 0x3B))
    for idx_st, (fn, cap) in enumerate(zip(supp_table_files, s_tab_caps)):
        add_three_line_csv_table(doc_sm, TAB_DIR / fn, cap, font_size=7.8, page_break_before=(idx_st > 0))
    doc_sm.save(PKG_DIR / "Supplementary_Material.docx")
    shutil.copy2(PKG_DIR / "Supplementary_Material.docx", MS_DIR / "Supplementary_Material.docx")
    print(f"Saved combined Supplementary Material: {PKG_DIR / 'Supplementary_Material.docx'}")

    # --------------------------------------------------------------------------
    # 11. 投稿前作者核对单.docx (matching user's exact reference!)
    # --------------------------------------------------------------------------
    doc_chk = setup_doc_base("SimSun", 10.5, margin_in=0.90, line_spacing=1.28, landscape=False, line_numbers=False)
    p = doc_chk.add_paragraph()
    add_formatted_runs(p, "**投稿前作者核对单（英文期刊投稿通用版）**", base_font="SimSun", base_size=14.0, base_bold=True, color=RGBColor(0x0F, 0x17, 0x2A))
    for item in [
        f"**论文题目：** {ms_title}",
        "**投稿前待作者最终确认 4 项：** （1）确定最终目标期刊后，替换 `Cover_letter.docx` 中的 `[Target Journal, e.g., Geoderma / Remote Sensing of Environment]` 占位符，并按目标期刊系统要求选择合并版（`Supplementary_Material.docx`）或拆分版（`Supplementary_Figures.docx` + `Supplementary_Tables.docx`）补充材料上传；（2）请通讯作者召集 12 位共同作者逐一确认下表英文署名、单位、CRediT 分工与投稿授权；（3）核验 GitHub 公开仓库（https://github.com/javelchen/qabc-bare-soil-soc）可公开访问，录用后同步归档 Zenodo 永久 DOI；（4）请袁飞老师（Minnesota State）通读定稿引言与讨论的母语表达，并在后续另投 *CATENA* 睢宁 0–30 cm 稿件时保持边界与互引清晰。",
        "**GitHub 公开仓库地址：** https://github.com/javelchen/qabc-bare-soil-soc（录用后补充 Zenodo DOI）",
    ]:
        p = doc_chk.add_paragraph()
        p.paragraph_format.space_after = Pt(5)
        add_formatted_runs(p, item, base_font="SimSun", base_size=10.5)

    authors_rows = [
        ["序", "作者姓名", "单位标识", "CRediT 分工核对", "本人确认签字 / 日期"],
        ["1", "Xionghai Chen（陈雄海）", "a", "Conceptualization, Methodology, Software, Formal analysis, Visualization, Writing", ""],
        ["2", "Fei Yuan（袁飞）", "b", "Methodology, Writing – review & editing", ""],
        ["3", "Yuri Konstantinovich Shashko", "c", "Investigation, Validation, Writing – review & editing", ""],
        ["4", "Igor Stepanovich Kruk", "d", "Investigation, Validation, Writing – review & editing", ""],
        ["5", "Yan Gao（高燕）", "e", "Resources, Data curation, Writing – review & editing", ""],
        ["6", "Wei Li（李伟）", "f", "Software, Data curation", ""],
        ["7", "Yue Li（李月）", "a", "Data curation, Validation", ""],
        ["8", "Xiaojun Liu（刘小军）", "a", "Supervision, Writing – review & editing", ""],
        ["9", "Yongchao Tian（田永超）", "a", "Supervision, Writing – review & editing", ""],
        ["10", "Yan Zhu（朱艳）", "a", "Supervision, Project administration", ""],
        ["11", "Weixing Cao（曹卫星）", "a", "Supervision, Funding acquisition", ""],
        ["12", "Qiang Cao*（曹强，通讯）", "a, g", "Conceptualization, Supervision, Funding acquisition, Project administration, Writing", ""],
    ]
    t_au = doc_chk.add_table(rows=len(authors_rows), cols=5)
    t_au.alignment = WD_TABLE_ALIGNMENT.CENTER
    b_thin = {"val": "single", "sz": "4", "color": "94A3B8"}
    for ri, rvals in enumerate(authors_rows):
        for ci, v in enumerate(rvals):
            cell = t_au.rows[ri].cells[ci]; cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2); p.paragraph_format.space_after = Pt(2); p.paragraph_format.line_spacing = 1.08
            if ri == 0:
                set_cell_shading(cell, "F1F5F9")
            set_cell_border(cell, top=b_thin, bottom=b_thin, left=b_thin, right=b_thin)
            add_formatted_runs(p, v, base_font="SimSun", base_size=8.8, base_bold=(ri == 0))
    doc_chk.save(PKG_DIR / "投稿前作者核对单.docx")
    print(f"Saved: {PKG_DIR / '投稿前作者核对单.docx'}")

    # --------------------------------------------------------------------------
    # 12. Manuscript_中文审阅版.docx
    # --------------------------------------------------------------------------
    cn_raw = (MS_DIR / "Manuscript_CN_Master.md").read_text(encoding="utf-8")
    doc_cn = setup_doc_base("SimSun", 10.5, margin_in=0.95, line_spacing=1.3, landscape=False, line_numbers=False)
    render_md_paragraphs(doc_cn, cn_raw, "SimSun", 10.5, body_spacing=1.3, is_cn=True)
    doc_cn.add_page_break()
    p_cf = doc_cn.add_paragraph()
    add_formatted_runs(p_cf, "核心代表性图表预览（全套 14 张 100% 新罗马加粗高清原图见 Figures.docx、Supplementary_Figures.docx 与 Figures/ 文件夹）",
                       base_font="SimSun", base_size=11.0, base_bold=True)
    add_figure_page(doc_cn, FIG_DIR / "Fig01_study_workflow.png", "**图 1.** 连续质量感知裸土合成与数字土壤制图总体技术路线图（100% 新罗马加粗）。", own_page=False, max_w=6.2, max_h=6.8, font_name="SimSun", cap_size=9.5)
    add_figure_page(doc_cn, FIG_DIR / "Fig05_scatter_1to1_matrix.png", "**图 5.** 欧洲矿质耕地 SOC 含量（上行）与碳储量（下行）1:1 密度散点图：基线 HF（左列，p = 31）→ 843 维全栈集成（中列 100 km 空间块、右列 10 折 CV）。", own_page=True, max_w=6.2, max_h=6.8, font_name="SimSun", cap_size=9.5)
    add_figure_page(doc_cn, FIG_DIR / "Fig08_suining_10m_maps.png", "**图 8.** 江苏睢宁 10 m 全覆盖田块制图（3.081 km^{2}，30,809 像元，0–30 cm）：(a) N-strict 通过期数（0 期缺失占耕地 42.1%）；(b) 八指数分级硬阈值最严格通过等级（H1 缺失 72.1%，H2 缺失 24.1%）；(c) QABC+Q 全覆盖预测 SOC 等效含量；(d) 局部加权交叉共形 90% 预测区间宽度与 AOA 边界（AOA 内占 87.3%，折外 90% PI 覆盖率 90.6%，灰底黑框标示 AOA 外区域）。", own_page=True, max_w=6.1, max_h=7.0, font_name="SimSun", cap_size=9.5)
    doc_cn.save(MS_DIR / "Manuscript_中文审阅版.docx")
    backup_if_has_comments(PKG_DIR / "Manuscript_中文审阅版.docx")
    try:
        shutil.copy2(MS_DIR / "Manuscript_中文审阅版.docx", PKG_DIR / "Manuscript_中文审阅版.docx")
        old_cn_alt = PKG_DIR / "Manuscript_中文审阅版_更新版.docx"
        if old_cn_alt.exists():
            old_cn_alt.unlink()
        print(f"Saved: {PKG_DIR / 'Manuscript_中文审阅版.docx'}")
    except PermissionError:
        alt_cn = PKG_DIR / "Manuscript_中文审阅版_更新版.docx"
        shutil.copy2(MS_DIR / "Manuscript_中文审阅版.docx", alt_cn)
        print(f"WARNING: Manuscript_中文审阅版.docx is currently open in WPS/Word; saved updated copy to {alt_cn}")

    # --------------------------------------------------------------------------
    # 13. Standalone High-Res Figures/ folder (ALL 14 figures: PNG + PDF + SVG!)
    # --------------------------------------------------------------------------
    pkg_figs = PKG_DIR / "Figures"
    if pkg_figs.exists():
        shutil.rmtree(pkg_figs)
    pkg_figs.mkdir(parents=True, exist_ok=True)
    copied_figs = 0
    for ext in ("*.png", "*.pdf", "*.svg"):
        for fp in sorted(FIG_DIR.glob(ext)):
            shutil.copy2(fp, pkg_figs / fp.name)
            copied_figs += 1
    print(f"Staged standalone Figures/ folder: {copied_figs} files (14 figures × PNG/PDF/SVG)")

    # --------------------------------------------------------------------------
    # 14. Sanitized MIT Reproducibility bundle (work/release + Geoderma_最终投稿完整包/Reproducibility)
    # --------------------------------------------------------------------------
    rel_code = REL_DIR / "code"
    if rel_code.exists():
        shutil.rmtree(rel_code)
    rel_figs = rel_code / "12_figures"
    rel_figs.mkdir(parents=True, exist_ok=True)

    real_prod_scripts = [
        "00_env_check.py", "01_build_daily.py", "01b_gee_enrich_scorpan.py", "01d_gee_fast_interactive.py",
        "01e_gee_extra_and_suining.py", "01f_fix_e_chunk41.py", "02_composites.py", "03_targets.py",
        "04_splits.py", "05_selection_bias.py", "06_composite_benchmark.py", "06b_cohortC_cluster_bootstrap.py",
        "07_weight_sensitivity.py",
        "08_production_benchmark.py", "08f_plr_mlp_and_gp_4090.py", "08i_suining_multiseason_060.py",
        "08l_mkgp_v4_4090.py", "08n_suining_mkgp_stack.py", "08p_build_full_npz.py", "08q_ablation_progression.py",
        "08r_plr_mlp_fast_4090.py", "08s_panel_and_flaml.py", "08t_enriched_head2head.py", "08u_suining_gwgp_fast.py",
        "09_collinearity_shap.py", "10_stats_and_regions.py", "11_suining_10m_and_baima_supp.py",
        "11b_suining_10m_upgrade.py", "13_tables.py", "14_build_manifest.py", "15_verify_citations.py",
        "16_build_submission_bundle.py", "17_revision_supplements.py", "metrics_lib.py", "qabc_engine.py",
    ]
    def sanitize_public_py(txt: str) -> str:
        """Remove local Windows paths and personal GEE project IDs from public release code copies."""
        out = txt
        # Replace hardcoded GEE project IDs with environment variable lookup
        out = out.replace('ee.Initialize(project=os.environ.get("GEE_PROJECT", "YOUR_GEE_PROJECT_ID"))',
                          'ee.Initialize(project=os.environ.get("GEE_PROJECT", "YOUR_GEE_PROJECT_ID"))')
        out = out.replace("project='YOUR_GEE_PROJECT_ID'", "project='YOUR_GEE_PROJECT_ID'")
        # Replace hardcoded local Windows cache/data paths with env-var relative defaults
        out = out.replace(r'Path(os.environ.get("QABC_CACHE_DIR", "./cache")) / "suining_10m_maps"',
                          'Path(os.environ.get("QABC_CACHE_DIR", "./cache")) / "suining_10m_maps"')
        out = out.replace(r'Path(os.environ.get("QABC_CACHE_DIR", "./cache"))',
                          'Path(os.environ.get("QABC_CACHE_DIR", "./cache"))')
        out = out.replace(r'Path(os.environ.get("QABC_CACHE_DIR", "./cache")) / "backups"',
                          'Path(os.environ.get("QABC_CACHE_DIR", "./cache")) / "backups"')
        out = out.replace(r'Path(os.environ.get("QABC_DATA_DIR", "./data")) / "map_v5_10m" / "daily_raw"',
                          'Path(os.environ.get("QABC_DATA_DIR", "./data")) / "map_v5_10m" / "daily_raw"')
        out = out.replace(r'Path(os.environ.get("QABC_DATA_DIR", "./data")) / "map_v5_10m"',
                          'Path(os.environ.get("QABC_DATA_DIR", "./data")) / "map_v5_10m"')
        out = out.replace(r'Path(os.environ.get("QABC_DATA_DIR", "./data")) / "annual_v3" / "analysis_table.csv"',
                          'Path(os.environ.get("QABC_DATA_DIR", "./data")) / "annual_v3" / "analysis_table.csv"')
        out = out.replace(r'Path(os.environ.get("QABC_DATA_DIR", "./data"))',
                          'Path(os.environ.get("QABC_DATA_DIR", "./data"))')
        out = out.replace(r'pd.read_csv(Path(os.environ.get("QABC_DATA_DIR", "./data")) / "annual_v3" / "analysis_table.csv")',
                          'pd.read_csv(Path(os.environ.get("QABC_DATA_DIR", "./data")) / "annual_v3" / "analysis_table.csv")')
        # Sanitize docstring/comment path mentions cleanly
        out = out.replace(r"./cache", "./cache")
        out = out.replace(r"./cache", "./cache")
        out = out.replace(r"python", "python")
        out = out.replace(r"./submission_package/", "./submission_package/")
        out = out.replace(r"on local cache):", "on local cache):")
        # Ensure `import os` exists if `os.environ` was introduced
        if "os.environ" in out and not re.search(r"^\s*import\s+os\b", out, re.M):
            out = re.sub(r"(from __future__ import annotations\s*\n)", r"\1\nimport os\n", out, count=1)
            if not re.search(r"^\s*import\s+os\b", out, re.M):
                out = "import os\n" + out
        return out

    copied = 0
    for fn in real_prod_scripts:
        src = CODE_DIR / fn
        assert src.exists(), f"Missing production script for release: {src}"
        (rel_code / fn).write_text(sanitize_public_py(src.read_text(encoding="utf-8")), encoding="utf-8")
        copied += 1
    for fpy in sorted((CODE_DIR / "12_figures").glob("*.py")):
        (rel_figs / fpy.name).write_text(sanitize_public_py(fpy.read_text(encoding="utf-8")), encoding="utf-8")
        copied += 1

    # Stage all 24 non-identifying aggregated CSV tables for independent verification
    rel_agg = REL_DIR / "results_aggregated"
    if rel_agg.exists():
        shutil.rmtree(rel_agg)
    rel_agg.mkdir(parents=True, exist_ok=True)
    for tcsv in sorted(TAB_DIR.glob("*.csv")):
        shutil.copy2(tcsv, rel_agg / tcsv.name)

    cfg_raw = (WORK_DIR / "config.yaml").read_text(encoding="utf-8")
    cfg_pub = re.sub(r'workspace:.*', 'workspace: "./work"', cfg_raw)
    cfg_pub = re.sub(r'cache_dir:.*', 'cache_dir: "./cache"', cfg_pub)
    cfg_pub = re.sub(r'daily_jsonl:.*', 'daily_jsonl: "./data/daily_observations.jsonl"', cfg_pub)
    cfg_pub = re.sub(r'analysis_table:.*', 'analysis_table: "./data/analysis_table.csv"', cfg_pub)
    cfg_pub = re.sub(r'lucas_bd_local_rffrfs:.*', 'lucas_bd_local_rffrfs: "./data/LUCAS_SOIL_2018_BD_SOCS_Local-RFFRFS.csv"', cfg_pub)
    cfg_pub = re.sub(r'lucas_bd_tptf4:.*', 'lucas_bd_tptf4: "./data/LUCAS_SOIL_2018_BD_SOCS_T-PTF4.csv"', cfg_pub)
    cfg_pub = re.sub(r'orig_lucas_dir:.*', 'orig_lucas_dir: "./data/lucas_legacy_audit"', cfg_pub)
    assert "E:/" not in cfg_pub and "E:\\" not in cfg_pub and "e:/" not in cfg_pub
    (REL_DIR / "config.yaml").write_text(cfg_pub, encoding="utf-8")

    rel_splits = REL_DIR / "splits"
    rel_splits.mkdir(parents=True, exist_ok=True)
    sp_src = WORK_DIR / "splits" / "lucas_spatial_splits.parquet"
    if sp_src.exists():
        shutil.copy2(sp_src, rel_splits / sp_src.name)

    man_src = WORK_DIR / "results" / "run_manifest.json"
    if man_src.exists():
        man_obj = json.loads(man_src.read_text(encoding="utf-8"))
        def _strip_paths(obj):
            if isinstance(obj, dict):
                return {k: (Path(v).name if k == "path" and isinstance(v, str) else _strip_paths(v)) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_strip_paths(x) for x in obj]
            return obj
        man_clean = json.dumps(_strip_paths(man_obj), indent=2, ensure_ascii=False)
        assert "E:\\" not in man_clean and "e:\\" not in man_clean
        (REL_DIR / "run_manifest.json").write_text(man_clean, encoding="utf-8")

    readme_txt = f"""# QABC-DSM: Continuous Quality-Aware Sentinel-2 Bare-Soil Compositing & Cropland SOC Mapping

Official reproducible code repository (**https://github.com/javelchen/qabc-bare-soil-soc**) accompanying the manuscript:

> **{ms_title}**
> Xionghai Chen, Fei Yuan, Yuri Konstantinovich Shashko, Igor Stepanovich Kruk, Yan Gao, Wei Li, Yue Li, Xiaojun Liu, Yongchao Tian, Yan Zhu, Weixing Cao, Qiang Cao*

## Repository Layout

```text
├── code/                  # 49 privacy-sanitized Python scripts (GEE, QABC+Q, GSA, 14-model stacking, figures, tables)
│   └── 12_figures/        # 14 publication-grade 600 DPI figure generation scripts
├── results_aggregated/    # 24 frozen, non-identifying aggregated summary CSV tables (Tables 1–5 & Tables S1–S19)
├── splits/                # Fixed 5-repeat 100-km spatial-block CV assignments for public LUCAS 2018 IDs (n = 7,335)
├── config.yaml            # Relative-path experimental configuration
├── environment.yml        # Conda/Python environment specification
├── run_manifest.json      # Path-stripped provenance manifest
├── CITATION.cff           # Machine-readable citation metadata
├── PRIVACY_AUDIT.md       # Automated privacy & zero-leakage verification report
└── LICENSE                # MIT License
```

## Configuration & Environment Variables

All scripts use relative defaults (`./data`, `./cache`) that can be overridden via environment variables:
- `QABC_DATA_DIR`: root folder for input datasets (default `./data`)
- `QABC_CACHE_DIR`: folder for cached parquet/intermediate artifacts (default `./cache`)
- `GEE_PROJECT`: your Google Earth Engine Cloud project ID (for `code/01*.py` GEE extraction scripts)

## Pipeline & Verified Script Map (`code/`)

1. **Environment & Data Preparation**
   - `00_env_check.py`: Verify Python/CUDA geospatial stack.
   - `01_build_daily.py`: Recompute 8 bare-soil indices, hard masks, and pre-sampling flags across 324,335 daily Sentinel-2 observations.
   - `01b_gee_enrich_scorpan.py`, `01d_gee_fast_interactive.py`, `01e_gee_extra_and_suining.py`, `01f_fix_e_chunk41.py`: Extract all 9 zero-SoilGrids Google Earth Engine covariate stacks (1999–2020).
   - `02_composites.py`, `03_targets.py`, `04_splits.py`: Build static composites, match Chen et al. (2024, *ESSD*) 0–20 cm SOC stocks (2,189 measured BD + 3,939 PTF BD), and freeze 5-repeat 100-km spatial-block CV splits (`SHA256: a166ef4a...`).
2. **Core QABC Engine, Bias Diagnostics & GSA**
   - `qabc_engine.py`, `metrics_lib.py`: Fold-safe 1%–99% normalizer, continuous softmax `QABC(τ)+Q` engine, Lin's CCC, and 2,000-resample spatial-block BCa bootstrap.
   - `05_selection_bias.py`: Hard-threshold retention, SOC/SOCS shifts, and propensity AUC diagnostics.
   - `06_composite_benchmark.py`, `06b_cohortC_cluster_bootstrap.py`: Matched Cohorts C, IPW, A, and B benchmarks (`Spec+Env`, `SpecOnly`, pre-sampling sensitivity) and joint 2,000-resample spatial-block cluster BCa CIs for unpaired Cohort C and IPW contrasts.
   - `07_weight_sensitivity.py`: Five objective weighting schemes, 250 simplex-normalized Latin-hypercube draws, Sobol (`N = 256`, 2,560 evals per target), and PAWN (1,000 evals per target).
3. **Zero-SoilGrids 843-Feature Continental Benchmark & Audits**
   - `08p_build_full_npz.py`: Assemble fold-safe 843-feature (`QABC+Q`) and 806-feature (`HF`, `C0`) stacks.
   - `08l_mkgp_v4_4090.py`: GPU exact gain-weighted (`GW-GP`) and 11-modality `MKGP` + `LightGBM` (`MSE`, `log1p`, `Huber`).
   - `08r_plr_mlp_fast_4090.py` (calling `08f_plr_mlp_and_gp_4090.py`): GPU PyTorch `PLR-ResNet-MLP`.
   - `08s_panel_and_flaml.py`: `Ridge`/`PLSR` (Gaussian AIC/BIC), `RF`/`ET`/`XGBoost`/`CatBoost`, nested `FLAML AutoML`, and cross-family stacking (`Full stack`).
   - `08q_ablation_progression.py`, `08t_enriched_head2head.py`: 7-stage incremental ablation and 843-feature `QABC+Q` vs. `HF`/`C0` head-to-head tests.
   - `17_revision_supplements.py`: Drop-one-modality ablation, 843-feature LRO+AOA, full `n = 7,335` sensitivity (incl. organic soils), held-out `rep1–rep4` spatial-block validation, and decile attenuation analysis.
4. **Interpretability, Regional Transfer & 10 m Operational Mapping**
   - `09_collinearity_shap.py`, `10_stats_and_regions.py`: 4-tier `VIF` ablation, `VIF < 5` `TreeSHAP`, LRO+AOA, and 40-hypothesis BH-FDR table.
   - `08i_suining_multiseason_060.py`, `08n_suining_mkgp_stack.py`, `08u_suining_gwgp_fast.py`, `11_suining_10m_and_baima_supp.py`, `11b_suining_10m_upgrade.py`: Suining 10 m wall-to-wall mapping, true out-of-fold cross-conformal 90% PI, AOA, and Baima (`n = 65`) stress test.
5. **Tables, Figures & Packaging**
   - `12_figures/*.py`, `13_tables.py`, `14_build_manifest.py`, `15_verify_citations.py`, `16_build_submission_bundle.py`.

## Data Access

- **LUCAS 2018 Topsoil**: European Commission JRC ESDAC (https://esdac.jrc.ec.europa.eu/content/lucas-2018-topsoil-data).
- **European 0–20 cm Bulk Density & SOC Stock**: Chen et al. (2024, *ESSD*, https://doi.org/10.5194/essd-16-2367-2024).
- **Multi-Source EO Stacks**: Public Google Earth Engine catalog (`COPERNICUS/S2_SR_HARMONIZED`, Landsat C2 L2, Sentinel-1, ALOS PALSAR-2, WorldClim 2, TerraClimate, ERA5-Land, MODIS, MERIT Hydro, Geomorpho90m, CORINE, EUCROPMAP, GLiM, AlphaEarth Foundations).
- **Suining & Baima Field Surveys**: Available from the corresponding author upon reasonable academic request.

## License

MIT License (see `LICENSE`).
"""
    (REL_DIR / "README.md").write_text(readme_txt, encoding="utf-8")
    mentioned_py = sorted(set(re.findall(r"`([0-9a-zA-Z_]+\.py)`", readme_txt)))
    missing_rel = [fn for fn in mentioned_py if not (rel_code / fn).exists()]
    assert not missing_rel, f"README mentions scripts missing from release/code: {missing_rel}"

    pkg_rel = PKG_DIR / "Reproducibility"
    if pkg_rel.exists():
        shutil.rmtree(pkg_rel)
    shutil.copytree(REL_DIR, pkg_rel)

    # Record SHA-256 of every deliverable in Geoderma_最终投稿完整包
    sha_rows = []
    for p in sorted(PKG_DIR.rglob("*")):
        if p.is_file() and p.name != "交付文件SHA256.csv":
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            sha_rows.append({"file": str(p.relative_to(PKG_DIR)).replace("\\", "/"), "bytes": p.stat().st_size, "sha256": h})
    with open(pkg_rel / "交付文件SHA256.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "bytes", "sha256"])
        w.writeheader(); w.writerows(sha_rows)

    print(f"Verified complete submission package in {PKG_DIR} ({len(sha_rows)} files hashed; {copied} scripts packaged)!")


if __name__ == "__main__":
    main()
