#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
18_build_cn_full_docx.py
Builds the 100% verbatim, zero-omission Chinese full-text review Word document
(Manuscript_全文完整中文审阅版.docx) directly from Manuscript_CN_Full.md,
with native Word OMML equations (1)-(2), mixed Times New Roman + SimSun fonts,
uniform 22 pt line spacing, continuous line numbering, and automated completeness checks.
"""
from __future__ import annotations

import re
import shutil
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT_DIR = Path(__file__).resolve().parents[2]
WORK_DIR = Path(__file__).resolve().parents[1]
MS_DIR = WORK_DIR / "manuscript"
PKG_DIR = ROOT_DIR / "Geoderma_最终投稿完整包"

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
    return (
        f'<m:oMathPara xmlns:m="{M_NS}" xmlns:w="{W_NS}">'
        f'<m:oMathParaPr><m:jc m:val="center"/></m:oMathParaPr>'
        f'<m:oMath>{lhs}{_omml_r(" = ", False)}{rhs}</m:oMath></m:oMathPara>'
    )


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
        f'<m:oMathPara xmlns:m="{M_NS}" xmlns:w="{W_NS}">'
        f'<m:oMathParaPr><m:jc m:val="center"/></m:oMathParaPr>'
        f'<m:oMath>{lhs}{_omml_r(" = ", False)}{nary}{_omml_r(",   ", False)}{w_eq}</m:oMath></m:oMathPara>'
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


def add_omml_equation(doc: Document, eq_key: str, eq_num: str):
    """Symmetric 3-column borderless fixed table so the OMML equation sits dead-center on the page."""
    widths = [0.65, 5.07, 0.65]
    tbl = doc.add_table(rows=1, cols=3)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tblPr = tbl._tbl.tblPr
    tblLayout = OxmlElement("w:tblLayout")
    tblLayout.set(qn("w:type"), "fixed")
    tblPr.append(tblLayout)
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is None:
        tblW = OxmlElement("w:tblW")
        tblPr.append(tblW)
    tblW.set(qn("w:w"), str(int(round(sum(widths) * 1440))))
    tblW.set(qn("w:type"), "dxa")
    tblGrid = tbl._tbl.tblGrid
    if tblGrid is not None:
        for gcol, w_in in zip(tblGrid.findall(qn("w:gridCol")), widths):
            gcol.set(qn("w:w"), str(int(round(w_in * 1440))))

    none_b = {"val": "none", "sz": "0", "color": "auto"}
    cells = tbl.rows[0].cells
    for c, w_in in zip(cells, widths):
        tcPr = c._tc.get_or_add_tcPr()
        tcW = tcPr.find(qn("w:tcW"))
        if tcW is None:
            tcW = OxmlElement("w:tcW")
            tcPr.append(tcW)
        tcW.set(qn("w:w"), str(int(round(w_in * 1440))))
        tcW.set(qn("w:type"), "dxa")
        vAlign = OxmlElement("w:vAlign")
        vAlign.set(qn("w:val"), "center")
        tcPr.append(vAlign)
        set_cell_border(c, top=none_b, bottom=none_b, left=none_b, right=none_b)

    p_pad = cells[0].paragraphs[0]
    p_pad.paragraph_format.space_before = Pt(4); p_pad.paragraph_format.space_after = Pt(4); p_pad.paragraph_format.line_spacing = 1.0

    p0 = cells[1].paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_before = Pt(4); p0.paragraph_format.space_after = Pt(4); p0.paragraph_format.line_spacing = 1.0
    p0._p.append(parse_xml(build_eq1_omml() if eq_key == "EQ1_NORM" else build_eq2_omml()))

    p1 = cells[2].paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.space_before = Pt(4); p1.paragraph_format.space_after = Pt(4); p1.paragraph_format.line_spacing = 1.0
    r = p1.add_run(f"({eq_num})")
    r.font.name = "Times New Roman"
    r.font.size = Pt(11.5)


def _set_run_fonts(run, ascii_font: str = "Times New Roman", east_asia_font: str = "SimSun"):
    run.font.name = ascii_font
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), ascii_font)
    rFonts.set(qn("w:hAnsi"), ascii_font)
    rFonts.set(qn("w:cs"), ascii_font)
    rFonts.set(qn("w:eastAsia"), east_asia_font)


def add_formatted_runs(
    p,
    text: str,
    base_size: float = 11.5,
    base_bold: bool = False,
    base_italic: bool = False,
    color: RGBColor | None = None,
    east_asia_font: str = "SimSun",
):
    text = text.replace("`", "")
    tok_pat = re.compile(r"(\*\*(?:(?!\*\*).)+\*\*|\^\{[^}]+\}|_\{[^}]+\}|\*[^*]+\*)")
    pos = 0

    def _add(txt: str, bold: bool, italic: bool, sup: bool = False, sub: bool = False):
        if not txt:
            return
        r = p.add_run(txt)
        _set_run_fonts(r, "Times New Roman", east_asia_font)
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
            add_formatted_runs(
                p, tok[2:-2], base_size=base_size, base_bold=True,
                base_italic=base_italic, color=color, east_asia_font=east_asia_font,
            )
        elif tok.startswith("*"):
            add_formatted_runs(
                p, tok[1:-1], base_size=base_size, base_bold=base_bold,
                base_italic=True, color=color, east_asia_font=east_asia_font,
            )
        elif tok.startswith("^{"):
            _add(tok[2:-1], base_bold, base_italic, sup=True)
        elif tok.startswith("_{"):
            _add(tok[2:-1], base_bold, base_italic, sub=True)
        pos = m.end()
    if pos < len(text):
        _add(text[pos:], base_bold, base_italic)


def setup_cn_doc() -> Document:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Inches(8.27)
    sec.page_height = Inches(11.69)
    sec.top_margin = Inches(0.95)
    sec.bottom_margin = Inches(0.95)
    sec.left_margin = Inches(0.95)
    sec.right_margin = Inches(0.95)

    # Continuous line numbering for line-by-line review
    sectPr = sec._sectPr
    ln = OxmlElement("w:lnNumType")
    ln.set(qn("w:countBy"), "1")
    ln.set(qn("w:restart"), "continuous")
    sectPr.append(ln)

    # Centered page number footer
    sec.footer.is_linked_to_previous = False
    fp = sec.footer.paragraphs[0]
    fp.text = ""
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = fp.add_run()
    _set_run_fonts(r1, "Times New Roman", "SimSun")
    r1.font.size = Pt(9.5)
    fld1 = OxmlElement("w:fldChar"); fld1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = " PAGE "
    fld2 = OxmlElement("w:fldChar"); fld2.set(qn("w:fldCharType"), "separate")
    fld3 = OxmlElement("w:fldChar"); fld3.set(qn("w:fldCharType"), "end")
    r1._r.extend([fld1, instr, fld2, fld3])

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11.5)
    rPr = normal.element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), "Times New Roman")
    rFonts.set(qn("w:hAnsi"), "Times New Roman")
    rFonts.set(qn("w:eastAsia"), "SimSun")
    return doc


def _set_fixed_spacing(pf, pt_val: float = 22.0, before: float = 0.0, after: float = 4.0):
    pf.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    pf.line_spacing = Pt(pt_val)
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)


def main():
    md_path = MS_DIR / "Manuscript_CN_Full.md"
    raw = md_path.read_text(encoding="utf-8")
    doc = setup_cn_doc()

    in_refs = False
    in_figs_or_tabs = False
    lines = raw.splitlines()

    for ln_raw in lines:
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
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            _set_fixed_spacing(p.paragraph_format, pt_val=26.0, before=6.0, after=12.0)
            add_formatted_runs(p, ln[2:].strip(), base_size=15.0, base_bold=True,
                               color=RGBColor(0x0F, 0x17, 0x2A), east_asia_font="SimHei")
            continue

        if ln.startswith("## "):
            htxt = ln[3:].strip()
            in_refs = htxt.startswith("参考文献")
            in_figs_or_tabs = htxt.startswith(("正文主图图注", "正文主表标题与表注"))
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.keep_with_next = True
            if htxt.startswith(("1. 引言", "正文主图图注", "参考文献")):
                p.paragraph_format.page_break_before = True
            _set_fixed_spacing(p.paragraph_format, pt_val=24.0, before=10.0, after=6.0)
            add_formatted_runs(p, htxt, base_size=13.0, base_bold=True,
                               color=RGBColor(0x0F, 0x17, 0x2A), east_asia_font="SimHei")
            continue

        if ln.startswith("### "):
            htxt = ln[4:].strip()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.keep_with_next = True
            _set_fixed_spacing(p.paragraph_format, pt_val=22.0, before=8.0, after=4.0)
            add_formatted_runs(p, htxt, base_size=12.0, base_bold=True,
                               color=RGBColor(0x1E, 0x29, 0x3B), east_asia_font="SimHei")
            continue

        if ln.startswith("- "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Inches(0.28)
            p.paragraph_format.first_line_indent = Inches(-0.16)
            _set_fixed_spacing(p.paragraph_format, pt_val=21.0, before=0.0, after=3.0)
            add_formatted_runs(p, "• " + ln[2:].strip(), base_size=11.0, color=RGBColor(0x00, 0x00, 0x00))
            continue

        p = doc.add_paragraph()
        is_author = ln.startswith("陈雄海")
        is_affil = ln.startswith("^{")
        is_corr = ln.startswith("* 通讯作者")
        is_kw = ln.startswith("**关键词：**")

        if is_author:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            _set_fixed_spacing(p.paragraph_format, pt_val=21.0, before=2.0, after=8.0)
            add_formatted_runs(p, ln, base_size=11.0, base_bold=True, color=RGBColor(0x00, 0x00, 0x00))
        elif is_affil:
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            _set_fixed_spacing(p.paragraph_format, pt_val=17.5, before=0.0, after=2.0)
            add_formatted_runs(p, ln, base_size=9.5, color=RGBColor(0x1E, 0x29, 0x3B))
        elif is_corr:
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            _set_fixed_spacing(p.paragraph_format, pt_val=18.5, before=4.0, after=10.0)
            add_formatted_runs(p, ln, base_size=9.5, color=RGBColor(0x1E, 0x29, 0x3B))
        elif is_kw:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            _set_fixed_spacing(p.paragraph_format, pt_val=22.0, before=4.0, after=6.0)
            add_formatted_runs(p, ln, base_size=11.5, color=RGBColor(0x00, 0x00, 0x00))
        elif in_refs:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Inches(0.32)
            p.paragraph_format.first_line_indent = Inches(-0.32)
            _set_fixed_spacing(p.paragraph_format, pt_val=19.0, before=0.0, after=2.0)
            add_formatted_runs(p, ln, base_size=10.0, color=RGBColor(0x00, 0x00, 0x00))
        elif in_figs_or_tabs:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            _set_fixed_spacing(p.paragraph_format, pt_val=21.0, before=0.0, after=5.0)
            add_formatted_runs(p, ln, base_size=10.5, color=RGBColor(0x00, 0x00, 0x00))
        else:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.first_line_indent = Inches(0.32)
            _set_fixed_spacing(p.paragraph_format, pt_val=22.0, before=0.0, after=4.0)
            add_formatted_runs(p, ln, base_size=11.5, color=RGBColor(0x00, 0x00, 0x00))

    out_ms = MS_DIR / "Manuscript_中文审阅版.docx"
    out_pkg = PKG_DIR / "Manuscript_中文审阅版.docx"
    doc.save(out_ms)
    try:
        shutil.copy2(out_ms, out_pkg)
        for stale in ("Manuscript_全文完整中文审阅版.docx", "Manuscript_中文审阅版_更新版.docx"):
            sp = PKG_DIR / stale
            if sp.exists():
                sp.unlink()
        stale_ms = MS_DIR / "Manuscript_全文完整中文审阅版.docx"
        if stale_ms.exists():
            stale_ms.unlink()
    except PermissionError:
        out_pkg = PKG_DIR / "Manuscript_中文审阅版_更新版.docx"
        shutil.copy2(out_ms, out_pkg)
        print(f"WARNING: Manuscript_中文审阅版.docx is open in Word/WPS; wrote {out_pkg}")

    # Automated QA verification on generated docx XML
    with zipfile.ZipFile(out_pkg) as z:
        xml = z.read("word/document.xml").decode("utf-8")
    plain_text = "".join(p.text for p in doc.paragraphs)
    for bad in ("[[EQ", "[cite:", "^{", "_{", "**"):
        assert bad not in plain_text, f"Leftover markup found: {bad}"
    omml_count = xml.count("</m:oMathPara>")
    assert omml_count == 2, f"Expected 2 OMML equations, got {omml_count}"

    # Verify strict 1-to-1 paragraph parity for body (Title through Data availability)
    en_body = (MS_DIR / "Manuscript_Resolved.md").read_text(encoding="utf-8").split("## References")[0]
    cn_body = raw.split("## 研究亮点")[0]
    en_body_lines = [l.strip() for l in en_body.splitlines() if l.strip() and l.strip() != "---"]
    cn_body_lines = [l.strip() for l in cn_body.splitlines() if l.strip() and l.strip() != "---"]
    assert len(en_body_lines) == len(cn_body_lines), (
        f"Body paragraph count mismatch: EN={len(en_body_lines)} vs CN={len(cn_body_lines)}"
    )
    cn_chars = len(re.findall(r"[\u4e00-\u9fff]", raw))
    ref_count = sum(1 for l in raw.split("## 参考文献")[1].splitlines() if l.strip())

    print(f"SUCCESS: {out_pkg}")
    print(f"Synced:  {out_ms}")
    print(f"Paragraphs in docx: {len(doc.paragraphs)} | OMML equations: {omml_count} | Chinese chars: {cn_chars}")
    print(f"Body 1-to-1 parity VERIFIED: EN={len(en_body_lines)} == CN={len(cn_body_lines)} | Refs: {ref_count}")


if __name__ == "__main__":
    main()
