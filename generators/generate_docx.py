#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["python-docx"]
# ///
"""
PUM Project — Final DOCX Report Generator
Converts FINAL_REPORT_DRAFT.md to a formatted Word document.
Available images are inserted; missing images get yellow placeholders.

Usage:
    uv run temporal/generate_docx.py
Output:
    FINAL_REPORT.docx (project root)
"""

import re
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING

ROOT    = Path(__file__).parent.parent
MD_FILE = ROOT / "docs" / "FINAL_REPORT_DRAFT.md"
IMAGES  = ROOT / "images"
OUT     = ROOT / "FINAL_REPORT_v7.docx"

# ── Image map: placeholder key → filename ──────────────────────────────────────
IMAGE_MAP = {
    "1":  None,                              # manual: pipeline concept
    "2":  "plot_02_band_distribution.png",
    "3":  "plot_03_duration_by_band.png",
    "4":  None,                              # manual: four sources diagram
    "5":  "plot_05_label_distribution.png",
    "6":  "plot_06_example_arc.png",
    "7":  "plot_07_feature_correlations.png",
    "8":  "plot_08_roi_heatmap.png",
    "9":  "plot_09_dataiku_flow.png",        # from PDF
    "10": "plot_10_band_split.png",
    "11": "plot_11_session_history.png",
    "12": "plot_12_model_comparison.png",    # from PDF
    "13": "plot_13_shap_gbt.png",
    "14": "plot_14_shap_rf.png",
    "15": "plot_15_shap_beeswarm.png",       # from PDF
    "16": "plot_16_scatter.png",
    "17": "plot_17_residuals.png",
    "18": "plot_18_arc_comparison.png",
    "19": "plot_19_arc_high_detail.png",
    "20": "plot_arc_predicted_vs_actual_high.png",
    "A1": "appendix_a1_stats_table.png",
    "A2": "appendix_a2_histograms.png",
    "A3": "appendix_a3_boxplot_band.png",
    "A4": "appendix_a4_correlations.png",
    "A5": "appendix_a5_full_heatmap.png",
    "A6": "appendix_a6_temporal.png",
}


# ── Document setup ─────────────────────────────────────────────────────────────
def setup_doc():
    doc = Document()

    sec = doc.sections[0]
    sec.page_width    = Cm(21)
    sec.page_height   = Cm(29.7)
    sec.left_margin   = Cm(3)
    sec.right_margin  = Cm(2.5)
    sec.top_margin    = Cm(2.5)
    sec.bottom_margin = Cm(2.5)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    pf = normal.paragraph_format
    pf.space_after = Pt(6)
    # Do NOT set fixed line_spacing here — exact pt values clip inline images

    dark = RGBColor(0x1E, 0x3A, 0x5F)
    for level, size in [(1, 16), (2, 13), (3, 11)]:
        h = doc.styles[f"Heading {level}"]
        h.font.name  = "Calibri"
        h.font.size  = Pt(size)
        h.font.bold  = True
        h.font.color.rgb = dark
        h.paragraph_format.space_before = Pt(14)
        h.paragraph_format.space_after  = Pt(4)

    return doc


# ── Inline formatter ───────────────────────────────────────────────────────────
_INLINE = re.compile(r"(\*\*\*[^*]+\*\*\*|\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")

def add_inline(paragraph, text: str, base_bold=False):
    """Add text to a paragraph, honoring **bold**, *italic*, `code`."""
    text = text.strip()
    if not text:
        return
    parts = _INLINE.split(text)
    for part in parts:
        if not part:
            continue
        run = paragraph.add_run()
        if part.startswith("***") and part.endswith("***"):
            run.text = part[3:-3]; run.bold = True; run.italic = True
        elif part.startswith("**") and part.endswith("**"):
            run.text = part[2:-2]; run.bold = True
        elif part.startswith("*") and part.endswith("*"):
            run.text = part[1:-1]; run.italic = True
        elif part.startswith("`") and part.endswith("`"):
            run.text = part[1:-1]
            run.font.name = "Courier New"
            run.font.size = Pt(9.5)
        else:
            run.text = part
            if base_bold:
                run.bold = True


# ── Image / placeholder insertion ─────────────────────────────────────────────
def shade_paragraph(p, hex_fill: str):
    pPr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"),   "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"),  hex_fill)
    pPr.append(shd)


def insert_image(doc, key: str, title: str, desc: str):
    filename = IMAGE_MAP.get(key)
    img_path = (IMAGES / filename) if filename else None

    if img_path and img_path.exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        # Reset to single/auto spacing so Word sizes the row to the image height
        p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        p.paragraph_format.line_spacing      = None
        p.paragraph_format.space_before      = Pt(8)
        p.paragraph_format.space_after       = Pt(4)
        run = p.add_run()
        run.add_picture(str(img_path), width=Inches(5.8))
    else:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(f"[ RYSUNEK {key} — WSTAW RĘCZNIE ]\n{title}")
        r.bold = True
        r.font.size = Pt(11)
        r.font.color.rgb = RGBColor(0x7B, 0x4F, 0x00)
        shade_paragraph(p, "FFF3CD")

    # Caption
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run(f"Rysunek {key}. {title}")
    r.italic = True
    r.font.size = Pt(9.5)
    r.font.color.rgb = RGBColor(0x44, 0x44, 0x44)
    cap.paragraph_format.space_after = Pt(10)


# ── Table builder ──────────────────────────────────────────────────────────────
def build_table(doc, rows):
    if not rows:
        return
    n_cols = max(len(r) for r in rows)
    t = doc.add_table(rows=len(rows), cols=n_cols)
    t.style = "Table Grid"

    header_bg = "1E3A5F"
    for r_i, row in enumerate(rows):
        for c_i, cell_text in enumerate(row):
            if c_i >= n_cols:
                break
            cell = t.cell(r_i, c_i)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(2)
            add_inline(p, cell_text, base_bold=(r_i == 0))
            if r_i == 0:
                for run in p.runs:
                    run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                tc_pr = cell._tc.get_or_add_tcPr()
                shd = OxmlElement("w:shd")
                shd.set(qn("w:val"),   "clear")
                shd.set(qn("w:color"), "auto")
                shd.set(qn("w:fill"),  header_bg)
                tc_pr.append(shd)

    doc.add_paragraph().paragraph_format.space_after = Pt(4)


# ── Key extraction from image blockquote line ──────────────────────────────────
_KEY_RE   = re.compile(r"\[OBRAZ[^\[]*?([A-Z]?\d+)\s*:")
_TITLE_RE = re.compile(r"[A-Z]?\d+\s*:\s*([^\]]+)\]")

def parse_image_line(line: str):
    km = _KEY_RE.search(line)
    tm = _TITLE_RE.search(line)
    key   = km.group(1) if km else "?"
    title = tm.group(1).strip() if tm else ""
    return key, title


# ── Is a table separator row ───────────────────────────────────────────────────
def is_sep_row(cells):
    return all(re.fullmatch(r"[-:| ]+", c.replace(" ", "")) for c in cells if c)


# ── Main processor ─────────────────────────────────────────────────────────────
def process(doc, md_text: str):
    lines = md_text.splitlines()
    n = len(lines)
    i = 0

    while i < n:
        raw  = lines[i]
        line = raw.strip()

        # ── empty line
        if not line:
            i += 1
            continue

        # ── horizontal rule
        if re.fullmatch(r"[-*_]{3,}", line):
            doc.add_paragraph().paragraph_format.space_after = Pt(2)
            i += 1
            continue

        # ── fenced code block
        if line.startswith("```"):
            code_lines = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            if code_lines:
                p = doc.add_paragraph()
                run = p.add_run("\n".join(code_lines))
                run.font.name = "Courier New"
                run.font.size = Pt(9)
                p.paragraph_format.left_indent  = Cm(1)
                p.paragraph_format.space_after  = Pt(8)
                shade_paragraph(p, "F0F0F0")
            continue

        # ── headings
        if line.startswith("#### "):
            doc.add_heading(line[5:], level=3); i += 1; continue
        if line.startswith("### "):
            doc.add_heading(line[4:], level=2); i += 1; continue
        if line.startswith("## "):
            doc.add_heading(line[3:], level=1); i += 1; continue
        if line.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(line[2:])
            r.bold = True; r.font.size = Pt(20)
            r.font.color.rgb = RGBColor(0x1E, 0x3A, 0x5F)
            p.paragraph_format.space_after = Pt(6)
            i += 1; continue

        # ── markdown table
        if line.startswith("|"):
            table_rows = []
            while i < n and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().split("|")[1:-1]]
                if not is_sep_row(cells):
                    table_rows.append(cells)
                i += 1
            build_table(doc, table_rows)
            continue

        # ── image blockquote  > **[OBRAZ N: ...]**
        if line.startswith("> **[OBRAZ"):
            key, title = parse_image_line(line)
            desc_parts = []
            i += 1
            while i < n and lines[i].strip().startswith(">"):
                desc = lines[i].strip().lstrip(">").strip().strip("*")
                if desc:
                    desc_parts.append(desc)
                i += 1
            insert_image(doc, key, title, " ".join(desc_parts))
            continue

        # ── regular blockquote  > text  (citations, etc.)
        if line.startswith("> "):
            content = line[2:]
            p = doc.add_paragraph()
            p.paragraph_format.left_indent  = Cm(1.2)
            p.paragraph_format.right_indent = Cm(0.5)
            p.paragraph_format.space_after  = Pt(8)
            shade_paragraph(p, "EFF6FF")
            add_inline(p, content)
            i += 1; continue

        # ── bullet list
        if line.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            add_inline(p, line[2:])
            i += 1; continue

        # ── numbered list
        m = re.match(r"^(\d+)\.\s+(.+)", line)
        if m:
            p = doc.add_paragraph(style="List Number")
            add_inline(p, m.group(2))
            i += 1; continue

        # ── regular paragraph
        p = doc.add_paragraph()
        add_inline(p, line)
        i += 1


# ── Entry point ────────────────────────────────────────────────────────────────
def main():
    print(f"Reading  {MD_FILE.relative_to(ROOT)}")
    md_text = MD_FILE.read_text(encoding="utf-8")

    print("Building document...")
    doc = setup_doc()
    process(doc, md_text)

    doc.save(OUT)
    print(f"Saved    {OUT.relative_to(ROOT)}")

    available = sum(
        1 for k, f in IMAGE_MAP.items()
        if f and (IMAGES / f).exists()
    )
    manual = sum(1 for f in IMAGE_MAP.values() if f is None)
    print(f"\nImages:  {available} inserted  |  {manual} placeholders (insert manually)")


if __name__ == "__main__":
    main()
