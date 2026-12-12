"""
Build formatted DOCX and PDF versions of IMPLEMENTATION_AND_RESEARCH_PAPER.md
with embedded research figures from deliverables/figures/.
"""

import re
from pathlib import Path
from xml.sax.saxutils import escape

import docx
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Preformatted, Spacer, Table, TableStyle, Image as RLImage, HRFlowable
)

DELIV_DIR = Path(__file__).resolve().parent.parent / "deliverables"
MD_PATH = DELIV_DIR / "IMPLEMENTATION_AND_RESEARCH_PAPER.md"
DOCX_PATH = DELIV_DIR / "AI_Sports_Performance_Assessment_Research_Paper.docx"
PDF_PATH = DELIV_DIR / "AI_Sports_Performance_Assessment_Research_Paper.pdf"


def clean_latex(text: str) -> str:
    text = text.replace(r"\$", "$")
    replacements = {
        r"$$\theta_{ABC} = \arccos\left(\frac{\vec{BA} \cdot \vec{BC}}{|\vec{BA}||\vec{BC}|}\right) \qquad (1)$$":
            "Equation (1):  θ_ABC = arccos( (BA · BC) / (|BA| |BC|) )",
        r"$$\mathbf{r}_{\text{COM}} = \frac{1}{4}\sum_{i \in \{L\text{-hip}, R\text{-hip}, L\text{-shoulder}, R\text{-shoulder}\}} \mathbf{r}_i \qquad (2)$$":
            "Equation (2):  r_COM = (1/4) Σ r_i   for i ∈ {L-hip, R-hip, L-shoulder, R-shoulder}",
        r"$$\alpha_{\text{takeoff}} = \arctan2(-v_y, |v_x|) \qquad (3)$$":
            "Equation (3):  α_takeoff = arctan2( −v_y , |v_x| )",
        r"$$\text{MAE} = \frac{1}{n}\sum_{i=1}^{n} |y_i - \hat{y}_i| \quad (\text{meters}) \qquad (4)$$":
            "Equation (4):  MAE = (1/n) Σ |y_i − ŷ_i|   (meters)",
        r"$$\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n} (y_i - \hat{y}_i)^2} \quad (\text{meters}) \qquad (5)$$":
            "Equation (5):  RMSE = sqrt( (1/n) Σ (y_i − ŷ_i)² )   (meters)",
        r"$$R^2 = 1 - \frac{\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2} \quad (\text{dimensionless}) \qquad (6)$$":
            "Equation (6):  R² = 1 − Σ(y_i − ŷ_i)² / Σ(y_i − ȳ)²   (dimensionless)",
        r"$$\text{MAPE} = \frac{100}{n}\sum_{i=1}^{n}\left|\frac{y_i - \hat{y}_i}{y_i}\right| \quad (\%) \qquad (7)$$":
            "Equation (7):  MAPE = (100/n) Σ |(y_i − ŷ_i) / y_i|   (%)",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    text = text.replace("$R^2$", "R²")
    return text


def build_docx(md_text: str, out_path: Path = DOCX_PATH):
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.85)
        sec.bottom_margin = Inches(0.85)
        sec.left_margin = Inches(0.85)
        sec.right_margin = Inches(0.85)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor(30, 41, 59)

    lines = clean_latex(md_text).splitlines()
    i, n = 0, len(lines)
    while i < n:
        s = lines[i].strip()
        if not s or re.match(r"^-{3,}$", s):
            i += 1
            continue

        # Fenced code block
        if s.startswith("```"):
            code_lines = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            if i < n:
                i += 1
            if code_lines:
                p = doc.add_paragraph()
                r = p.add_run("\n".join(code_lines))
                r.font.name = "Consolas"
                r.font.size = Pt(8.5)
                r.font.color.rgb = RGBColor(15, 23, 42)
            continue

        # Blockquote
        if s.startswith(">"):
            q_parts = []
            while i < n and lines[i].strip().startswith(">"):
                q_parts.append(lines[i].strip().lstrip(">").strip())
                i += 1
            p = doc.add_paragraph(re.sub(r"\*\*(.+?)\*\*", r"\1", " ".join(q_parts)).replace("`", ""))
            p.paragraph_format.left_indent = Inches(0.25)
            for r in p.runs:
                r.italic = True
                r.font.color.rgb = RGBColor(30, 58, 138)
            continue

        # Image ![caption](path)

        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", s)
        if m_img:
            cap, rel = m_img.group(1), m_img.group(2)
            img_path = DELIV_DIR / rel
            if img_path.exists():
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.add_run().add_picture(str(img_path), width=Inches(6.3))
                pc = doc.add_paragraph()
                pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
                rc = pc.add_run(cap)
                rc.italic = True
                rc.font.size = Pt(9)
                rc.font.color.rgb = RGBColor(71, 85, 105)
            i += 1
            continue

        # Table
        if s.startswith("|") and i + 1 < n and lines[i + 1].strip().startswith("|"):
            tbl_rows = []
            while i < n and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not (len(tbl_rows) == 1 and all(re.match(r"^:?-{2,}:?$", c) for c in cells if c)):
                    tbl_rows.append(cells)
                i += 1
            if tbl_rows:
                ncols = max(len(r) for r in tbl_rows)
                t = doc.add_table(rows=len(tbl_rows), cols=ncols)
                t.style = "Table Grid"
                for r_i, row in enumerate(tbl_rows):
                    for c_i in range(ncols):
                        val = row[c_i] if c_i < len(row) else ""
                        val = re.sub(r"\*\*(.+?)\*\*", r"\1", val).replace("`", "")
                        cell = t.cell(r_i, c_i)
                        cell.text = val
                        for p in cell.paragraphs:
                            for run in p.runs:
                                run.font.size = Pt(8.5)
                                if r_i == 0:
                                    run.bold = True
                                    run.font.color.rgb = RGBColor(255, 255, 255)
                        if r_i == 0:
                            tcPr = cell._tc.get_or_add_tcPr()
                            tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="1E3A8A"/>'))
                doc.add_paragraph()
            continue

        # Headings
        m_h = re.match(r"^(#{1,3})\s+(.+)$", s)
        if m_h:
            lvl = len(m_h.group(1))
            txt = re.sub(r"`([^`]+)`", r"\1", m_h.group(2))
            p = doc.add_heading(txt, level=min(lvl, 3))
            i += 1
            continue

        # List item
        m_li = re.match(r"^([-*]|\d+\.)\s+(.+)$", s)
        if m_li:
            txt = re.sub(r"\*\*(.+?)\*\*", r"\1", m_li.group(2)).replace("`", "")
            style_name = "List Bullet" if m_li.group(1) in ("-", "*") else "List Number"
            doc.add_paragraph(txt, style=style_name)
            i += 1
            continue

        # Paragraph
        txt = re.sub(r"\*\*(.+?)\*\*", r"\1", s).replace("`", "")
        doc.add_paragraph(txt)
        i += 1

    doc.save(str(out_path))
    print(f"Generated DOCX: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def register_fonts():
    fonts_dir = Path(r"C:\Windows\Fonts")
    cals = [("DocSans", fonts_dir / "calibri.ttf"), ("DocSans-Bold", fonts_dir / "calibrib.ttf"),
            ("DocSans-Italic", fonts_dir / "calibrii.ttf"), ("DocMono", fonts_dir / "consola.ttf")]
    if all(p.exists() for _, p in cals):
        for name, p in cals:
            pdfmetrics.registerFont(TTFont(name, str(p)))
        pdfmetrics.registerFontFamily("DocSans", normal="DocSans", bold="DocSans-Bold", italic="DocSans-Italic", boldItalic="DocSans-Bold")
        return "DocSans", "DocSans-Bold", "DocMono"
    return "Helvetica", "Helvetica-Bold", "Courier"


def inline_rl(text: str, mono_font: str) -> str:
    tokens = []
    def _save(m):
        tokens.append(f'<font name="{mono_font}" size="8.5">{escape(m.group(1))}</font>')
        return f"\x00C{len(tokens)-1}\x00"
    text = re.sub(r"`([^`]+)`", _save, text)
    text = escape(text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<i>\1</i>", text)
    for idx, tok in enumerate(tokens):
        text = text.replace(f"\x00C{idx}\x00", tok)
    return text


def build_pdf(md_text: str, out_path: Path = PDF_PATH):
    f_reg, f_bold, f_mono = register_fonts()
    base = getSampleStyleSheet()
    styles = {
        "h1": ParagraphStyle("H1", parent=base["Normal"], fontName=f_bold, fontSize=15.5, leading=19, textColor=colors.HexColor("#0f172a"), spaceAfter=8, keepWithNext=True),
        "h2": ParagraphStyle("H2", parent=base["Normal"], fontName=f_bold, fontSize=12, leading=15, textColor=colors.HexColor("#1e3a8a"), spaceBefore=10, spaceAfter=4, keepWithNext=True),
        "h3": ParagraphStyle("H3", parent=base["Normal"], fontName=f_bold, fontSize=10.5, leading=13.5, textColor=colors.HexColor("#1e40af"), spaceBefore=6, spaceAfter=3, keepWithNext=True),
        "body": ParagraphStyle("Body", parent=base["Normal"], fontName=f_reg, fontSize=9.6, leading=13.5, textColor=colors.HexColor("#1e293b"), spaceAfter=5, alignment=TA_LEFT),
        "bullet": ParagraphStyle("Bul", parent=base["Normal"], fontName=f_reg, fontSize=9.5, leading=13, leftIndent=14, firstLineIndent=-10, spaceAfter=3),
        "quote": ParagraphStyle("Quote", parent=base["Normal"], fontName=f_reg, fontSize=9.2, leading=13, leftIndent=10, rightIndent=8, textColor=colors.HexColor("#1e3a8a"), backColor=colors.HexColor("#eff6ff"), borderPadding=6, spaceBefore=3, spaceAfter=6),
        "code": ParagraphStyle("Code", parent=base["Normal"], fontName=f_mono, fontSize=7.8, leading=10.5, textColor=colors.HexColor("#0f172a"), leftIndent=6, spaceBefore=3, spaceAfter=5),
        "th": ParagraphStyle("TH", parent=base["Normal"], fontName=f_bold, fontSize=8.2, leading=10.5, textColor=colors.white),
        "td": ParagraphStyle("TD", parent=base["Normal"], fontName=f_reg, fontSize=8.1, leading=10.5, textColor=colors.HexColor("#1e293b")),
        "cap": ParagraphStyle("Cap", parent=base["Normal"], fontName=f_reg, fontSize=8.5, leading=11, textColor=colors.HexColor("#475569"), alignment=1, spaceAfter=6),
    }

    doc = SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=16*mm, rightMargin=16*mm, topMargin=16*mm, bottomMargin=16*mm)
    avail_w = A4[0] - 32*mm
    story = []

    lines = clean_latex(md_text).splitlines()
    i, n = 0, len(lines)
    while i < n:
        s = lines[i].strip()
        if not s:
            i += 1
            continue
        if re.match(r"^-{3,}$", s):
            story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#cbd5e1"), spaceBefore=3, spaceAfter=5))
            i += 1
            continue

        if s.startswith("```"):
            code_lines = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            if i < n:
                i += 1
            if code_lines:
                story.append(Preformatted("\n".join(code_lines), styles["code"]))
                story.append(Spacer(1, 3))
            continue

        if s.startswith(">"):
            q_parts = []
            while i < n and lines[i].strip().startswith(">"):
                q_parts.append(lines[i].strip().lstrip(">").strip())
                i += 1
            story.append(Paragraph(inline_rl(" ".join(q_parts), f_mono), styles["quote"]))
            continue

        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", s)
        if m_img:
            cap, rel = m_img.group(1), m_img.group(2)
            img_path = DELIV_DIR / rel
            if img_path.exists():
                im = RLImage(str(img_path))
                aspect = im.imageHeight / float(im.imageWidth)
                w = min(avail_w, 165*mm)
                im.drawWidth = w
                im.drawHeight = w * aspect
                story.append(Spacer(1, 4))
                story.append(im)
                story.append(Paragraph(f"<i>{escape(cap)}</i>", styles["cap"]))
            i += 1
            continue

        if s.startswith("|") and i + 1 < n and lines[i + 1].strip().startswith("|"):
            tbl_rows = []
            while i < n and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not (len(tbl_rows) == 1 and all(re.match(r"^:?-{2,}:?$", c) for c in cells if c)):
                    tbl_rows.append(cells)
                i += 1
            if tbl_rows:
                ncols = max(len(r) for r in tbl_rows)
                for r in tbl_rows:
                    while len(r) < ncols:
                        r.append("")
                lens = [max(9, min(max(len(re.sub(r"[`*]", "", r[c])) for r in tbl_rows), 42)) for c in range(ncols)]
                widths = [avail_w * (l / sum(lens)) for l in lens]
                data = [[Paragraph(inline_rl(c, f_mono), styles["th"] if r_i == 0 else styles["td"]) for c in r] for r_i, r in enumerate(tbl_rows)]
                t = Table(data, colWidths=widths, repeatRows=1)
                cmds = [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ]
                for r_i in range(1, len(data)):
                    if r_i % 2 == 0:
                        cmds.append(("BACKGROUND", (0, r_i), (-1, r_i), colors.HexColor("#f8fafc")))
                t.setStyle(TableStyle(cmds))
                story.append(t)
                story.append(Spacer(1, 5))
            continue

        m_h = re.match(r"^(#{1,3})\s+(.+)$", s)
        if m_h:
            lvl = len(m_h.group(1))
            story.append(Paragraph(inline_rl(m_h.group(2), f_mono), styles[f"h{lvl}"]))
            i += 1
            continue

        m_li = re.match(r"^([-*]|\d+\.)\s+(.+)$", s)
        if m_li:
            mk = "•" if m_li.group(1) in ("-", "*") else m_li.group(1)
            story.append(Paragraph(f"{mk} {inline_rl(m_li.group(2), f_mono)}", styles["bullet"]))
            i += 1
            continue

        story.append(Paragraph(inline_rl(s, f_mono), styles["body"]))
        i += 1

    def page_num(canvas, doc_obj):
        canvas.saveState()
        canvas.setFont(f_reg, 8)
        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawRightString(A4[0] - 16*mm, 10*mm, f"Page {doc_obj.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=page_num, onLaterPages=page_num)
    print(f"Generated PDF: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Build DOCX and PDF from Markdown report")
    parser.add_argument("--input", type=Path, default=MD_PATH)
    parser.add_argument("--docx", type=Path, default=DOCX_PATH)
    parser.add_argument("--pdf", type=Path, default=PDF_PATH)
    args = parser.parse_args()

    text = args.input.read_text(encoding="utf-8")
    build_docx(text, args.docx)
    build_pdf(text, args.pdf)

