"""
Complete build script for generating:
1. sports_talent_assessment_implementation_paper.docx (with embedded figures & photos)
2. sports_talent_assessment_implementation_paper.pdf (via Word COM automation)
"""
import os
import re
import sys
from pathlib import Path
import docx
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls
import win32com.client

FIG_DIR = Path("implementation-paper/figures")

def set_cell_background(cell, fill_hex):
    """Set background color of a table cell."""
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)

def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    """Set inner padding for a table cell in dxa (1 pt = 20 dxa)."""
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        f'</w:tcMar>'
    )
    tcPr.append(tcMar)

def add_figure(doc, img_path, caption_text, width=Inches(6.2)):
    """Add centered image and stylized caption."""
    p_img = doc.add_paragraph()
    p_img.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(12)
    p_img.paragraph_format.space_after = Pt(4)
    run_img = p_img.add_run()
    run_img.add_picture(str(img_path), width=width)

    p_cap = doc.add_paragraph()
    p_cap.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(2)
    p_cap.paragraph_format.space_after = Pt(14)
    r_cap = p_cap.add_run(caption_text)
    r_cap.font.name = "Arial"
    r_cap.font.size = Pt(9.5)
    r_cap.font.italic = True
    r_cap.font.color.rgb = RGBColor(71, 85, 105)

def build_paper():
    md_path = Path("implementation-paper/sports_talent_assessment_implementation_paper.md")
    with open(md_path, "r", encoding="utf-8") as f:
        md_text = f.read()

    doc = Document()

    # Configure Margins (Normal 1 inch)
    for section in doc.sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)

        # Header
        header = section.header
        hp = header.paragraphs[0]
        hp.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hrun = hp.add_run("Democratizing Sports Talent Assessment — B.Tech Capstone Paper")
        hrun.font.name = "Calibri"
        hrun.font.size = Pt(8.5)
        hrun.font.color.rgb = RGBColor(148, 163, 184)

        # Footer
        footer = section.footer
        fp = footer.paragraphs[0]
        fp.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        frun = fp.add_run("Department of Computer Science and Business Systems (CSBS)")
        frun.font.name = "Calibri"
        frun.font.size = Pt(8.5)
        frun.font.color.rgb = RGBColor(148, 163, 184)

    # Base Styles
    style_normal = doc.styles['Normal']
    style_normal.font.name = 'Calibri'
    style_normal.font.size = Pt(11)
    style_normal.font.color.rgb = RGBColor(34, 34, 34)
    style_normal.paragraph_format.line_spacing = 1.15
    style_normal.paragraph_format.space_after = Pt(6)

    # Title & Metadata
    title_p = doc.add_paragraph()
    title_p.paragraph_format.space_before = Pt(24)
    title_p.paragraph_format.space_after = Pt(12)
    title_p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_t = title_p.add_run(
        "Democratizing Sports Talent Assessment:\n"
        "Design and Implementation of a Computer Vision-Based "
        "Sports Performance Monitoring and Analytics System"
    )
    run_t.font.name = 'Arial'
    run_t.font.size = Pt(20)
    run_t.font.bold = True
    run_t.font.color.rgb = RGBColor(16, 37, 66)

    meta_p = doc.add_paragraph()
    meta_p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta_p.paragraph_format.space_after = Pt(24)
    
    meta_runs = [
        ("Project Implementation Paper\n", True, 12, RGBColor(70, 70, 70)),
        ("Bachelor of Technology (B.Tech) Capstone Project\n", False, 11, RGBColor(90, 90, 90)),
        ("Discipline: Computer Science and Business Systems (CSBS) | Academic Year: 2025–2026\n", False, 10, RGBColor(110, 110, 110)),
        ("GitHub Repository: https://github.com/chinmay4411/Democratizing-Sports-Talent-Assessment\n\n", False, 9.5, RGBColor(0, 102, 204)),
        ("Author / Candidate: ", True, 10.5, RGBColor(50, 50, 50)),
        ("[Author Name Placeholder]    |    ", False, 10.5, RGBColor(50, 50, 50)),
        ("Guide / Supervisor: ", True, 10.5, RGBColor(50, 50, 50)),
        ("[Guide Name Placeholder]\n", False, 10.5, RGBColor(50, 50, 50)),
        ("Department of Computer Science and Business Systems\n[Institution Name Placeholder]", False, 10.5, RGBColor(70, 70, 70))
    ]
    for text, bold, sz, color in meta_runs:
        r = meta_p.add_run(text)
        r.font.name = 'Calibri'
        r.font.bold = bold
        r.font.size = Pt(sz)
        r.font.color.rgb = color

    doc.add_page_break()

    # Track figures inserted to avoid duplication
    inserted_figs = set()

    lines = md_text.splitlines()
    in_code_block = False
    code_lines = []
    in_table = False
    table_rows = []

    i = 0
    while i < len(lines):
        line = lines[i]

        # Check for Section Insertion of Figures
        if "### 2.4 Project Motivation and Scope" in line and "fig1" not in inserted_figs:
            p = doc.add_paragraph()
            _parse_inline(p, line)
            i += 1
            # Add next paragraph
            while i < len(lines) and lines[i].strip() and not lines[i].startswith("#"):
                p = doc.add_paragraph()
                _parse_inline(p, lines[i])
                i += 1
            # Insert Figure 1
            fig1_path = FIG_DIR / "fig1_long_jump_pose_cv.jpg"
            if fig1_path.exists():
                add_figure(doc, fig1_path, "Figure 1: High-speed athletic photograph showing real-time 33-point computer vision skeletal pose estimation during long jump takeoff plant with instantaneous joint angles and approach speed telemetry.")
                inserted_figs.add("fig1")
            continue

        if "### 7.1 Layer Responsibilities and Interfaces" in line and "fig4" not in inserted_figs:
            p = doc.add_paragraph()
            _parse_inline(p, line)
            i += 1
            while i < len(lines) and lines[i].strip() and not lines[i].startswith("#"):
                p = doc.add_paragraph()
                _parse_inline(p, lines[i])
                i += 1
            # Insert Figure 4
            fig4_path = FIG_DIR / "fig4_system_architecture.png"
            if fig4_path.exists():
                add_figure(doc, fig4_path, "Figure 4: Multi-tier system architecture block diagram showing Presentation, Camera Acquisition, Dual API Gateways (Flask & FastAPI), AI/ML Processing, and Persistence Layer.")
                inserted_figs.add("fig4")
            continue

        if "### 9.4 AI and Computer Vision Implementation" in line and "fig2" not in inserted_figs:
            p = doc.add_paragraph()
            _parse_inline(p, line)
            i += 1
            while i < len(lines) and lines[i].strip() and not lines[i].startswith("#"):
                p = doc.add_paragraph()
                _parse_inline(p, lines[i])
                i += 1
            # Insert Figure 2
            fig2_path = FIG_DIR / "fig2_high_jump_pose_cv.jpg"
            if fig2_path.exists():
                add_figure(doc, fig2_path, "Figure 2: Computer vision skeletal tracking during high jump Fosbury Flop bar clearance, capturing back arch angle (142°) and vertical velocity telemetry (3.8 m/s).")
                inserted_figs.add("fig2")
            continue

        if "### 9.5 Sports Analytics and Feedback Engine" in line and "fig5" not in inserted_figs:
            p = doc.add_paragraph()
            _parse_inline(p, line)
            i += 1
            while i < len(lines) and lines[i].strip() and not lines[i].startswith("#"):
                p = doc.add_paragraph()
                _parse_inline(p, lines[i])
                i += 1
            # Insert Figure 5 & 6
            fig5_path = FIG_DIR / "fig5_com_flight_parabola.png"
            if fig5_path.exists():
                add_figure(doc, fig5_path, "Figure 5: Ballistic Center-of-Mass (COM) flight trajectory parabola curve with takeoff, peak elevation, and sand touchdown phase segmentation.")
                inserted_figs.add("fig5")
            fig6_path = FIG_DIR / "fig6_biomechanical_radar.png"
            if fig6_path.exists():
                add_figure(doc, fig6_path, "Figure 6: Multi-axis 6-feature biomechanical balance radar comparing athlete technique against world-class and collegiate baselines.", width=Inches(5.5))
                inserted_figs.add("fig6")
            continue

        if "### 9.6 Database Relational Implementation" in line and "fig9" not in inserted_figs:
            p = doc.add_paragraph()
            _parse_inline(p, line)
            i += 1
            while i < len(lines) and lines[i].strip() and not lines[i].startswith("#"):
                p = doc.add_paragraph()
                _parse_inline(p, lines[i])
                i += 1
            # Insert Figure 9
            fig9_path = FIG_DIR / "fig9_database_erd.png"
            if fig9_path.exists():
                add_figure(doc, fig9_path, "Figure 9: Relational database Entity-Relationship Diagram (ERD) detailing entities, primary keys, foreign keys, and cardinalities.")
                inserted_figs.add("fig9")
            continue

        if "## Section 10: Dashboard and User Interface" in line and "fig3" not in inserted_figs:
            h = doc.add_heading(level=1)
            h.paragraph_format.space_before = Pt(16)
            h.paragraph_format.space_after = Pt(6)
            h.paragraph_format.keep_with_next = True
            r = h.add_run(line[2:].strip())
            r.font.name = "Arial"
            r.font.size = Pt(16)
            r.font.bold = True
            r.font.color.rgb = RGBColor(16, 37, 66)
            i += 1

            fig3_path = FIG_DIR / "fig3_dashboard_live_telemetry.jpg"
            if fig3_path.exists():
                add_figure(doc, fig3_path, "Figure 3: Professional sports analytics dashboard interface (BIOMEX PRO) displaying live camera monitoring, joint kinematics HUD, COM flight trajectory, and master technique score banner.")
                inserted_figs.add("fig3")
            continue

        if "## Section 11: Algorithms and Methodology" in line and "fig7" not in inserted_figs:
            h = doc.add_heading(level=1)
            h.paragraph_format.space_before = Pt(16)
            h.paragraph_format.space_after = Pt(6)
            h.paragraph_format.keep_with_next = True
            r = h.add_run(line[2:].strip())
            r.font.name = "Arial"
            r.font.size = Pt(16)
            r.font.bold = True
            r.font.color.rgb = RGBColor(16, 37, 66)
            i += 1

            fig7_path = FIG_DIR / "fig7_stacking_ensemble.png"
            if fig7_path.exists():
                add_figure(doc, fig7_path, "Figure 7: Stacking Ensemble Regressor architecture combining Level-0 Base Learners (XGBoost, GradientBoosting) and Level-1 Meta-Learner (Ridge regression).")
                inserted_figs.add("fig7")
            fig8_path = FIG_DIR / "fig8_athlete_performance_net.png"
            if fig8_path.exists():
                add_figure(doc, fig8_path, "Figure 8: PyTorch AthletePerformanceNet dual-branch deep neural architecture fusing 3D pose sequences (TCN + BiLSTM) with engineered physics vectors.")
                inserted_figs.add("fig8")
            continue

        if "## Section 14: Results and Discussion" in line and "fig10" not in inserted_figs:
            h = doc.add_heading(level=1)
            h.paragraph_format.space_before = Pt(16)
            h.paragraph_format.space_after = Pt(6)
            h.paragraph_format.keep_with_next = True
            r = h.add_run(line[2:].strip())
            r.font.name = "Arial"
            r.font.size = Pt(16)
            r.font.bold = True
            r.font.color.rgb = RGBColor(16, 37, 66)
            i += 1

            fig10_path = FIG_DIR / "fig10_model_benchmarks.png"
            if fig10_path.exists():
                add_figure(doc, fig10_path, "Figure 10: Empirical performance benchmarks (R² goodness of fit and Mean Absolute Error in centimeters) across Long Jump and High Jump models.")
                inserted_figs.add("fig10")
            continue

        # Handle Code / Pseudocode Blocks (Skip Mermaid blocks in docx since we have real diagrams!)
        if line.startswith("```"):
            if in_code_block:
                in_code_block = False
                # If it was mermaid diagram code, don't write raw mermaid text since we have high-res figures!
                if not (code_lines and ("graph " in code_lines[0] or "flowchart " in code_lines[0] or "sequenceDiagram" in code_lines[0] or "erDiagram" in code_lines[0] or "classDiagram" in code_lines[0])):
                    code_text = "\n".join(code_lines)
                    table = doc.add_table(rows=1, cols=1)
                    table.alignment = WD_TABLE_ALIGNMENT.CENTER
                    cell = table.cell(0, 0)
                    cell.width = Inches(6.5)
                    set_cell_background(cell, "1E293B")
                    set_cell_margins(cell, top=100, bottom=100, left=150, right=150)
                    
                    cp = cell.paragraphs[0]
                    cp.paragraph_format.space_before = Pt(2)
                    cp.paragraph_format.space_after = Pt(2)
                    c_run = cp.add_run(code_text)
                    c_run.font.name = "Consolas"
                    c_run.font.size = Pt(8.5)
                    c_run.font.color.rgb = RGBColor(226, 232, 240)
                    doc.add_paragraph()
                code_lines = []
            else:
                in_code_block = True
                code_lines = []
            i += 1
            continue

        if in_code_block:
            code_lines.append(line)
            i += 1
            continue

        # Handle Tables
        if line.strip().startswith("|") and line.strip().endswith("|"):
            in_table = True
            table_rows.append(line)
            i += 1
            continue
        elif in_table:
            in_table = False
            content_rows = [r for r in table_rows if not re.match(r'^\s*\|(?:\s*[-:]+\s*\|)+\s*$', r)]
            if content_rows:
                parsed_cells = []
                for row_str in content_rows:
                    raw_cells = [c.strip() for c in row_str.strip().split("|")[1:-1]]
                    parsed_cells.append(raw_cells)

                if parsed_cells:
                    num_cols = len(parsed_cells[0])
                    table = doc.add_table(rows=len(parsed_cells), cols=num_cols)
                    table.alignment = WD_TABLE_ALIGNMENT.CENTER
                    table.autofit = True

                    tblPr = table._tbl.tblPr
                    tblBorders = parse_xml(
                        f'<w:tblBorders {nsdecls("w")}>'
                        f'<w:top w:val="single" w:sz="8" w:space="0" w:color="CCCCCC"/>'
                        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="CCCCCC"/>'
                        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="E5E7EB"/>'
                        f'<w:insideV w:val="none"/>'
                        f'<w:left w:val="none"/>'
                        f'<w:right w:val="none"/>'
                        f'</w:tblBorders>'
                    )
                    tblPr.append(tblBorders)

                    for r_idx, row_data in enumerate(parsed_cells):
                        is_header = (r_idx == 0)
                        for c_idx, cell_value in enumerate(row_data):
                            if c_idx < num_cols:
                                cell = table.cell(r_idx, c_idx)
                                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                                set_cell_margins(cell, top=80, bottom=80, left=100, right=100)
                                if is_header:
                                    set_cell_background(cell, "1E293B")
                                else:
                                    if r_idx % 2 == 1:
                                        set_cell_background(cell, "F8FAFC")
                                    else:
                                        set_cell_background(cell, "FFFFFF")

                                cp = cell.paragraphs[0]
                                cp.paragraph_format.space_before = Pt(2)
                                cp.paragraph_format.space_after = Pt(2)
                                clean_val = cell_value.replace("**", "").replace("*", "")
                                run = cp.add_run(clean_val)
                                run.font.name = "Arial" if is_header else "Calibri"
                                run.font.size = Pt(9 if is_header else 9)
                                if is_header:
                                    run.font.bold = True
                                    run.font.color.rgb = RGBColor(255, 255, 255)
                                else:
                                    run.font.color.rgb = RGBColor(30, 41, 59)
                    doc.add_paragraph()
            table_rows = []

        # Headings
        if line.startswith("# "):
            h = doc.add_heading(level=1)
            h.paragraph_format.space_before = Pt(16)
            h.paragraph_format.space_after = Pt(6)
            h.paragraph_format.keep_with_next = True
            r = h.add_run(line[2:].strip())
            r.font.name = "Arial"
            r.font.size = Pt(16)
            r.font.bold = True
            r.font.color.rgb = RGBColor(16, 37, 66)
            i += 1
            continue

        if line.startswith("## "):
            h = doc.add_heading(level=2)
            h.paragraph_format.space_before = Pt(14)
            h.paragraph_format.space_after = Pt(4)
            h.paragraph_format.keep_with_next = True
            r = h.add_run(line[3:].strip())
            r.font.name = "Arial"
            r.font.size = Pt(13.5)
            r.font.bold = True
            r.font.color.rgb = RGBColor(15, 76, 129)
            i += 1
            continue

        if line.startswith("### "):
            h = doc.add_heading(level=3)
            h.paragraph_format.space_before = Pt(10)
            h.paragraph_format.space_after = Pt(2)
            h.paragraph_format.keep_with_next = True
            r = h.add_run(line[4:].strip())
            r.font.name = "Arial"
            r.font.size = Pt(11.5)
            r.font.bold = True
            r.font.color.rgb = RGBColor(30, 58, 95)
            i += 1
            continue

        # Bullet list
        if line.strip().startswith("- ") or line.strip().startswith("* "):
            p = doc.add_paragraph(style='List Bullet')
            p.paragraph_format.space_after = Pt(3)
            _parse_inline(p, line.strip()[2:])
            i += 1
            continue

        # Numbered list
        m_num = re.match(r'^\s*(\d+)\.\s+(.*)$', line)
        if m_num:
            p = doc.add_paragraph(style='List Number')
            p.paragraph_format.space_after = Pt(3)
            _parse_inline(p, m_num.group(2))
            i += 1
            continue

        # Blank line
        if not line.strip():
            i += 1
            continue

        # Regular paragraph
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.15
        _parse_inline(p, line.strip())
        i += 1

    # Save Word document
    out_docx = Path("implementation-paper/sports_talent_assessment_implementation_paper.docx")
    doc.save(str(out_docx))
    print(f"[OK] Successfully built DOCX with figures: {out_docx} ({out_docx.stat().st_size} bytes)")

    # Convert to PDF using Word COM Automation
    out_pdf = Path("implementation-paper/sports_talent_assessment_implementation_paper.pdf")
    print(f"[CONVERTING] Converting {out_docx.name} to {out_pdf.name} via Microsoft Word COM...")
    
    word = win32com.client.Dispatch('Word.Application')
    word.Visible = False
    try:
        abs_docx = str(out_docx.resolve())
        abs_pdf = str(out_pdf.resolve())
        word_doc = word.Documents.Open(abs_docx)
        word_doc.SaveAs(abs_pdf, FileFormat=17) # wdFormatPDF = 17
        word_doc.Close()
        print(f"[SUCCESS] PDF successfully created: {out_pdf} ({out_pdf.stat().st_size} bytes)")
    finally:
        word.Quit()

def _parse_inline(paragraph, text):
    """Parse bold, italic, code formatting in text."""
    parts = re.split(r'(\*\*.*?\*\*)', text)
    for part in parts:
        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            run.font.bold = True
        else:
            subparts = re.split(r'(`.*?`)', part)
            for subpart in subparts:
                if subpart.startswith("`") and subpart.endswith("`"):
                    run = paragraph.add_run(subpart[1:-1])
                    run.font.name = "Consolas"
                    run.font.size = Pt(9.5)
                    run.font.color.rgb = RGBColor(180, 40, 40)
                else:
                    paragraph.add_run(subpart)

if __name__ == "__main__":
    build_paper()
