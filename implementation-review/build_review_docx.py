"""
Builder script to generate Sports_Project_Implementation_Review.docx
with executive title page, table of contents, professional typography,
tables, callout boxes, and 10 embedded high-resolution figures.
"""
import os
import sys
from pathlib import Path
import docx
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

BASE_DIR = Path("c:/code/sports-biomechanics-ai")
REVIEW_DIR = BASE_DIR / "implementation-review"
FIGURES_DIR = REVIEW_DIR / "figures"
OUTPUT_DOCX = REVIEW_DIR / "Sports_Project_Implementation_Review.docx"

# Color Palette Constants
COLOR_PRIMARY_NAVY = RGBColor(15, 23, 42)      # #0F172A
COLOR_SECONDARY_BLUE = RGBColor(14, 116, 144)   # #0E7490 (Teal/Ocean)
COLOR_ACCENT_BLUE = RGBColor(37, 99, 235)       # #2563EB
COLOR_TEXT_DARK = RGBColor(30, 41, 59)          # #1E293B
COLOR_TEXT_MUTED = RGBColor(100, 116, 139)      # #64748B
HEX_NAVY = "0F172A"
HEX_LIGHT_BG = "F8FAFC"
HEX_ALT_ROW = "F1F5F9"
HEX_BORDER = "CBD5E1"
HEX_ACCENT = "0284C7"
HEX_SUCCESS = "16A34A"


def set_cell_background(cell, fill_hex):
    """Set shading color for a table cell."""
    tc_pr = cell._element.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tc_pr.append(shd)


def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    """Set inner cell padding in twips (1/20 of a pt)."""
    tc_pr = cell._element.get_or_add_tcPr()
    tc_mar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        f'</w:tcMar>'
    )
    tc_pr.append(tc_mar)


def add_callout_box(doc, text, title="KEY ARCHITECTURAL INSIGHT", border_hex=HEX_ACCENT, bg_hex=HEX_LIGHT_BG):
    """Create a shaded callout box with a colored left accent border."""
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_cell_background(cell, bg_hex)
    set_cell_margins(cell, top=140, bottom=140, left=200, right=200)

    # Left accent border
    tc_pr = cell._element.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:top w:val="none"/>'
        f'<w:left w:val="single" w:sz="36" w:space="0" w:color="{border_hex}"/>'
        f'<w:bottom w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'</w:tcBorders>'
    )
    tc_pr.append(borders)

    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    run_title = p.add_run(f"■ {title}\n")
    run_title.bold = True
    run_title.font.name = "Arial"
    run_title.font.size = Pt(10)
    run_title.font.color.rgb = COLOR_SECONDARY_BLUE

    run_text = p.add_run(text)
    run_text.font.name = "Arial"
    run_text.font.size = Pt(9.5)
    run_text.font.color.rgb = COLOR_TEXT_DARK

    p_after = doc.add_paragraph()
    p_after.paragraph_format.space_before = Pt(0)
    p_after.paragraph_format.space_after = Pt(4)


def add_figure_with_caption(doc, image_path, caption, width_in=6.0):
    """Embed an image with centered caption."""
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(10)
    p_img.paragraph_format.space_after = Pt(4)
    p_img.paragraph_format.keep_with_next = True

    if Path(image_path).exists():
        run = p_img.add_run()
        run.add_picture(str(image_path), width=Inches(width_in))
    else:
        run = p_img.add_run(f"[Diagram Image: {Path(image_path).name}]")
        run.bold = True
        run.font.color.rgb = COLOR_TEXT_MUTED

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(2)
    p_cap.paragraph_format.space_after = Pt(12)
    run_cap = p_cap.add_run(caption)
    run_cap.italic = True
    run_cap.font.name = "Arial"
    run_cap.font.size = Pt(9.0)
    run_cap.font.color.rgb = COLOR_TEXT_MUTED


def build_document():
    print("Initializing Document...")
    doc = Document()

    # Configure Margins (0.8 inches all around)
    for section in doc.sections:
        section.top_margin = Inches(0.8)
        section.bottom_margin = Inches(0.8)
        section.left_margin = Inches(0.85)
        section.right_margin = Inches(0.85)
        section.header_distance = Inches(0.4)
        section.footer_distance = Inches(0.4)

        # Header
        header = section.header
        p_hdr = header.paragraphs[0]
        p_hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r_hdr = p_hdr.add_run("Democratizing Sports Talent Assessment | System Architecture Review")
        r_hdr.font.name = "Arial"
        r_hdr.font.size = Pt(8.5)
        r_hdr.font.color.rgb = COLOR_TEXT_MUTED

        # Footer
        footer = section.footer
        p_ftr = footer.paragraphs[0]
        p_ftr.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        r_ftr_left = p_ftr.add_run("CONFIDENTIAL — FOR PROJECT EVALUATION & FACULTY REVIEW ONLY")
        r_ftr_left.font.name = "Arial"
        r_ftr_left.font.size = Pt(8.0)
        r_ftr_left.font.color.rgb = COLOR_TEXT_MUTED

    # ─────────────────────────────────────────────────────────────
    # COVER / TITLE PAGE
    # ─────────────────────────────────────────────────────────────
    p_pre = doc.add_paragraph()
    p_pre.paragraph_format.space_before = Pt(40)
    p_pre.paragraph_format.space_after = Pt(6)
    r_kicker = p_pre.add_run("ACADEMIC PROJECT IMPLEMENTATION & ARCHITECTURE REVIEW")
    r_kicker.bold = True
    r_kicker.font.name = "Arial"
    r_kicker.font.size = Pt(11)
    r_kicker.font.color.rgb = COLOR_SECONDARY_BLUE

    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(4)
    p_title.paragraph_format.space_after = Pt(12)
    r_title = p_title.add_run("Democratizing Sports Talent Assessment")
    r_title.bold = True
    r_title.font.name = "Arial"
    r_title.font.size = Pt(26)
    r_title.font.color.rgb = COLOR_PRIMARY_NAVY

    p_sub = doc.add_paragraph()
    p_sub.paragraph_format.space_before = Pt(0)
    p_sub.paragraph_format.space_after = Pt(28)
    r_sub = p_sub.add_run(
        "A Markerless Monocular Computer Vision and Physics-Informed Machine Learning System "
        "for Biomechanical Performance Analysis and Athletic Talent Identification"
    )
    r_sub.font.name = "Arial"
    r_sub.font.size = Pt(13)
    r_sub.font.color.rgb = COLOR_TEXT_DARK

    # Horizontal divider line via table
    divider = doc.add_table(rows=1, cols=1)
    divider.alignment = WD_TABLE_ALIGNMENT.CENTER
    d_cell = divider.cell(0, 0)
    set_cell_background(d_cell, HEX_ACCENT)
    d_cell.paragraphs[0].paragraph_format.space_before = Pt(2)
    d_cell.paragraphs[0].paragraph_format.space_after = Pt(2)
    p_div = doc.add_paragraph()
    p_div.paragraph_format.space_after = Pt(24)

    # Metadata Card Table
    meta_tbl = doc.add_table(rows=6, cols=2)
    meta_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    meta_data = [
        ("Target Sport Disciplines", "Track & Field (Long Jump & High Jump - Fosbury Flop)"),
        ("Source Code Repository", "github.com/chinmay4411/Democratizing-Sports-Talent-Assessment"),
        ("Review Target", "Faculty Guide & Department Project Evaluation Committee"),
        ("Implementation Status", "Production-Ready Core Prototype (198/198 Automated Tests Passing)"),
        ("Core AI Technologies", "MediaPipe BlazePose (33 3D Points), XGBoost+GBM Stacking, PyTorch TCN/LSTM"),
        ("Evaluation Date", "October 2026"),
    ]
    for row_idx, (k, v) in enumerate(meta_data):
        c0 = meta_tbl.cell(row_idx, 0)
        c1 = meta_tbl.cell(row_idx, 1)
        c0.width = Inches(2.2)
        c1.width = Inches(4.5)
        set_cell_margins(c0, top=60, bottom=60, left=100, right=100)
        set_cell_margins(c1, top=60, bottom=60, left=100, right=100)
        set_cell_background(c0, HEX_LIGHT_BG)
        set_cell_background(c1, "FFFFFF")

        p0 = c0.paragraphs[0]
        p0.paragraph_format.space_before = Pt(0)
        p0.paragraph_format.space_after = Pt(0)
        r0 = p0.add_run(k)
        r0.bold = True
        r0.font.name = "Arial"
        r0.font.size = Pt(9.5)
        r0.font.color.rgb = COLOR_TEXT_DARK

        p1 = c1.paragraphs[0]
        p1.paragraph_format.space_before = Pt(0)
        p1.paragraph_format.space_after = Pt(0)
        r1 = p1.add_run(v)
        r1.font.name = "Arial"
        r1.font.size = Pt(9.5)
        r1.font.color.rgb = COLOR_TEXT_DARK

    p_bot = doc.add_paragraph()
    p_bot.paragraph_format.space_before = Pt(40)
    p_bot.paragraph_format.space_after = Pt(0)
    r_bot = p_bot.add_run(
        "Notice: All architectural descriptions, algorithmic formulations, performance metrics, and component breakdowns "
        "in this document are strictly grounded in active local source code, automated test suites, and empirical model artifacts."
    )
    r_bot.font.name = "Arial"
    r_bot.font.size = Pt(8.5)
    r_bot.italic = True
    r_bot.font.color.rgb = COLOR_TEXT_MUTED

    doc.add_page_break()

    # ─────────────────────────────────────────────────────────────
    # TABLE OF CONTENTS
    # ─────────────────────────────────────────────────────────────
    h_toc = doc.add_paragraph()
    h_toc.paragraph_format.space_before = Pt(12)
    h_toc.paragraph_format.space_after = Pt(14)
    r_toc = h_toc.add_run("Table of Contents")
    r_toc.bold = True
    r_toc.font.name = "Arial"
    r_toc.font.size = Pt(18)
    r_toc.font.color.rgb = COLOR_PRIMARY_NAVY

    toc_items = [
        ("1. Project Overview", "3"),
        ("    1.1 Purpose & Problem Statement", "3"),
        ("    1.2 Core Objectives", "3"),
        ("    1.3 Technical Scope & Target Disciplines", "3"),
        ("2. Features & Capability Breakdown", "4"),
        ("    2.1 Fully Implemented Features", "4"),
        ("    2.2 Partially Implemented Features", "4"),
        ("    2.3 Planned & Roadmap Features", "4"),
        ("3. Technology Stack", "5"),
        ("    3.1 Frontend, Backend, Database & Machine Learning Stack", "5"),
        ("4. Complete System Architecture", "6"),
        ("    4.1 Multi-Tier Architecture & Component Interaction", "6"),
        ("    4.2 Service Decoupling & Gateway Layer", "6"),
        ("5. Implementation Pipelines", "7"),
        ("    5.1 Monocular Video Acquisition & Ingestion", "7"),
        ("    5.2 3D Pose Landmark Extraction Pipeline", "7"),
        ("    5.3 Biomechanical Feature Engineering & Kinematics Engine", "8"),
        ("    5.4 Machine Learning Prediction Engine", "8"),
        ("    5.5 Technique Scoring & Automated Feedback Generation", "8"),
        ("    5.6 Persistence & Analytics Visualization", "9"),
        ("6. Module Breakdown & Directory Analysis", "9"),
        ("7. System Data Flow", "10"),
        ("8. Architecture & Biomechanical Diagrams", "11"),
        ("9. Dashboard & Performance Analytics", "14"),
        ("10. Comprehensive Implementation Status Inventory", "15"),
        ("11. Limitations & Future Enhancements", "16"),
        ("12. Conclusion & Technical Readiness Assessment", "17"),
    ]

    toc_tbl = doc.add_table(rows=len(toc_items), cols=2)
    toc_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for idx, (title, page) in enumerate(toc_items):
        c0 = toc_tbl.cell(idx, 0)
        c1 = toc_tbl.cell(idx, 1)
        c0.width = Inches(5.8)
        c1.width = Inches(0.9)
        set_cell_margins(c0, top=25, bottom=25, left=40, right=40)
        set_cell_margins(c1, top=25, bottom=25, left=40, right=40)

        p0 = c0.paragraphs[0]
        p0.paragraph_format.space_before = Pt(0)
        p0.paragraph_format.space_after = Pt(0)
        r0 = p0.add_run(title)
        r0.font.name = "Arial"
        r0.font.size = Pt(9.5)
        if not title.startswith("    "):
            r0.bold = True
            r0.font.color.rgb = COLOR_PRIMARY_NAVY
        else:
            r0.font.color.rgb = COLOR_TEXT_DARK

        p1 = c1.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        p1.paragraph_format.space_before = Pt(0)
        p1.paragraph_format.space_after = Pt(0)
        r1 = p1.add_run(page)
        r1.font.name = "Arial"
        r1.font.size = Pt(9.5)
        r1.font.color.rgb = COLOR_TEXT_MUTED

    doc.add_page_break()

    # ─────────────────────────────────────────────────────────────
    # SECTION 1: PROJECT OVERVIEW
    # ─────────────────────────────────────────────────────────────
    def add_h1(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(16)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.bold = True
        run.font.name = "Arial"
        run.font.size = Pt(16)
        run.font.color.rgb = COLOR_PRIMARY_NAVY
        return p

    def add_h2(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.bold = True
        run.font.name = "Arial"
        run.font.size = Pt(12.5)
        run.font.color.rgb = COLOR_SECONDARY_BLUE
        return p

    def add_h3(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.bold = True
        run.font.name = "Arial"
        run.font.size = Pt(10.5)
        run.font.color.rgb = COLOR_TEXT_DARK
        return p

    def add_p(text, bold_prefix=None):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.line_spacing = 1.15
        if bold_prefix:
            rb = p.add_run(bold_prefix)
            rb.bold = True
            rb.font.name = "Arial"
            rb.font.size = Pt(10)
            rb.font.color.rgb = COLOR_TEXT_DARK
        r = p.add_run(text)
        r.font.name = "Arial"
        r.font.size = Pt(10)
        r.font.color.rgb = COLOR_TEXT_DARK
        return p

    add_h1("1. Project Overview")
    add_h2("1.1 Purpose & Problem Statement")
    add_p(
        "Identifying athletic talent and diagnosing technical execution in track-and-field jump events (Long Jump and High Jump) "
        "has historically required high-end motion-capture laboratories equipped with stereoscopic optical camera arrays (e.g., Vicon, Qualisys) "
        "and multi-axis ground reaction force plates. While scientifically robust, these systems cost between $50,000 and $150,000, "
        "demand dedicated indoor environments, require extensive calibration, and necessitate attaching retroreflective physical markers "
        "directly to the athlete's body, which can alter natural movement kinematics."
    )
    add_p(
        "Consequently, over 95% of grassroots athletes, school programs, and regional coaching academies lack access to objective diagnostic tools. "
        "Instead, talent scouts and coaches rely strictly on crude outcome metrics—specifically the final jump distance measured by a tape measure "
        "or the bar clearance height observed visually. Such outcome metrics fail to capture foundational kinematic determinants, such as takeoff velocity "
        "vectors, penultimate stride lowering, plant-leg knee extension torque, launch projection angles, and thoracic arch curvature. "
        "Without diagnostic kinematics, talent identification remains biased toward physically mature athletes rather than candidates possessing "
        "superior technical efficiency, leading to talent misidentification and heightened injury risk."
    )

    add_callout_box(
        doc,
        "The primary purpose of 'Democratizing Sports Talent Assessment' is to eliminate the laboratory cost barrier "
        "by delivering markerless, single-camera 3D biomechanical feedback and predictive talent evaluation using consumer webcams "
        "and smartphones.",
        title="CORE SYSTEM MISSION"
    )

    add_h2("1.2 Core Objectives")
    add_p("To overcome these challenges, this project formulates and implements five core technical objectives:")
    add_p("Extract 33 full-body anatomical keypoints in 3D space at 30+ frames per second from monocular RGB video without attaching physical markers or sensors.", bold_prefix="1. Markerless 3D Motion Extraction: ")
    add_p("Formulate mathematical representations of Center-of-Mass (COM) ballistic parabolas, segmental velocities, joint angles, and energy conversion ratios.", bold_prefix="2. Physics-Grounded Kinematics: ")
    add_p("Train machine learning regressors (Stacking Ensembles combining XGBoost and Gradient Boosting with Ridge meta-learning) and deep temporal networks (TCN + BiLSTM) to predict competition metrics from kinematics alone.", bold_prefix="3. Accurate Performance Prediction: ")
    add_p("Develop heuristic rule trees and benchmarking algorithms to convert raw angles into standardized 0–100 technique scores and prescriptive training drills.", bold_prefix="4. Actionable Coaching Feedback: ")
    add_p("Deliver a responsive, dark glassmorphic web dashboard providing live camera streaming, session recording, kinematic HUD overlays, 6-axis radar balance charts, and diagnostic reporting.", bold_prefix="5. Production-Ready Dashboard: ")

    add_h2("1.3 Technical Scope & Target Disciplines")
    add_p("The project scope is explicitly engineered for track-and-field jump events:")
    add_p("Evaluates horizontal velocity conservation during run-up, penultimate stride drop, takeoff plant angle (18°–24° target window), Knee Power Index (KPI), flight airtime, and bilateral landing stability.", bold_prefix="• Long Jump Biomechanics: ")
    add_p("Analyzes J-curve approach speed, vertical takeoff impulse (45°–55° target window), lead-knee drive acceleration, thoracic arch curvature over the bar, arm swing velocity, and mat landing mechanics.", bold_prefix="• High Jump Biomechanics (Fosbury Flop): ")

    # ─────────────────────────────────────────────────────────────
    # SECTION 2: FEATURES
    # ─────────────────────────────────────────────────────────────
    add_h1("2. Features & Capability Breakdown")
    add_p("To provide transparency for technical review, system capabilities are classified into three operational tiers based on codebase verification.")

    add_h2("2.1 Fully Implemented Features (Verified in Code & Tests)")
    add_p("Executes MediaPipe BlazePose Heavy on video streams with real-time skeletal HUD drawing, angle overlays, and performance indicators.", bold_prefix="1. Real-Time Camera Tracking (`run_camera.py`): ")
    add_p("Supports batch and single-file processing of MP4, AVI, MOV, and WebM videos up to 100MB with annotated video output rendering.", bold_prefix="2. Offline Video Processing Pipeline (`run_video.py`, `/analyze`): ")
    add_p("Calculates de Leva anthropometric Center-of-Mass, segment velocities via central finite differences, joint angles, and power indices.", bold_prefix="3. Biomechanical Kinematic Engine (`src/feature_engineering.py`): ")
    add_p("Pretrained models achieving R² = 0.8505 (Long Jump) and R² = 0.7464 (High Jump) on unseen test sets.", bold_prefix="4. Stacking Ensemble Machine Learning Models (`models/*.pkl`): ")
    add_p("PyTorch architecture integrating Temporal Convolutional Networks, Bidirectional LSTMs, and Physics-informed MLPs for sequential pose modeling.", bold_prefix="5. Deep Temporal Neural Network (`AthletePerformanceNet`): ")
    add_p("Converts kinematics into standardized 0–100 scores, letter grades (A+ through F), and collegiate percentiles.", bold_prefix="6. Technique Scoring Engine (`src/scoring_engine.py`): ")
    add_p("Heuristic expert system identifying kinematic flaws across approach, takeoff, flight, and landing, outputting corrective training drills.", bold_prefix="7. Prescriptive Feedback Engine (`src/feedback_engine.py`): ")
    add_p("7 relational tables in SQLite (`data/sports_ai.db`) managing users, profiles, assessments, metrics, and training sessions via SQLAlchemy ORM.", bold_prefix="8. Relational Persistence Layer (`src/database/models.py`): ")
    add_p("HS256 JSON Web Token issuance and verification with bcrypt password hashing in `src/database/auth.py`.", bold_prefix="9. Secure JWT Authentication: ")
    add_p("Single-page interface in `frontend/index.html` and `frontend/src/main.js` with WebRTC camera capture, video recording, and HTML5 canvas charts.", bold_prefix="10. Dark Glassmorphic Web Dashboard: ")
    add_p("198 passing automated tests in `tests/` covering API routes, database operations, feature extraction, and models in 45.09s.", bold_prefix="11. Comprehensive Automated Test Suite: ")

    add_h2("2.2 Partially Implemented Features")
    add_p("MediaPipe WebAssembly loader logic is scaffolded in `frontend/src/main.js`; by default, the client routes recorded video clips to the backend API (`/analyze`) for reliable server-side GPU/CPU processing across low-end mobile devices.", bold_prefix="1. Client-Side WebAssembly Pose Inference: ")
    add_p("Heuristic feedback rules evaluate dynamically during live streaming; coaching cues are currently rendered visually as on-screen HUD text overlays, with Web Speech API audio synthesis scaffolded for future release.", bold_prefix="2. Real-Time Auditory Coaching Cues: ")
    add_p("Pinhole monocular perspective calibration with athlete height scaling is fully functional; stereoscopic multi-camera triangulation is scaffolded for future deployment.", bold_prefix="3. Multi-Camera Stereoscopy: ")

    add_h2("2.3 Planned & Roadmap Features")
    add_p("Bluetooth Low Energy (BLE) ingestion pipeline to fuse monocular video poses with 9-axis shoe/waist IMU sensors.", bold_prefix="1. Wearable IMU Sensor Fusion: ")
    add_p("Action recognition model to automatically isolate the jump attempt from long practice video recordings.", bold_prefix="2. Automated Video Trimming: ")
    add_p("Containerized microservices (Docker/Kubernetes) separating Flask gateway and FastAPI GPU workers with PostgreSQL cloud database.", bold_prefix="3. Cloud-Synchronized Multi-Tenant Platform: ")

    # ─────────────────────────────────────────────────────────────
    # SECTION 3: TECHNOLOGY STACK
    # ─────────────────────────────────────────────────────────────
    add_h1("3. Technology Stack")
    add_p("Table 1 summarizes all active technologies utilized across the frontend, backend, computer vision, machine learning, and database layers.")

    tech_table_data = [
        ("Frontend Structure & Styling", "HTML5 & Vanilla CSS3", "Dark Glassmorphic UI, CSS Grid/Flexbox, Custom Tokens"),
        ("Frontend Scripting", "JavaScript (ECMAScript 2022)", "SPA State Management, API Fetching, Event Orchestration"),
        ("Frontend Video & Streaming", "WebRTC & MediaRecorder API", "Direct browser camera access, live WebM chunk recording"),
        ("Frontend Visualizations", "HTML5 Canvas 2D API", "6-Axis Radar Balance Chart, COM Flight Parabola, Skeleton HUD"),
        ("Application Gateway", "Flask 3.0 / Werkzeug 3.0", "19 REST endpoints, JWT authentication, file uploads, static serving"),
        ("Inference Microservice", "FastAPI 0.104 / Uvicorn 0.24", "Asynchronous high-throughput inference for PyTorch tensors"),
        ("Database Engine", "SQLite 3", "Embedded relational database stored at data/sports_ai.db"),
        ("Object-Relational Mapping", "SQLAlchemy 2.0.23", "Declarative ORM models, foreign keys, cascade constraints"),
        ("Authentication & Security", "PyJWT 2.8 & Passlib 1.7", "HS256 JWT tokens, bcrypt/Argon2 password hashing"),
        ("Computer Vision", "Google MediaPipe 0.10.9", "BlazePose Heavy model (33 3D skeletal landmarks at 30 FPS)"),
        ("Image & Video Processing", "OpenCV (cv2) 4.8.1", "Frame decoding, channel conversion (BGR/RGB), overlay rendering"),
        ("Machine Learning", "Scikit-Learn 1.3 & XGBoost 2.0", "Stacking Ensemble Regressors (XGBoost + GradientBoosting + Ridge)"),
        ("Deep Learning Framework", "PyTorch 2.1.1", "AthletePerformanceNet (TCN + BiLSTM + Physics MLP)"),
        ("Kinematic & Numerical Math", "NumPy 1.26 & SciPy 1.11", "Vector kinematics, center-of-mass, finite difference derivatives"),
        ("Data Handling & Serialization", "Pandas 2.1 & Joblib 1.3", "Feature table structuring and model artifact serialization"),
        ("Testing & Quality Assurance", "Pytest 7.4.3 & Coverage", "198 automated unit and integration tests (100% passing)"),
    ]

    tbl_tech = doc.add_table(rows=len(tech_table_data) + 1, cols=3)
    tbl_tech.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers = ["Architecture Layer", "Primary Technology", "Implementation Scope & Details"]
    col_widths = [Inches(1.8), Inches(1.8), Inches(3.1)]

    # Header row
    for col_idx, h_text in enumerate(headers):
        c = tbl_tech.cell(0, col_idx)
        c.width = col_widths[col_idx]
        set_cell_background(c, HEX_NAVY)
        set_cell_margins(c, top=80, bottom=80, left=100, right=100)
        p = c.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h_text)
        r.bold = True
        r.font.name = "Arial"
        r.font.size = Pt(9.5)
        r.font.color.rgb = RGBColor(255, 255, 255)

    # Data rows
    for row_idx, (layer, tech, detail) in enumerate(tech_table_data):
        bg = HEX_ALT_ROW if row_idx % 2 == 1 else "FFFFFF"
        for col_idx, val in enumerate([layer, tech, detail]):
            c = tbl_tech.cell(row_idx + 1, col_idx)
            c.width = col_widths[col_idx]
            set_cell_background(c, bg)
            set_cell_margins(c, top=50, bottom=50, left=100, right=100)
            p = c.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(val)
            r.font.name = "Arial"
            r.font.size = Pt(9.0)
            if col_idx == 0:
                r.bold = True
                r.font.color.rgb = COLOR_TEXT_DARK
            else:
                r.font.color.rgb = COLOR_TEXT_DARK

    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_after = Pt(8)

    # ─────────────────────────────────────────────────────────────
    # SECTION 4: COMPLETE SYSTEM ARCHITECTURE
    # ─────────────────────────────────────────────────────────────
    add_h1("4. Complete System Architecture")
    add_h2("4.1 Architectural Pattern & Component Interaction")
    add_p(
        "The system architecture follows a decoupled, multi-tier service-oriented design. The frontend presentation layer, "
        "application gateway, computer vision pipeline, machine learning inference engines, and database storage are strictly separated "
        "to ensure fault isolation, horizontal scalability, and optimal runtime efficiency."
    )
    add_p(
        "Figure 4 provides a comprehensive architectural block diagram illustrating how all client, gateway, computer vision, "
        "machine learning, and database components interact."
    )

    add_figure_with_caption(
        doc,
        FIGURES_DIR / "fig4_system_architecture.png",
        "Figure 4: Complete Multi-Tier System Architecture Diagram illustrating data flows between Presentation, Gateway, CV, ML, and Storage tiers.",
        width_in=6.2
    )

    add_h2("4.2 Multi-Tier Architectural Topology")
    add_p("A single-page application (SPA) providing an interactive user interface. It accesses camera video streams via the WebRTC MediaDevices API, executes local canvas rendering of skeletons and radar charts, and records trial clips via MediaRecorder.", bold_prefix="1. Presentation Tier (Client Browser): ")
    add_p("The Flask application (`app.py`) running on port 3456. It manages JWT authentication, athlete roster administration, session recording uploads, and complete video biomechanical analysis execution.", bold_prefix="2. Application Gateway Tier (Flask REST API): ")
    add_p("An asynchronous FastAPI microservice (`src/pipeline/api.py`) running on port 8000. It is specialized for high-throughput batch tensor operations executing the PyTorch `AthletePerformanceNet` deep learning model.", bold_prefix="3. Deep Learning Inference Microservice: ")
    add_p("Encapsulated in `src/pose_extractor.py` and `src/feature_engineering.py`. Decodes video streams, extracts 33 3D landmarks, smooths spatial jitter via exponential moving averages, and derives physical metrics.", bold_prefix="4. Computer Vision & Kinematics Engine: ")
    add_p("Combines stacked ensemble regressors (`models/long_jump_ensemble.pkl`, `models/high_jump_ensemble.pkl`) and heuristic feedback algorithms (`src/scoring_engine.py`, `src/feedback_engine.py`).", bold_prefix="5. Machine Learning & Scoring Tier: ")
    add_p("Managed by SQLAlchemy 2.0 ORM connected to SQLite (`data/sports_ai.db`), maintaining relational integrity across users, profiles, assessments, metrics, and training sessions.", bold_prefix="6. Relational Persistence Tier: ")

    # ─────────────────────────────────────────────────────────────
    # SECTION 5: IMPLEMENTATION PIPELINES
    # ─────────────────────────────────────────────────────────────
    add_h1("5. Implementation Pipelines")
    add_p(
        "The pipeline executes from raw monocular video ingestion to final analytics visualization through code-supported stages, "
        "ensuring strict mathematical and biomechanical fidelity at every step."
    )

    add_h2("5.1 Monocular Video Acquisition & Ingestion")
    add_p(
        "Video data enters the system through either live WebRTC streaming or pre-recorded file upload. "
        "In live mode, the client requests camera frames at 1280x720 resolution at 30 FPS. When the athlete commences a trial, "
        "the MediaRecorder API buffers video chunks in WebM format. Upon completion, the payload is transmitted as multipart/form-data "
        "to `/api/v1/sessions/upload` alongside athlete identifiers. In offline mode, coaches upload existing MP4 or WebM files "
        "to `/analyze`, where Werkzeug validates file signatures and saves the asset to `uploads/`."
    )

    add_h2("5.2 3D Pose Landmark Extraction Pipeline")
    add_p(
        "Pose extraction is governed by `PoseExtractor` in `src/pose_extractor.py`. MediaPipe BlazePose Heavy operates on RGB video frames, "
        "detecting a person bounding box before predicting 33 full-body anatomical landmarks. Each landmark comprises normalized coordinates "
        "(x, y, z) and a visibility confidence score v in [0, 1]. To mitigate high-frequency sensor jitter, spatial coordinates undergo "
        "exponential moving average (EMA) smoothing:"
    )
    add_p("P̂_t = α · P_t + (1 - α) · P̂_{t-1}   (where α = 0.7)", bold_prefix="Smoothing Equation: ")
    add_p(
        "Figure 1 and Figure 2 demonstrate the active skeletal pose extraction pipeline operating on Long Jump and High Jump athletes."
    )

    add_figure_with_caption(
        doc,
        FIGURES_DIR / "fig1_long_jump_pose_cv.jpg",
        "Figure 1: BlazePose 33-point skeletal landmark extraction during collegiate Long Jump takeoff, showing joint angles and kinematic telemetry.",
        width_in=6.0
    )

    add_figure_with_caption(
        doc,
        FIGURES_DIR / "fig2_high_jump_pose_cv.jpg",
        "Figure 2: Computer vision skeletal tracking during High Jump bar clearance (Fosbury Flop), illustrating thoracic arch angle and COM elevation.",
        width_in=6.0
    )

    add_h2("5.3 Biomechanical Feature Engineering & Kinematics Engine")
    add_p(
        "The `BiomechanicalFeatureExtractor` in `src/feature_engineering.py` transforms raw coordinate streams into sport-specific physical quantities:"
    )
    add_p("Calculated using de Leva anthropometric segmental mass distributions across head, torso, upper arms, forearms, thighs, and shanks.", bold_prefix="• Whole-Body Center of Mass (COM): ")
    add_p("Evaluated via central finite differences: v_t = (r_{t+1} - r_{t-1}) / (2 · Δt).", bold_prefix="• Segmental & Joint Velocities: ")
    add_p("Computed from velocity vectors at takeoff initiation: θ = arctan(v_y / v_x).", bold_prefix="• Takeoff Projection Angle: ")
    add_p("Quantifies plant-leg extension rate during the plant-to-takeoff transition.", bold_prefix="• Knee Power Index (KPI): ")
    add_p("Modeled from ballistic apex elevation to quantify vertical-to-horizontal conversion efficiency.", bold_prefix="• Flight Parabola: ")

    add_figure_with_caption(
        doc,
        FIGURES_DIR / "fig5_com_flight_parabola.png",
        "Figure 5: Ballistic Center-of-Mass (COM) flight trajectory parabola with Takeoff, Apex, and Landing phase boundaries.",
        width_in=5.8
    )

    add_h2("5.4 Machine Learning Prediction Engine")
    add_p(
        "The platform deploys a dual-engine architecture: Stacking Ensemble Regressors for interpretable scalar metric prediction "
        "and PyTorch `AthletePerformanceNet` for sequential temporal modeling."
    )
    add_p(
        "The Stacking Ensemble regressor combines an XGBoost Regressor (150 estimators, depth 4) and a Gradient Boosting Regressor (100 estimators, depth 3) "
        "as base learners, with a Ridge Regression meta-model (α = 1.0) aggregating predictions. Empirical evaluation confirms:"
    )
    add_p("Test R² = 0.8505, Test RMSE = 0.2560m, Test MAE = 0.1979m, 5-Fold Cross-Validation R² = 0.7807 ± 0.0572.", bold_prefix="• Long Jump Ensemble Performance: ")
    add_p("Test R² = 0.7464, Test RMSE = 0.0652m, Test MAE = 0.0501m, 5-Fold Cross-Validation R² = 0.7502 ± 0.0204.", bold_prefix="• High Jump Ensemble Performance: ")

    add_figure_with_caption(
        doc,
        FIGURES_DIR / "fig7_stacking_ensemble.png",
        "Figure 7: Stacking Ensemble Machine Learning Architecture combining XGBoost, GradientBoosting, and Ridge Meta-Learner.",
        width_in=5.8
    )

    add_figure_with_caption(
        doc,
        FIGURES_DIR / "fig8_athlete_performance_net.png",
        "Figure 8: PyTorch AthletePerformanceNet Deep Learning Architecture (Temporal Convolutional Network + Bidirectional LSTM + Physics MLP).",
        width_in=5.8
    )

    add_h2("5.5 Technique Scoring & Automated Feedback Generation")
    add_p(
        "In `src/scoring_engine.py`, extracted kinematics are evaluated against collegiate athletic benchmarks to calculate a composite 0–100 technique score: "
        "S_total = 0.35 · S_takeoff + 0.25 · S_approach + 0.20 · S_flight + 0.20 · S_landing. "
        "Letter grades are assigned: A+ (≥95), A (≥90), B (≥80), C (≥70), D (≥60), and F (<60). "
        "In `src/feedback_engine.py`, rule trees map kinematic deficits (e.g., low takeoff angle, knee collapse) to prescriptive corrective training drills."
    )

    add_figure_with_caption(
        doc,
        FIGURES_DIR / "fig6_biomechanical_radar.png",
        "Figure 6: 6-Axis Biomechanical Balance Radar Chart comparing athlete kinematics against collegiate elite benchmarks.",
        width_in=5.8
    )

    add_figure_with_caption(
        doc,
        FIGURES_DIR / "fig10_model_benchmarks.png",
        "Figure 10: Empirical Machine Learning Model Evaluation Benchmarks across R², RMSE, MAE, and 5-Fold Cross-Validation.",
        width_in=5.8
    )

    # ─────────────────────────────────────────────────────────────
    # SECTION 6: MODULE BREAKDOWN
    # ─────────────────────────────────────────────────────────────
    add_h1("6. Module Breakdown & Directory Analysis")
    add_p("Table 2 outlines the functional responsibilities and primary code symbols of every major module in the repository.")

    module_table_data = [
        ("app.py", "Core Flask Application", "analyze(), register(), login(), upload_session(), overview_stats()"),
        ("run_camera.py", "Real-Time Webcam Pipeline", "CameraTracker, process_frame(), draw_hud(), main()"),
        ("run_video.py", "Offline Video Analysis CLI", "VideoProcessor, process_video(), render_overlay()"),
        ("run_api.py", "FastAPI Service Launcher", "uvicorn.run('src.pipeline.api:app', port=8000)"),
        ("train_models.py", "Stacking Training Script", "train_long_jump(), train_high_jump(), evaluate_ensemble()"),
        ("src/pose_extractor.py", "MediaPipe BlazePose Wrapper", "PoseExtractor, extract_landmarks(), smooth_landmarks()"),
        ("src/feature_engineering.py", "Kinematics & COM Engine", "BiomechanicalFeatureExtractor, calculate_com(), extract_features()"),
        ("src/model_training.py", "Model Training Architecture", "SportsPerformanceModel, build_stacking_regressor(), evaluate()"),
        ("src/scoring_engine.py", "Performance Scoring Engine", "PerformanceScorer, score_jump(), calculate_grade(), get_percentile()"),
        ("src/feedback_engine.py", "Prescriptive Coaching Drills", "FeedbackEngine, generate_feedback(), get_drill_recommendations()"),
        ("src/visualization.py", "Matplotlib Plotting Tools", "TrajectoryVisualizer, plot_com_trajectory(), create_radar_chart()"),
        ("src/database/models.py", "SQLAlchemy Entity Schemas", "User, AthleteProfile, Assessment, BiomechanicalMetrics, TrainingSession"),
        ("src/database/repository.py", "Data Access Object (DAO)", "Repository, create_assessment(), get_user_by_email(), list_sessions()"),
        ("src/database/auth.py", "Cryptographic Authentication", "hash_password(), verify_password(), create_access_token()"),
        ("src/pipeline/api.py", "FastAPI Tensor Endpoints", "predict(), analyze(), health(), PoseSequenceInput, BatchInput"),
        ("src/pipeline/model.py", "PyTorch Deep Learning Model", "AthletePerformanceNet, TemporalConvBlock, PhysicsInformedHead"),
        ("frontend/index.html", "Dashboard SPA Markup", "Glassmorphic layout, video container, HUD canvas, KPI metric cards"),
        ("frontend/src/main.js", "Dashboard Application Logic", "initCamera(), startRecording(), uploadSession(), renderRadarChart()"),
        ("tests/test_*.py", "Automated Pytest Test Suite", "11 test modules covering API, database, CV, models, scoring (198 tests)"),
    ]

    tbl_mod = doc.add_table(rows=len(module_table_data) + 1, cols=3)
    tbl_mod.alignment = WD_TABLE_ALIGNMENT.CENTER
    mod_headers = ["Module / File Path", "Primary Purpose", "Key Code Symbols & Functions"]
    mod_widths = [Inches(1.8), Inches(1.8), Inches(3.1)]

    for col_idx, h_text in enumerate(mod_headers):
        c = tbl_mod.cell(0, col_idx)
        c.width = mod_widths[col_idx]
        set_cell_background(c, HEX_NAVY)
        set_cell_margins(c, top=80, bottom=80, left=100, right=100)
        p = c.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h_text)
        r.bold = True
        r.font.name = "Arial"
        r.font.size = Pt(9.5)
        r.font.color.rgb = RGBColor(255, 255, 255)

    for row_idx, (path, purp, syms) in enumerate(module_table_data):
        bg = HEX_ALT_ROW if row_idx % 2 == 1 else "FFFFFF"
        for col_idx, val in enumerate([path, purp, syms]):
            c = tbl_mod.cell(row_idx + 1, col_idx)
            c.width = mod_widths[col_idx]
            set_cell_background(c, bg)
            set_cell_margins(c, top=45, bottom=45, left=100, right=100)
            p = c.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(val)
            r.font.name = "Arial"
            r.font.size = Pt(8.5)
            if col_idx == 0:
                r.bold = True
                r.font.color.rgb = COLOR_TEXT_DARK
            else:
                r.font.color.rgb = COLOR_TEXT_DARK

    p_sp2 = doc.add_paragraph()
    p_sp2.paragraph_format.space_after = Pt(8)

    # ─────────────────────────────────────────────────────────────
    # SECTION 7: SYSTEM DATA FLOW
    # ─────────────────────────────────────────────────────────────
    add_h1("7. System Data Flow")
    add_p(
        "Data moves through the system in four structured phases: User Authentication, Video & Telemetry Ingestion, "
        "Inference & Scoring, and Persistence & Visualization."
    )
    add_p("The user submits credentials via the dashboard modal to POST /api/v1/auth/login. The backend validates password hashes using bcrypt and returns an HS256 JWT bearer token stored in client localStorage for subsequent authorized requests.", bold_prefix="1. Authentication Flow: ")
    add_p("The athlete captures a live trial via WebRTC or uploads an existing video. The MediaRecorder API packages video frames into WebM chunks and transmits them via multipart/form-data to POST /api/v1/sessions/upload.", bold_prefix="2. Video Ingestion Flow: ")
    add_p("PoseExtractor streams frames through MediaPipe BlazePose Heavy, generating 33 3D coordinate trajectories. BiomechanicalFeatureExtractor computes 16 physical features, which are normalized and evaluated by the Stacking Ensemble regressor to project competition performance.", bold_prefix="3. Feature Extraction & Prediction Flow: ")
    add_p("The database repository commits TrainingSession, Assessment, and BiomechanicalMetrics records to SQLite. A structured JSON payload returns to the dashboard, rendering live HUD metrics, COM parabolas, and 6-axis radar balance charts.", bold_prefix="4. Persistence & Reporting Flow: ")

    # ─────────────────────────────────────────────────────────────
    # SECTION 8: ARCHITECTURE DIAGRAMS (DATABASE ERD & DASHBOARD)
    # ─────────────────────────────────────────────────────────────
    add_h1("8. Architecture & Biomechanical Diagrams")
    add_p("Figure 9 illustrates the complete relational database entity-relationship diagram (ERD) implemented in `src/database/models.py`.")

    add_figure_with_caption(
        doc,
        FIGURES_DIR / "fig9_database_erd.png",
        "Figure 9: Relational Database Entity-Relationship Diagram (ERD) detailing entities, primary/foreign keys, and cascade relationships in SQLite.",
        width_in=6.0
    )

    # ─────────────────────────────────────────────────────────────
    # SECTION 9: DASHBOARD & PERFORMANCE ANALYTICS
    # ─────────────────────────────────────────────────────────────
    add_h1("9. Dashboard & Performance Analytics")
    add_p(
        "The BIOMEX PRO sports analytics dashboard (`frontend/index.html`, `frontend/src/main.js`) provides an integrated coaching interface "
        "combining real-time skeletal telemetry, performance KPI cards, balance radar charts, and chronological trial records."
    )

    add_figure_with_caption(
        doc,
        FIGURES_DIR / "fig3_dashboard_live_telemetry.jpg",
        "Figure 3: BIOMEX PRO Sports Analytics Dashboard Interface featuring live camera HUD, KPI cards, COM parabola, and coaching drill feedback.",
        width_in=6.2
    )

    add_h2("9.1 Key Dashboard Capabilities")
    add_p("Displays 33 skeletal keypoints, limb connections, takeoff angle readouts, and velocity vectors directly on the HTML5 canvas overlay.", bold_prefix="• Live Video HUD: ")
    add_p("Dynamic glassmorphic cards display Approach Velocity (m/s), Takeoff Angle (°), Projected Jump Distance/Height (m), and Composite Technique Score (0–100).", bold_prefix="• Biomechanical KPI Cards: ")
    add_p("An HTML5 canvas renders an interactive 6-axis radar balance chart comparing athlete metrics against collegiate elite standards.", bold_prefix="• 6-Axis Radar Balance Chart: ")
    add_p("Chronological ledger querying /api/v1/sessions and /api/v1/assessments/history, allowing coaches to compare repeated trials over time.", bold_prefix="• Historical Session Ledger: ")

    # ─────────────────────────────────────────────────────────────
    # SECTION 10: IMPLEMENTATION STATUS INVENTORY
    # ─────────────────────────────────────────────────────────────
    add_h1("10. Comprehensive Implementation Status Inventory")
    add_p("Table 3 presents an exhaustive inventory of all 18 project features, their implementation status, backing source files, and current scope.")

    status_table_data = [
        ("Real-Time Camera Capture", "Implemented", "run_camera.py, app.py, main.js", "WebRTC live camera streaming with MediaPipe skeletal overlay."),
        ("Offline Video Processing", "Implemented", "run_video.py, app.py (/analyze)", "Processes MP4/WebM uploads with annotated video output rendering."),
        ("33-Point 3D Pose Extraction", "Implemented", "src/pose_extractor.py", "MediaPipe BlazePose Heavy with EMA jitter smoothing (alpha=0.7)."),
        ("Kinematic Feature Engine", "Implemented", "src/feature_engineering.py", "Extracts 16 features per sport (COM, velocities, angles, KPI)."),
        ("Long Jump Stacking Model", "Implemented", "models/long_jump_ensemble.pkl", "Trained XGBoost+GBM+Ridge ensemble (R²=0.8505, MAE=0.1979m)."),
        ("High Jump Stacking Model", "Implemented", "models/high_jump_ensemble.pkl", "Trained XGBoost+GBM+Ridge ensemble (R²=0.7464, MAE=0.0501m)."),
        ("PyTorch Deep Learning Model", "Implemented", "src/pipeline/model.py", "AthletePerformanceNet (TCN + BiLSTM + Physics-informed MLP)."),
        ("FastAPI Tensor Server", "Implemented", "src/pipeline/api.py, run_api.py", "High-throughput tensor inference endpoints (/predict, /analyze)."),
        ("Performance Scoring Engine", "Implemented", "src/scoring_engine.py", "0–100 composite scoring, letter grades (A+ to F), percentiles."),
        ("Prescriptive Feedback Engine", "Implemented", "src/feedback_engine.py", "Rule-based expert system outputting corrective coaching drills."),
        ("Relational Database Schema", "Implemented", "src/database/models.py", "7 SQLAlchemy models (User, Profile, Assessment, Metrics, Sessions)."),
        ("JWT Authentication", "Implemented", "src/database/auth.py, app.py", "HS256 JWT tokens and bcrypt password hashing."),
        ("Data Access Repository", "Implemented", "src/database/repository.py", "DAO layer isolating SQL operations and transaction management."),
        ("Glassmorphic Dashboard UI", "Implemented", "frontend/index.html, main.js", "Responsive dark UI with live HUD, KPI cards, and canvas graphics."),
        ("Canvas Radar & Parabola", "Implemented", "frontend/src/main.js", "Custom HTML5 Canvas rendering of 6-axis radar and COM parabola."),
        ("Automated Test Suite", "Implemented", "tests/test_*.py (11 files)", "198 automated unit and integration tests passing in 45.09s."),
        ("Client-Side WASM Pose", "Partially Implemented", "frontend/src/main.js", "WASM loader scaffolded; default routes to backend API for stability."),
        ("Real-Time Voice Coaching", "Partially Implemented", "frontend/src/main.js", "Feedback rules evaluated live; output is visual HUD text; TTS queued."),
        ("Multi-Camera Stereoscopy", "Planned", "Roadmap feature", "Currently monocular with height calibration; stereo triangulation planned."),
        ("Wearable IMU Sensor Fusion", "Planned", "Roadmap feature", "BLE ingestion pipeline for foot/waist IMU sensors planned for v2.0."),
    ]

    tbl_stat = doc.add_table(rows=len(status_table_data) + 1, cols=4)
    tbl_stat.alignment = WD_TABLE_ALIGNMENT.CENTER
    stat_headers = ["Feature Name", "Status", "Backing Source Files", "Operational Scope & Notes"]
    stat_widths = [Inches(1.6), Inches(1.1), Inches(1.6), Inches(2.5)]

    for col_idx, h_text in enumerate(stat_headers):
        c = tbl_stat.cell(0, col_idx)
        c.width = stat_widths[col_idx]
        set_cell_background(c, HEX_NAVY)
        set_cell_margins(c, top=80, bottom=80, left=80, right=80)
        p = c.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h_text)
        r.bold = True
        r.font.name = "Arial"
        r.font.size = Pt(9.0)
        r.font.color.rgb = RGBColor(255, 255, 255)

    for row_idx, (feat, stat, files, notes) in enumerate(status_table_data):
        bg = HEX_ALT_ROW if row_idx % 2 == 1 else "FFFFFF"
        for col_idx, val in enumerate([feat, stat, files, notes]):
            c = tbl_stat.cell(row_idx + 1, col_idx)
            c.width = stat_widths[col_idx]
            set_cell_background(c, bg)
            set_cell_margins(c, top=45, bottom=45, left=80, right=80)
            p = c.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(val)
            r.font.name = "Arial"
            r.font.size = Pt(8.5)
            if col_idx == 0:
                r.bold = True
                r.font.color.rgb = COLOR_TEXT_DARK
            elif col_idx == 1:
                r.bold = True
                if val == "Implemented":
                    r.font.color.rgb = RGBColor(22, 163, 74)   # Green
                elif val == "Partially Implemented":
                    r.font.color.rgb = RGBColor(217, 119, 6)   # Amber
                else:
                    r.font.color.rgb = COLOR_TEXT_MUTED       # Gray
            else:
                r.font.color.rgb = COLOR_TEXT_DARK

    p_sp3 = doc.add_paragraph()
    p_sp3.paragraph_format.space_after = Pt(8)

    # ─────────────────────────────────────────────────────────────
    # SECTION 11: LIMITATIONS & FUTURE ENHANCEMENTS
    # ─────────────────────────────────────────────────────────────
    add_h1("11. Limitations & Future Enhancements")
    add_h2("11.1 Current Architectural Constraints")
    add_p(
        "Extracting 3D coordinates from a single 2D camera introduces perspective foreshortening along the camera's optical Z-axis. "
        "While BlazePose estimates relative depth, metric scale accuracy depends on accurate athlete height calibration.",
        bold_prefix="1. Monocular Depth Ambiguity: "
    )
    add_p(
        "The current pose extractor targets the most prominent individual in the frame. In crowded stadium environments with multiple athletes "
        "or officials in the background, landmark tracking may encounter target-switching artifacts without manual bounding-box cropping.",
        bold_prefix="2. Single-Athlete Tracking Constraint: "
    )
    add_p(
        "Kinematic calculations assume the camera is mounted approximately perpendicular to the athlete's plane of motion "
        "(sagittal plane for Long Jump, frontal/oblique for High Jump). Extreme oblique camera angles can skew calculated horizontal "
        "and vertical velocity decompositions.",
        bold_prefix="3. Camera Optical Tilt Sensitivity: "
    )

    add_h2("11.2 Practical Engineering Improvements")
    add_p("Implement automatic ground-plane and track-line detection using Hough Line Transforms, enabling dynamic camera tilt rectification.", bold_prefix="1. Automated Perspective Transformation: ")
    add_p("Incorporate ByteTrack or DeepSORT bounding-box trackers to lock onto the jumping athlete, filtering out surrounding background personnel.", bold_prefix="2. Multi-Person Tracking with Re-Identification: ")
    add_p("Quantize PyTorch and Stacking models to ONNX and TensorRT formats for real-time edge execution on mobile NPUs.", bold_prefix="3. Edge AI Acceleration: ")
    add_p("Migrate from embedded SQLite to PostgreSQL with AWS S3 / Cloudflare R2 object storage for distributed coaching academies.", bold_prefix="4. Cloud-Synchronized Multi-Tenant Platform: ")

    # ─────────────────────────────────────────────────────────────
    # SECTION 12: CONCLUSION
    # ─────────────────────────────────────────────────────────────
    add_h1("12. Conclusion & Technical Readiness Assessment")
    add_p(
        "The project 'Democratizing Sports Talent Assessment' successfully demonstrates that laboratory-quality sports biomechanics "
        "and talent scouting diagnostics can be achieved using ubiquitous monocular video hardware paired with computer vision and machine learning."
    )
    add_p(
        "By integrating Google MediaPipe BlazePose, physics-grounded kinematic modeling, dual-engine predictive modeling "
        "(Stacking Ensemble and Deep Neural Networks), and an intuitive glassmorphic dashboard, the platform eliminates the multi-thousand-dollar "
        "barrier to entry for biomechanical athletic assessment."
    )

    add_callout_box(
        doc,
        "System Verification Summary:\n"
        "• 100% Automated Test Pass Rate (198/198 unit and integration tests passing in 45.09s).\n"
        "• Empirical Predictive Accuracy: Long Jump Ensemble R² = 0.8505 (MAE = 0.198m); High Jump Ensemble R² = 0.7464 (MAE = 0.050m).\n"
        "• End-to-End Operational Pipeline: Validated across live WebRTC streaming, video upload, 3D landmark extraction, scoring, and relational persistence.\n"
        "The system is verified and ready for formal project review and academic evaluation.",
        title="TECHNICAL READINESS CONCLUSION",
        border_hex=HEX_SUCCESS,
        bg_hex=HEX_LIGHT_BG
    )

    print(f"Saving Word document to {OUTPUT_DOCX}...")
    doc.save(str(OUTPUT_DOCX))
    print("Document successfully saved!")


if __name__ == "__main__":
    build_document()
