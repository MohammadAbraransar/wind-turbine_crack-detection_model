"""Professional PDF Inspection Report Generator using ReportLab (Phase 12)."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from inference_service.severity import PRELIMINARY_DISCLAIMER


def generate_inspection_pdf(
    session_data: Dict[str, Any],
    defects: List[Dict[str, Any]],
    output_pdf_path: Path,
    previous_session_summary: Optional[Dict[str, Any]] = None,
) -> Path:
    """Render an industrial PDF inspection report strictly from actual stored database records."""
    output_pdf_path = Path(output_pdf_path)
    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(str(output_pdf_path), pagesize=A4, rightMargin=1.8 * cm, leftMargin=1.8 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm)
    styles = getSampleStyleSheet()
    story: List[Any] = []

    story.append(Paragraph("WIND TURBINE BLADE AI INSPECTION REPORT", styles["Title"]))
    story.append(Paragraph(f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}", styles["Normal"]))
    story.append(Spacer(1, 0.4 * cm))

    # Session Metadata Table
    meta_rows = [
        ["Inspection ID", str(session_data.get("session_code", "N/A"))],
        ["Turbine / Blade", f"{session_data.get('turbine_id', 'N/A')} / {session_data.get('blade_id', 'N/A')}"],
        ["Started At", str(session_data.get("started_at", "N/A"))],
        ["Ended At", str(session_data.get("ended_at") or "In Progress / N/A")],
        ["Model Version", str(session_data.get("model_version", "N/A"))],
        ["Dataset Version", str(session_data.get("dataset_version", "N/A"))],
        ["Review Status", str(session_data.get("review_status", "pending_review"))],
        ["Inspector Notes", str(session_data.get("inspector_notes") or "None recorded")],
    ]
    meta_table = Table(meta_rows, colWidths=[4.5 * cm, 12.5 * cm])
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#142236")),
                ("TEXTCOLOR", (0, 0), (0, -1), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 0.5 * cm))

    # Summary Statistics
    cat_counts = Counter(d.get("category") for d in defects)
    sev_counts = Counter(d.get("preliminary_severity") for d in defects)
    story.append(Paragraph("Inspection Summary", styles["Heading2"]))
    story.append(
        Paragraph(
            f"Total recorded defect observations: <b>{len(defects)}</b>. "
            f"Category breakdown: {dict(cat_counts) or 'None recorded'}. "
            f"Preliminary severity distribution: {dict(sev_counts) or 'None recorded'}.",
            styles["Normal"],
        )
    )
    if previous_session_summary:
        prev_cnt = previous_session_summary.get("defect_count", 0)
        story.append(
            Paragraph(
                f"Historical comparison vs <b>{previous_session_summary.get('session_code')}</b> "
                f"({prev_cnt} defect(s)): delta = {len(defects) - prev_cnt:+d}.",
                styles["Normal"],
            )
        )
    story.append(Spacer(1, 0.4 * cm))

    # Defect Records Table
    story.append(Paragraph("Recorded Defect Detections", styles["Heading2"]))
    if defects:
        rows = [["Tracking ID", "Category", "Confidence", "Prelim. Severity", "Obs.", "Review Req."]]
        for d in defects[:50]:
            rows.append(
                [
                    str(d.get("tracking_id", "")),
                    str(d.get("category", "")),
                    f"{float(d.get('confidence', 0.0)):.2f}",
                    str(d.get("preliminary_severity", "")),
                    str(d.get("observation_count", 1)),
                    "Yes" if d.get("requires_expert_review", True) else "No",
                ]
            )
        det_table = Table(rows, colWidths=[2.8 * cm, 4.2 * cm, 2.3 * cm, 3.2 * cm, 1.5 * cm, 3.0 * cm])
        det_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#087bff")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ]
            )
        )
        story.append(det_table)
    else:
        story.append(Paragraph("No defect detections were recorded during this inspection session.", styles["Normal"]))
    story.append(Spacer(1, 0.4 * cm))

    # Embedded Captured & Annotated Images (if present on disk)
    embedded_count = 0
    for d in defects:
        if embedded_count >= 4:
            break
        raw_p = d.get("raw_image_path")
        ann_p = d.get("annotated_image_path")
        img_pair = []
        for label, p_str in (("Captured Frame", raw_p), ("AI Annotated Frame", ann_p)):
            if p_str and Path(p_str).is_file():
                try:
                    img_pair.append([Paragraph(f"{label} ({d.get('tracking_id')})", styles["Normal"]), RLImage(p_str, width=7.5 * cm, height=5.2 * cm)])
                except Exception:
                    pass
        if img_pair:
            if embedded_count == 0:
                story.append(Paragraph("Captured & Annotated Visual Evidence", styles["Heading2"]))
            t = Table([[c[0] for c in img_pair], [c[1] for c in img_pair]], colWidths=[8.3 * cm] * len(img_pair))
            story.append(t)
            story.append(Spacer(1, 0.3 * cm))
            embedded_count += 1

    # Expert Review & Limitations
    story.append(Paragraph("Expert Review Recommendations & System Limitations", styles["Heading2"]))
    story.append(Paragraph(PRELIMINARY_DISCLAIMER, styles["Normal"]))
    story.append(
        Paragraph(
            "Physical measurements (crack width/length/depth) are omitted unless external laser/photogrammetry "
            "calibration is configured. Follow-up ultrasonic or thermographic NDE is recommended for all High/Critical flags.",
            styles["Normal"],
        )
    )

    doc.build(story)
    return output_pdf_path
