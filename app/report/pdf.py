"""Downloadable PDF audit report (ReportLab)."""

from __future__ import annotations

import io
from datetime import date
from xml.sax.saxutils import escape

from reportlab.graphics.charts.barcharts import HorizontalBarChart
from reportlab.graphics.shapes import Drawing
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.schemas import BLOOM_LEVELS, PaperAuditResult

NAVY = colors.HexColor("#14213D")
ORANGE = colors.HexColor("#B3400B")
GREY = colors.HexColor("#5A6475")
LIGHT = colors.HexColor("#ECEAE3")
REVIEW = colors.HexColor("#FBE3D3")
SEV_COLOR = {"critical": colors.HexColor("#9B1C1C"), "warning": ORANGE, "info": GREY}


def _styles():
    ss = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("t", parent=ss["Title"], textColor=NAVY, fontSize=20, alignment=0, spaceAfter=2),
        "sub": ParagraphStyle("s", parent=ss["Normal"], textColor=GREY, fontSize=9),
        "h": ParagraphStyle("h", parent=ss["Heading2"], textColor=NAVY, fontSize=13, spaceBefore=10, spaceAfter=6),
        "body": ParagraphStyle("b", parent=ss["Normal"], fontSize=9, leading=12),
        "cell": ParagraphStyle("c", parent=ss["Normal"], fontSize=8, leading=10),
    }


def _bar(values: dict[str, float]) -> Drawing:
    d = Drawing(170 * mm, 52 * mm)
    ch = HorizontalBarChart()
    ch.x, ch.y, ch.width, ch.height = 28 * mm, 4 * mm, 135 * mm, 44 * mm
    labels = list(values.keys())[::-1]
    ch.data = [[round(values[k] * 100, 1) for k in labels]]
    ch.categoryAxis.categoryNames = labels
    ch.categoryAxis.labels.fontSize = 8
    ch.categoryAxis.labels.fontName = "Helvetica"
    ch.valueAxis.labels.fontName = "Helvetica"
    ch.barLabels.fontName = "Helvetica"
    ch.valueAxis.valueMin, ch.valueAxis.valueMax, ch.valueAxis.valueStep = 0, 100, 20
    ch.valueAxis.labels.fontSize = 7
    ch.valueAxis.labelTextFormat = "%d%%"
    ch.bars[0].fillColor = NAVY
    ch.barLabelFormat = "%.0f%%"
    ch.barLabels.fontSize = 7
    ch.barLabels.nudge = 8
    d.add(ch)
    return d


def build_pdf(result: PaperAuditResult) -> bytes:
    st = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm,
                            topMargin=14 * mm, bottomMargin=14 * mm, title=f"PaperAudit – {result.paper_name}")
    el = [
        Paragraph("PaperAudit — Question Paper Audit Report", st["title"]),
        Paragraph(f"{escape(result.paper_name)} · generated {date.today():%d %b %Y} · "
                  f"components: {escape(', '.join(result.components_used))}", st["sub"]),
        Spacer(1, 6),
    ]

    summary = [
        ["Total marks", "Questions", "Higher-order share", "Flagged for review"],
        [f"{result.total_marks:g}", str(len(result.questions)), f"{result.hot_share:.0%}", str(result.review_count)],
    ]
    t = Table(summary, colWidths=[44 * mm] * 4)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), LIGHT), ("TEXTCOLOR", (0, 0), (-1, 0), GREY),
        ("FONTSIZE", (0, 0), (-1, 0), 8), ("FONTSIZE", (0, 1), (-1, 1), 15),
        ("TEXTCOLOR", (0, 1), (-1, 1), NAVY), ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"), ("BOTTOMPADDING", (0, 1), (-1, 1), 8),
    ]))
    el += [t]

    el.append(Paragraph("Findings", st["h"]))
    if not result.flags:
        el.append(Paragraph("No issues found.", st["body"]))
    for f in result.flags:
        c = SEV_COLOR[f.severity].hexval()[2:]
        el.append(Paragraph(f'<font color="#{c}"><b>{f.severity.upper()}</b></font>  {escape(f.message)}', st["body"]))

    el.append(Paragraph("Bloom’s level distribution (share of marks)", st["h"]))
    el.append(_bar({lvl.value: result.btl_distribution.get(lvl, 0.0) for lvl in BLOOM_LEVELS}))

    if result.co_coverage:
        el.append(Paragraph("Course Outcome coverage (share of marks)", st["h"]))
        el.append(_bar(result.co_coverage))

    el.append(Paragraph("Question-level tags", st["h"]))
    rows = [["Q", "Question", "Marks", "CO", "Bloom’s level", "Conf.", "Review"]]
    for q in result.questions:
        text = q.text if len(q.text) < 220 else q.text[:217] + "…"
        review = "; ".join(q.review_reasons) if q.needs_review else "—"
        rows.append([
            q.q_id, Paragraph(escape(text), st["cell"]), f"{q.marks:g}" if q.marks is not None else "—",
            q.co or "—", q.btl.value, f"{q.confidence:.2f}", Paragraph(escape(review), st["cell"]),
        ])
    qt = Table(rows, colWidths=[11 * mm, 70 * mm, 12 * mm, 12 * mm, 20 * mm, 11 * mm, 42 * mm], repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8), ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, 1), (-1, -1), 0.25, colors.HexColor("#D5D3CC")),
    ]
    for i, q in enumerate(result.questions, start=1):
        if q.needs_review:
            style.append(("BACKGROUND", (0, i), (-1, i), REVIEW))
    qt.setStyle(TableStyle(style))
    el.append(qt)
    el.append(Spacer(1, 6))
    el.append(Paragraph("Rows shaded orange are flagged for faculty review. Confidence is the fused, "
                        "calibrated probability of the chosen Bloom’s level.", st["sub"]))

    doc.build(el)
    return buf.getvalue()
