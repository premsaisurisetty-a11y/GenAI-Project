"""Build per-paper reports and the independent-annotation benchmark export."""
import csv
from html import escape
from io import BytesIO, StringIO
import json

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from schemas import summarize
from storage import latest, reviewer_tags

BENCHMARK_FIELDS = [
    "paper_id", "course_code", "question_id", "question_text", "marks", "co_definitions", "annotator_id",
    "faculty_co", "faculty_btl", "ambiguity_notes", "review_seconds", "assisted",
    "faculty_disagreement", "assisted_model", "suggested_co", "suggested_btl",
]


def csv_bytes(fields, rows, spreadsheet=False):
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        if spreadsheet:
            row = {key: "'" + value if isinstance(value, str)
                   and value.lstrip().startswith(("=", "+", "-", "@")) else value for key, value in row.items()}
        writer.writerow(row)
    return buffer.getvalue().encode("utf-8-sig")


def benchmark_csv(records, include_assisted=False):
    versions = {}
    for record, history in records:
        predictions = {p.question.id: p for p in record.predictions}
        benchmark_id = record.benchmark_id or record.id
        for review in latest(history):
            if review["assisted"] and not include_assisted:
                continue
            prediction = predictions[review["question_id"]]
            question = prediction.question
            model = ""
            if review["assisted"]:
                model = record.model_source + (f" + {record.judge_model}" if record.judge_model else "")
            key = (benchmark_id, question.id, review["annotator_id"], review["assisted"], model)
            prior = versions.get(key)
            if prior is None or prior[0] < review["created_at"]:
                versions[key] = (review["created_at"], dict(
                    paper_id=benchmark_id, course_code=record.paper.course_code, question_id=question.id,
                    question_text=question.text, marks=question.marks,
                    co_definitions=json.dumps(record.paper.outcomes, ensure_ascii=False),
                    annotator_id=review["annotator_id"], faculty_co=review["co"], faculty_btl=review["btl"],
                    ambiguity_notes=review["notes"], review_seconds=review["review_seconds"],
                    assisted=str(review["assisted"]).lower(), assisted_model=model,
                    suggested_co=prediction.co if model else "", suggested_btl=prediction.btl if model else "",
                ))
    disagreements = {}
    for key, (_, row) in versions.items():
        if row["assisted"] == "false":
            disagreements.setdefault(key[:2], set()).add((row["faculty_co"], row["faculty_btl"]))
    return csv_bytes(BENCHMARK_FIELDS, [
        dict(row, faculty_disagreement=str(len(disagreements.get(key[:2], ())) > 1).lower())
        for key, (_, row) in sorted(versions.items())
    ])


def audit_csv(record, history, reviewer):
    rows = []
    for prediction, final in zip(record.predictions, reviewer_tags(record, history, reviewer), strict=True):
        rows.append(dict(question_id=prediction.question.id, question=prediction.question.text,
                         marks=prediction.question.marks, suggested_co=prediction.co,
                         suggested_btl=prediction.btl, co_confidence=prediction.co_confidence,
                         btl_confidence=prediction.btl_confidence, final_co=final.co, final_btl=final.btl,
                         evidence=prediction.evidence, flags=" | ".join(prediction.flags)))
    return csv_bytes(list(rows[0]), rows, spreadsheet=True)


def audit_pdf(record, history, reviewer):
    tags = reviewer_tags(record, history, reviewer)
    distribution = summarize(record.paper, tags)
    buffer = BytesIO()
    styles = getSampleStyleSheet()
    styles["BodyText"].spaceBefore = 4
    styles["BodyText"].leading = 11
    styles["Heading3"].spaceBefore = 8
    styles["Heading3"].spaceAfter = 2

    def para(value, style="BodyText"):
        return Paragraph(escape(str(value)).replace("\n", "<br/>"), styles[style])

    report = [para("PaperAudit", "Title"), para(record.paper.title, "Heading1"),
              para(f"{record.paper.course_code} · {record.created_at[:10]} · {record.model_source}"),
              para(f"Review view: {reviewer or 'automated suggestions'}", "Italic"),
              para(f"Coverage by {distribution.basis}", "Heading2")]
    rows = [["Category", "Label", "Weight", "Share", "Target"]]
    for category, weights, targets in (("CO", distribution.co, record.paper.blueprint.co),
                                       ("Bloom", distribution.btl, record.paper.blueprint.btl)):
        for key, weight in weights.items():
            target = f"{targets.get(key, 0):.1%}" if targets and key != "Unclassified" else "–"
            rows.append([category, key, f"{weight:g}", f"{weight / distribution.total:.1%}", target])
    table = Table(rows, colWidths=[82, 135, 75, 75, 75], repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#123947")),
                               ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                               ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
                               ("TOPPADDING", (0, 0), (-1, -1), 4),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    report.append(table)
    report.extend(para(warning) for warning in distribution.warnings)
    report.append(para("Question audit", "Heading2"))
    for prediction, final in zip(record.predictions, tags, strict=True):
        question = prediction.question
        marks = f" · {question.marks:g} marks" if question.marks is not None else ""
        tags = f"{final.co} / {final.btl}"
        if (prediction.co, prediction.btl) != (final.co, final.btl):
            tags = f"Suggested {prediction.co} / {prediction.btl} · Reported {tags}"
        section = [para(f"{question.id}{marks}", "Heading3"), para(question.text), para(tags)]
        for label, confidence in (("CO", prediction.co_confidence), ("BTL", prediction.btl_confidence)):
            if confidence is not None:
                section.append(para(f"{label} calibrated confidence {confidence:.0%}"))
        section.append(para(prediction.evidence.replace("\n", " · ")))
        section.extend(para(flag, "Italic") for flag in prediction.flags)
        report.append(KeepTogether([*section, Spacer(1, 4)]))

    def footer(canvas, document):
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#42515A"))
        canvas.drawString(50, 23, "PaperAudit")
        canvas.drawRightString(A4[0] - 50, 23, f"Page {document.page}")

    SimpleDocTemplate(buffer, pagesize=A4, title=f"PaperAudit - {record.paper.title}",
                      topMargin=36, bottomMargin=42, leftMargin=50, rightMargin=50).build(
        report, onFirstPage=footer, onLaterPages=footer
    )
    return buffer.getvalue()
