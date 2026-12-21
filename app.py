"""PaperAudit's local faculty workspace."""
from datetime import datetime, timezone
from functools import partial
import os
from uuid import uuid4

import pandas as pd
import streamlit as st

from engine import LEVELS, llm_judge, parse_questions
from ingest import read_document, read_handout
from pipeline import Pipeline
from reports import audit_csv, audit_pdf, benchmark_csv
from schemas import Annotation, AuditRequest, Blueprint, summarize
from service import rerun_audit
from storage import Store, latest, reviewer_tags

DEMO_CO = """CO1: Explain cloud computing models and service types.
CO2: Apply network addressing and subnetting methods.
CO3: Analyze cloud security threats and controls."""
DEMO_PAPER = """1. Define cloud computing. [2 marks]
2. Calculate the subnet mask for a cloud network with 30 hosts. [4 marks]
3. Compare encryption and access control for cloud security. [6 marks]
4. Design a secure cloud architecture for a hospital. [8 marks]"""

st.set_page_config(page_title="PaperAudit", page_icon="📄", layout="wide")
st.title("PaperAudit")
st.caption("Review exam coverage by course outcome and Bloom’s level")


@st.cache_resource
def store_resource(url):
    return Store(url)


@st.cache_resource
def pipeline_resource(directory, implementation_id):
    return Pipeline.load(directory)


def workbook_text(upload, fallback, ocr):
    return read_document(upload.name, upload.getvalue(), ocr=ocr) if upload else fallback


def shares(text):
    result = {}
    for line in text.splitlines():
        if line.strip():
            label, share = line.split("=", 1)
            result[label.strip()] = float(share.strip().rstrip("%")) / 100
    return result


def optional_share(value):
    return None if value is None else value / 100


def label_entry(store, pipeline):
    with st.sidebar:
        st.header("Audit settings")
        st.caption(f"Active classifier · {pipeline.source}")
        ocr = st.toggle("OCR for scanned PDF pages")
        use_llm = st.toggle("Enable LLM judge",
                            help="Sends each question and the course outcomes to the configured endpoint.")
        endpoint = st.text_input("Chat completions URL", value=os.getenv("LLM_ENDPOINT", ""), disabled=not use_llm)
        model = st.text_input("LLM model", value=os.getenv("LLM_MODEL", ""), disabled=not use_llm)
        key = st.text_input("API key", value=os.getenv("LLM_API_KEY", ""), type="password", disabled=not use_llm)

    title, code = st.columns([2, 1])
    paper_title = title.text_input("Paper title", value="Cloud computing sample")
    course_code = code.text_input("Course code", value="DEMO-CLOUD")
    one, two = st.columns(2)
    with one:
        st.subheader("Course outcomes")
        handout = st.file_uploader("Course handout (PDF or TXT)", type=["pdf", "txt"])
        co_text = st.text_area("Course outcome definitions", value=DEMO_CO, height=150)
    with two:
        st.subheader("Question paper")
        paper_file = st.file_uploader("Exam paper (PDF or TXT)", type=["pdf", "txt"])
        pasted = st.text_area("Question text", value=DEMO_PAPER, height=150)

    with st.expander("Assessment blueprint"):
        left, right = st.columns(2)
        co_targets = left.text_area("CO target shares (%)", placeholder="CO1=40\nCO2=30\nCO3=30")
        btl_targets = right.text_area("Bloom target shares (%)", placeholder="Remember=25\nApply=25\nAnalyze=50")
        left, middle, right = st.columns(3)
        tolerance = left.number_input("Target tolerance (percentage points)", min_value=0, max_value=100, value=10)
        max_remember = middle.number_input("Maximum Remember (%)", min_value=0, max_value=100, value=None)
        min_higher = right.number_input("Minimum higher-order (%)", min_value=0, max_value=100, value=None)

    def extract():
        questions = parse_questions(workbook_text(paper_file, pasted, ocr))
        outcomes = read_handout(workbook_text(handout, co_text, ocr))
        if not outcomes or not questions:
            raise ValueError("The extracted text must contain at least one question and one CO definition.")
        return {"outcomes": outcomes, "questions": questions}

    def run_audit(outcomes, questions):
        try:
            blueprint = Blueprint(co=shares(co_targets), btl=shares(btl_targets), tolerance=tolerance / 100,
                                  max_remember=optional_share(max_remember), min_higher_order=optional_share(min_higher))
            request = AuditRequest(title=paper_title, course_code=course_code, outcomes=outcomes,
                                   questions=questions, blueprint=blueprint, use_llm=use_llm)
            if use_llm and not (endpoint and model):
                raise ValueError("Enter a chat completions URL and model in Audit settings.")
            judge = partial(llm_judge, endpoint=endpoint, model=model, api_key=key) if use_llm else None
            with st.spinner("Auditing questions"):
                record = store.save(pipeline.predict(request, judge, model))
            st.session_state["next_audit"] = record.id
            st.session_state["next_workspace"] = "Results"
            st.rerun()
        except (ValueError, OSError) as error:
            st.error(str(error))

    automatic, preview = st.columns(2)
    if automatic.button("Run automatic audit", type="primary",
                        help="Map the uploaded or pasted inputs and open the results directly."):
        try:
            extracted = extract()
        except Exception as error:
            st.error(f"Extraction failed. {error}")
        else:
            run_audit(**extracted)

    if preview.button("Extract for review"):
        try:
            st.session_state["draft"] = extract()
            st.session_state["draft_version"] = st.session_state.get("draft_version", 0) + 1
        except Exception as error:
            st.error(f"Extraction failed. {error}")

    if "draft" not in st.session_state:
        return
    draft = st.session_state["draft"]
    version = st.session_state["draft_version"]
    st.subheader("Confirm extracted content")
    definitions = st.text_area("Edit extracted outcome definitions", key=f"outcomes_{version}",
                               value="\n".join(f"{co}: {text}" for co, text in draft["outcomes"].items()))
    frame = pd.DataFrame(draft["questions"])
    frame["marks"] = frame["marks"].astype(float)
    edited = st.data_editor(frame, key=f"questions_{version}", hide_index=True, num_rows="dynamic",
                            width="stretch", column_config={"id": "Question ID", "text": "Question",
                                                            "marks": st.column_config.NumberColumn("Marks", min_value=0.0)})
    if st.button("Run and save audit"):
        questions = edited.astype(object).where(pd.notna(edited), None).to_dict("records")
        run_audit(read_handout(definitions), questions)


def review_entry(store, record, history):
    reviewer = st.text_input("Faculty reviewer ID", placeholder="Use a study participant code").strip()
    mode = st.radio("Review mode", ("Independent", "Assisted"), horizontal=True,
                    help="Independent mode hides automated suggestions.")
    assisted = mode == "Assisted"
    entries = {row["question_id"]: row for row in latest(history)
               if row["annotator_id"] == reviewer and row["assisted"] == assisted}
    if not reviewer:
        st.info("Enter your reviewer ID to save annotations.")
        return reviewer, assisted
    predictions = {prediction.question.id: prediction for prediction in record.predictions}
    question_id = st.selectbox("Question", options=list(predictions), format_func=lambda x: f"{x} {'· saved' if x in entries else ''}")
    prediction = predictions[question_id]
    key = (record.id, reviewer, mode, question_id)
    if st.session_state.get("active_review") != key:
        st.session_state["active_review"] = key
        st.session_state["review_start"] = datetime.now(timezone.utc)
    st.write(prediction.question.text)
    if assisted:
        st.info(f"Suggested {prediction.co} · {prediction.btl}\n\n{prediction.evidence}")
        for flag in prediction.flags:
            st.caption(flag)
    existing = entries.get(question_id)
    option_co = [*record.paper.outcomes, "Unclassified"]
    option_btl = [*LEVELS, "Unclassified"]
    default_co = existing["co"] if existing else prediction.co if assisted else None
    default_btl = existing["btl"] if existing else prediction.btl if assisted else None
    with st.form(f"review_{key}"):
        left, right = st.columns(2)
        co = left.selectbox("Faculty CO", option_co, index=option_co.index(default_co) if default_co else None,
                            format_func=lambda name: f"{name} · {record.paper.outcomes[name]}"
                            if name in record.paper.outcomes else name)
        btl = right.selectbox("Faculty Bloom level", option_btl,
                              index=option_btl.index(default_btl) if default_btl else None)
        notes = st.text_area("Ambiguity notes", value=existing["notes"] if existing else "")
        if st.form_submit_button("Save faculty label", type="primary"):
            if not co or not btl:
                st.error("Choose both labels before saving.")
            else:
                seconds = (datetime.now(timezone.utc) - st.session_state["review_start"]).total_seconds()
                timed = round(seconds, 1) if not existing and 0 <= seconds <= 86400 else (
                    existing["review_seconds"] if existing else None)
                try:
                    review = Annotation(event_id=uuid4(), question_id=question_id, annotator_id=reviewer,
                                        co=co, btl=btl, notes=notes, assisted=assisted, review_seconds=timed)
                    store.annotate(record.id, review)
                except ValueError as error:
                    st.error(str(error))
                else:
                    st.session_state["saved_review"] = question_id
                    st.rerun()
    st.caption(f"{len(entries)} of {len(predictions)} questions submitted in this mode")
    return reviewer, assisted


def select_saved_paper(store):
    items = {item["id"]: item for item in store.list()}
    if not items:
        st.info("Run an audit to see a saved paper here.")
        return None
    next_audit = st.session_state.pop("next_audit", None)
    if next_audit or st.session_state.get("opened") not in items:
        st.session_state["opened"] = next_audit or next(iter(items))
    audit_id = st.selectbox("Saved paper", list(items), key="opened",
                            format_func=lambda x: f"{items[x]['title']} · {items[x]['course_code']} · {items[x]['created_at'][:10]} · {x[:8]}")
    return store.get(audit_id)


def results_page(store):
    record = select_saved_paper(store)
    if record is None:
        return
    if st.button("Open faculty review"):
        st.session_state["next_audit"] = record.id
        st.session_state["next_workspace"] = "Review"
        st.rerun()
    show_report(record)


def review_page(store, pipeline):
    record = select_saved_paper(store)
    if record is None:
        return
    history = store.history(record.id)
    if "saved_review" in st.session_state:
        st.success(f"Saved question {st.session_state.pop('saved_review')}.")
    reviewer, assisted = review_entry(store, record, history)
    if not assisted:
        return
    with st.expander("Run a new model version"):
        st.caption(f"Active classifier · {pipeline.source}. This saves a linked audit for the same benchmark paper.")
        judge = st.checkbox("Use the environment-configured LLM judge for the new audit")
        if st.button("Run new model version"):
            try:
                with st.spinner("Auditing questions"):
                    updated = rerun_audit(store, pipeline, record, judge)
                st.session_state["next_audit"] = updated.id
                st.rerun()
            except ValueError as error:
                st.error(str(error))
    show_report(record, history, reviewer)


def show_report(record, history=(), reviewer=""):
    tags = reviewer_tags(record, history, reviewer)
    coverage = summarize(record.paper, tags)
    st.divider()
    st.subheader(f"Audit coverage by {coverage.basis}")
    st.caption(f"{len(tags)} questions · {sum(bool(p.flags) for p in record.predictions)} flagged · {record.model_source}")
    left, right = st.columns(2)
    for column, series, title in [(left, coverage.co, "Course outcomes"), (right, coverage.btl, "Bloom levels")]:
        with column:
            st.markdown(f"**{title}**")
            for label, weight in series.items():
                share = weight / coverage.total
                st.progress(share, text=f"{label} · {weight:g} · {share:.0%}")
    for warning in coverage.warnings:
        st.warning(warning)
    table = []
    for prediction, tag in zip(record.predictions, tags, strict=True):
        row = {"ID": prediction.question.id, "Question": prediction.question.text,
               "Suggested CO": prediction.co, "Suggested Bloom": prediction.btl}
        if reviewer:
            row.update({"Reported CO": tag.co, "Reported Bloom": tag.btl})
        row.update({"CO confidence": prediction.co_confidence, "Bloom confidence": prediction.btl_confidence,
                    "Review flags": " · ".join(prediction.flags)})
        table.append(row)
    st.dataframe(table, width="stretch", hide_index=True)
    one, two = st.columns(2)
    one.download_button("Download audit CSV", audit_csv(record, history, reviewer), "paperaudit.csv", "text/csv")
    two.download_button("Download PDF report", audit_pdf(record, history, reviewer), "paperaudit.pdf", "application/pdf")


def benchmark_page(store):
    records = [(store.get(item["id"]), store.history(item["id"])) for item in store.list()]
    summary = []
    for record, history in records:
        current = latest(history)
        summary.append({"Paper": record.paper.title, "Course": record.paper.course_code,
                        "Questions": len(record.predictions),
                        "Independent labels": sum(not row["assisted"] for row in current),
                        "Assisted labels": sum(row["assisted"] for row in current),
                        "Revisions": len(history)})
    st.subheader("Faculty benchmark")
    if summary:
        st.dataframe(summary, hide_index=True, width="stretch")
    else:
        st.info("Saved audits and faculty annotations will appear here.")
    include_assisted = st.checkbox("Include assisted review time in the export")
    st.download_button("Download benchmark CSV", benchmark_csv(records, include_assisted),
                       "paperaudit-benchmark.csv", "text/csv")
    if records:
        with st.expander("Revision history"):
            for record, history in records:
                if history:
                    st.markdown(f"**{record.paper.title}**")
                    st.dataframe(history, hide_index=True, width="stretch")


def main():
    try:
        store = store_resource(os.getenv("PAPERAUDIT_DB"))
        pipeline = pipeline_resource(os.getenv("PAPERAUDIT_MODEL"), id(Pipeline))
    except Exception as error:
        st.error(f"PaperAudit could not initialize. {error}")
        return
    workspace = st.session_state.pop("next_workspace", None)
    if workspace or "workspace" not in st.session_state:
        st.session_state["workspace"] = workspace or "New audit"
    page = st.segmented_control("Workspace", ("New audit", "Results", "Review", "Benchmark"), key="workspace",
                                selection_mode="single")
    if page == "New audit":
        label_entry(store, pipeline)
    elif page == "Results":
        results_page(store)
    elif page == "Review":
        review_page(store, pipeline)
    elif page == "Benchmark":
        benchmark_page(store)


main()

