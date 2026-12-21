"""Keep immutable audits and append-only, idempotent faculty revisions."""
from datetime import datetime, timezone
import os

from sqlalchemy import JSON, Column, ForeignKey, Integer, MetaData, String, Table, create_engine, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.pool import NullPool

from schemas import Annotation, AuditRecord, Tag

metadata = MetaData()
audits = Table("audits", metadata, Column("id", String(36), primary_key=True),
               Column("created_at", String(40), nullable=False), Column("record", JSON, nullable=False))
reviews = Table("reviews", metadata, Column("revision", Integer, primary_key=True, autoincrement=True),
                Column("event_id", String(36), nullable=False, unique=True),
                Column("audit_id", ForeignKey("audits.id"), nullable=False, index=True),
                Column("created_at", String(40), nullable=False),
                Column("annotation", JSON, nullable=False))


class Store:
    def __init__(self, url=None):
        url = url or os.getenv("PAPERAUDIT_DB", "sqlite:///paperaudit.db")
        options = {"poolclass": NullPool} if url.startswith("sqlite:///") and ":memory:" not in url else {}
        self.db = create_engine(url, pool_pre_ping=True, **options)
        try:
            metadata.create_all(self.db)
        except IntegrityError:
            # Another process may have initialized the schema concurrently.
            with self.db.connect() as connection:
                connection.execute(select(audits.c.id).limit(1))
                connection.execute(select(reviews.c.revision).limit(1))

    def save(self, record):
        with self.db.begin() as connection:
            connection.execute(audits.insert().values(id=record.id, created_at=record.created_at,
                                                      record=record.model_dump(mode="json")))
        return record

    def list(self):
        with self.db.connect() as connection:
            rows = connection.execute(select(audits.c.record).order_by(audits.c.created_at.desc())).scalars()
            return [{"id": row["id"], "title": row["paper"]["title"], "course_code": row["paper"]["course_code"],
                     "created_at": row["created_at"]} for row in rows]

    def get(self, audit_id):
        with self.db.connect() as connection:
            row = connection.execute(select(audits.c.record).where(audits.c.id == audit_id)).scalar_one_or_none()
        if row is None:
            raise KeyError("Audit not found.")
        return AuditRecord.model_validate(row)

    def annotate(self, audit_id, annotation):
        record = self.get(audit_id)
        if annotation.question_id not in {q.id for q in record.paper.questions}:
            raise ValueError("Question ID does not belong to this audit.")
        if annotation.co not in (*record.paper.outcomes, "Unclassified"):
            raise ValueError("Faculty CO does not belong to this course.")
        event_id = str(annotation.event_id)
        payload = annotation.model_dump(mode="json")
        try:
            with self.db.begin() as connection:
                connection.execute(reviews.insert().values(
                    audit_id=audit_id, event_id=event_id, annotation=payload,
                    created_at=datetime.now(timezone.utc).isoformat(),
                ))
        except IntegrityError:
            with self.db.connect() as connection:
                found = connection.execute(select(reviews.c.audit_id, reviews.c.annotation)
                                           .where(reviews.c.event_id == event_id)).one_or_none()
            if found is None:
                raise
            if found.audit_id != audit_id or found.annotation != payload:
                raise ValueError("Review event ID is already used for a different annotation.") from None
        return annotation

    def history(self, audit_id):
        self.get(audit_id)
        with self.db.connect() as connection:
            rows = connection.execute(select(reviews.c.created_at, reviews.c.annotation)
                                      .where(reviews.c.audit_id == audit_id).order_by(reviews.c.revision))
            return [{"created_at": row.created_at, **row.annotation} for row in rows]


def latest(history):
    labels = {}
    for row in history:
        labels[row["question_id"], row["annotator_id"], row["assisted"]] = row
    return list(labels.values())


def reviewer_tags(record, history, reviewer, assisted=True):
    annotations = {row["question_id"]: row for row in latest(history)
                   if row["annotator_id"] == reviewer and row["assisted"] == assisted}
    return [Tag(co=annotations[p.question.id]["co"], btl=annotations[p.question.id]["btl"])
            if p.question.id in annotations else Tag(co=p.co, btl=p.btl) for p in record.predictions]
