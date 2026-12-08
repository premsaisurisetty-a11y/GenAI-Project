"""Voter 3: map each question to its most similar Course Outcome.

Uses Sentence-BERT when sentence-transformers is installed (and USE_SBERT=1),
otherwise TF-IDF cosine similarity, which needs no download.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.config import settings
from app.schemas import CourseOutcome


@dataclass
class COMatch:
    co: str | None
    similarity: float
    margin: float            # top-1 minus top-2 similarity
    ranked: list[tuple[str, float]]
    co_text: str | None


class COMapper:
    def __init__(self, outcomes: list[CourseOutcome]):
        self.outcomes = outcomes
        self.backend = "none"
        self._sbert = None
        self._tfidf = None
        if not outcomes:
            return
        if settings.USE_SBERT:
            try:
                from sentence_transformers import SentenceTransformer

                self._sbert = SentenceTransformer(settings.SBERT_MODEL)
                self._co_vecs = self._sbert.encode([c.text for c in outcomes], normalize_embeddings=True)
                self.backend = "sbert"
            except Exception:  # not installed or no network: fall back quietly
                self._sbert = None
        if self._sbert is None:
            from sklearn.feature_extraction.text import TfidfVectorizer

            self._tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
            self._co_vecs = self._tfidf.fit_transform([c.text for c in outcomes])
            self.backend = "tfidf"

    def _sims(self, texts: list[str]) -> np.ndarray:
        if self._sbert is not None:
            q = self._sbert.encode(texts, normalize_embeddings=True)
            return q @ self._co_vecs.T
        from sklearn.metrics.pairwise import cosine_similarity

        return cosine_similarity(self._tfidf.transform(texts), self._co_vecs)

    def match_many(self, texts: list[str]) -> list[COMatch]:
        if not self.outcomes:
            return [COMatch(None, 0.0, 0.0, [], None) for _ in texts]
        sims = self._sims(texts)
        out = []
        for row in sims:
            order = np.argsort(-row)
            ranked = [(self.outcomes[i].id, float(row[i])) for i in order]
            top = ranked[0]
            margin = top[1] - ranked[1][1] if len(ranked) > 1 else top[1]
            out.append(COMatch(top[0], top[1], margin, ranked, self.outcomes[order[0]].text))
        return out
