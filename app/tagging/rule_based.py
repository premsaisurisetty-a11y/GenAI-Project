"""Voter 1: rule-based Bloom's level from action verbs (also the rule-based baseline in RC3)."""

from __future__ import annotations

import re
from functools import lru_cache

from app.schemas import BLOOM_LEVELS, BloomLevel, VoterResult
from app.tagging.bloom_lexicon import FIRST_VERB_WEIGHT, OTHER_VERB_WEIGHT, PHRASES, VERBS

SMOOTHING = 0.15  # keeps probabilities away from 0/1: verb rules are never certain


def _forms(verb: str) -> list[str]:
    if " " in verb:
        return [verb]
    forms = {verb, verb + "s", verb + "es", verb + "d", verb + "ed", verb + "ing"}
    if verb.endswith("e"):
        forms |= {verb[:-1] + "ing", verb + "d"}
    if verb.endswith("y"):
        forms |= {verb[:-1] + "ies", verb[:-1] + "ied"}
    return sorted(forms, key=len, reverse=True)


@lru_cache(maxsize=1)
def _patterns() -> list[tuple[re.Pattern[str], BloomLevel, str]]:
    entries: list[tuple[str, BloomLevel]] = list(PHRASES.items())
    entries += [(v, lvl) for lvl, verbs in VERBS.items() for v in verbs]
    # Longest entries first, so "construct a new" (Create) beats "construct" (Apply).
    entries.sort(key=lambda e: len(e[0]), reverse=True)
    pats: list[tuple[re.Pattern[str], BloomLevel, str]] = []
    for verb, lvl in entries:
        alt = "|".join(re.escape(f) for f in _forms(verb))
        pats.append((re.compile(rf"\b(?:{alt})\b", re.I), lvl, verb))
    return pats


def find_verbs(text: str) -> list[tuple[int, BloomLevel, str]]:
    """Return (position, level, verb) for every lexicon hit, phrases first, no overlaps."""
    hits: list[tuple[int, int, BloomLevel, str]] = []
    taken: list[tuple[int, int]] = []
    for pat, lvl, verb in _patterns():
        for m in pat.finditer(text):
            s, e = m.span()
            if any(s < te and e > ts for ts, te in taken):
                continue
            taken.append((s, e))
            hits.append((s, e, lvl, verb))
    hits.sort()
    return [(s, lvl, verb) for s, _, lvl, verb in hits]


def rule_vote(text: str) -> VoterResult:
    hits = find_verbs(text)
    scores = {lvl: 0.0 for lvl in BLOOM_LEVELS}
    for i, (_, lvl, _) in enumerate(hits):
        scores[lvl] += FIRST_VERB_WEIGHT if i == 0 else OTHER_VERB_WEIGHT

    total = sum(scores.values())
    if total == 0:
        # No verb found: weak prior toward Understand, very low confidence.
        probs = {lvl: 1 / 6 for lvl in BLOOM_LEVELS}
        probs[BloomLevel.UNDERSTAND] += 0.05
        z = sum(probs.values())
        probs = {k: v / z for k, v in probs.items()}
        return VoterResult(name="rules", level=BloomLevel.UNDERSTAND, probs=probs,
                           confidence=max(probs.values()), rationale="No Bloom action verb found.")

    raw = {lvl: s / total for lvl, s in scores.items()}
    probs = {lvl: (1 - SMOOTHING) * p + SMOOTHING / 6 for lvl, p in raw.items()}
    best = max(probs, key=probs.get)
    verbs = [v for _, _, v in hits]
    return VoterResult(
        name="rules",
        level=best,
        probs=probs,
        confidence=probs[best],
        rationale=f"Verb cues: {', '.join(dict.fromkeys(verbs))}",
    )
