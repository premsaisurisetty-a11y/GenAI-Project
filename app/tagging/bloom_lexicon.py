"""Revised Bloom's taxonomy action-verb lexicon, tuned for engineering exam papers.

Phrases are matched before single words, so "write a program" (Apply) wins over "write".
Edit this file to match your department's rubric; the rule-based voter reads it directly.
"""

from app.schemas import BloomLevel

R, U, AP, AN, EV, CR = (
    BloomLevel.REMEMBER,
    BloomLevel.UNDERSTAND,
    BloomLevel.APPLY,
    BloomLevel.ANALYZE,
    BloomLevel.EVALUATE,
    BloomLevel.CREATE,
)

PHRASES: dict[str, BloomLevel] = {
    "what is": R, "what are": R, "list out": R, "write short note": U, "write short notes": U,
    "give an example": U, "with an example": U, "with examples": U, "with a neat diagram": U,
    "write a program": AP, "write an algorithm": AP, "write a query": AP, "write the code": AP,
    "write a function": AP, "find the": AP, "draw the": AP, "trace the": AP,
    "differentiate between": AN, "distinguish between": AN, "compare and contrast": AN,
    "what is the difference": AN, "analyse the": AN, "analyze the": AN,
    "justify your answer": EV, "which is better": EV, "is it possible": EV,
    "design an algorithm": CR, "design a system": CR, "design a schema": CR, "propose a": CR,
    "develop a": CR, "come up with": CR,
}

VERBS: dict[BloomLevel, list[str]] = {
    R: ["define", "list", "state", "name", "identify", "recall", "recognize", "label", "enumerate",
        "mention", "outline", "who", "when", "where", "memorize", "reproduce", "tabulate"],
    U: ["explain", "describe", "discuss", "summarize", "summarise", "interpret", "illustrate",
        "classify", "paraphrase", "elaborate", "express", "infer", "relate", "represent",
        "review", "translate", "why", "how", "brief", "comment", "give"],
    AP: ["apply", "solve", "compute", "calculate", "implement", "use", "demonstrate", "execute",
         "determine", "construct", "convert", "derive", "show", "simulate", "sketch", "draw",
         "find", "evaluate the expression", "perform", "prepare", "trace", "predict", "write",
         "simplify", "prove", "verify", "obtain", "estimate", "modify"],
    AN: ["analyze", "analyse", "compare", "contrast", "differentiate", "distinguish", "examine",
         "categorize", "categorise", "deconstruct", "inspect", "investigate", "organize",
         "attribute", "break down", "debug", "diagnose", "test", "relationship", "correlate",
         "infer the cause", "identify the error"],
    EV: ["evaluate", "assess", "justify", "critique", "criticize", "judge", "argue", "defend",
         "recommend", "appraise", "conclude", "decide", "prioritize", "rank", "rate", "select",
         "support", "validate", "weigh", "choose", "measure the effectiveness"],
    CR: ["design", "create", "develop", "formulate", "propose", "compose", "construct a new",
         "devise", "plan", "generate", "invent", "build", "author", "integrate", "combine",
         "originate", "hypothesize", "hypothesise", "synthesize", "synthesise", "architect"],
}

# A question's first action verb usually carries the intent ("Explain ... and compare" -> mostly Explain).
FIRST_VERB_WEIGHT = 2.0
OTHER_VERB_WEIGHT = 1.0
