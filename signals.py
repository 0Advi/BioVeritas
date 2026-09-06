"""Rule-based warning signs and evidence markers.

The classifier returns a probability, which tells a reader *what* the model
concluded but never *why*. These pattern checks exist to give a reader
something they can verify for themselves: concrete phrases in their own text,
quoted back with an explanation.

They are deliberately transparent and independent of the model. They do not
adjust the credibility score -- a reader who disagrees with a flag can see
exactly what triggered it and discount it.
"""

import re

# Phrases that characterise health misinformation. Each carries a plain
# explanation, because a flag the reader cannot evaluate is not useful.
WARNING_PATTERNS = [
    (
        "absolute_cure",
        r"\b(cures?|curing|heals?)\s+(all|any|every|100%|completely)\b|\b(complete|total|permanent)\s+cure\b",
        "Claims a complete or universal cure. Real treatments are described with effect sizes and populations, not absolutes.",
    ),
    (
        "no_side_effects",
        r"\b(no|zero|without any)\s+(side[- ]effects?|adverse effects?|risks?)\b",
        "Claims no side effects at all. Effective interventions almost always carry some risk.",
    ),
    (
        "suppression",
        r"\b(big pharma|pharmaceutical (companies|giants|industry)|medical (establishment|mafia)|doctors?)\b[^.]{0,60}\b(hid(e|ing|den)|suppress|cover|don'?t want|won'?t tell|conspir)",
        "Alleges deliberate suppression by the medical profession or industry. A hallmark of misinformation.",
    ),
    (
        "secret_knowledge",
        r"\b(secret|hidden|banned|censored|forbidden)\s+(study|studies|cure|remedy|truth|research|knowledge)\b|\bthey don'?t want you to know\b",
        "Frames the claim as secret knowledge, which discourages the reader from checking sources.",
    ),
    (
        "miracle_language",
        r"\b(miracle|magical?|revolutionary breakthrough|one weird trick|shocking truth)\b",
        "Sensational framing. Clinical findings are usually reported in measured language.",
    ),
    (
        "instant_results",
        r"\b(instantly|overnight|immediately|within (24|48|72) hours|in (just )?\d+ (days?|hours?|weeks?))\b[^.]{0,40}\b(cure|heal|reverse|eliminate)",
        "Promises near-immediate results. Biological effects rarely work on these timescales.",
    ),
    (
        "detox_pseudoscience",
        r"\b(detoxif(y|ies|ication)|flush(es)? out toxins|alkaliz(e|es|ing)|cleanse your (body|blood|system))\b",
        "Uses detox or alkalisation language, which has no established clinical meaning.",
    ),
    (
        "anti_conventional",
        r"\b(chemotherapy|vaccines?|antibiotics?|medication)\b[^.]{0,50}\b(poison|toxic|useless|kills? more|causes? (cancer|autism))",
        "Asserts that standard treatment is harmful or useless without qualification.",
    ),
]

# Markers that a text is reporting evidence rather than asserting a claim.
# Their presence is not proof of truth -- fabricated claims can and do imitate
# them -- so they are reported as observations, never scored.
EVIDENCE_PATTERNS = [
    ("study_design", r"\b(randomi[sz]ed controlled trial|double[- ]blind|placebo[- ]controlled|meta[- ]analysis|systematic review|cohort study|longitudinal study|phase [123] trial)\b", "Names a study design"),
    ("citation", r"\b(doi:\s*10\.\d{4,}|et al\.?|published in|according to (a|the) (study|research|trial))\b", "Cites or attributes a source"),
    ("journal", r"\b(new england journal of medicine|the lancet|jama|the bmj|nature|science|cochrane|neurology|diabetes care)\b", "Names a journal"),
    ("institution", r"\b(who|cdc|fda|nih|ema|mayo clinic|johns hopkins|cleveland clinic|american heart association)\b", "Names a health institution"),
    ("sample_size", r"\b\d{2,3}(,\d{3})+\s+(participants?|patients?|adults?|people|subjects?)\b|\b\d+\s+(participants?|patients?|subjects?)\b", "States a sample size"),
    ("effect_size", r"\b\d{1,3}(\.\d+)?\s*%\s*(of|reduction|increase|efficacy|accuracy|lower|higher|response)\b|\bhazard ratio\b|\bconfidence interval\b|\bp\s*[<=]\s*0?\.\d+", "Reports a quantified effect"),
    ("hedging", r"\b(may|might|suggests?|associated with|correlat(ed|ion)|evidence indicates|appears to)\b", "Uses hedged language rather than certainty"),
]


def _find(patterns, text):
    found = []
    for name, pattern, description in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            phrase = match.group(0).strip()
            found.append(
                {
                    "id": name,
                    "phrase": phrase[:120],
                    "description": description,
                }
            )
    return found


def analyze_signals(text):
    """Return warning signs and evidence markers present in `text`."""
    warnings = _find(WARNING_PATTERNS, text)
    evidence = _find(
        [(n, p, d) for n, p, d in EVIDENCE_PATTERNS], text
    )
    return {
        "warnings": warnings,
        "evidence": evidence,
        "warning_count": len(warnings),
        "evidence_count": len(evidence),
    }
