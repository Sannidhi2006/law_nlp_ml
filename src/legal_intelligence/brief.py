"""Source-linked document intelligence using deterministic NLP, without generated facts."""

import re
from datetime import datetime
from decimal import Decimal, InvalidOperation

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from legal_intelligence.preprocessing import DATE_RE, sentences

MONEY_RE = re.compile(
    r"(?:₹\s*|\b(?:INR|Rs\.?|Rupees)\s*)(?P<amount>\d[\d,]*(?:\.\d+)?)"
    r"(?:\s*(?P<unit>lakhs?|lacs?|crores?|millions?|thousands?))?",
    re.IGNORECASE,
)
ROLE_RE = re.compile(
    r"^\s*(?P<role>petitioner|respondent|appellant|complainant|accused|defendant|plaintiff|"
    r"advocate|counsel|judge)\s*:\s*(?P<name>[^\n;]+)",
    re.IGNORECASE | re.MULTILINE,
)
DENIAL_RE = re.compile(
    r"\b(?:den(?:y(?:ing)?|ies|ied)|disput(?:e[sd]?|ing)|refut(?:e[sd]?|ing)|"
    r"contest(?:s|ed|ing)?|not admitted)\b",
    re.IGNORECASE,
)
ALLEGATION_RE = re.compile(
    r"\b(?:alleg\w*|claim(?:s|ed|ing)?|according to|complainant (?:said|stated))\b", re.IGNORECASE
)
DECISION_RE = re.compile(
    r"\b(?:court\s+(?:(?:has|had|hereby)\s+)?(?:dismissed|allowed|ordered|directed)|"
    r"(?:appeal|petition|application|complaint)\s+(?:(?:is|was|stands|hereby|accordingly)\s+)*"
    r"(?:dismissed|allowed|disposed)|we\s+(?:hold|allow|dismiss|direct)|bail is granted)\b",
    re.IGNORECASE,
)
EVIDENCE_RE = re.compile(
    r"\b(?:receipts?|exhibits?|invoices?|messages?|emails?|e-mails?|"
    r"agreements?|contracts?|testimony|witness\w*|bank statements?|FIR|reports?)\b",
    re.IGNORECASE,
)
ACTION_RE = re.compile(
    r"\b(?:paid|transferred|received|delivered|promised|filed|arrested|"
    r"signed|registered|issued|repaid|refunded|injured|died|purchased)\b",
    re.IGNORECASE,
)


def document_sentences(passages):
    # spaCy's blank English tokenizer can split "Rs. 85,000" at the currency abbreviation.
    # Join only contiguous spans within the same passage, preserving the original slice.
    result = []
    for passage in passages:
        items = sentences([passage])
        i = 0
        while i < len(items):
            item = items[i]
            if (
                i + 1 < len(items)
                and re.search(r"\bRs\.$", item.text)
                and re.match(r"\s*\d", items[i + 1].text)
            ):
                end = items[i + 1].end_char
                item = item.model_copy(
                    update={
                        "text": passage.text[item.start_char - passage.start_char : end - passage.start_char],
                        "end_char": end,
                    }
                )
                i += 1
            result.append(item)
            i += 1
    return result


def stance(text):
    if DENIAL_RE.search(text):
        return "disputed statement"
    if ALLEGATION_RE.search(text):
        return "allegation"
    if DECISION_RE.search(text):
        return "decision-language excerpt"
    return "document statement"


def evidence_for(passage, start, end, sentence_list):
    absolute_start, absolute_end = passage.start_char + start, passage.start_char + end
    for sentence in sentence_list:
        if (
            sentence.source_id == passage.source_id
            and sentence.page == passage.page
            and sentence.start_char <= absolute_start
            and sentence.end_char >= absolute_end
        ):
            return sentence
    # Handles PDF line breaks and money expressions split by the sentence tokenizer.
    lo, hi = max(0, start - 140), min(len(passage.text), end + 180)
    return passage.model_copy(
        update={
            "text": passage.text[lo:hi],
            "start_char": passage.start_char + lo,
            "end_char": passage.start_char + hi,
        }
    )


def normalize_date(value):
    value = re.sub(r"(\d)(?:st|nd|rd|th)\b", r"\1", value, flags=re.IGNORECASE)
    value = re.sub(r"\s+", " ", value.replace(",", "")).strip()
    # Two-digit years have no unambiguous century: retain the source mention without guessing.
    formats = ("%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y", "%d-%m-%Y", "%d %B %Y", "%d %b %Y")
    for fmt in formats:
        try:
            return datetime.strptime(value, fmt).date().isoformat()
        except ValueError:
            pass
    return None


def build_brief(passages, details, references):
    sentence_list = document_sentences(passages)
    facts, timeline, amounts, parties, evidence_items = [], [], [], [], []
    seen = set()
    for sentence in sentence_list:
        text = sentence.text
        if not (
            ACTION_RE.search(text)
            or ALLEGATION_RE.search(text)
            or DENIAL_RE.search(text)
            or DECISION_RE.search(text)
            or EVIDENCE_RE.search(text)
        ):
            continue
        key = " ".join(text.casefold().split())
        if key in seen:
            continue
        seen.add(key)
        fact = {
            "id": f"fact-{len(facts) + 1}",
            "text": text,
            "status": stance(text),
            "evidence": sentence.model_dump(),
            "verified": False,
        }
        facts.append(fact)
        if EVIDENCE_RE.search(text):
            evidence_items.append(fact)
    for passage in passages:
        for match in DATE_RE.finditer(passage.text):
            context = evidence_for(passage, match.start(), match.end(), sentence_list)
            timeline.append(
                {
                    "date_text": match.group(),
                    "normalized_date": normalize_date(match.group()),
                    "description": context.text,
                    "status": stance(context.text),
                    "evidence": context.model_dump(),
                    "date_role": "unverified",
                }
            )
        for match in MONEY_RE.finditer(passage.text):
            unit = (match.group("unit") or "").casefold()
            multiplier = (
                100000
                if unit.startswith(("lac", "lakh"))
                else (
                    10000000
                    if unit.startswith("crore")
                    else 1000000
                    if unit.startswith("million")
                    else 1000
                    if unit.startswith("thousand")
                    else 1
                )
            )
            try:
                value = str(Decimal(match.group("amount").replace(",", "")) * multiplier)
            except InvalidOperation:
                value = None
            context = evidence_for(passage, match.start(), match.end(), sentence_list)
            amounts.append(
                {
                    "text": match.group(),
                    "currency": "INR",
                    "normalized_value": value,
                    "evidence": context.model_dump(),
                }
            )
        for match in ROLE_RE.finditer(passage.text):
            parties.append(
                {
                    "name": match.group("name").strip(),
                    "role": match.group("role").lower(),
                    "method": "explicit role heading",
                    "evidence": evidence_for(passage, match.start(), match.end(), sentence_list).model_dump(),
                }
            )
    timeline.sort(key=lambda item: (item["normalized_date"] is None, item["normalized_date"] or ""))
    questions = []
    if any(f["status"] == "disputed statement" for f in facts):
        questions.append("Which original records support each side of the disputed statements?")
    if amounts:
        questions.append(
            "For each amount, verify its purpose, transaction record, and any repayment or adjustment."
        )
    if not any(f["status"] == "decision-language excerpt" for f in facts):
        questions.append("Is an operative court order available? No explicit decision language was detected.")
    if references:
        questions.append("Check each cited provision against the named Act and the relevant time period.")
    if not details.get("judgment_date"):
        questions.append(
            "Confirm the judgment date from the document heading; event dates are not judgment dates."
        )
    words = sum(len(p.text.split()) for p in passages)
    total = {
        "facts": len(facts),
        "timeline": len(timeline),
        "amounts": len(amounts),
        "parties": len(parties),
        "evidence_items": len(evidence_items),
    }
    return {
        "method": "Source-linked rules and extractive NLP; statements require human verification.",
        "facts": facts[:80],
        "timeline": timeline[:100],
        "amounts": amounts[:80],
        "parties": parties[:50],
        "evidence_items": evidence_items[:40],
        "decisions": [f for f in facts if f["status"] == "decision-language excerpt"][-10:],
        "review_questions": questions,
        "counts": total,
        "coverage": {
            "words": words,
            "passages": len(passages),
            "pages": len({p.page for p in passages if p.page is not None}) or None,
            "display_limits": {
                "facts": 80,
                "timeline": 100,
                "amounts": 80,
                "parties": 50,
                "evidence_items": 40,
                "decisions": 10,
            },
            "note": "Counts refer to detected mentions, not verified events or unique facts.",
        },
    }


def answer_from_sources(passages, question, top_k=3):
    """Return ranked excerpts, never a synthesized legal answer or inference."""
    candidates = document_sentences(passages)
    # Small, explicit vocabulary expansion bridges common question/excerpt wording.
    groups = [
        (
            {"payment", "paid", "amount", "money", "transferred"},
            "payment paid amount money transferred received rupees",
        ),
        (
            {"evidence", "proof", "documents"},
            "evidence proof receipt messages testimony witness exhibit invoice agreement report",
        ),
        (
            {"order", "ordered", "decision", "outcome"},
            "order ordered decision dismissed allowed directed disposed",
        ),
        ({"delivery", "delivered", "goods"}, "delivery delivered goods equipment"),
    ]
    original_tokens = set(re.findall(r"[a-z]+", question.casefold()))
    expanded = question + " " + " ".join(words for triggers, words in groups if original_tokens & triggers)
    tokens = {t.lower() for t in re.findall(r"[A-Za-z]{3,}|\d+", expanded)} - ENGLISH_STOP_WORDS
    if not candidates or not tokens:
        return {"status": "insufficient_evidence", "excerpts": [], "method": "extractive passage retrieval"}
    try:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        matrix = vectorizer.fit_transform([p.text for p in candidates])
        scores = np.asarray((matrix @ vectorizer.transform([expanded]).T).toarray()).ravel()
    except ValueError:
        scores = np.zeros(len(candidates))
    ranking = scores.copy()
    for i, candidate in enumerate(candidates):
        if scores[i] <= 0:
            continue
        if original_tokens & {
            "payment",
            "payments",
            "paid",
            "amount",
            "money",
            "transferred",
        } and MONEY_RE.search(candidate.text):
            ranking[i] += 0.24
        if original_tokens & {"evidence", "proof", "documents"} and EVIDENCE_RE.search(candidate.text):
            ranking[i] += 0.16
        if original_tokens & {"order", "ordered", "decision", "outcome"} and DECISION_RE.search(
            candidate.text
        ):
            ranking[i] += 0.20
    selected = []
    for i in np.argsort(-ranking, kind="stable"):
        words = set(re.findall(r"[a-z]{3,}|\d+", candidates[i].text.lower()))
        if scores[i] < 0.08 or not tokens & words:
            continue
        selected.append(
            {
                "passage": candidates[i].model_dump(),
                "similarity": float(scores[i]),
                "ranking_score": float(ranking[i]),
            }
        )
        if len(selected) >= top_k:
            break
    return {
        "status": "excerpts_found" if selected else "insufficient_evidence",
        "excerpts": selected,
        "method": "TF-IDF sentence retrieval; excerpts may not answer the question completely",
        "message": "Check the original context. No generated answer or legal conclusion is supplied.",
    }
