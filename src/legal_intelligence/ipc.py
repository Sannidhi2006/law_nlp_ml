"""Explicit IPC mentions and faithful feature explanations for the local linear model."""

import re

import numpy as np

from legal_intelligence.preprocessing import sentences
from legal_intelligence.schemas import IPCMention, Reference

NUMBER = r"\d{1,3}(?!\d)(?:\s*-?\s*[A-Z]\b)?(?:\s*\([a-zA-Z0-9]+\))*"
CONNECTOR = r"(?:,|/|&|\band\b|\br\.?\s*/\s*w\.?|\bread\s+with\b|\bto\b|[-–])"
NUMBER_LIST = rf"{NUMBER}(?:\s*{CONNECTOR}\s*(?:sections?\s+)?{NUMBER})*"
IPC_NAME = r"(?:Indian\s+Penal\s+Code|I\.?\s*P\.?\s*C\.?)"
SECTION_RE = re.compile(rf"\b(?:sections?|secs?\.?|s\.)\s*(?P<numbers>{NUMBER_LIST})", re.IGNORECASE)
IPC_PREFIX_RE = re.compile(
    rf"\b{IPC_NAME}\s*(?:[,;:]\s*)?(?:sections?\s+)?(?P<numbers>{NUMBER_LIST})", re.IGNORECASE
)
ACT_RE = re.compile(
    rf"^\s*(?:(?:of|under|in)\s+)?(?:the\s+)?(?P<act>{IPC_NAME}|"
    r"Code\s+of\s+Criminal\s+Procedure|Cr\.?\s*P\.?\s*C\.?|"
    r"(?:Indian\s+)?Evidence\s+Act|Bharatiya\s+Nyaya\s+Sanhita|BNS|Constitution)\b",
    re.IGNORECASE,
)


def _numbers(expression):
    matches = list(re.finditer(NUMBER, expression, re.IGNORECASE))
    values = []
    for i, match in enumerate(matches):
        number = re.sub(r"\s+|-", "", match.group()).upper()
        if (
            i
            and values
            and re.fullmatch(
                r"\s*(?:to|[-–])\s*", expression[matches[i - 1].end() : match.start()], re.IGNORECASE
            )
        ):
            previous = values[-1]
            if previous.isdigit() and number.isdigit() and 0 < int(number) - int(previous) <= 30:
                values.extend(str(n) for n in range(int(previous) + 1, int(number)))
        if 1 <= int(re.match(r"\d+", number).group()) <= 511:
            values.append(number)
    return list(dict.fromkeys(values))


def _evidence(passage, start, end):
    for sentence in sentences([passage]):
        if sentence.start_char <= start and sentence.end_char >= end:
            return sentence
    local_start = max(0, start - passage.start_char - 180)
    local_end = min(len(passage.text), end - passage.start_char + 280)
    return passage.model_copy(
        update={
            "text": passage.text[local_start:local_end],
            "start_char": passage.start_char + local_start,
            "end_char": passage.start_char + local_end,
        }
    )


def extract_ipc_mentions(passages):
    groups = {}
    for passage in passages:
        found = []
        for match in SECTION_RE.finditer(passage.text):
            act = ACT_RE.match(passage.text[match.end() :])
            if act and re.fullmatch(IPC_NAME, act["act"], re.IGNORECASE):
                found.append((match.start(), match.end() + act.end(), match["numbers"]))
        for match in IPC_PREFIX_RE.finditer(passage.text):
            # A bare year following the act's name is not a section reference.
            if not any(start <= match.start() < end for start, end, _ in found):
                found.append((match.start(), match.end(), match["numbers"]))
        for start, end, expression in found:
            reference = Reference(
                text=passage.text[start:end],
                kind="provision",
                method="explicit_ipc_reference",
                page=passage.page,
                paragraph=passage.paragraph,
                start_char=passage.start_char + start,
                end_char=passage.start_char + end,
            )
            evidence = _evidence(passage, reference.start_char, reference.end_char)
            for number in _numbers(expression):
                group = groups.setdefault(number, IPCMention(section_number=number, mention_count=0))
                group.mention_count += 1
                group.references.append(reference)
                if passage.page is not None and passage.page not in group.pages:
                    group.pages.append(passage.page)
                if len(group.evidence) < 3 and not any(
                    item.text == evidence.text and item.page == evidence.page for item in group.evidence
                ):
                    group.evidence.append(evidence)
    return sorted(
        groups.values(),
        key=lambda item: (int(re.match(r"\d+", item.section_number).group()), item.section_number),
    )


def explain_suggestions(bundle, features, narrative, suggestions):
    """Expose positive coefficient × TF-IDF terms; never call these a legal finding."""
    pipeline = bundle["pipeline"]
    classifier = pipeline.named_steps.get("classifier")
    vectorizer = pipeline.named_steps.get("tfidf")
    if not hasattr(classifier, "estimators_") or vectorizer is None:
        return
    vector = pipeline[:-1].transform([features]).tocsr()
    terms = vectorizer.get_feature_names_out()
    positions = {label: i for i, label in enumerate(bundle["labels"])}
    for suggestion in suggestions:
        estimator = classifier.estimators_[positions[suggestion.label]]
        if not hasattr(estimator, "coef_"):
            continue
        contributions = vector.data * estimator.coef_[0, vector.indices]
        positive = [
            int(i)
            for i in np.argsort(contributions)[::-1]
            if contributions[i] > 0
            and "legal_provision" not in terms[vector.indices[i]]
            and re.search(r"[a-zA-Z]", terms[vector.indices[i]])
        ][:6]
        suggestion.trigger_terms = [str(terms[vector.indices[i]]) for i in positive]
        ranked = []
        for index, passage in enumerate(narrative):
            cleaned = " ".join(passage.text.lower().split())
            hits = sum(
                float(contributions[i])
                for i in positive
                if re.search(rf"(?<!\w){re.escape(str(terms[vector.indices[i]]))}(?!\w)", cleaned)
            )
            if hits > 0:
                ranked.append((hits, index, passage))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        suggestion.evidence = [item[2] for item in ranked[:2]]
