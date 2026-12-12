"""Extractive case briefs with source offsets and coverage of the judgment's conclusion."""

import re
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from legal_intelligence.preprocessing import sentences
from legal_intelligence.schemas import SummarySection

BACKGROUND = "Background and evidence"
ASSESSMENT = "Court's assessment"
DECISION = "Decision and directions"


@dataclass(frozen=True)
class SummaryOptions:
    centrality: bool = True
    position: bool = True
    redundancy: bool = True
    reserve_roles: bool = True


HEADER_RE = re.compile(
    r"^(?:REPORTABLE|NON.REPORTABLE|IN THE .*COURT|CRIMINAL APPEAL NO|CIVIL APPEAL NO|"
    r"J\s*U\s*D\s*G\s*M\s*E\s*N\s*T|Signature Not Verified|Digitally signed|\d{4} INSC)\b",
    re.IGNORECASE,
)
OUTCOME_RE = re.compile(
    r"\b(?:appeals?|petitions?|applications?|revisions?)\s+"
    r"(?:(?:is|are|stands?|hereby|accordingly|therefore|thus|partly|partially)[,\s]+)*"
    r"(?:dismissed|allowed|disposed)|\b(?:we\s+(?:therefore\s+|accordingly\s+)?(?:allow|dismiss)|"
    r"no reason to interfere|(?:conviction|sentence|orders?)\s+(?:(?:is|are|stands?)\s+)?set aside|"
    r"stands? vacated|directed to surrender|shall be released|bail is granted)\b",
    re.IGNORECASE,
)
ASSESSMENT_RE = re.compile(
    r"\b(?:we (?:find|hold|agree|disagree|are|have|see)|in our (?:view|opinion)|"
    r"(?:evidence|testimony)\s+(?:is|was|of|establishes)|not required to establish|"
    r"cannot be (?:accepted|sustained)|well.settled|principle|corroborat\w*|"
    r"(?:reliable|credible) (?:eye.?witness|evidence)|lack or absence of motive)\b",
    re.IGNORECASE,
)


def summary_candidates(passages):
    candidates, seen = [], set()
    for sentence in sentences(passages):
        prefix = re.match(r"^\s*(?:\d{1,3}[.)]\s+)", sentence.text)
        if prefix:
            sentence = sentence.model_copy(
                update={
                    "text": sentence.text[prefix.end() :],
                    "start_char": sentence.start_char + prefix.end(),
                }
            )
        compact = " ".join(sentence.text.split())
        key = re.sub(r"\W+", "", compact.casefold())
        if not key or key in seen or HEADER_RE.search(compact):
            continue
        if len(re.findall(r"[A-Za-z]+", compact)) < 5 and not OUTCOME_RE.search(compact):
            continue
        seen.add(key)
        candidates.append(sentence)
    useful = [
        item
        for item in candidates
        if (len(item.text) >= 45 or OUTCOME_RE.search(item.text))
        and len(item.text) <= 1600
        and re.search(r"[.!?][\s\"'”’)]*$", item.text)
        and re.match(r"[\s\"'“‘(]*[A-Z]", item.text)
        and not re.search(r"\b(?:cm\s*x|incised wound|incised stab wound)\b", item.text, re.IGNORECASE)
    ]
    return useful or candidates


def _role(sentence, position):
    if (
        position >= 0.55
        and OUTCOME_RE.search(sentence.text)
        and not sentence.text.lstrip().startswith(("“", '"', "‘"))
    ):
        return DECISION
    reasoning = ASSESSMENT_RE.search(sentence.text) or re.search(
        r"\b(?:motive|credibility|circumstantial evidence|burden of proof|settled law)\b",
        sentence.text,
        re.IGNORECASE,
    )
    if reasoning and (position >= 0.25 or re.match(r"(?:We|In our)\b", sentence.text)):
        return ASSESSMENT
    return BACKGROUND


def summarize_with_sections(passages, length=5, max_candidates=1200, options=None):
    options = options or SummaryOptions()
    candidates = summary_candidates(passages)
    if not candidates or length <= 0:
        return [], []
    max_candidates = max(1, max_candidates)
    # Sample the whole judgment, preserving its opening and conclusion under the memory cap.
    positions = np.arange(len(candidates), dtype=float) / max(len(candidates) - 1, 1)
    if len(candidates) == 1:
        positions[0] = 1
    if len(candidates) > max_candidates:
        edge = max_candidates // 4
        indices = sorted(
            {
                *range(edge),
                *range(len(candidates) - edge, len(candidates)),
                *np.linspace(edge, len(candidates) - edge - 1, max_candidates - 2 * edge, dtype=int),
            }
        )
        candidates = [candidates[i] for i in indices]
        positions = positions[indices]
    roles = [_role(item, position) for item, position in zip(candidates, positions)]
    try:
        matrix = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True, max_features=30000
        ).fit_transform([item.text for item in candidates])
    except ValueError:
        chosen = list(range(min(length, len(candidates))))
    else:
        centroid = np.asarray(matrix.mean(axis=0)).ravel()
        centroid /= max(np.linalg.norm(centroid), 1e-12)
        centrality = np.asarray(matrix @ centroid).ravel()
        centrality /= max(centrality.max(), 1e-12)
        scores = (0.55 if options.centrality else 0) * centrality + 0.12 * np.asarray(
            [min(len(item.text.split()), 35) / 35 for item in candidates]
        )
        for i, item in enumerate(candidates):
            if roles[i] == DECISION:
                scores[i] += 0.45 + (0.12 * positions[i] if options.position else 0)
                if re.search(
                    r"\b(?:appeals?|petitions?|applications?)\b[\s\S]{0,45}\b(?:allowed|dismissed|disposed)\b",
                    item.text,
                    re.IGNORECASE,
                ):
                    scores[i] += 0.25
            if roles[i] == BACKGROUND:
                if options.position:
                    scores[i] += 0.22 * (1 - positions[i])
                if re.search(
                    r"\b(?:convicted|charged|alleged|incident|contract|agreement)\b", item.text, re.IGNORECASE
                ):
                    scores[i] += 0.08
            if re.search(r"\b(?:brief facts|prosecution case|facts of the case)\b", item.text, re.IGNORECASE):
                scores[i] += 0.18
            if re.search(
                r"\b(?:AIR|SCC)\b|it was held|as under|this is what was held", item.text, re.IGNORECASE
            ):
                scores[i] -= 0.4
            if len(item.text.split()) > 110:
                scores[i] -= 0.15
        chosen, redundancy = [], np.zeros(len(candidates))

        def choose(index):
            chosen.append(index)
            if options.redundancy:
                redundancy[:] = np.maximum(redundancy, (matrix @ matrix[index].T).toarray().ravel())

        # Reserve space for the final decision instead of letting repeated factual terms crowd it out.
        for role in (DECISION, BACKGROUND, ASSESSMENT) if options.reserve_roles else ():
            available = [i for i, item_role in enumerate(roles) if item_role == role and i not in chosen]
            if available and len(chosen) < length:
                choose(max(available, key=lambda i: scores[i] - 0.3 * redundancy[i]))
        while len(chosen) < min(length, len(candidates)):
            ranking = scores - 0.4 * redundancy
            ranking[chosen] = -np.inf
            limits = {
                BACKGROUND: max(1, round(length * 0.4)),
                ASSESSMENT: max(1, (length + 2) // 3),
                DECISION: max(1, length // 3),
            }
            eligible = [
                i
                for i in range(len(candidates))
                if i not in chosen and sum(roles[j] == roles[i] for j in chosen) < limits[roles[i]]
            ]
            if eligible:
                ranking[[i for i in range(len(candidates)) if i not in eligible]] = -np.inf
            choose(int(np.argmax(ranking)))
    chosen.sort()
    selected = [candidates[i] for i in chosen]
    sections = [
        SummarySection(title=role, sentences=[candidates[i] for i in chosen if roles[i] == role])
        for role in (BACKGROUND, ASSESSMENT, DECISION)
        if any(roles[i] == role for i in chosen)
    ]
    return selected, sections


def summarize(passages, length=5, max_candidates=1200, options=None):
    return summarize_with_sections(passages, length, max_candidates, options)[0]
