"""Strict annotation-based metrics; unlabeled records cannot become measured results."""

from collections import Counter

from legal_intelligence.brief import DATE_RE, MONEY_RE, ROLE_RE, build_brief
from legal_intelligence.preprocessing import text_passages
from legal_intelligence.review import compare_facts


def count_metrics(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "precision": precision,
        "recall": recall,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def edit_distance(reference, hypothesis):
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for i, a in enumerate(reference, 1):
        current = [i]
        for j, b in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def ocr_metrics(reference, hypothesis):
    if not reference.strip():
        raise ValueError("OCR reference must contain verified text.")
    chars = edit_distance(reference, hypothesis)
    words = edit_distance(reference.split(), hypothesis.split())
    return {
        "character_edits": chars,
        "reference_characters": len(reference),
        "word_edits": words,
        "reference_words": len(reference.split()),
        "cer": chars / len(reference),
        "wer": words / len(reference.split()),
    }


def require_annotation(record):
    if record.get("annotated") is not True or not record.get("reviewer", "").strip():
        raise ValueError("A record needs completed reference annotation and an identified reviewer.")


def entity_predictions(text):
    output = []
    for kind, pattern in [("date", DATE_RE), ("amount", MONEY_RE), ("party", ROLE_RE)]:
        for match in pattern.finditer(text):
            start, end = match.span("name") if kind == "party" else match.span()
            output.append(
                {
                    "type": f"party:{match.group('role').lower()}" if kind == "party" else kind,
                    "start": start,
                    "end": end,
                    "text": text[start:end],
                }
            )
    return output


def evaluate_entities(records):
    totals, per_type, per_record = Counter(), {}, []
    for record in records:
        require_annotation(record)
        gold = record["entities"]
        for e in gold:
            if (
                not (0 <= e["start"] < e["end"] <= len(record["text"]))
                or record["text"][e["start"] : e["end"]] != e["text"]
            ):
                raise ValueError("Gold entity offsets do not match the reference text.")
        predicted = entity_predictions(record["text"])
        key = lambda e: (e["type"], e["start"], e["end"])
        expected, actual = Counter(map(key, gold)), Counter(map(key, predicted))
        counts = (
            sum((actual & expected).values()),
            sum((actual - expected).values()),
            sum((expected - actual).values()),
        )
        totals.update(dict(zip(["tp", "fp", "fn"], counts)))
        for kind in {e["type"] for e in gold + predicted}:
            g = Counter(key(e) for e in gold if e["type"] == kind)
            p = Counter(key(e) for e in predicted if e["type"] == kind)
            c = per_type.setdefault(kind, Counter())
            c.update(tp=sum((p & g).values()), fp=sum((p - g).values()), fn=sum((g - p).values()))
        per_record.append({"id": record["id"], "metrics": count_metrics(*counts), "predicted": predicted})
    return {
        "records": len(records),
        "matching": "exact type and start/end character span",
        "micro": count_metrics(totals["tp"], totals["fp"], totals["fn"]),
        "per_type": {k: count_metrics(v["tp"], v["fp"], v["fn"]) for k, v in per_type.items()},
        "per_record": per_record,
    }


def change_key(item):
    return (
        item["kind"],
        (item.get("before") or {}).get("text"),
        (item.get("after") or {}).get("text"),
        tuple(sorted(item.get("changed_fields", []))),
    )


def evaluate_changes(records):
    totals, rows = Counter(), []
    for record in records:
        require_annotation(record)
        briefs = []
        for text in [record["before"], record["after"]]:
            briefs.append(build_brief(text_passages(text), {}, [])["facts"][:80])
        predictions = compare_facts(*briefs)
        actual = Counter(map(change_key, predictions))
        expected = Counter(map(change_key, record["changes"]))
        counts = (
            sum((actual & expected).values()),
            sum((actual - expected).values()),
            sum((expected - actual).values()),
        )
        totals.update(dict(zip(["tp", "fp", "fn"], counts)))
        rows.append({"id": record["id"], "metrics": count_metrics(*counts), "predictions": predictions})
    return {
        "pairs": len(records),
        "matching": "exact event kind, before/after statement and changed-field set",
        "micro": count_metrics(totals["tp"], totals["fp"], totals["fn"]),
        "per_pair": rows,
    }
