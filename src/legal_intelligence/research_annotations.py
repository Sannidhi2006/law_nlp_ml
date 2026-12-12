"""CLI entry point for independently completed reference annotations."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from legal_intelligence.artifacts import write_json
from legal_intelligence.research_metrics import (
    evaluate_changes,
    evaluate_entities,
    ocr_metrics,
    require_annotation,
)


def evaluate_annotations(source, task, output):
    source, output = Path(source), Path(output)
    if output.exists():
        raise ValueError("Annotation results already exist; choose a new output path.")
    if source.stat().st_size > 50 * 1024 * 1024:
        raise ValueError("Annotation input exceeds 50 MB.")
    records = [
        json.loads(line) for line in source.read_text(encoding="utf-8-sig").splitlines() if line.strip()
    ]
    if not records or not all(isinstance(record, dict) for record in records):
        raise ValueError("Supply nonempty JSONL reference annotation objects.")
    ids = [record.get("id") for record in records]
    if any(not isinstance(identifier, str) or not identifier for identifier in ids) or len(ids) != len(
        set(ids)
    ):
        raise ValueError("Each annotation needs a unique nonempty string id.")
    try:
        if task == "entities":
            metrics = evaluate_entities(records)
        elif task == "changes":
            metrics = evaluate_changes(records)
        else:
            rows = []
            for record in records:
                require_annotation(record)
                rows.append({"id": record["id"], **ocr_metrics(record["reference"], record["hypothesis"])})
            metrics = {
                "per_record": rows,
                "cer": sum(r["character_edits"] for r in rows) / sum(r["reference_characters"] for r in rows),
                "wer": sum(r["word_edits"] for r in rows) / sum(r["reference_words"] for r in rows),
            }
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Annotation schema is incomplete: {exc}") from exc
    result = {
        "evaluated_at": datetime.now(UTC).isoformat(),
        "task": task,
        "records": len(records),
        "annotation_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "reviewers": sorted({r["reviewer"] for r in records}),
        "metrics": metrics,
        "note": "Reviewer identities and independent annotation quality are not authenticated by this scorer.",
    }
    write_json(output, result)
    return result
