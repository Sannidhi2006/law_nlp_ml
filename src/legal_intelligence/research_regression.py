"""Controlled regression measurements, explicitly separate from real-world benchmarks."""

import io
import json
import textwrap
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

from legal_intelligence.artifacts import write_json
from legal_intelligence.data.store import connect
from legal_intelligence.pdf_processing import extract_pdf
from legal_intelligence.research_metrics import evaluate_changes, evaluate_entities, ocr_metrics


def fixtures():
    entities, changes = [], []
    for i in range(10):
        amount, date, party = f"Rs. {50000 + i * 1000:,}", f"{i + 1} March 2024", f"Person {i + 1}"
        text = f"Petitioner: {party}\nThe petitioner paid {amount} on {date}. The witness filed a receipt."
        gold = []
        for kind, value in [("party:petitioner", party), ("amount", amount), ("date", date)]:
            start = text.index(value)
            gold.append({"type": kind, "start": start, "end": start + len(value), "text": value})
        entities.append(
            {
                "id": f"positive-{i}",
                "text": text,
                "entities": gold,
                "annotated": True,
                "reviewer": "constructed-fixture",
                "scope": "synthetic regression",
            }
        )
        negative = f"The witness filed {i + 3} receipts and described a journey of 25 kilometres."
        entities.append(
            {
                "id": f"negative-{i}",
                "text": negative,
                "entities": [],
                "annotated": True,
                "reviewer": "constructed-fixture",
                "scope": "synthetic regression",
            }
        )
        before = f"The petitioner paid {amount} on {date} and filed the receipt."
        for kind, after, fields in [
            ("amount", before.replace(amount, f"Rs. {80000 + i * 1000:,}"), ["amount"]),
            ("date", before.replace(date, f"{i + 11} March 2024"), ["date"]),
            ("negation", before.replace("paid", "has not paid"), ["negation"]),
            ("wording", before.replace("petitioner", "respondent"), ["wording"]),
            ("unchanged", before, []),
        ]:
            events = (
                []
                if kind == "unchanged"
                else [
                    {
                        "kind": "possible_change",
                        "before": {"text": before},
                        "after": {"text": after},
                        "changed_fields": fields,
                    }
                ]
            )
            changes.append(
                {
                    "id": f"{kind}-{i}",
                    "before": before,
                    "after": after,
                    "changes": events,
                    "annotated": True,
                    "reviewer": "constructed-fixture",
                    "scope": "synthetic regression",
                }
            )
        addition = "The witness delivered a separate signed agreement from the warehouse."
        changes.append(
            {
                "id": f"addition-{i}",
                "before": before,
                "after": before + "\n\n" + addition,
                "changes": [
                    {
                        "kind": "new_statement",
                        "before": None,
                        "after": {"text": addition},
                        "changed_fields": [],
                    }
                ],
                "annotated": True,
                "reviewer": "constructed-fixture",
                "scope": "synthetic regression",
            }
        )
        changes.append(
            {
                "id": f"removal-{i}",
                "before": before + "\n\n" + addition,
                "after": before,
                "changes": [
                    {
                        "kind": "not_found_in_new_version",
                        "before": {"text": addition},
                        "after": None,
                        "changed_fields": [],
                    }
                ],
                "annotated": True,
                "reviewer": "constructed-fixture",
                "scope": "synthetic regression",
            }
        )
    return entities, changes


def controlled_ocr(settings, texts, directory):
    if not (settings.ocr_tessdata_dir / "eng.traineddata").is_file():
        return {"status": "unavailable", "reason": "English OCR language data missing."}
    directory.mkdir(parents=True, exist_ok=True)
    font_path = Path("C:/Windows/Fonts/times.ttf")
    if not font_path.is_file():
        return {"status": "unavailable", "reason": "Provide a local TrueType test font."}
    font = ImageFont.truetype(str(font_path), 28)
    rows = []
    for number, text in enumerate(texts):
        reference = " ".join(text.split())[:950]
        # Complete tokens only; the exact drawn string is the reference.
        reference = reference.rsplit(" ", 1)[0]
        image = Image.new("RGB", (1600, 1100), "white")
        draw = ImageDraw.Draw(image)
        draw.multiline_text((70, 80), textwrap.fill(reference, 95), font=font, fill="black", spacing=13)
        for condition in ["clear", "low_resolution", "noise"]:
            rendered = image.copy()
            if condition == "low_resolution":
                rendered = rendered.resize((640, 440)).resize(image.size)
            if condition == "noise":
                pixels = np.array(rendered)
                mask = np.random.default_rng(number + 42).random(pixels.shape[:2]) < 0.006
                pixels[mask] = 0
                rendered = Image.fromarray(pixels)
            data = io.BytesIO()
            rendered.save(data, format="PNG")
            document = pymupdf.open()
            page = document.new_page(width=800, height=550)
            page.insert_image(page.rect, stream=data.getvalue())
            pdf = document.tobytes()
            document.close()
            filename = f"{number:02}-{condition}"
            (directory / f"{filename}.pdf").write_bytes(pdf)
            started = time.perf_counter()
            passages, warnings = extract_pdf(pdf, settings)
            hypothesis = " ".join(" ".join(p.text for p in passages).split())
            metrics = ocr_metrics(reference, hypothesis)
            rows.append(
                {
                    "id": filename,
                    "condition": condition,
                    "reference": reference,
                    "hypothesis": hypothesis,
                    "metrics": metrics,
                    "seconds": time.perf_counter() - started,
                    "warnings": warnings,
                }
            )
    aggregate = {}
    for condition in ["clear", "low_resolution", "noise"]:
        subset = [r for r in rows if r["condition"] == condition]
        char_edits = sum(r["metrics"]["character_edits"] for r in subset)
        word_edits = sum(r["metrics"]["word_edits"] for r in subset)
        aggregate[condition] = {
            "pages": len(subset),
            "cer": char_edits / sum(r["metrics"]["reference_characters"] for r in subset),
            "wer": word_edits / sum(r["metrics"]["reference_words"] for r in subset),
            "mean_seconds": sum(r["seconds"] for r in subset) / len(subset),
        }
    return {
        "status": "measured",
        "scope": "controlled rendered pages from public training-corpus text",
        "conditions": aggregate,
        "per_page": rows,
        "limitations": [
            "Generated scans are not a representative benchmark of original court scans.",
            "Whitespace normalized; case and punctuation retained; no handwriting or multilingual evaluation.",
        ],
    }


def run_regression(settings, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    entity_rows, change_rows = fixtures()
    started = time.perf_counter()
    extraction = evaluate_entities(entity_rows)
    extraction["seconds"] = time.perf_counter() - started
    started = time.perf_counter()
    comparison = evaluate_changes(change_rows)
    comparison["seconds"] = time.perf_counter() - started
    with connect(settings.db_path) as db:
        corpus = db.execute(
            "SELECT case_id,full_text FROM cases WHERE split=? AND eligible=1 ORDER BY source_line LIMIT 30",
            ("train",),
        ).fetchall()
    review = [
        {
            "id": r["case_id"],
            "text": r["full_text"][:6000],
            "entities": [],
            "annotated": False,
            "reviewer": "",
        }
        for r in corpus
    ]
    for name, records in [
        ("synthetic_extraction", entity_rows),
        ("synthetic_changes", change_rows),
        ("extraction_annotation_template", review),
    ]:
        (output / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf8"
        )
    ocr = controlled_ocr(settings, [r["full_text"] for r in corpus[:10]], output / "ocr_pages")
    report = {
        "evaluated_at": datetime.now(UTC).isoformat(),
        "scope": "controlled regression; not expert validation",
        "extraction": extraction,
        "change_detection": comparison,
        "ocr": ocr,
        "pending": {
            "extraction": "30 real training-corpus samples prepared; independent span annotations required.",
            "change_detection": "Independent legal-document version pairs and expert change labels required.",
            "summary_factuality": "Expert ratings and agreement remain required.",
        },
        "limitations": [
            "Constructed fixtures measure covered behavior, not accuracy on unseen legal documents.",
            "Do not publish these regression F1 scores as legal-domain benchmark results.",
        ],
    }
    write_json(output / "report.json", report)
    return report
