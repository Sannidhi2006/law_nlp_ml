"""Reproducible IN-Abs evaluation; source snapshots, fixed budgets and paired intervals."""

import csv
import hashlib
import json
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

from legal_intelligence.artifacts import write_json
from legal_intelligence.preprocessing import text_passages
from legal_intelligence.summarization import SummaryOptions, summarize, summary_candidates


def lexrank(passages, length=5):
    candidates = summary_candidates(passages)
    if len(candidates) > 1200:
        candidates = [candidates[i] for i in np.linspace(0, len(candidates) - 1, 1200, dtype=int)]
    if len(candidates) <= length:
        return candidates
    try:
        matrix = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit_transform(
            [p.text for p in candidates]
        )
    except ValueError:
        return candidates[:length]
    graph = (matrix @ matrix.T).toarray()
    np.fill_diagonal(graph, 0)
    graph[graph < 0.1] = 0
    empty = graph.sum(axis=1) == 0
    graph[empty] = 1
    graph /= graph.sum(axis=1, keepdims=True)
    score = np.full(len(candidates), 1 / len(candidates))
    for _ in range(100):
        updated = 0.15 / len(candidates) + 0.85 * graph.T @ score
        if np.abs(updated - score).sum() < 1e-8:
            score = updated
            break
        score = updated
    chosen = sorted(np.argsort(-score, kind="stable")[:length])
    return [candidates[i] for i in chosen]


def benchmark_pairs(archive):
    folders = {}
    for folder in ("judgement", "summary"):
        selected = {}
        for name in archive.namelist():
            path = PurePosixPath(name)
            if (
                path.suffix == ".txt"
                and "IN-Abs" in path.parts
                and "test-data" in path.parts
                and path.parent.name == folder
                and "__MACOSX" not in path.parts
                and not path.name.startswith(".")
            ):
                if path.name in selected:
                    raise ValueError("Duplicate benchmark case identifier.")
                selected[path.name] = name
        folders[folder] = selected
    if len(folders["judgement"]) != 100 or set(folders["judgement"]) != set(folders["summary"]):
        raise ValueError("Expected all 100 matched IN-Abs test cases.")
    return folders


def evaluate_summaries(archive_path, output, sentences=5):
    from rouge_score.rouge_scorer import RougeScorer

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    archive_path = Path(archive_path)
    if hashlib.md5(archive_path.read_bytes()).hexdigest() != "c77948fe580d26200f5c9fe53b81485d":
        raise ValueError("IN-Abs archive differs from the pinned Zenodo release checksum.")
    scorer = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    variants = {
        "project": SummaryOptions(),
        "without_redundancy": SummaryOptions(redundancy=False),
        "without_position": SummaryOptions(position=False),
        "without_centrality": SummaryOptions(centrality=False),
        "without_role_reservation": SummaryOptions(reserve_roles=False),
    }
    rows, predictions = [], []
    with zipfile.ZipFile(archive_path) as archive:
        pairs = benchmark_pairs(archive)
        for number, case in enumerate(sorted(pairs["judgement"]), 1):
            raw = archive.read(pairs["judgement"][case])
            raw_reference = archive.read(pairs["summary"][case])
            document, reference = raw.decode("utf-8-sig").strip(), raw_reference.decode("utf-8-sig").strip()
            passages = text_passages(document, source_id=case)
            methods = {**variants, "lead_sentences": None, "lexrank": None}
            record = {
                "case_id": case,
                "document_sha256": hashlib.sha256(raw).hexdigest(),
                "reference_sha256": hashlib.sha256(raw_reference).hexdigest(),
                "document_archive_path": pairs["judgement"][case],
                "reference_archive_path": pairs["summary"][case],
                "reference": reference,
                "methods": {},
            }
            for method in methods:
                started = time.perf_counter()
                with threadpool_limits(limits=1):
                    if method == "lead_sentences":
                        selected = summary_candidates(passages)[:sentences]
                    elif method == "lexrank":
                        selected = lexrank(passages, sentences)
                    else:
                        selected = summarize(passages, sentences, options=variants[method])
                hypothesis = "\n".join(p.text for p in selected)
                assert all(document[p.start_char : p.end_char] == p.text for p in selected)
                metrics = scorer.score(reference, hypothesis)
                row = {
                    "case_id": case,
                    "method": method,
                    "sentences": len(selected),
                    "words": len(hypothesis.split()),
                    "seconds": time.perf_counter() - started,
                    **{f"{k}_f1": float(v.fmeasure) for k, v in metrics.items()},
                }
                rows.append(row)
                record["methods"][method] = {
                    "summary": hypothesis,
                    "source_spans": [p.model_dump() for p in selected],
                }
            # Additional lead baseline with exactly the project's output word budget, independent of references.
            budget = len(record["methods"]["project"]["summary"].split())
            hypothesis = " ".join(document.split()[:budget])
            metrics = scorer.score(reference, hypothesis)
            rows.append(
                {
                    "case_id": case,
                    "method": "matched_word_lead",
                    "sentences": None,
                    "words": budget,
                    "seconds": None,
                    **{f"{k}_f1": float(v.fmeasure) for k, v in metrics.items()},
                }
            )
            predictions.append(record)
            if number % 10 == 0:
                print(
                    f"Summary benchmark {number}/100: production, two sentence baselines, word baseline, four ablations.",
                    flush=True,
                )
    methods = sorted({r["method"] for r in rows})
    rng = np.random.default_rng(42)
    resamples = rng.integers(0, 100, size=(2000, 100))
    aggregates = {}
    project = [r for r in rows if r["method"] == "project"]
    for method in methods:
        subset = [r for r in rows if r["method"] == method]
        aggregates[method] = {
            "cases": len(subset),
            "mean_words": float(np.mean([r["words"] for r in subset])),
            "mean_seconds": float(np.mean([r["seconds"] for r in subset if r["seconds"] is not None]))
            if method != "matched_word_lead"
            else None,
            "metrics": {},
        }
        for metric in ["rouge1_f1", "rouge2_f1", "rougeL_f1"]:
            values = np.array([r[metric] for r in subset])
            delta = np.array([r[metric] for r in project]) - values
            aggregates[method]["metrics"][metric] = {
                "mean": float(values.mean()),
                "ci95": np.quantile(values[resamples].mean(axis=1), [0.025, 0.975]).tolist(),
                "project_minus_method": float(delta.mean()),
                "paired_difference_ci95": np.quantile(delta[resamples].mean(axis=1), [0.025, 0.975]).tolist(),
            }
    report = {
        "evaluated_at": datetime.now(UTC).isoformat(),
        "dataset": "IN-Abs test, 100 cases",
        "source": "https://zenodo.org/records/7152317",
        "license": "CC BY 4.0",
        "attribution": "Shukla et al., Legal Case Document Summarization, AACL-IJCNLP 2022",
        "archive_sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
        "source_sha256": {
            name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
            for name in ["summarization.py", "preprocessing.py", "summary_benchmark.py"]
        },
        "budget": f"{sentences} sentences per method; candidate rules shared; words may differ. Matched-word lead uses project length, never reference length.",
        "bootstrap": {
            "resamples": 2000,
            "seed": 42,
            "unit": "document",
            "multiple_comparison_correction": False,
        },
        "models": aggregates,
        "bert_score": {"status": "not_run", "reason": "Run optional semantic scorer with a pinned model."},
        "limitations": [
            "Lexical overlap does not establish factual correctness or legal usefulness.",
            "Fixed sentence budget and filtered candidate baselines, not published-system replications.",
            "Existing test benchmark was evaluated in earlier work; no claim of a newly untouched test set.",
            "No algorithm tuning based on this benchmark. Ablations are descriptive.",
        ],
    }
    write_json(output / "report.json", report)
    with (output / "per_case.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "predictions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in predictions) + "\n", encoding="utf8"
    )
    return report
