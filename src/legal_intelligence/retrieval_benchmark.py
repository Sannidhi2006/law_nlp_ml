"""Prepare a two-ranking judgment pool; only human-supplied grades produce quality metrics."""

import csv
import json
import math
import time
from pathlib import Path

from legal_intelligence.artifacts import load_bundle, write_json
from legal_intelligence.retrieval import search
from legal_intelligence.review import ReviewStore

QUERIES = [
    "eyewitness testimony and contradictory statements",
    "circumstantial evidence chain of events",
    "criminal conspiracy common intention",
    "theft recovery of stolen property",
    "robbery identification of accused",
    "dowry demand and cruelty allegations",
    "medical evidence and witness testimony",
    "confession made to a police officer",
    "delay in filing first information report",
    "bail pending criminal appeal",
    "dishonest misappropriation of entrusted property",
    "cheating false representation financial loss",
    "forged signature and disputed document",
    "unlawful assembly common object",
    "right of private defence bodily injury",
    "kidnapping age of victim consent",
    "rash negligent driving fatal accident",
    "grievous hurt dangerous weapon",
    "identification parade reliability of witness",
    "recovery evidence disclosure statement",
    "attempt to murder intention nature of injury",
    "abetment suicide allegation evidence",
    "presumption of innocence burden of proof",
    "hostile witness cross examination",
    "electronic records admissibility certificate",
    "dying declaration corroborating evidence",
    "sentencing mitigating circumstances",
    "criminal breach of trust bank account",
    "property dispute possession evidence",
    "alibi defence prosecution witnesses",
]


def prepare_pool(settings, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    bundle = load_bundle(settings.index_path, "retrieval")
    store = ReviewStore(settings)
    saved = {q["query"] for q in store.queries()}
    pools, rows = [], []
    for i, query in enumerate(QUERIES):
        rankings, hits_by_id, durations = {}, {}, {}
        for name, rerank in [("tfidf_cosine", False), ("lexical_reranker", True)]:
            started = time.perf_counter()
            hits = search(bundle, query, 5, rerank=rerank)
            durations[name] = time.perf_counter() - started
            rankings[name] = [h.case_id for h in hits]
            hits_by_id.update({h.case_id: h for h in hits})
            if rerank and len(hits) >= 5 and query not in saved:
                store.save_query(query, hits)
                saved.add(query)
        identifier = f"query-{i + 1:02}"
        pools.append({"query_id": identifier, "query": query, "rankings": rankings, "seconds": durations})
        for case_id in sorted(hits_by_id):
            hit = hits_by_id[case_id]
            rows.append(
                {
                    "query_id": identifier,
                    "query": query,
                    "case_id": case_id,
                    "grade": "",
                    "reviewer": "",
                    "note": "",
                    "excerpt": hit.passage.text,
                    "source_file": hit.source_file,
                    "source_line": hit.source_line,
                }
            )
    with (output / "human_grades.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "status": "awaiting_human_ratings",
        "queries": len(pools),
        "pooled_results": len(rows),
        "rankings": pools,
        "index_metadata": bundle["metadata"],
        "grade_scale": {"0": "irrelevant", "1": "partially relevant", "2": "relevant"},
        "metrics": None,
        "limitations": [
            "Fixed author-written query sample, not a population sample of lawyer queries.",
            "No recall without exhaustive corpus judgments. Pooled nDCG uses the union of the two top-five lists.",
        ],
    }
    write_json(output / "pool.json", report)
    return report


def score_pool(directory, grades_path):
    directory = Path(directory)
    pool = json.loads((directory / "pool.json").read_text(encoding="utf8"))
    with Path(grades_path).open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    expected = {
        (q["query_id"], c) for q in pool["rankings"] for ranking in q["rankings"].values() for c in ranking
    }
    grades, seen = {}, set()
    for row in rows:
        key = (row["query_id"], row["case_id"])
        if key not in expected or key in seen:
            raise ValueError("Unknown or duplicate query/case rating.")
        seen.add(key)
        if row["grade"] == "":
            continue
        if row["grade"] not in {"0", "1", "2"} or not row["reviewer"].strip():
            raise ValueError("Ratings require grade 0/1/2 and reviewer identity.")
        grades[key] = int(row["grade"])
    results = {method: [] for method in ["tfidf_cosine", "lexical_reranker"]}
    for query in pool["rankings"]:
        candidates = {c for ranking in query["rankings"].values() for c in ranking}
        if not candidates or not all((query["query_id"], c) in grades for c in candidates):
            continue
        ideal_grades = sorted((grades[(query["query_id"], c)] for c in candidates), reverse=True)[:5]
        ideal = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(ideal_grades))
        for method, ranking in query["rankings"].items():
            values = [grades[(query["query_id"], c)] for c in ranking[:5]]
            dcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(values))
            results[method].append(
                {
                    "query_id": query["query_id"],
                    "precision_at_5": sum(g > 0 for g in values) / 5,
                    "pooled_ndcg_at_5": dcg / ideal if ideal else 0,
                    "mrr_at_5": next((1 / (i + 1) for i, g in enumerate(values) if g > 0), 0),
                }
            )
    complete = len(results["tfidf_cosine"])
    return {
        "status": "measured" if complete else "awaiting_human_ratings",
        "fully_judged_queries": complete,
        "models": {
            method: {
                key: sum(r[key] for r in values) / len(values)
                for key in ["precision_at_5", "pooled_ndcg_at_5", "mrr_at_5"]
            }
            if values
            else None
            for method, values in results.items()
        },
        "per_query": results,
        "recall": None,
    }
