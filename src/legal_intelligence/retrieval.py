import re
from datetime import UTC, datetime

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from legal_intelligence.artifacts import save_bundle, write_json
from legal_intelligence.data.store import connect, iter_cases, load_metadata
from legal_intelligence.preprocessing import normalize_text
from legal_intelligence.schemas import SearchHit, SourcePassage


def case_passages(row, target_chars=1200):
    offset, start, first, parts = 0, 0, 1, []
    for number, sentence in enumerate(row["sentences"], 1):
        if parts and sum(map(len, parts)) + len(sentence) > target_chars:
            text = "\n\n".join(parts)
            yield SourcePassage(
                text=text,
                source_id=row["case_id"],
                start_char=start,
                end_char=start + len(text),
                sentence_start=first,
                sentence_end=number - 1,
            )
            parts, start, first = [], offset, number
        if not parts:
            start, first = offset, number
        parts.append(sentence)
        offset += len(sentence) + 2
    if parts:
        text = "\n\n".join(parts)
        yield SourcePassage(
            text=text,
            source_id=row["case_id"],
            start_char=start,
            end_char=start + len(text),
            sentence_start=first,
            sentence_end=len(row["sentences"]),
        )


def build_index(db_path, index_path, report_dir, splits=("train",), max_passages=100000):
    passages, cases = [], {}
    truncated = False
    fields = (
        "case_id",
        "case_title",
        "court",
        "judgment_date",
        "citation",
        "source_url",
        "source_dataset",
        "dataset_record_url",
        "source_file",
        "source_line",
        "text_kind",
    )
    with connect(db_path) as db:
        provenance = load_metadata(db, "provenance")
        rows = (
            row
            for split in splits
            for row in iter_cases(db, split, eligible=False, fields=fields + ("sentences",))
        )
        available_cases = sum(
            db.execute("SELECT COUNT(*) FROM cases WHERE split=?", (split,)).fetchone()[0] for split in splits
        )
        available_passages = 0
        base, remainder = divmod(max_passages, max(available_cases, 1)) if max_passages else (0, 0)
        selected_rows = (
            set(np.linspace(0, available_cases - 1, max_passages, dtype=int))
            if max_passages and max_passages < available_cases
            else None
        )
        for row_number, row in enumerate(rows):
            chunks = [p for p in case_passages(row) if len(p.text.strip()) >= 30]
            available_passages += len(chunks)
            quota = base + (row_number < remainder) if max_passages else len(chunks)
            if selected_rows is not None:
                quota = 1 if row_number in selected_rows else 0
            if len(chunks) > quota:
                truncated = True
                indices = np.linspace(0, len(chunks) - 1, quota, dtype=int) if quota else []
                chunks = [chunks[int(i)] for i in indices]
            for passage in chunks:
                passages.append(passage.model_dump())
                cases[row["case_id"]] = {field: row[field] for field in fields}
    if not passages:
        raise ValueError("No judgment passages available; run prepare first.")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=40000,
        dtype=np.float32,
        preprocessor=normalize_text,
    )
    matrix = vectorizer.fit_transform([p["text"] for p in passages]).tocsr()
    info = {
        "created_at": datetime.now(UTC).isoformat(),
        "index_policy": "Evenly sampled passage coverage across cases, not a corpus prefix",
        "available_cases": available_cases,
        "available_passages": available_passages,
        "case_coverage": len(cases) / max(available_cases, 1),
        "ranking_method": "TF-IDF cosine candidates + lexical coverage reranking; distinct cases",
        "source_limitations": "Dataset excerpts may lack titles, court names, dates and original judgment URLs.",
        "passages": len(passages),
        "cases": len(cases),
        "splits": splits,
        "max_passages": max_passages,
        "truncated": truncated,
        "dataset_provenance": provenance,
        "sparse_shape": list(matrix.shape),
        "score_meaning": "TF-IDF cosine retrieval similarity; not legal relevance probability.",
        "accuracy": None,
        "accuracy_note": "No labelled query-relevance evaluation set.",
    }
    save_bundle(
        {
            "kind": "retrieval",
            "format_version": 1,
            "vectorizer": vectorizer,
            "matrix": matrix,
            "passages": passages,
            "cases": cases,
            "metadata": info,
        },
        index_path,
    )
    write_json(report_dir / "retrieval.json", info)
    return info


def search(bundle, query, top_k=5, rerank=True):
    query_vector = bundle["vectorizer"].transform([query])
    if query_vector.nnz == 0:
        return []
    similarities = (bundle["matrix"] @ query_vector.T).tocoo()
    # Rerank a bounded candidate pool. Preserve the cosine score separately from ranking score.
    order = np.argsort(-similarities.data, kind="stable")[: max(200, top_k * 25)]
    query_terms = set(re.findall(r"[a-z]{3,}|\d+", query.casefold())) - ENGLISH_STOP_WORDS
    query_terms -= {"case", "court", "judgment", "judgement", "section", "sections", "ipc"}
    query_phrases = re.findall(r'"([^"\n]{3,100})"', query.casefold())
    ranked = []
    for position in order:
        cosine = float(similarities.data[position])
        if cosine <= 0:
            continue
        passage = bundle["passages"][int(similarities.row[position])]
        terms = set(re.findall(r"[a-z]{3,}|\d+", passage["text"].casefold()))
        matched = sorted(query_terms & terms)
        if rerank and query_terms and not matched:
            continue
        coverage = len(matched) / max(len(query_terms), 1)
        phrase_match = sum(phrase in passage["text"].casefold() for phrase in query_phrases)
        rank = (0.80 * cosine + 0.20 * coverage + 0.08 * min(phrase_match, 2)) if rerank else cosine
        ranked.append((rank, cosine, int(similarities.row[position]), passage, matched))
    ranked.sort(key=lambda item: (-item[0], -item[1], item[2]))
    results, by_case = [], {}
    for rank, cosine, _, passage, matched in ranked:
        case_id = passage["source_id"]
        if case_id in by_case:
            hit = by_case[case_id]
            if len(hit.additional_passages) < 2:
                hit.additional_passages.append(SourcePassage(**passage))
            continue
        if len(results) >= top_k:
            continue
        case = bundle["cases"][case_id]
        hit = SearchHit(
            **case,
            passage=SourcePassage(**passage),
            retrieval_similarity=cosine,
            ranking_score=rank,
            matched_terms=matched[:16],
            match_explanation="Shared query terms: " + ", ".join(matched[:12])
            if matched
            else "Shared TF-IDF vocabulary; inspect the source context.",
            source_link_status="available"
            if case["source_url"]
            else "Original judgment source link unavailable",
        )
        results.append(hit)
        by_case[case_id] = hit
    return results
