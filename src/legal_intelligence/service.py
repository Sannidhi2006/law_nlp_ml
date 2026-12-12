import logging
import re
import sqlite3

from legal_intelligence.artifacts import load_bundle
from legal_intelligence.brief import build_brief
from legal_intelligence.config import Settings
from legal_intelligence.ipc import explain_suggestions, extract_ipc_mentions
from legal_intelligence.preprocessing import (
    extract_case_details,
    extract_references,
    select_fact_narrative,
    sentences,
    text_passages,
)
from legal_intelligence.retrieval import search
from legal_intelligence.review import ReviewStore
from legal_intelligence.schemas import AnalysisResponse, Prediction, SectionSuggestion
from legal_intelligence.summarization import summarize_with_sections
from legal_intelligence.training import predict_scores

SETUP = "Run: legal-intelligence download; legal-intelligence prepare; legal-intelligence train; legal-intelligence index."


class IntelligenceService:
    def __init__(self, settings=None):
        self.settings = settings or Settings()
        self.model, self.index, self.errors = None, None, {}
        for attribute, path, kind in [
            ("model", self.settings.model_path, "ipc_classifier"),
            ("index", self.settings.index_path, "retrieval"),
        ]:
            if path.exists():
                try:
                    setattr(self, attribute, load_bundle(path, kind))
                except Exception:
                    logging.getLogger(__name__).exception("Failed to load local %s artifact", attribute)
                    self.errors[attribute] = (
                        "Local artifact unreadable or incompatible. Rebuild it using the CLI."
                    )

    def model_info(self):
        return {
            "name": "AI-Based Legal Case Intelligence",
            "model_available": self.model is not None,
            "dataset_available": self.settings.db_path.exists(),
            "retrieval_available": self.index is not None,
            "supported_labels": self.model["labels"] if self.model else [],
            "metadata": self.model["metadata"] if self.model else None,
            "retrieval_metadata": self.index["metadata"] if self.index else None,
            "capabilities": [
                "extractive_case_brief",
                "fact_ledger",
                "event_timeline",
                "amount_extraction",
                "explicit_party_roles",
                "document_questions",
                "reranked_judgment_search",
            ],
            "analysis_version": "2.0-source-linked",
            "category_classifier_available": False,
            "trained_ner_available": False,
            "statutory_reference": "https://indiacode.gov.in/",
            "setup_guidance": SETUP,
            "artifact_errors": self.errors,
        }

    def predict(self, passages):
        if self.model is None:
            unavailable = "model" in self.errors
            return Prediction(
                status="unavailable_model" if unavailable else "missing_model",
                message=self.errors.get("model", SETUP),
            )
        source_sentences = sentences(passages)
        selected = select_fact_narrative([p.text for p in source_sentences])
        features = "\n\n".join(text for _, text in selected)
        version = self.model["metadata"]["model_version"]
        if not features or self.model["pipeline"][:-1].transform([features]).nnz == 0:
            return Prediction(
                status="insufficient_evidence",
                model_version=version,
                message="No usable narrative or in-vocabulary evidence after preprocessing.",
            )
        values = predict_scores(self.model["pipeline"], [features], self.model["labels"])[0]
        above, below = [], []
        for i in values.argsort()[::-1]:
            label, score, threshold = (
                self.model["labels"][i],
                float(values[i]),
                float(self.model["thresholds"][i]),
            )
            match = re.match(r"Section (\S+) in", label)
            item = SectionSuggestion(
                label=label,
                score=score,
                threshold=threshold,
                above_threshold=score >= threshold,
                section_number=match[1] if match else None,
            )
            (above if item.above_threshold else below).append(item)
        narrative = [source_sentences[number - 1] for number, _ in selected]
        explain_suggestions(self.model, features, narrative, above + below[:3])
        return Prediction(
            status="ok" if above else "insufficient_evidence",
            suggestions=above,
            below_threshold=below[:3],
            model_version=version,
            message=None if above else "No section passes its validation-selected threshold.",
        )

    def search(self, query, top_k=5):
        if self.index is None:
            return [], "unavailable_index" if "index" in self.errors else "missing_index"
        results = search(self.index, query, top_k)
        try:
            metadata = ReviewStore(self.settings).metadata_for([hit.case_id for hit in results])
            for hit in results:
                for field, value in metadata.get(hit.case_id, {}).items():
                    setattr(hit, field, value)
                if hit.metadata_provenance and hit.source_url:
                    hit.source_link_status = "Reviewer-supplied link; inspect the original source."
        except sqlite3.Error:
            logging.getLogger(__name__).exception("Could not load reviewer-supplied source metadata")
        return results, "ok" if results else "no_results"

    def analyze(self, passages, summary_length=5, top_k=5, warnings=None):
        references = extract_references(passages)
        summary, summary_sections = summarize_with_sections(passages, summary_length)
        brief = build_brief(passages, extract_case_details(passages), references)
        # Keep the retrieval request factual and bounded, rather than diluting it with every page.
        factual = [item["text"] for item in brief["facts"] if item["status"] != "decision-language excerpt"]
        query = "\n\n".join(factual or [p.text for p in summary] or [p.text for p in passages])[:18000]
        similar, status = self.search(query, top_k)
        notices = list(warnings or []) + [
            "Historical IPC dataset labels only; no automatic IPC-to-BNS conversion.",
            "Predictions use a rule-selected narrative and are research suggestions, not legal advice.",
            "Regex detects mentions and date-like strings; dates are not verified event or judgment dates.",
            "Summary excerpts are copied from the input and grouped by text rules; grouping may be imperfect.",
            "IPC mentions name the Indian Penal Code explicitly; other or unspecified laws are not assumed to be IPC.",
            "Model trigger terms are positive learned text features, not proof that an IPC section applies.",
        ]
        if self.index and self.index["metadata"].get("truncated"):
            notices.append(
                "Retrieval index is limited to the recorded passage cap; see model-info for corpus coverage."
            )
        prediction = self.predict(passages)
        mentions = extract_ipc_mentions(passages)
        return AnalysisResponse(
            case_brief=brief,
            statute_context=self.statute_context(
                [m.section_number for m in mentions]
                + [s.section_number for s in prediction.suggestions if s.section_number]
            ),
            retrieval_context=self.index["metadata"] if self.index else {},
            prediction=prediction,
            detected_references=[r for r in references if r.kind == "provision"],
            dates=[r for r in references if r.kind == "date"],
            case_details={
                **extract_case_details(passages),
                "citations": [r.model_dump() for r in references if r.kind == "case_citation"],
            },
            similar_judgments=similar,
            retrieval_status=status,
            summary=summary,
            summary_sections=summary_sections,
            ipc_mentions=mentions,
            source_passages=passages,
            warnings=notices,
        )

    def statute_context(self, numbers):
        if not numbers or not self.settings.db_path.is_file():
            return []
        output = []
        try:
            with sqlite3.connect(f"{self.settings.db_path.resolve().as_uri()}?mode=ro", uri=True) as db:
                db.row_factory = sqlite3.Row
                for number in dict.fromkeys(numbers):
                    row = db.execute(
                        "SELECT act_name,section_number,section_title,text,version_date,"
                        "effective_from,effective_to,source_url,dataset_record_url "
                        "FROM statutes WHERE section_number=? AND act_name LIKE '%Penal%'",
                        (number,),
                    ).fetchone()
                    if row:
                        output.append({**dict(row), "status": "historical dataset text; verify current law"})
        except sqlite3.Error:
            logging.getLogger(__name__).exception("Could not load local statute context")
        return output

    def analyze_text(self, text, summary_length=5, top_k=5):
        return self.analyze(text_passages(text), summary_length, top_k)
