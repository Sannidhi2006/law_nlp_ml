import json
import logging
import sqlite3
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse

from legal_intelligence.brief import answer_from_sources
from legal_intelligence.config import Settings
from legal_intelligence.judgments import JudgmentStore
from legal_intelligence.pdf_processing import PDFError, extract_pdf
from legal_intelligence.review import ReviewStore
from legal_intelligence.schemas import (
    AnalysisResponse,
    CaseCreate,
    DocumentQuestion,
    RelevanceGrade,
    RelevanceQuery,
    ReviewDecision,
    SearchRequest,
    SourceMetadata,
    TextRequest,
    VersionCreate,
)
from legal_intelligence.service import IntelligenceService

logger = logging.getLogger(__name__)


def create_app(settings=None):
    settings = settings or Settings()
    application = FastAPI(title="AI-Based Legal Case Intelligence", version="0.2.0")
    application.state.service = IntelligenceService(settings)
    judgments = application.state.judgments = JudgmentStore(settings)
    reviews = application.state.reviews = ReviewStore(settings)

    def review_call(operation, *args):
        try:
            return operation(*args)
        except FileNotFoundError as exc:
            raise HTTPException(404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, detail=str(exc)) from exc
        except (OSError, sqlite3.Error) as exc:
            logger.exception("Could not access the local review database")
            raise HTTPException(503, detail="Review storage is unavailable; check disk access.") from exc

    @application.get("/cases")
    def list_cases():
        return {"cases": review_call(reviews.list_cases)}

    @application.post("/cases")
    def create_case(request: CaseCreate):
        return review_call(reviews.create_case, request.name)

    @application.get("/cases/{case_id}")
    def case_workspace(case_id: str):
        return review_call(reviews.workspace, case_id)

    @application.post("/cases/{case_id}/versions")
    def add_version(case_id: str, request: VersionCreate):
        if sum(len(p.text) for p in request.passages) > settings.max_text_chars:
            raise HTTPException(413, detail="Version text exceeds the configured limit.")
        return review_call(reviews.add_version, case_id, request.label, request.passages)

    @application.get("/cases/{case_id}/versions/{version_id}")
    def version(case_id: str, version_id: str):
        return review_call(reviews.version, case_id, version_id)

    @application.post("/cases/{case_id}/reviews")
    def review_decision(case_id: str, request: ReviewDecision):
        return review_call(
            reviews.decide,
            case_id,
            request.target_kind,
            request.target_id,
            request.status,
            request.reviewer,
            request.note,
        )

    @application.post("/sources/{case_id}")
    def save_source_metadata(case_id: str, request: SourceMetadata):
        service = application.state.service
        if service.index is None or case_id not in service.index["cases"]:
            raise HTTPException(404, detail="Case is not in the connected retrieval index.")
        values = request.model_dump(mode="json", exclude={"reviewer", "note"})
        if values.get("source_url") and not values["source_url"].startswith("https://"):
            raise HTTPException(422, detail="Use an HTTPS source link.")
        return review_call(reviews.save_metadata, case_id, values, request.reviewer, request.note)

    @application.get("/evaluation")
    def evaluation():
        service = application.state.service
        classifier = None
        if service.model:
            version = service.model["metadata"]["model_version"]
            path = settings.artifact_dir / "reports" / f"test-{version}.json"
            if path.is_file():
                try:
                    report = json.loads(path.read_text(encoding="utf8"))
                    if report.get("model_version") == version:
                        classifier = {
                            k: report[k]
                            for k in (
                                "model_version",
                                "split",
                                "evaluated_at",
                                "metrics",
                                "dataset_checksums",
                            )
                        }
                except (OSError, ValueError, KeyError):
                    logger.exception("Could not read the held-out evaluation report")
        return {
            "classifier": classifier,
            "retrieval": review_call(reviews.relevance_report),
            "ocr": {
                "available": settings.ocr_enabled
                and (settings.ocr_tessdata_dir / "eng.traineddata").is_file(),
                "language": "English",
                "max_pages": settings.ocr_max_pages,
            },
            "note": "Classifier figures are the recorded held-out result for this model version, not live document accuracy.",
        }

    @application.get("/evaluation/queries")
    def relevance_queries():
        return {"queries": review_call(reviews.queries)}

    @application.get("/evaluation/research")
    def research_evaluation():
        from legal_intelligence.research_reports import research_report

        return research_report(settings)

    @application.get("/evaluation/research/{name}")
    def research_download(name: str):
        from legal_intelligence.research_reports import research_path

        try:
            path = research_path(settings, name)
        except FileNotFoundError as exc:
            raise HTTPException(404, detail=str(exc)) from exc
        return FileResponse(path, filename=path.name)

    @application.post("/evaluation/queries")
    def save_relevance_query(request: RelevanceQuery):
        return review_call(reviews.save_query, request.query, request.hits)

    @application.post("/evaluation/queries/{query_id}/grades")
    def grade_relevance(query_id: str, request: RelevanceGrade):
        return review_call(
            reviews.grade, query_id, request.case_id, request.grade, request.reviewer, request.note
        )

    def library_call(operation, *args):
        try:
            return operation(*args)
        except FileNotFoundError as exc:
            raise HTTPException(404, detail={"code": "judgment_not_found", "message": str(exc)}) from exc
        except PDFError as exc:
            raise HTTPException(exc.status_code, detail={"code": exc.code, "message": str(exc)}) from exc
        except (OSError, sqlite3.Error) as exc:
            logger.exception("Could not access the saved judgment library")
            raise HTTPException(
                503,
                detail={
                    "code": "judgment_storage_unavailable",
                    "message": "Cannot access saved judgments. Check disk space and folder access, then retry.",
                },
            ) from exc

    @application.post("/judgments")
    def save_judgment(file: Annotated[UploadFile, File()]):
        try:
            content = file.file.read(settings.max_upload_bytes + 1)
            return library_call(judgments.save, content, file.filename)
        finally:
            file.file.close()

    @application.get("/judgments")
    def list_judgments():
        return {"judgments": library_call(judgments.list)}

    @application.get("/judgments/{judgment_id}/pdf")
    def download_judgment(judgment_id: str):
        record = library_call(judgments.get, judgment_id)
        return FileResponse(
            judgments.pdf_path(judgment_id), media_type="application/pdf", filename=record["filename"]
        )

    @application.post("/judgments/{judgment_id}/analyze", response_model=AnalysisResponse)
    def analyze_saved_judgment(
        judgment_id: str,
        summary_sentences: Annotated[int, Query(ge=1, le=20)] = 5,
        top_k: Annotated[int, Query(ge=1, le=20)] = 5,
    ):
        content = library_call(judgments.read, judgment_id)
        try:
            passages, warnings = extract_pdf(content, settings)
            return application.state.service.analyze(passages, summary_sentences, top_k, warnings)
        except PDFError as exc:
            raise HTTPException(exc.status_code, detail={"code": exc.code, "message": str(exc)}) from exc

    @application.get("/health")
    def health():
        service = application.state.service
        return {
            "status": "ok",
            "model_available": service.model is not None,
            "retrieval_available": service.index is not None,
            "artifact_errors": service.errors,
        }

    @application.get("/model-info")
    def model_info():
        return {
            **application.state.service.model_info(),
            "ocr_available": settings.ocr_enabled
            and (settings.ocr_tessdata_dir / "eng.traineddata").is_file(),
            "review_available": True,
            "evaluation_available": True,
        }

    @application.post("/analyze-text", response_model=AnalysisResponse)
    def analyze_text(request: TextRequest):
        if not request.text.strip():
            raise HTTPException(422, detail={"code": "empty_text", "message": "Enter non-empty case facts."})
        if len(request.text) > settings.max_text_chars:
            raise HTTPException(
                413, detail={"code": "oversized_text", "message": "Text exceeds configured limit."}
            )
        return application.state.service.analyze_text(request.text, request.summary_sentences, request.top_k)

    @application.post("/analyze-pdf", response_model=AnalysisResponse)
    def analyze_pdf(
        file: Annotated[UploadFile, File()],
        summary_sentences: Annotated[int, Query(ge=1, le=20)] = 5,
        top_k: Annotated[int, Query(ge=1, le=20)] = 5,
    ):
        # Read at most limit+1; library paths use content hashes, never uploaded filenames.
        try:
            content = file.file.read(settings.max_upload_bytes + 1)
            library_call(judgments.save, content, file.filename)
            passages, warnings = extract_pdf(content, settings)
            return application.state.service.analyze(passages, summary_sentences, top_k, warnings)
        except PDFError as exc:
            raise HTTPException(exc.status_code, detail={"code": exc.code, "message": str(exc)}) from exc
        finally:
            file.file.close()

    @application.post("/document-question")
    def document_question(request: DocumentQuestion):
        if not request.question.strip():
            raise HTTPException(422, detail="Enter a question about the document.")
        if sum(len(p.text) for p in request.passages) > settings.max_text_chars:
            raise HTTPException(413, detail="Source passages exceed the configured text limit.")
        return answer_from_sources(request.passages, request.question, request.top_k)

    @application.post("/search")
    def search(request: SearchRequest):
        if not request.query.strip():
            raise HTTPException(422, detail={"code": "empty_query", "message": "Enter a search query."})
        hits, status = application.state.service.search(request.query, request.top_k)
        return {
            "status": status,
            "results": hits,
            "corpus": application.state.service.index["metadata"] if application.state.service.index else {},
            "ranking_method": "TF-IDF candidate retrieval with lexical coverage reranking and case diversity",
            "score_meaning": "TF-IDF cosine retrieval similarity; not legal relevance probability.",
        }

    return application


app = create_app()
