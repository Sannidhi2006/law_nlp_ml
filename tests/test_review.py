from dataclasses import replace

import pymupdf
import pytest
from fastapi.testclient import TestClient

from legal_intelligence.api import create_app
from legal_intelligence.config import Settings
from legal_intelligence.pdf_processing import extract_pdf
from legal_intelligence.preprocessing import text_passages
from legal_intelligence.review import ReviewStore, compare_facts
from legal_intelligence.schemas import SearchHit, SourcePassage


def store(tmp_path):
    return ReviewStore(Settings(data_dir=tmp_path / "data", artifact_dir=tmp_path / "artifacts"))


def test_versions_changes_reviews_are_persistent_and_append_only(tmp_path):
    reviews = store(tmp_path)
    case = reviews.create_case("Artificial case")
    before = text_passages(
        "On 12 April 2024, Arun paid INR 85000 to the supplier. The goods were not delivered."
    )
    after = text_passages("On 13 April 2024, Arun paid INR 95000 to the supplier. The goods were delivered.")
    one = reviews.add_version(case["id"], "Original", before)
    assert one["alerts_created"] == 0
    assert reviews.add_version(case["id"], "Duplicate", before)["duplicate"]
    two = reviews.add_version(case["id"], "Updated", after)
    workspace = reviews.workspace(case["id"])
    assert len(workspace["versions"]) == 2 and two["alerts_created"] == 2
    assert any("amount" in a["payload"]["changed_fields"] for a in workspace["alerts"])
    assert any("negation" in a["payload"]["changed_fields"] for a in workspace["alerts"])
    alert = workspace["alerts"][0]
    reviews.decide(case["id"], "alert", alert["id"], "confirmed", "Test reviewer", "Compared sources")
    reviews.decide(case["id"], "alert", alert["id"], "unresolved", "Test reviewer", "Need bank receipt")
    persisted = store(tmp_path).workspace(case["id"])
    assert persisted["history"][0]["context"]["sources"]
    assert persisted["history"][0]["context"]["document"] == "Updated"
    assert len(persisted["history"]) == 2 and persisted["alerts"][0]["review"]["status"] == "unresolved"
    version = reviews.version(case["id"], one["id"])
    assert "85000" in version["brief"]["facts"][0]["text"]
    target = version["brief"]["facts"][0]["review_target"]
    reviews.decide(case["id"], "fact", target, "confirmed", "Test reviewer", "Read source")
    assert reviews.version(case["id"], one["id"])["brief"]["facts"][0]["review"]["status"] == "confirmed"
    other = reviews.create_case("Other case")
    with pytest.raises(FileNotFoundError):
        reviews.decide(other["id"], "fact", target, "confirmed", "Test reviewer", "Wrong workspace")


def test_missing_statements_not_assumed_false():
    old = [{"text": "The buyer paid INR 1000."}]
    new = [{"text": "A witness described a car at the railway station."}]
    changes = compare_facts(old, new)
    assert {c["kind"] for c in changes} == {"not_found_in_new_version", "new_statement"}


def test_relevance_metrics_wait_for_human_ratings(tmp_path):
    reviews = store(tmp_path)
    hits = [
        SearchHit(
            case_id=str(i),
            source_dataset="artificial-test-only",
            text_kind="excerpt",
            passage=SourcePassage(text="Artificial evidence.", source_id=str(i)),
            retrieval_similarity=0.5,
            source_link_status="unavailable",
        )
        for i in range(5)
    ]
    query = reviews.save_query("Artificial evaluation query", hits)
    assert reviews.relevance_report()["metrics"] is None
    for i, grade in enumerate([2, 1, 0, 2]):
        reviews.grade(query["id"], str(i), grade, "Human test reviewer", "Test fixture")
    assert reviews.relevance_report()["status"] == "awaiting_human_ratings"
    reviews.grade(query["id"], "4", 0, "Human test reviewer", "Test fixture")
    report = reviews.relevance_report()
    assert report["queries_fully_judged"] == 1 and report["metrics"]["precision_at_5"] == 0.6
    assert 0 < report["metrics"]["pooled_ndcg_at_5"] <= 1 and report["recall"] is None
    with pytest.raises(ValueError):
        reviews.grade(query["id"], "0", 3, "Human test reviewer", "Invalid grade")


def test_review_and_evaluation_endpoints_validate_ownership(tmp_path):
    client = TestClient(create_app(Settings(data_dir=tmp_path / "data", artifact_dir=tmp_path / "artifacts")))
    case = client.post("/cases", json={"name": "Example case"}).json()
    passages = [p.model_dump() for p in text_passages("The buyer paid INR 500 to the supplier.")]
    version = client.post(f"/cases/{case['id']}/versions", json={"label": "v1", "passages": passages})
    assert version.status_code == 200
    assert client.get(f"/cases/{case['id']}").json()["versions"]
    assert client.get("/cases/nonexistent").status_code == 404
    assert (
        client.post(
            f"/cases/{case['id']}/reviews",
            json={
                "target_kind": "fact",
                "target_id": "bad",
                "status": "confirmed",
                "reviewer": "Reviewer",
                "note": "",
            },
        ).status_code
        == 404
    )
    report = client.get("/evaluation").json()
    assert report["classifier"] is None and report["retrieval"]["metrics"] is None


def test_english_ocr_on_real_image_only_pdf():
    settings = Settings()
    if not (settings.ocr_tessdata_dir / "eng.traineddata").is_file():
        pytest.skip("Optional English OCR data not installed")
    with pymupdf.open() as source:
        page = source.new_page()
        page.insert_text((55, 70), "Case title: Arun v Supplier", fontsize=16)
        page.insert_text((55, 110), "On 12 April 2024, Arun paid INR 85000 to the supplier.", fontsize=15)
        page.insert_text(
            (55, 145), "The supplier promised delivery. A bank receipt was produced.", fontsize=15
        )
        image = page.get_pixmap(matrix=pymupdf.Matrix(2, 2)).tobytes("png")
        with pymupdf.open() as scanned:
            page = scanned.new_page()
            page.insert_image(page.rect, stream=image)
            content = scanned.tobytes()
    passages, warnings = extract_pdf(content, settings)
    text = " ".join(p.text for p in passages)
    assert "85000" in text and "supplier" in text.casefold()
    assert all(p.page == 1 and p.extraction_method == "ocr_tesseract_eng" for p in passages)
    assert any("OCR applied" in w for w in warnings)
    with pytest.raises(ValueError, match="OCR required"):
        extract_pdf(content, replace(settings, ocr_enabled=False))


def test_metadata_keeps_per_field_provenance(tmp_path):
    reviews = store(tmp_path)
    reviews.save_metadata("doc", {"case_title": "Artificial A v B"}, "Reader A", "Read heading")
    reviews.save_metadata("doc", {"court": "Artificial Court"}, "Reader B", "Read court heading")
    metadata = reviews.metadata_for(["doc"])["doc"]
    assert metadata["case_title"] == "Artificial A v B"
    assert metadata["metadata_provenance"]["fields"]["case_title"]["reviewer"] == "Reader A"
    assert metadata["metadata_provenance"]["fields"]["court"]["reviewer"] == "Reader B"
    with reviews.db() as db:
        assert db.execute("SELECT COUNT(*) FROM source_metadata").fetchone()[0] == 2


def test_ocr_attempt_limit_includes_blank_pages(tmp_path, monkeypatch):
    settings = Settings(data_dir=tmp_path / "data", artifact_dir=tmp_path / "artifacts", ocr_max_pages=1)
    settings.ocr_tessdata_dir.mkdir(parents=True)
    (settings.ocr_tessdata_dir / "eng.traineddata").write_bytes(b"test fixture, not a real model")
    calls = []

    def fake_ocr(page, **kwargs):
        calls.append(page.number)
        return page.get_textpage()

    monkeypatch.setattr(pymupdf.Page, "get_textpage_ocr", fake_ocr)
    with pymupdf.open() as document:
        document.new_page()
        document.new_page()
        content = document.tobytes()
    with pytest.raises(ValueError, match="OCR required"):
        extract_pdf(content, settings)
    assert len(calls) == 1


def test_repeated_short_pages_keep_body_text(tmp_path):
    settings = Settings(data_dir=tmp_path / "data", artifact_dir=tmp_path / "artifacts", ocr_enabled=False)
    with pymupdf.open() as document:
        for _ in range(3):
            page = document.new_page()
            page.insert_text((50, 60), "The buyer paid INR 85000 to the supplier on 12 April 2024.")
            page.insert_text((50, 85), "A bank receipt and messages were produced as evidence.")
        content = document.tobytes()
    passages, _ = extract_pdf(content, settings)
    assert {p.page for p in passages} == {1, 2, 3}
    assert all("85000" in p.text for p in passages)


def test_metadata_api_labels_manual_provenance_and_rejects_http(prepared):
    from legal_intelligence.retrieval import build_index

    settings = prepared[0]
    build_index(settings.db_path, settings.index_path, settings.artifact_dir / "reports", max_passages=0)
    client = TestClient(create_app(settings))
    hit = client.post("/search", json={"query": "weapon victim", "top_k": 5}).json()["results"][0]
    payload = {
        "case_title": "Artificial fixture title",
        "source_url": "https://www.sci.gov.in/",
        "reviewer": "Unit test reviewer",
        "note": "Artificial test metadata only",
    }
    response = client.post("/sources/" + hit["case_id"], json=payload)
    assert response.status_code == 200
    changed = client.post("/search", json={"query": "weapon victim", "top_k": 5}).json()["results"][0]
    assert changed["case_title"] == "Artificial fixture title"
    assert changed["metadata_provenance"]["status"] == "reviewer_supplied"
    assert changed["metadata_provenance"]["fields"]["case_title"]["reviewer"] == "Unit test reviewer"
    payload["source_url"] = "http://example.com/"
    assert client.post("/sources/" + hit["case_id"], json=payload).status_code == 422
    assert client.post("/sources/unknown-id", json=payload).status_code == 404


def test_scanned_pdf_endpoint_keeps_ocr_source_provenance(tmp_path, monkeypatch):
    real = Settings()
    if not (real.ocr_tessdata_dir / "eng.traineddata").is_file():
        pytest.skip("Optional English OCR data not installed")
    monkeypatch.setenv("LEGAL_TESSDATA_DIR", str(real.ocr_tessdata_dir.resolve()))
    with pymupdf.open() as source:
        page = source.new_page()
        page.insert_text((50, 70), "The buyer paid INR 85000 to the supplier on 12 April 2024.", fontsize=14)
        page.insert_text((50, 110), "A bank receipt and messages were produced as evidence.", fontsize=14)
        image = page.get_pixmap(matrix=pymupdf.Matrix(2, 2)).tobytes("png")
        with pymupdf.open() as document:
            page = document.new_page()
            page.insert_image(page.rect, stream=image)
            content = document.tobytes()
    settings = Settings(data_dir=tmp_path / "data", artifact_dir=tmp_path / "artifacts")
    client = TestClient(create_app(settings))
    result = client.post("/analyze-pdf", files={"file": ("artificial-scan.pdf", content, "application/pdf")})
    assert result.status_code == 200
    payload = result.json()
    assert payload["case_brief"]["amounts"][0]["normalized_value"] == "85000"
    assert payload["source_passages"][0]["extraction_method"] == "ocr_tesseract_eng"
    assert payload["case_brief"]["facts"][0]["evidence"]["extraction_method"] == "ocr_tesseract_eng"
    assert client.get("/judgments").json()["judgments"][0]["filename"] == "artificial-scan.pdf"
