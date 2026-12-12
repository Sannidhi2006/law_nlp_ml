"""Upload persistence checks; artificial PDFs stay in pytest's temporary directories."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import pymupdf
import pytest
import streamlit as st
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from legal_intelligence.api import create_app
from legal_intelligence.config import Settings
from legal_intelligence.judgments import JudgmentStore


def make_pdf(
    text=(
        "The witness described the vehicle beside the station. The guard did not leave the entrance. "
        "The police recorded both accounts and inspected the location."
    ),
):
    with pymupdf.open() as document:
        page = document.new_page()
        if text:
            page.insert_text((40, 60), text)
        return document.tobytes()


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path / "data", artifact_dir=tmp_path / "artifacts")


def upload(client, content, filename="judgment.pdf"):
    return client.post("/judgments", files={"file": (filename, content, "application/pdf")})


def test_upload_persists_deduplicates_and_reopens_after_restart(settings):
    content = make_pdf()
    with TestClient(create_app(settings)) as client:
        assert client.get("/judgments").json() == {"judgments": []}
        first = upload(client, content, "../../original.pdf").json()
        assert first["filename"] == "original.pdf"
        assert first["page_count"] == 1 and first["size_bytes"] == len(content)
        assert upload(client, content, "renamed.pdf").json() == first
        assert client.get("/judgments").json()["judgments"] == [first]
    with TestClient(create_app(settings)) as restarted:
        assert restarted.get("/judgments").json()["judgments"] == [first]
        downloaded = restarted.get(f"/judgments/{first['id']}/pdf")
        assert downloaded.status_code == 200 and downloaded.content == content
        assert "original.pdf" in downloaded.headers["content-disposition"]
        analyzed = restarted.post(f"/judgments/{first['id']}/analyze", params={"summary_sentences": 1})
        assert analyzed.status_code == 200
        assert analyzed.json()["summary"][0]["page"] == 1
    assert len(list(settings.judgment_dir.glob("*.pdf"))) == 1


def test_same_filename_keeps_distinct_pdfs_and_scans_remain_downloadable(settings):
    with TestClient(create_app(settings)) as client:
        first = upload(client, make_pdf()).json()
        blank = make_pdf("")
        second = upload(client, blank).json()
        assert first["id"] != second["id"]
        assert len(client.get("/judgments").json()["judgments"]) == 2
        assert client.get(f"/judgments/{second['id']}/pdf").content == blank
        analysis = client.post(f"/judgments/{second['id']}/analyze")
        assert analysis.status_code == 422
        assert analysis.json()["detail"]["code"] == "ocr_required"


@pytest.mark.parametrize("content", [b"not a PDF", b"%PDF-broken"])
def test_invalid_upload_is_not_saved(settings, content):
    with TestClient(create_app(settings)) as client:
        response = upload(client, content)
        assert response.status_code == 422 and response.json()["detail"]["code"] == "invalid_pdf"
        assert client.get("/judgments").json()["judgments"] == []
    assert not settings.judgment_dir.exists()


def test_storage_rejects_oversized_encrypted_and_excess_pages(settings):
    content = make_pdf()
    with TestClient(create_app(replace(settings, max_upload_bytes=10))) as client:
        assert upload(client, content).status_code == 413
    with pymupdf.open(stream=content, filetype="pdf") as document:
        encrypted = document.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="secret", owner_pw="owner"
        )
        document.new_page()
        two_pages = document.tobytes()
    with TestClient(create_app(replace(settings, max_pdf_pages=1))) as client:
        assert upload(client, encrypted).status_code == 422
        response = upload(client, two_pages)
        assert response.status_code == 413 and response.json()["detail"]["code"] == "too_many_pages"
        assert client.get("/judgments").json()["judgments"] == []


def test_invalid_identifiers_and_missing_files_are_not_served(settings):
    with TestClient(create_app(settings)) as client:
        for judgment_id in ("not-a-hash", "0" * 64):
            assert client.get(f"/judgments/{judgment_id}/pdf").status_code == 404
            assert client.post(f"/judgments/{judgment_id}/analyze").status_code == 404
    with pytest.raises(FileNotFoundError):
        JudgmentStore(settings).pdf_path("../../outside")


def test_storage_failure_is_reported_instead_of_success(settings, monkeypatch):
    def disk_failure(*args):
        raise OSError("Artificial disk failure")

    monkeypatch.setattr(JudgmentStore, "save", disk_failure)
    with TestClient(create_app(settings)) as client:
        response = upload(client, make_pdf())
        assert response.status_code == 503
        assert response.json()["detail"]["code"] == "judgment_storage_unavailable"
        assert client.get("/judgments").json()["judgments"] == []


def test_existing_pdf_analysis_endpoint_also_saves_upload(settings):
    with TestClient(create_app(settings)) as client:
        content = make_pdf()
        response = client.post("/analyze-pdf", files={"file": ("original.pdf", content, "application/pdf")})
        assert response.status_code == 200
        record = client.get("/judgments").json()["judgments"][0]
        assert record["filename"] == "original.pdf"
        assert client.get(f"/judgments/{record['id']}/pdf").content == content


def test_interface_saves_before_analyze_and_can_reuse_a_saved_judgment(settings, monkeypatch):
    content = make_pdf()
    fake_upload = SimpleNamespace(name="ui-test.pdf", getvalue=lambda: content)
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: fake_upload)
    saved_requests = []
    with TestClient(create_app(settings)) as client:

        def request(method, url, **kwargs):
            if method == "POST" and url.endswith("/judgments"):
                saved_requests.append(url)
            kwargs.pop("timeout", None)
            return client.request(method, url, **kwargs)

        monkeypatch.setattr(httpx, "request", request)
        app = AppTest.from_file(Path(__file__).resolve().parents[1] / "streamlit_app.py", default_timeout=15)
        app.run()
        app.radio[0].set_value("Judgment PDF").run()
        assert not app.exception
        assert len(client.get("/judgments").json()["judgments"]) == 1
        assert "Saved automatically: ui-test.pdf" in [item.value for item in app.success]
        assert "analysis" not in app.session_state
        app.run()
        assert len(saved_requests) == 1
        app.radio[1].set_value("Saved judgments").run()
        assert app.selectbox[0].options[0].startswith("ui-test.pdf")
        app.button[0].click().run()
        assert not app.exception
        assert "Judgment summary" in [item.value for item in app.subheader]
