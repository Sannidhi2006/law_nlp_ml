import pytest

from legal_intelligence.brief import answer_from_sources, build_brief, normalize_date
from legal_intelligence.preprocessing import text_passages


def test_brief_preserves_disputes_offsets_and_original_amounts():
    text = (
        "Petitioner: Asha Rao\nRespondent: Orion Traders\n\n"
        "On 14 March 2024, Asha transferred Rs. 85,000 to Orion Traders. "
        "The supplier denied fraud and disputed the payment purpose.\n\n"
        "A bank receipt and messages were produced on 20 April 2024."
    )
    brief = build_brief(text_passages(text), {}, [])
    assert brief["parties"][0]["name"] == "Asha Rao"
    assert brief["amounts"][0]["normalized_value"] == "85000"
    assert brief["timeline"][0]["normalized_date"] == "2024-03-14"
    assert any(f["status"] == "disputed statement" for f in brief["facts"])
    assert not any(f["verified"] for f in brief["facts"])
    for group in ("facts", "timeline", "parties", "amounts", "evidence_items"):
        for item in brief[group]:
            evidence = item["evidence"]
            assert text[evidence["start_char"] : evidence["end_char"]] == evidence["text"]
    assert brief["review_questions"] and not brief["decisions"]


def test_amount_units_dates_and_no_invented_parties():
    text = "On 31 February 2024, a buyer paid INR 2.5 lakh. Another person transferred ₹1 crore."
    brief = build_brief(text_passages(text), {}, [])
    assert [a["normalized_value"] for a in brief["amounts"]] == ["250000.0", "10000000"]
    assert brief["timeline"][0]["normalized_date"] is None
    assert brief["parties"] == []
    assert normalize_date("12.04.20") is None
    assert normalize_date("2024-04-12") == "2024-04-12"


def test_questions_return_source_text_and_abstain_for_unknown_content():
    text = "Asha paid the supplier Rs. 85,000 for equipment. The goods were not delivered."
    passages = text_passages(text)
    result = answer_from_sources(passages, "How much was paid to the supplier?")
    assert result["status"] == "excerpts_found"
    assert "85,000" in result["excerpts"][0]["passage"]["text"]
    assert (
        "not delivered"
        in answer_from_sources(passages, "Were the goods delivered?")["excerpts"][0]["passage"]["text"]
    )
    assert answer_from_sources(passages, "astronomy supernova galaxies")["status"] == "insufficient_evidence"


def test_repeated_dates_on_separate_pdf_pages_keep_page_provenance():
    passages = text_passages("On 12 April 2024 the buyer paid INR 50.", page=1)
    passages += text_passages("On 12 April 2024 the seller denied receiving INR 50.", page=2)
    brief = build_brief(passages, {}, [])
    assert [i["evidence"]["page"] for i in brief["timeline"]] == [1, 2]
    assert brief["timeline"][1]["status"] == "disputed statement"


def test_question_endpoint_limits_and_brief_schema(tmp_path):
    from fastapi.testclient import TestClient

    from legal_intelligence.api import create_app
    from legal_intelligence.config import Settings

    client = TestClient(create_app(Settings(data_dir=tmp_path / "data", artifact_dir=tmp_path / "artifacts")))
    result = client.post("/analyze-text", json={"text": "The buyer paid INR 500 to the supplier."}).json()
    assert result["case_brief"]["amounts"][0]["normalized_value"] == "500"
    response = client.post(
        "/document-question", json={"question": "How much was paid?", "passages": result["source_passages"]}
    )
    assert response.status_code == 200 and response.json()["status"] == "excerpts_found"
    assert client.post("/document-question", json={"question": "abc", "passages": []}).status_code == 422


def test_balanced_index_covers_late_cases_and_search_explains_matches(prepared):
    from legal_intelligence.artifacts import load_bundle
    from legal_intelligence.retrieval import build_index, search

    settings = prepared[0]
    report = build_index(
        settings.db_path, settings.index_path, settings.artifact_dir / "reports", max_passages=12
    )
    assert report["cases"] == report["available_cases"]
    assert report["passages"] <= 12
    bundle = load_bundle(settings.index_path, "retrieval")
    hits = search(bundle, "weapon victim", 3)
    assert hits and all(h.matched_terms and h.ranking_score is not None for h in hits)
    assert len({h.case_id for h in hits}) == len(hits)


def test_question_vocabulary_expansion_keeps_transferred_amount_in_context():
    passages = text_passages("On Monday, Arun transferred INR 1500 to the supplier.")
    result = answer_from_sources(passages, "What payment was made?")
    assert result["status"] == "excerpts_found"
    assert "1500" in result["excerpts"][0]["passage"]["text"]


def test_payment_question_prefers_amount_over_generic_acknowledgment():
    text = (
        "Case title: Asha v Orion Traders\nCourt: Example District Court\n"
        "On 14 March 2024, Asha transferred Rs. 85,000 to Orion Traders for equipment. "
        "The supplier acknowledged receiving the payment and promised delivery within two weeks. "
        "The supplier denied fraud and said the payment was an advance subject to availability."
    )
    result = answer_from_sources(text_passages(text), "What payment was made?")
    assert "85,000" in result["excerpts"][0]["passage"]["text"]


@pytest.mark.parametrize(
    "text",
    [
        "The respondents deny receiving the payment.",
        "The respondent is denying receipt of the payment.",
        "The respondent refutes the allegation of fraud.",
        "The respondent is refuting the allegation of fraud.",
        "The respondents contest the allegation of fraud.",
        "The respondent contests the allegation of fraud.",
        "The respondent is contesting the allegation of fraud.",
        "The respondent is disputing the allegation of fraud.",
    ],
)
def test_disputed_statements_are_kept_with_their_source(text):
    brief = build_brief(text_passages(text), {}, [])
    assert len(brief["facts"]) == 1
    fact = brief["facts"][0]
    assert fact["status"] == "disputed statement"
    assert not fact["verified"]
    evidence = fact["evidence"]
    assert text[evidence["start_char"] : evidence["end_char"]] == fact["text"]


@pytest.mark.parametrize(
    "text",
    [
        "The claimants claim that the payment remains outstanding.",
        "The claimant is claiming that the payment remains outstanding.",
    ],
)
def test_claim_statements_are_kept_as_unverified_allegations(text):
    brief = build_brief(text_passages(text), {}, [])
    assert len(brief["facts"]) == 1
    assert brief["facts"][0]["status"] == "allegation"
    assert not brief["facts"][0]["verified"]
