import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from legal_intelligence.api import create_app
from legal_intelligence.artifacts import load_bundle
from legal_intelligence.config import Settings
from legal_intelligence.model_comparison import ComparisonConfig, evaluate_models, select_models
from legal_intelligence.preprocessing import text_passages
from legal_intelligence.research_metrics import edit_distance, evaluate_entities, ocr_metrics
from legal_intelligence.research_regression import fixtures
from legal_intelligence.retrieval_benchmark import score_pool
from legal_intelligence.summarization import SummaryOptions, summarize
from legal_intelligence.summary_benchmark import lexrank
from legal_intelligence.training import predict_scores


def test_gold_annotations_are_required_and_span_errors_rejected():
    rows, _ = fixtures()
    with pytest.raises(ValueError, match="annotation"):
        evaluate_entities([{**rows[0], "annotated": False}])
    broken = {**rows[0], "entities": [{**rows[0]["entities"][0], "start": 0}]}
    with pytest.raises(ValueError, match="offsets"):
        evaluate_entities([broken])
    # A missed gold entity must lower recall; duplicating predictions cannot repair it.
    text = "The witness referred to March twelve."
    report = evaluate_entities(
        [
            {
                "id": "missed",
                "text": text,
                "annotated": True,
                "reviewer": "tester",
                "entities": [{"type": "date", "text": "March twelve", "start": 24, "end": 36}],
            }
        ]
    )
    assert report["micro"]["recall"] == 0


def test_edit_metrics_count_insertions_deletions_and_substitutions():
    assert edit_distance("kitten", "sitting") == 3
    m = ocr_metrics("one two three", "one four")
    assert m["word_edits"] == 2 and m["wer"] == pytest.approx(2 / 3)
    assert ocr_metrics("a", "abc")["cer"] == 2  # CER is not bounded to 100%.
    with pytest.raises(ValueError):
        ocr_metrics("", "extra")


def test_ablation_and_lexrank_outputs_remain_source_slices():
    text = (
        "The witness described a payment and signed a receipt for the goods. "
        "A second witness delivered the same receipt to the warehouse. "
        "We find that the evidence is reliable and consistent with the contract. "
        "The appeal is accordingly dismissed and the order is upheld."
    )
    passages = text_passages(text)
    for options in [
        SummaryOptions(),
        SummaryOptions(centrality=False, position=False, redundancy=False, reserve_roles=False),
    ]:
        selected = summarize(passages, 3, options=options)
        assert selected and all(text[p.start_char : p.end_char] == p.text for p in selected)
    selected = lexrank(passages, 2)
    assert len(selected) == 2 and all(text[p.start_char : p.end_char] == p.text for p in selected)


def test_comparison_selection_never_reads_test_and_evaluation_is_frozen(trained, tmp_path, monkeypatch):
    import legal_intelligence.model_comparison as module

    settings, _ = trained
    real = module.load_cases

    def guarded(db, split, **kwargs):
        assert split != "test"
        return real(db, split, **kwargs)

    monkeypatch.setattr(module, "load_cases", guarded)
    directory = tmp_path / "comparison"
    selection = select_models(
        settings, directory, ComparisonConfig(svm_c=(1.0,), nb_alpha=(1.0,), thresholds=(0.25, 0.5))
    )
    assert set(selection["models"]) == {"logistic_regression", "linear_svm", "naive_bayes"}
    monkeypatch.setattr(module, "load_cases", real)
    result = evaluate_models(settings, directory)
    assert result["winner_selected_before_test"] == selection["winner"]
    with pytest.raises(ValueError, match="already recorded"):
        evaluate_models(settings, directory)
    bundle = load_bundle(directory / "linear_svm.joblib", "ipc_classifier")
    scores = predict_scores(bundle["pipeline"], ["The witness described an attack."], bundle["labels"])
    assert scores.shape == (1, len(bundle["labels"])) and np.all((scores >= 0) & (scores <= 1))


def test_retrieval_empty_grades_do_not_become_scores(tmp_path):
    pool = {
        "rankings": [
            {"query_id": "q", "rankings": {"tfidf_cosine": ["a", "b"], "lexical_reranker": ["b", "a"]}}
        ]
    }
    (tmp_path / "pool.json").write_text(json.dumps(pool))
    path = tmp_path / "grades.csv"
    path.write_text("query_id,case_id,grade,reviewer\nq,a,,\nq,b,,\n")
    report = score_pool(tmp_path, path)
    assert report["status"] == "awaiting_human_ratings"
    assert all(value is None for value in report["models"].values())
    path.write_text("query_id,case_id,grade,reviewer\nq,a,2,Tester\nq,b,0,Tester\n")
    report = score_pool(tmp_path, path)
    assert report["models"]["tfidf_cosine"]["mrr_at_5"] == 1
    assert report["models"]["lexical_reranker"]["mrr_at_5"] == 0.5


def test_research_api_missing_reports_and_download_allowlist(tmp_path):
    client = TestClient(create_app(Settings(data_dir=tmp_path / "data", artifact_dir=tmp_path / "artifacts")))
    assert client.get("/evaluation/research").json()["downloads"] == []
    assert client.get("/evaluation/research/secrets").status_code == 404
    folder = tmp_path / "artifacts/research/summarization"
    folder.mkdir(parents=True)
    (folder / "report.json").write_text('{"dataset":"test benchmark"}')
    assert client.get("/evaluation/research").json()["summarization"]["dataset"] == "test benchmark"
    assert client.get("/evaluation/research/summary").status_code == 200


def test_empty_retrieval_pools_cannot_count_as_completed_human_review(tmp_path):
    pool = {"rankings": [{"query_id": "empty", "rankings": {"tfidf_cosine": [], "lexical_reranker": []}}]}
    (tmp_path / "pool.json").write_text(json.dumps(pool))
    path = tmp_path / "grades.csv"
    path.write_text("query_id,case_id,grade,reviewer\n")
    report = score_pool(tmp_path, path)
    assert report["status"] == "awaiting_human_ratings"
    assert report["fully_judged_queries"] == 0
