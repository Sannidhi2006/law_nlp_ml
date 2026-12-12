import re

import pymupdf

from legal_intelligence.config import Settings
from legal_intelligence.ipc import extract_ipc_mentions
from legal_intelligence.pdf_processing import extract_pdf
from legal_intelligence.preprocessing import text_passages
from legal_intelligence.service import IntelligenceService
from legal_intelligence.summarization import DECISION, summarize, summarize_with_sections


def test_summary_covers_final_decision_and_retains_verbatim_locations():
    text = (
        "REPORTABLE\nIN THE SUPREME COURT OF INDIA\n\n"
        "The prosecution alleged that the accused attacked the victim outside the railway station. "
        "The High Court had allowed the appeal in an earlier proceeding. "
        "An eyewitness identified the accused and described the weapon used during the incident. "
        "The police recovered the weapon from a nearby abandoned building. "
        "We find the eyewitness testimony reliable and consistent with the medical evidence. "
        "The defence could not explain the corroborating evidence recorded at the trial. "
        "In view of the above, the appeal is dismissed. "
        "The appellant is directed to surrender before the Trial Court within four weeks."
    )
    passages = text_passages(text)
    summary, sections = summarize_with_sections(passages, 5)
    assert len(summary) == 5
    decision = next(section for section in sections if section.title == DECISION)
    assert any("appeal is dismissed" in item.text for item in decision.sentences)
    assert not any("High Court had allowed" in item.text for item in decision.sentences)
    assert all(text[item.start_char : item.end_char] == item.text for item in summary)
    assert not any("REPORTABLE" in item.text for item in summary)
    assert [item.start_char for item in summary] == sorted(item.start_char for item in summary)


def test_summary_memory_cap_keeps_the_judgment_ending():
    text = (
        " ".join(
            f"The witness described the incident near the distinct building numbered {i}."
            for i in range(1250)
        )
        + " Consequently, the appeal is dismissed."
    )
    summary = summarize(text_passages(text), 3, max_candidates=20)
    assert any("appeal is dismissed" in item.text for item in summary)


def test_short_text_and_repetition_do_not_produce_empty_or_duplicate_summary():
    assert summarize([]) == []
    text = "A witness saw the car. The driver did not stop. A witness saw the car."
    result = summarize(text_passages(text), 5)
    assert result and len({item.text for item in result}) == len(result)
    assert all(text[item.start_char : item.end_char] == item.text for item in result)


def test_pdf_lines_are_joined_without_losing_page_and_offset_evidence(tmp_path):
    with pymupdf.open() as document:
        page = document.new_page()
        # Separate text blocks reproduce legal PDFs whose layout inserts a gap after every line.
        for i, line in enumerate(
            [
                "1. The appellant was convicted under Section",
                "302 of IPC. The prosecution relied on a reliable eyewitness.",
                "The medical evidence supported the eyewitness account in this case.",
            ]
        ):
            page.insert_text((60, 160 + i * 30), line)
        document.new_page().insert_text((60, 120), "In view of the above, the appeal is dismissed.")
        content = document.tobytes()
    passages, _ = extract_pdf(content, Settings(data_dir=tmp_path, artifact_dir=tmp_path))
    ipc = extract_ipc_mentions(passages)
    assert [item.section_number for item in ipc] == ["302"]
    assert ipc[0].pages == [1]
    summary = summarize(passages, 3)
    assert any(item.page == 2 and "appeal is dismissed" in item.text for item in summary)
    assert not any(item.text.strip() in {"The", "Section", "302 of IPC."} for item in summary)
    for item in summary:
        source = next(p for p in passages if p.page == item.page and p.paragraph == item.paragraph)
        assert (
            source.text[item.start_char - source.start_char : item.end_char - source.start_char] == item.text
        )


def test_ipc_lists_repeated_mentions_and_other_laws_stay_distinct():
    text = (
        "Sections 302 and 34 of the Indian Penal Code were mentioned. "
        "Section 125 of the Code of Criminal Procedure was also discussed. "
        "Section 106 of the Evidence Act and Article 21 of the Constitution were cited. "
        "Section 302 IPC was mentioned again. Section 420 was mentioned without naming a law. "
        "The IPC, 1860 is the historical code."
    )
    result = extract_ipc_mentions(text_passages(text, page=4))
    assert [item.section_number for item in result] == ["34", "302"]
    assert result[1].mention_count == 2 and result[1].pages == [4]
    for group in result:
        for reference in group.references:
            assert text[reference.start_char : reference.end_char] == reference.text
        for evidence in group.evidence:
            assert text[evidence.start_char : evidence.end_char] == evidence.text


def test_ipc_read_with_subsections_and_ranges():
    text = (
        "Section 302 read with Section 34 IPC was discussed. "
        "Sections 299 to 301 IPC were compared. IPC: 420, 406. "
        "Section 498-A of I.P.C. was cited. Section 3(1)(a) of BNS was not an IPC reference."
    )
    result = extract_ipc_mentions(text_passages(text))
    assert {item.section_number for item in result} == {
        "34",
        "299",
        "300",
        "301",
        "302",
        "406",
        "420",
        "498A",
    }


def test_model_explanations_use_positive_features_and_real_source_passages(trained):
    service = IntelligenceService(trained[0])
    text = "A person attacked the victim using a sharp weapon while witnesses watched from a nearby house that evening."
    prediction = service.analyze_text(text).prediction
    explained = prediction.suggestions + prediction.below_threshold
    assert explained and any(item.trigger_terms for item in explained)
    pipeline = service.model["pipeline"]
    vocabulary = pipeline.named_steps["tfidf"].vocabulary_
    positions = {label: i for i, label in enumerate(service.model["labels"])}
    for item in explained:
        estimator = pipeline.named_steps["classifier"].estimators_[positions[item.label]]
        for term in item.trigger_terms:
            assert "legal_provision" not in term
            assert estimator.coef_[0, vocabulary[term]] > 0
            assert re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text.lower())
        for evidence in item.evidence:
            assert text[evidence.start_char : evidence.end_char] == evidence.text
