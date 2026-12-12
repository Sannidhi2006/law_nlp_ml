"""Run with: python -m streamlit run streamlit_app.py"""

import hashlib
import os
import re

import httpx
import streamlit as st

st.set_page_config(page_title="Legal Case Intelligence", page_icon="⚖️", layout="wide")
API_URL = os.getenv("LEGAL_API_URL", "http://127.0.0.1:8000").rstrip("/")


def api(method, path, **kwargs):
    try:
        response = httpx.request(method, API_URL + path, timeout=180, **kwargs)
        if response.is_error:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            st.error(detail.get("message", str(detail)) if isinstance(detail, dict) else str(detail))
            return None
        return response.json()
    except httpx.HTTPError:
        st.error(
            "Backend unavailable. Start: python -m uvicorn legal_intelligence.api:app --host 127.0.0.1 --port 8000"
        )
        return None


def location(passage):
    values = []
    if passage.get("page") is not None:
        values.append(f"Page {passage['page']}")
    if passage.get("paragraph") is not None:
        values.append(f"paragraph {passage['paragraph']}")
    if passage.get("sentence_start") is not None:
        values.append(f"dataset sentences {passage['sentence_start']}–{passage['sentence_end']}")
    return " · ".join(values) or "Source text"


def render_excerpt(passage):
    text = re.sub(r"-\s*\n\s*", "-", passage["text"])
    st.write(" ".join(text.split()))
    st.caption(location(passage))


def prediction_rows(suggestions):
    return [
        {
            "IPC section": item.get("section_number") or item["label"],
            "Model score": round(item["score"], 3),
            "Threshold": round(item["threshold"], 3),
        }
        for item in suggestions
    ]


def render_hits(hits, status):
    if not hits:
        if status in ("missing_index", "unavailable_index"):
            st.info("Search index unavailable. Run: legal-intelligence index, then restart the backend.")
        else:
            st.info("No matching judgments found.")
    for hit in hits:
        with st.expander(
            f"{hit.get('case_title') or hit['case_id']} · similarity {hit['retrieval_similarity']:.3f}"
        ):
            st.write(hit["passage"]["text"])
            st.caption(location(hit["passage"]))
            st.caption(f"{hit['source_dataset']} · {hit['source_file']}, line {hit['source_line']}")
            st.caption(
                f"Court: {hit.get('court') or 'unavailable'} · Judgment date: {hit.get('judgment_date') or 'unavailable'}"
            )
            if hit.get("source_url"):
                st.link_button("Original judgment", hit["source_url"])
            else:
                st.caption("Original judgment source link unavailable.")
            if hit.get("dataset_record_url"):
                st.link_button("Dataset provenance", hit["dataset_record_url"])
            st.caption(
                "Dataset excerpt; completeness as a full judgment is unverified. Cosine similarity is not legal relevance probability."
            )


st.title("AI-Based Legal Case Intelligence")
st.write("Explore IPC section suggestions, source passages, and extractive summaries with local CPU models.")
st.caption(
    "Research aid. IPC labels remain IPC labels. Verify statutory applicability and text at India Code."
)
info = api("GET", "/model-info")
with st.sidebar:
    st.header("Model & coverage")
    if info:
        metadata = info.get("metadata") or {}
        st.write("Model: " + metadata.get("model_version", "not trained"))
        st.write(f"Supported labels: {len(info['supported_labels'])}")
        st.caption("Statute version and effective dates: unavailable in this release.")
        with st.expander("Supported IPC labels"):
            for label in info["supported_labels"]:
                st.text(label)
        st.checkbox(
            "Civil/criminal category classifier",
            value=False,
            disabled=True,
            help="Disabled until a suitable labelled dataset and real trained model exist.",
        )
        st.link_button("Official statutory reference", "https://indiacode.gov.in/")
        if not info["model_available"] or not info["dataset_available"]:
            st.info("Dataset/model setup required. Text extraction and summaries remain available.")
            st.code(
                "legal-intelligence download\nlegal-intelligence prepare\nlegal-intelligence train\nlegal-intelligence evaluate\nlegal-intelligence index"
            )
            st.caption("Restart the backend after building artifacts.")
        if info.get("artifact_errors"):
            st.error(info["artifact_errors"])
        with st.expander("Retrieval corpus"):
            st.json(info.get("retrieval_metadata") or {"status": "Index missing"})
    summary_length = st.slider("Summary sentences", 1, 20, 7)
    top_k = st.slider("Similar judgments", 1, 10, 5)

analysis_tab, search_tab = st.tabs(["Analyze case facts or PDF", "Search judgments"])
with analysis_tab:
    mode = st.radio("Input", ["Case facts", "Judgment PDF"], horizontal=True)
    text, judgment_id = "", None
    if mode == "Case facts":
        text = st.text_area(
            "Case facts", height=230, placeholder="Enter the factual narrative to analyze…", max_chars=200000
        )
    else:
        pdf_source = st.radio("Judgment source", ["Upload PDF", "Saved judgments"], horizontal=True)
        st.caption("Uploaded PDFs are saved automatically on this computer, including after app restarts.")
        if pdf_source == "Upload PDF":
            upload = st.file_uploader("Upload a searchable judgment PDF", type=["pdf"])
            st.caption("Scanned PDFs need OCR. Upload limit defaults to 20 MB.")
            if upload is not None:
                content = upload.getvalue()
                upload_id = hashlib.sha256(content).hexdigest()
                saved = st.session_state.get("saved_upload")
                if not saved or saved["id"] != upload_id:
                    with st.spinner("Saving judgment…"):
                        saved = api(
                            "POST", "/judgments", files={"file": (upload.name, content, "application/pdf")}
                        )
                    if saved:
                        st.session_state["saved_upload"] = saved
                if saved and saved["id"] == upload_id:
                    judgment_id = saved["id"]
                    st.success(f"Saved automatically: {saved['filename']}")
        else:
            library = api("GET", "/judgments")
            records = library.get("judgments", []) if library else []
            if records:
                labels = {row["id"]: f"{row['filename']} · {row['saved_at'][:10]}" for row in records}
                judgment_id = st.selectbox(
                    "Choose a saved judgment", options=list(labels), format_func=labels.get
                )
                st.link_button("Download saved PDF", f"{API_URL}/judgments/{judgment_id}/pdf")
            elif library is not None:
                st.info("No saved judgments yet. Upload a PDF to add one.")
    if st.button("Analyze", type="primary"):
        if mode == "Case facts" and not text.strip():
            st.warning("Enter case facts first.")
        elif mode == "Judgment PDF" and judgment_id is None:
            st.warning("Upload a PDF successfully or choose a saved judgment first.")
        else:
            with st.spinner("Analyzing source text…"):
                if mode == "Case facts":
                    result = api(
                        "POST",
                        "/analyze-text",
                        json={"text": text, "summary_sentences": summary_length, "top_k": top_k},
                    )
                else:
                    result = api(
                        "POST",
                        f"/judgments/{judgment_id}/analyze",
                        params={"summary_sentences": summary_length, "top_k": top_k},
                    )
            if result:
                st.session_state["analysis"] = result
    result = st.session_state.get("analysis")
    if result:
        prediction = result["prediction"]
        mentions = result.get("ipc_mentions", [])
        page_numbers = {p["page"] for p in result["source_passages"] if p.get("page") is not None}
        overview = st.columns(3)
        overview[0].metric("IPC sections mentioned", len(mentions))
        overview[1].metric("Model suggestions", len(prediction["suggestions"]))
        overview[2].metric("Pages analyzed", len(page_numbers) if page_numbers else "Text input")

        st.subheader("Judgment summary")
        st.caption(
            "Key source excerpts, grouped automatically. Page references let you check the full context."
        )
        sections = result.get("summary_sections") or [{"title": "Key points", "sentences": result["summary"]}]
        for section in sections:
            with st.container(border=True):
                st.markdown(f"**{section['title']}**")
                for sentence in section["sentences"]:
                    render_excerpt(sentence)
        if not result["summary"]:
            st.info("No suitable summary excerpts were found in this text.")

        st.subheader("IPC sections mentioned in the judgment")
        st.caption("Only references explicitly naming the Indian Penal Code are counted here.")
        if mentions:
            st.markdown(" · ".join(f"**IPC {item['section_number']}**" for item in mentions))
            for item in mentions:
                pages = ", ".join(str(page) for page in item["pages"])
                title = f"IPC {item['section_number']} · {item['mention_count']} mention(s)"
                if pages:
                    title += f" · pages {pages}"
                with st.expander(title, expanded=len(mentions) <= 3):
                    st.caption("Trigger: an explicit IPC reference in the source text.")
                    for evidence in item["evidence"]:
                        render_excerpt(evidence)
            st.caption(
                "A mention can describe a charge, an earlier ruling, or a quotation; it does not establish applicability."
            )
        else:
            st.info("No explicitly identified IPC sections found. Other section references are listed below.")

        st.subheader("Model-suggested IPC sections")
        if prediction["status"] != "ok":
            st.info(prediction.get("message") or prediction["status"])
        if prediction["suggestions"]:
            st.dataframe(prediction_rows(prediction["suggestions"]), hide_index=True)
            for item in prediction["suggestions"]:
                with st.expander(
                    f"Why the model suggested IPC {item.get('section_number') or item['label']}"
                ):
                    if item.get("trigger_terms"):
                        st.markdown("**Text signals:** " + ", ".join(item["trigger_terms"]))
                        st.caption(
                            "These words contributed positively to the model score; they are not a legal finding."
                        )
                    else:
                        st.write("A word-level explanation is unavailable for this model.")
                    for evidence in item.get("evidence", []):
                        render_excerpt(evidence)
        st.caption(prediction["score_meaning"])
        if prediction["below_threshold"]:
            with st.expander("Below the model threshold"):
                st.caption("These labels did not trigger a model suggestion.")
                st.dataframe(prediction_rows(prediction["below_threshold"]), hide_index=True)

        with st.expander("Other section references and dates"):
            explicit = [reference for item in mentions for reference in item["references"]]
            others = [
                reference
                for reference in result["detected_references"]
                if not any(
                    match["page"] == reference["page"]
                    and match["paragraph"] == reference["paragraph"]
                    and match["start_char"] <= reference["start_char"] < match["end_char"]
                    for match in explicit
                )
            ]
            st.markdown("**Other or unspecified laws**")
            st.caption(
                "Section numbers alone do not identify a law. These references are not labelled as IPC."
            )
            if others:
                st.dataframe(
                    [{"Reference": item["text"], "Page": item.get("page")} for item in others],
                    hide_index=True,
                )
            else:
                st.write("No other section references detected.")
            st.markdown("**Date-like mentions**")
            if result["dates"]:
                st.dataframe(
                    [{"Date mention": item["text"], "Page": item.get("page")} for item in result["dates"]],
                    hide_index=True,
                )
            else:
                st.write("No dates detected.")
        st.subheader("Similar judgment excerpts")
        render_hits(result["similar_judgments"], result["retrieval_status"])
        with st.expander("Source text and analysis limits"):
            for warning in result["warnings"]:
                st.write(warning)
            for passage in result["source_passages"]:
                render_excerpt(passage)
        st.download_button(
            "Download analysis JSON",
            data=__import__("json").dumps(result, indent=2),
            file_name="legal-analysis.json",
            mime="application/json",
        )

with search_tab:
    query = st.text_input("Search available judgment passages")
    if st.button("Search"):
        if not query.strip():
            st.warning("Enter a search query.")
        else:
            result = api("POST", "/search", json={"query": query, "top_k": top_k})
            if result:
                render_hits(result["results"], result["status"])
