from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, HttpUrl


class TextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=200000)
    summary_sentences: int = Field(default=5, ge=1, le=20)
    top_k: int = Field(default=5, ge=1, le=20)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=20000)
    top_k: int = Field(default=5, ge=1, le=20)


class SourcePassage(BaseModel):
    extraction_method: str = "input_text"
    text: str
    source_id: str
    page: int | None = None
    paragraph: int | None = None
    start_char: int = 0
    end_char: int = 0
    sentence_start: int | None = None
    sentence_end: int | None = None


class Reference(BaseModel):
    text: str
    kind: Literal["provision", "date", "case_citation"]
    method: str = "regex"
    page: int | None = None
    paragraph: int | None = None
    start_char: int
    end_char: int


class SectionSuggestion(BaseModel):
    label: str
    score: float
    threshold: float
    above_threshold: bool
    act_name: str = "The Indian Penal Code"
    section_number: str | None = None
    statute_version: str | None = None
    effective_from: str | None = None
    effective_to: str | None = None
    trigger_terms: list[str] = Field(default_factory=list)
    evidence: list[SourcePassage] = Field(default_factory=list)


class IPCMention(BaseModel):
    section_number: str
    mention_count: int
    pages: list[int] = Field(default_factory=list)
    references: list[Reference] = Field(default_factory=list)
    evidence: list[SourcePassage] = Field(default_factory=list)


class SummarySection(BaseModel):
    title: str
    sentences: list[SourcePassage]


class Prediction(BaseModel):
    status: Literal["ok", "insufficient_evidence", "missing_model", "unavailable_model"]
    suggestions: list[SectionSuggestion] = Field(default_factory=list)
    below_threshold: list[SectionSuggestion] = Field(default_factory=list)
    model_version: str | None = None
    score_meaning: str = "Uncalibrated model score; not legal certainty or a calibrated confidence."
    message: str | None = None


class DocumentQuestion(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    passages: list[SourcePassage] = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=8)


class SearchHit(BaseModel):
    case_id: str
    case_title: str | None = None
    court: str | None = None
    judgment_date: str | None = None
    citation: str | None = None
    source_url: str | None = None
    source_dataset: str
    dataset_record_url: str | None = None
    source_file: str | None = None
    source_line: int | None = None
    text_kind: str
    passage: SourcePassage
    retrieval_similarity: float
    metadata_provenance: dict | None = None
    ranking_score: float | None = None
    matched_terms: list[str] = Field(default_factory=list)
    additional_passages: list[SourcePassage] = Field(default_factory=list)
    match_explanation: str | None = None
    source_link_status: str


class AnalysisResponse(BaseModel):
    case_brief: dict = Field(default_factory=dict)
    statute_context: list[dict] = Field(default_factory=list)
    retrieval_context: dict = Field(default_factory=dict)
    prediction: Prediction
    detected_references: list[Reference]
    dates: list[Reference]
    case_details: dict
    similar_judgments: list[SearchHit]
    retrieval_status: str
    summary: list[SourcePassage]
    summary_sections: list[SummarySection] = Field(default_factory=list)
    ipc_mentions: list[IPCMention] = Field(default_factory=list)
    source_passages: list[SourcePassage]
    warnings: list[str]


class CaseCreate(BaseModel):
    name: str = Field(min_length=1, max_length=150)


class VersionCreate(BaseModel):
    label: str = Field(default="Document", min_length=1, max_length=200)
    passages: list[SourcePassage] = Field(min_length=1, max_length=2000)


class ReviewDecision(BaseModel):
    target_kind: Literal["fact", "alert"]
    target_id: str = Field(min_length=1, max_length=100)
    status: Literal["confirmed", "dismissed", "unresolved"]
    reviewer: str = Field(min_length=1, max_length=100)
    note: str = Field(default="", max_length=2000)


class RelevanceQuery(BaseModel):
    query: str = Field(min_length=1, max_length=20000)
    hits: list[SearchHit] = Field(min_length=5, max_length=20)


class RelevanceGrade(BaseModel):
    case_id: str = Field(min_length=1, max_length=200)
    grade: int = Field(ge=0, le=2)
    reviewer: str = Field(min_length=1, max_length=100)
    note: str = Field(default="", max_length=2000)


class SourceMetadata(BaseModel):
    case_title: str | None = Field(default=None, max_length=300)
    court: str | None = Field(default=None, max_length=200)
    judgment_date: date | None = None
    citation: str | None = Field(default=None, max_length=200)
    source_url: HttpUrl | None = None
    reviewer: str = Field(min_length=1, max_length=100)
    note: str = Field(min_length=1, max_length=2000)
