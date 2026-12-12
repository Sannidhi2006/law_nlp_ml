# Research evaluation workflow

The December 2026 upgrade adds reproducible classifier comparisons, summarization
baselines and ablations, OCR error measurements, and strict reference-annotation
scorers. Open **Quality & evaluation** in the CaseScope website to inspect results
and download the source reports and human-review worksheets.

## Install optional evaluation dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[research]"
# Optional semantic scoring uses the existing GPU/transformers environment:
.\.venv\Scripts\python.exe -m pip install -e ".[semantic-evaluation]"
```

## Classifiers: validation first, held-out evaluation second

```powershell
.\.venv\Scripts\python.exe -m legal_intelligence.cli compare-models artifacts/research/classifier-comparison
.\.venv\Scripts\python.exe -m legal_intelligence.cli evaluate-comparison artifacts/research/classifier-comparison
```

Use a new experiment directory for a new preregistered experiment. Existing results
are retained; the held-out scorer refuses to overwrite a recorded result. Selection
never loads test rows. Model hashes freeze the selected artifacts before testing.
Test scores are reported for all three frozen families and do not select the winner.

The existing Logistic Regression baseline, Linear SVM and Multinomial Naive Bayes
share the baseline's training-only vocabulary, preprocessing, label order, audited
training examples and dataset provenance. C / alpha and a global decision threshold
are selected using validation data. SVM margins receive a monotonic sigmoid transform
for the existing score interface; this does **not** calibrate probabilities. No
classifier automatically replaces the live model. The original model was retained
because it won this validation comparison. Neural-model retraining is not part of
this CPU comparison; the existing separate GPU experiment remains available.

## Summarization

```powershell
.\.venv\Scripts\python.exe -m legal_intelligence.cli benchmark-summary PATH_TO_DATASET_ZIP artifacts/research/summarization
```

Download the pinned archive from https://zenodo.org/records/7152317. The scorer checks
its official MD5 (`c77948fe580d26200f5c9fe53b81485d`) before reading all 100 IN-Abs test
pairs. Attribution: Shukla et al., *Legal Case Document Summarization: Extractive and
Abstractive Methods and their Evaluation*, AACL-IJCNLP 2022. CC BY 4.0.

The current production summarizer is compared with lead sentences and a LexRank
baseline at a fixed five-sentence budget. An additional lead-prefix baseline uses
the exact per-document **project output** word count, never reference-summary length.
Sentence budgets can produce different word counts; the report gives those counts.
Four descriptive ablations remove centroid scoring, position weighting, redundancy
penalties or forced role reservation. Source offsets are checked for every selected
sentence. No production algorithm was tuned or switched using this test benchmark.

Reports include stemmed ROUGE-1/2/L F1, per-case predictions and metrics, runtime,
source/archive hashes, 2,000 document bootstrap intervals and paired differences.
These are descriptive intervals, with no multiple-comparison correction.

Optional BERTScore runs on an **explicit local model snapshot**:

```powershell
.\.venv\Scripts\python.exe scripts/score_semantic_summaries.py artifacts/research/summarization PATH_TO_LOCAL_MODEL_SNAPSHOT --layers 5
```

The recorded semantic run uses the cached DistilBERT snapshot
`12040accade4e8a0f71eabdb258fecc2e7e948be`, layer 5, IDF disabled, baseline rescaling
disabled. The script records weight-file hashes. Context truncation applies to long
summaries and references. This is semantic overlap, not factuality. It is not a
replication of scores from papers using another encoder or protocol.

## Controlled extraction, version-change and OCR checks

```powershell
.\.venv\Scripts\python.exe -m legal_intelligence.cli benchmark-controlled artifacts/research/controlled
```

The constructed fixtures cover 20 extraction examples (including negative examples)
and 70 version pairs (including unchanged text, wording, date, amount, negation,
addition and removal). Gold values are explicitly constructed independently of the
extractor's output. These are **software regression checks, not representative legal
accuracy measurements**. The existing date, currency and explicit-party-heading
rules are measured; this does not establish general NER performance.

OCR uses 10 public training-corpus excerpts rendered as image-only PDFs under each
of three conditions: clear, downsampled and noisy. CER/WER use edit counts divided
by reference character/word counts, with whitespace normalized and punctuation/case
retained. Generated scans cannot establish performance on original court scans,
handwriting, arbitrary fonts, tables or other languages. Exact drawn references and
recognized outputs are retained.

## Complete independent annotation work

`extraction_annotation_template.jsonl` contains 30 public training-corpus samples,
empty gold annotations, `annotated: false` and blank reviewer identities. For each
sample a reviewer should label all date/currency mentions and explicit party-name
headings. Entity objects have `type`, `start`, `end` and `text`; offsets are zero-based,
end-exclusive Python character offsets into the exact supplied `text`. Supported
type examples are `date`, `amount`, `party:petitioner`, `party:respondent`. Mark a
sample annotated only after completing the reference labels, including true negatives.

```powershell
.\.venv\Scripts\python.exe -m legal_intelligence.cli evaluate-annotations entities completed.jsonl extraction-results.json
.\.venv\Scripts\python.exe -m legal_intelligence.cli evaluate-annotations changes version-pairs.jsonl change-results.json
.\.venv\Scripts\python.exe -m legal_intelligence.cli evaluate-annotations ocr verified-transcripts.jsonl ocr-results.json
```

Every record needs a unique `id`, `annotated: true` and a nonempty `reviewer`. Entity
scoring requires exact type/span matches and validates reference offsets. Version
records contain `before`, `after` and `changes`; each expected change has `kind`,
`before`/`after` statement objects (or null) and `changed_fields`. Consult the clearly
labelled constructed fixtures for the schema, then annotate independently collected
real version pairs. Version comparison runs the actual fact-extraction pipeline and
the existing first-80-statements comparison limit. OCR records contain `reference`
and `hypothesis`. The scorer cannot authenticate reviewer expertise or independence.

## Retrieval: pooled, comparative human relevance evaluation

```powershell
.\.venv\Scripts\python.exe -m legal_intelligence.cli prepare-retrieval-review artifacts/research/retrieval
.\.venv\Scripts\python.exe -m legal_intelligence.cli evaluate-retrieval-review artifacts/research/retrieval completed-human-grades.csv
```

Thirty fixed author-written queries produce a union of the distinct-case top-five
results from TF-IDF cosine and the current lexical reranker. The worksheet is sorted
by case ID within each query to avoid revealing rank order. Grade 0 (irrelevant),
1 (partial) or 2 (relevant), and enter a reviewer and supporting note. No grades are
generated by the agent. Unknown/duplicate query/case keys and uncredited grades are
rejected. Only queries with the entire pooled union graded enter both comparisons.

P@5 and MRR@5 treat grades 1/2 as relevant. Pooled nDCG@5 uses exponential gains and
the best five grades in the shared union, not an ideal ranking of the whole corpus.
Recall is unavailable without exhaustive relevance labels. Results remain pending
when no complete human-graded query exists. Prepared reranked query snapshots are
also available in the app's existing relevance-review interface; its original
within-top-five metrics remain separate from the two-method pooled comparison.

## Remaining research work

Independent expert summary factuality/coverage ratings, agreement statistics, real
extraction and version-pair annotations, representative original scans and retrieval
grades still require people and reference data. LegalBERT comparison, repeated-seed
training and a prospective user study remain future experiments. Never replace
these missing measurements with generated scores, fixture F1 or top-k hit rate.
Historical IPC suggestions remain separate from current-law applicability.

The API exposes read-only allow-listed `/evaluation/research` reports and named
downloads. It does not trigger training, take arbitrary file paths or transmit case
documents to an external inference service.
