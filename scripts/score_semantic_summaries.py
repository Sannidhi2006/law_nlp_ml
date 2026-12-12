"""Optional BERTScore using an explicit local model snapshot; never downloads model weights."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from bert_score import BERTScorer

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("benchmark", type=Path)
parser.add_argument("model_snapshot", type=Path)
parser.add_argument("--layers", type=int, default=5)
args = parser.parse_args()
if not args.model_snapshot.is_dir():
    parser.error("Supply a pre-existing local model snapshot directory.")
output = args.benchmark / "bertscore.json"
if output.exists():
    parser.error("Semantic results already recorded; use a new experiment directory.")
records = [
    json.loads(line)
    for line in (args.benchmark / "predictions.jsonl").read_text(encoding="utf8").splitlines()
]
scorer = BERTScorer(
    model_type=str(args.model_snapshot.resolve()),
    num_layers=args.layers,
    idf=False,
    rescale_with_baseline=False,
    use_fast_tokenizer=False,
    device="cuda" if torch.cuda.is_available() else "cpu",
    batch_size=4,
)
result = {
    "model_snapshot": args.model_snapshot.name,
    "layers": args.layers,
    "idf": False,
    "rescale_with_baseline": False,
    "cases": len(records),
    "device": scorer.device,
    "model_files_sha256": {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in args.model_snapshot.iterdir()
        if p.is_file()
    },
    "limitations": [
        "DistilBERT semantic similarity, not legal factual correctness.",
        "Tokenizer truncates over-length text to its model context; not full-document semantic evaluation.",
        "No comparison with published BERTScore settings using other encoders.",
    ],
    "models": {},
}
for method in ["project", "lead_sentences", "lexrank"]:
    hypotheses = [r["methods"][method]["summary"] for r in records]
    references = [r["reference"] for r in records]
    precision, recall, f1 = scorer.score(hypotheses, references)
    result["models"][method] = {
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "f1": float(f1.mean()),
        "per_case_f1": f1.cpu().tolist(),
    }
    print(method, result["models"][method]["f1"], flush=True)
output.write_text(json.dumps(result, indent=2), encoding="utf8")
report_path = args.benchmark / "report.json"
report = json.loads(report_path.read_text(encoding="utf8"))
report["bert_score"] = {"status": "measured", **result}
report_path.write_text(json.dumps(report, indent=2), encoding="utf8")
