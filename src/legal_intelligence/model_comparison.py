"""Frozen baseline comparison: training/validation selection precedes any test access."""

import copy
import hashlib
import json
import time
import warnings
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from legal_intelligence.artifacts import load_bundle, save_bundle, write_json
from legal_intelligence.data.store import connect, load_cases, load_metadata
from legal_intelligence.evaluation import evaluate_labels
from legal_intelligence.training import predict_scores


@dataclass(frozen=True)
class ComparisonConfig:
    svm_c: tuple = (0.25, 1.0, 4.0)
    nb_alpha: tuple = (0.1, 1.0, 3.0)
    thresholds: tuple = (0.01, 0.03, 0.05, 0.1, 0.15, 0.25, 0.35, 0.5, 0.65)
    seed: int = 42
    max_iter: int = 5000


def gold_matrix(rows, labels):
    positions = {label: i for i, label in enumerate(labels)}
    y = np.zeros((len(rows), len(labels)), dtype=np.uint8)
    for i, row in enumerate(rows):
        for label in row["act_section_labels"]:
            if label in positions:
                y[i, positions[label]] = 1
    return y


def select_models(settings, directory, config=None):
    config = config or ComparisonConfig()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    baseline = load_bundle(settings.model_path, "ipc_classifier")
    with connect(settings.db_path) as db:
        fields = ("case_id", "facts_text", "act_section_labels")
        train = load_cases(db, "train", fields=fields)
        validation = load_cases(db, "validation", fields=fields)
        provenance = load_metadata(db, "provenance")
    if provenance != baseline["metadata"]["dataset_provenance"]:
        raise ValueError("Baseline and prepared data provenance differ.")
    if not train or not validation:
        raise ValueError("Nonempty train and validation splits are required.")
    ids_hash = hashlib.sha256("\n".join(r["case_id"] for r in train).encode()).hexdigest()
    if ids_hash != baseline["metadata"]["training_case_ids_sha256"]:
        raise ValueError("Training rows differ from the baseline feature vocabulary.")
    labels = baseline["labels"]
    feature_pipeline = baseline["pipeline"][:-1]
    print("Transforming audited train and validation narratives; test split is unopened.", flush=True)
    with threadpool_limits(limits=1):
        x = feature_pipeline.transform([r["facts_text"] for r in train])
        dev = feature_pipeline.transform([r["facts_text"] for r in validation])
        original_scores = predict_scores(baseline["pipeline"], [r["facts_text"] for r in validation], labels)
    y, dev_y = gold_matrix(train, labels), gold_matrix(validation, labels)
    gold = [r["act_section_labels"] for r in validation]
    original_metrics = evaluate_labels(gold, original_scores, labels, baseline["thresholds"])
    save_bundle(baseline, directory / "logistic_regression.joblib")
    selected = {
        "logistic_regression": {
            "validation": original_metrics,
            "threshold": baseline["thresholds"][0],
            "configuration": baseline["metadata"]["selected_configuration"],
            "fit_seconds": None,
        }
    }
    searches = []
    for family, parameters in [("linear_svm", config.svm_c), ("naive_bayes", config.nb_alpha)]:
        best = None
        for parameter in parameters:
            estimator = (
                LinearSVC(C=parameter, dual="auto", max_iter=config.max_iter, random_state=config.seed)
                if family == "linear_svm"
                else MultinomialNB(alpha=parameter)
            )
            classifier = OneVsRestClassifier(estimator, n_jobs=1)
            started = time.perf_counter()
            with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                classifier.fit(x, y)
                if any(issubclass(w.category, ConvergenceWarning) for w in caught):
                    raise ValueError(f"{family} did not converge; no metrics published.")
                pipeline = Pipeline([*feature_pipeline.steps, ("classifier", classifier)])
                if hasattr(classifier, "predict_proba"):
                    scores = np.asarray(classifier.predict_proba(dev))
                else:
                    from scipy.special import expit

                    scores = np.asarray(expit(classifier.decision_function(dev)))
                if scores.ndim == 1:
                    scores = scores[:, None]
                if len(labels) == 1 and scores.shape[1] == 2:
                    scores = scores[:, 1:2]
            duration = time.perf_counter() - started
            for threshold in config.thresholds:
                score = float(
                    f1_score(
                        dev_y.ravel() if len(labels) == 1 else dev_y,
                        (scores >= threshold).ravel() if len(labels) == 1 else scores >= threshold,
                        average="binary" if len(labels) == 1 else "micro",
                        zero_division=0,
                    )
                )
                row = {
                    "family": family,
                    "parameter": parameter,
                    "threshold": threshold,
                    "validation_supported_micro_f1": score,
                }
                searches.append(row)
                if best is None or score > best["score"]:
                    best = {
                        "score": score,
                        "pipeline": pipeline,
                        "scores": scores,
                        "configuration": row,
                        "fit_seconds": duration,
                    }
            print(
                f"{family} parameter={parameter}: best validation supported micro F1={best['score']:.4f}",
                flush=True,
            )
        bundle = {
            **baseline,
            "pipeline": best["pipeline"],
            "thresholds": [best["configuration"]["threshold"]] * len(labels),
            "metadata": copy.deepcopy(baseline["metadata"]),
        }
        stamp = datetime.now(UTC).isoformat()
        version = (
            "ipc-"
            + family
            + "-"
            + hashlib.sha256((stamp + str(best["configuration"])).encode()).hexdigest()[:12]
        )
        bundle["metadata"].update(
            model_version=version,
            trained_at=stamp,
            classifier_family=family,
            selected_configuration=best["configuration"],
            calibrated=False,
            score_transform="sigmoid of SVM margin" if family == "linear_svm" else "predict_proba",
            test_evaluated_during_training=False,
        )
        save_bundle(bundle, directory / f"{family}.joblib")
        write_json(directory / f"{family}.json", bundle["metadata"])
        selected[family] = {
            "validation": evaluate_labels(gold, best["scores"], labels, bundle["thresholds"]),
            "threshold": bundle["thresholds"][0],
            "configuration": best["configuration"],
            "fit_seconds": best["fit_seconds"],
        }
    winner = max(selected, key=lambda family: selected[family]["validation"]["micro_f1"])
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "selection_split": "validation",
        "training_documents": len(train),
        "validation_documents": len(validation),
        "selection_metric": "full-universe validation micro F1; ties retain earlier baseline",
        "winner": winner,
        "models": selected,
        "search": searches,
        "dataset_provenance": provenance,
        "model_sha256": {
            f: hashlib.sha256((directory / f"{f}.joblib").read_bytes()).hexdigest() for f in selected
        },
        "limitations": [
            "Shared training-only baseline TF-IDF vocabulary and audited narrative selection.",
            "One fixed seed; no claim of model-family novelty.",
            "SVM sigmoid scores are not calibrated probabilities.",
        ],
    }
    write_json(directory / "selection.json", report)
    return report


def evaluate_models(settings, directory):
    directory = Path(directory)
    output = directory / "test.json"
    if output.exists():
        raise ValueError("Comparison test results already recorded; do not tune against the test set.")
    report = json.loads((directory / "selection.json").read_text(encoding="utf8"))
    for family, expected in report["model_sha256"].items():
        if hashlib.sha256((directory / f"{family}.joblib").read_bytes()).hexdigest() != expected:
            raise ValueError("Frozen comparison model changed after validation selection.")
    with connect(settings.db_path) as db:
        if load_metadata(db, "provenance") != report["dataset_provenance"]:
            raise ValueError("Evaluation provenance mismatch.")
        rows = load_cases(db, "test", fields=("case_id", "facts_text", "act_section_labels"))
    gold = [r["act_section_labels"] for r in rows]
    result = {
        "evaluated_at": datetime.now(UTC).isoformat(),
        "selection_split": "validation",
        "winner_selected_before_test": report["winner"],
        "models": {},
        "test_documents": len(rows),
    }
    for family in report["models"]:
        bundle = load_bundle(directory / f"{family}.joblib", "ipc_classifier")
        started = time.perf_counter()
        with threadpool_limits(limits=1):
            scores = predict_scores(bundle["pipeline"], [r["facts_text"] for r in rows], bundle["labels"])
        result["models"][family] = {
            "metrics": evaluate_labels(gold, scores, bundle["labels"], bundle["thresholds"]),
            "inference_seconds": time.perf_counter() - started,
            "model_version": bundle["metadata"]["model_version"],
        }
        print(
            f"{family}: measured test micro F1={result['models'][family]['metrics']['micro_f1']:.4f}",
            flush=True,
        )
    write_json(output, result)
    return result
