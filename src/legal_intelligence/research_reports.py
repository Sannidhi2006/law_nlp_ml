"""Read-only, allow-listed research artifacts for the local evaluation UI."""

import json
import logging

FILES = {
    "runtime": "runtime.json",
    "classifier-selection": "classifier-comparison/selection.json",
    "classifier-test": "classifier-comparison/test.json",
    "summary": "summarization/report.json",
    "summary-cases": "summarization/per_case.csv",
    "controlled": "controlled/report.json",
    "extraction-annotations": "controlled/extraction_annotation_template.jsonl",
    "retrieval-pool": "retrieval/pool.json",
    "retrieval-grades": "retrieval/human_grades.csv",
    "retrieval-results": "retrieval/results.json",
}


def research_path(settings, name):
    if name not in FILES:
        raise FileNotFoundError("Unknown research artifact.")
    path = settings.artifact_dir / "research" / FILES[name]
    if not path.is_file():
        raise FileNotFoundError("This research artifact has not been generated.")
    return path


def read_report(settings, name):
    try:
        path = research_path(settings, name)
        report = json.loads(path.read_text(encoding="utf8"))
        if not isinstance(report, dict):
            raise TypeError("Research report must be an object.")
        return report
    except FileNotFoundError:
        return None
    except (OSError, ValueError, TypeError):
        logging.getLogger(__name__).exception("Could not read research report %s", name)
        return {
            "status": "unavailable",
            "message": "Stored report is unreadable; regenerate it from the CLI.",
        }


def research_report(settings):
    controlled = read_report(settings, "controlled")
    if controlled and "extraction" in controlled:
        controlled = {
            **controlled,
            "extraction": {k: v for k, v in controlled["extraction"].items() if k != "per_record"},
            "change_detection": {k: v for k, v in controlled["change_detection"].items() if k != "per_pair"},
            "ocr": {k: v for k, v in controlled["ocr"].items() if k != "per_page"},
        }
    retrieval = read_report(settings, "retrieval-pool")
    if retrieval and "rankings" in retrieval:
        rankings = retrieval.pop("rankings")
        retrieval["mean_query_seconds"] = (
            {
                method: sum(q["seconds"][method] for q in rankings) / len(rankings)
                for method in ["tfidf_cosine", "lexical_reranker"]
            }
            if rankings
            else {}
        )
        retrieval.pop("index_metadata", None)
    return {
        "runtime": read_report(settings, "runtime"),
        "classifier_selection": read_report(settings, "classifier-selection"),
        "classifier_test": read_report(settings, "classifier-test"),
        "summarization": read_report(settings, "summary"),
        "controlled": controlled,
        "retrieval": retrieval,
        "retrieval_results": read_report(settings, "retrieval-results"),
        "downloads": [name for name in FILES if (settings.artifact_dir / "research" / FILES[name]).is_file()],
        "note": "Real corpus benchmarks, controlled regression and uncompleted human evaluation are reported separately.",
    }
