"""Local case versions and append-only human review decisions; no identity verification."""

import hashlib
import json
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from difflib import SequenceMatcher
from math import log2

from legal_intelligence.brief import MONEY_RE, build_brief
from legal_intelligence.preprocessing import DATE_RE, extract_case_details, extract_references


def now():
    return datetime.now(UTC).isoformat()


def changed_fields(before, after):
    fields = []
    for name, pattern in [("amount", MONEY_RE), ("date", DATE_RE)]:
        a = [m.group().casefold() for m in pattern.finditer(before)]
        b = [m.group().casefold() for m in pattern.finditer(after)]
        if a != b:
            fields.append(name)
    if bool(re.search(r"\b(?:not|never|denied|denies)\b", before, re.IGNORECASE)) != bool(
        re.search(r"\b(?:not|never|denied|denies)\b", after, re.IGNORECASE)
    ):
        fields.append("negation")
    return fields or ["wording"]


def compare_facts(old, new):
    """Conservative one-to-one matching. Missing text is never labelled a proven conflict."""
    normalize = lambda t: " ".join(t.casefold().split())
    remaining_old, remaining_new = set(range(len(old))), set(range(len(new)))
    for j, current in enumerate(new):
        for i in sorted(remaining_old):
            if normalize(old[i]["text"]) == normalize(current["text"]):
                remaining_old.remove(i)
                remaining_new.remove(j)
                break
    pairs = []
    for i in remaining_old:
        for j in remaining_new:
            a, b = normalize(old[i]["text"]), normalize(new[j]["text"])
            ratio = SequenceMatcher(None, a[:2000] + a[-2000:], b[:2000] + b[-2000:], autojunk=False).ratio()
            # Keep unlike statements as additions/removals instead of forcing a match.
            if ratio >= 0.66:
                pairs.append((ratio, i, j))
    changes = []
    for _, i, j in sorted(pairs, key=lambda p: (-p[0], p[1], p[2])):
        if i not in remaining_old or j not in remaining_new:
            continue
        remaining_old.remove(i)
        remaining_new.remove(j)
        changes.append(
            {
                "kind": "possible_change",
                "before": old[i],
                "after": new[j],
                "changed_fields": changed_fields(old[i]["text"], new[j]["text"]),
            }
        )
    changes.extend(
        {"kind": "not_found_in_new_version", "before": old[i], "after": None, "changed_fields": []}
        for i in sorted(remaining_old)
    )
    changes.extend(
        {"kind": "new_statement", "before": None, "after": new[j], "changed_fields": []}
        for j in sorted(remaining_new)
    )
    return changes


class ReviewStore:
    def __init__(self, settings):
        self.path = settings.data_dir / "case_reviews.sqlite3"

    @contextmanager
    def db(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=15)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys=ON")
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS workspaces(id TEXT PRIMARY KEY,name TEXT NOT NULL,created_at TEXT);
                CREATE TABLE IF NOT EXISTS versions(id TEXT PRIMARY KEY,case_id TEXT NOT NULL REFERENCES workspaces(id),
                    label TEXT NOT NULL,created_at TEXT,digest TEXT NOT NULL,passages TEXT NOT NULL,brief TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS alerts(id TEXT PRIMARY KEY,case_id TEXT NOT NULL REFERENCES workspaces(id),
                    version_id TEXT NOT NULL REFERENCES versions(id),previous_version_id TEXT NOT NULL,
                    payload TEXT NOT NULL,created_at TEXT);
                CREATE TABLE IF NOT EXISTS decisions(seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    case_id TEXT NOT NULL REFERENCES workspaces(id),target_kind TEXT NOT NULL,target_id TEXT NOT NULL,
                    status TEXT NOT NULL,reviewer TEXT NOT NULL,note TEXT NOT NULL,created_at TEXT);
                CREATE INDEX IF NOT EXISTS decisions_target ON decisions(target_id,seq);
                CREATE TABLE IF NOT EXISTS source_metadata(seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    case_id TEXT NOT NULL,payload TEXT NOT NULL,reviewer TEXT NOT NULL,note TEXT NOT NULL,created_at TEXT);
                CREATE TABLE IF NOT EXISTS relevance_queries(id TEXT PRIMARY KEY,query TEXT NOT NULL,
                    hits TEXT NOT NULL,created_at TEXT);
                CREATE TABLE IF NOT EXISTS relevance_grades(seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_id TEXT NOT NULL REFERENCES relevance_queries(id),case_id TEXT NOT NULL,
                    grade INTEGER NOT NULL CHECK(grade BETWEEN 0 AND 2),reviewer TEXT NOT NULL,
                    note TEXT NOT NULL,created_at TEXT);
            """)
            with connection:
                yield connection
        finally:
            connection.close()

    @staticmethod
    def require_case(db, case_id):
        record = db.execute("SELECT * FROM workspaces WHERE id=?", (case_id,)).fetchone()
        if record is None:
            raise FileNotFoundError("Case workspace not found.")
        return dict(record)

    def create_case(self, name):
        record = {"id": uuid.uuid4().hex, "name": name.strip(), "created_at": now()}
        if not record["name"]:
            raise ValueError("Enter a case workspace name.")
        with self.db() as db:
            db.execute("INSERT INTO workspaces VALUES (:id,:name,:created_at)", record)
        return record

    def list_cases(self):
        with self.db() as db:
            return [dict(r) for r in db.execute("SELECT * FROM workspaces ORDER BY created_at DESC,id")]

    def add_version(self, case_id, label, passages):
        serialized = json.dumps([p.model_dump() for p in passages], ensure_ascii=False, sort_keys=True)
        digest = hashlib.sha256(serialized.encode()).hexdigest()
        brief = build_brief(passages, extract_case_details(passages), extract_references(passages))
        version_id, created_at = uuid.uuid4().hex, now()
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            self.require_case(db, case_id)
            latest = db.execute(
                "SELECT * FROM versions WHERE case_id=? ORDER BY rowid DESC LIMIT 1", (case_id,)
            ).fetchone()
            if latest and latest["digest"] == digest:
                return {"id": latest["id"], "duplicate": True, "alerts_created": 0}
            db.execute(
                "INSERT INTO versions VALUES (?,?,?,?,?,?,?)",
                (
                    version_id,
                    case_id,
                    label.strip() or "Document",
                    created_at,
                    digest,
                    serialized,
                    json.dumps(brief),
                ),
            )
            changes = compare_facts(json.loads(latest["brief"])["facts"], brief["facts"]) if latest else []
            for change in changes:
                db.execute(
                    "INSERT INTO alerts VALUES (?,?,?,?,?,?)",
                    (uuid.uuid4().hex, case_id, version_id, latest["id"], json.dumps(change), created_at),
                )
        return {"id": version_id, "duplicate": False, "alerts_created": len(changes)}

    @staticmethod
    def status(db, target_id):
        row = db.execute(
            "SELECT * FROM decisions WHERE target_id=? ORDER BY seq DESC LIMIT 1", (target_id,)
        ).fetchone()
        return dict(row) if row else {"status": "unresolved", "reviewer": None, "note": ""}

    def version(self, case_id, version_id):
        with self.db() as db:
            self.require_case(db, case_id)
            row = db.execute(
                "SELECT * FROM versions WHERE id=? AND case_id=?", (version_id, case_id)
            ).fetchone()
            if row is None:
                raise FileNotFoundError("Document version not found in this workspace.")
            result = dict(row)
            result["brief"] = json.loads(result["brief"])
            result["passages"] = json.loads(result["passages"])
            for fact in result["brief"]["facts"]:
                fact["review_target"] = version_id + ":" + fact["id"]
                fact["review"] = self.status(db, fact["review_target"])
            return result

    def workspace(self, case_id):
        with self.db() as db:
            result = self.require_case(db, case_id)
            result["versions"] = [
                dict(r)
                for r in db.execute(
                    "SELECT id,label,created_at,digest FROM versions WHERE case_id=? ORDER BY rowid DESC",
                    (case_id,),
                )
            ]
            result["alerts"] = []
            for row in db.execute("SELECT * FROM alerts WHERE case_id=? ORDER BY rowid DESC", (case_id,)):
                alert = dict(row)
                alert["payload"] = json.loads(alert["payload"])
                alert["review"] = self.status(db, alert["id"])
                result["alerts"].append(alert)
            result["history"] = [
                dict(r)
                for r in db.execute("SELECT * FROM decisions WHERE case_id=? ORDER BY seq DESC", (case_id,))
            ]
            labels = {v["id"]: v["label"] for v in result["versions"]}
            alert_lookup = {a["id"]: a for a in result["alerts"]}
            for event in result["history"]:
                if event["target_kind"] == "fact":
                    version_id, _, fact_id = event["target_id"].partition(":")
                    snapshot = db.execute(
                        "SELECT brief FROM versions WHERE id=? AND case_id=?", (version_id, case_id)
                    ).fetchone()
                    fact = (
                        next((f for f in json.loads(snapshot["brief"])["facts"] if f["id"] == fact_id), None)
                        if snapshot
                        else None
                    )
                    event["context"] = {
                        "document": labels.get(version_id, "Document version"),
                        "sources": [fact["evidence"]] if fact else [],
                    }
                else:
                    alert = alert_lookup.get(event["target_id"])
                    event["context"] = {
                        "document": labels.get(alert["version_id"], "Document version")
                        if alert
                        else "Document version",
                        "sources": [
                            f["evidence"]
                            for f in (alert["payload"].get("before"), alert["payload"].get("after"))
                            if f
                        ]
                        if alert
                        else [],
                    }
            result["identity_note"] = "Reviewer names are self-declared in this local workspace."
            return result

    def decide(self, case_id, kind, target_id, status, reviewer, note):
        if status not in {"confirmed", "dismissed", "unresolved"} or not reviewer.strip():
            raise ValueError("Choose a valid status and enter your reviewer name.")
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            self.require_case(db, case_id)
            if kind == "alert":
                found = db.execute(
                    "SELECT 1 FROM alerts WHERE id=? AND case_id=?", (target_id, case_id)
                ).fetchone()
            elif kind == "fact":
                version_id, _, fact_id = target_id.partition(":")
                version = db.execute(
                    "SELECT brief FROM versions WHERE id=? AND case_id=?", (version_id, case_id)
                ).fetchone()
                found = version and any(f["id"] == fact_id for f in json.loads(version["brief"])["facts"])
            else:
                found = False
            if not found:
                raise FileNotFoundError("Review target not found in this workspace.")
            cursor = db.execute(
                "INSERT INTO decisions(case_id,target_kind,target_id,status,reviewer,note,created_at) "
                "VALUES (?,?,?,?,?,?,?)",
                (case_id, kind, target_id, status, reviewer.strip(), note, now()),
            )
            return dict(db.execute("SELECT * FROM decisions WHERE seq=?", (cursor.lastrowid,)).fetchone())

    def save_query(self, query, hits):
        if not query.strip() or len(hits) < 5 or len({h.case_id for h in hits}) != len(hits):
            raise ValueError("Provide a query and at least five distinct case results.")
        identifier = uuid.uuid4().hex
        with self.db() as db:
            db.execute(
                "INSERT INTO relevance_queries VALUES (?,?,?,?)",
                (identifier, query.strip(), json.dumps([h.model_dump() for h in hits]), now()),
            )
        return {"id": identifier}

    def queries(self):
        with self.db() as db:
            output = []
            for row in db.execute("SELECT * FROM relevance_queries ORDER BY rowid DESC"):
                item = dict(row)
                item["hits"] = json.loads(item["hits"])
                grades = {}
                for grade in db.execute(
                    "SELECT * FROM relevance_grades WHERE query_id=? ORDER BY seq", (item["id"],)
                ):
                    grades[grade["case_id"]] = dict(grade)
                item["grades"] = grades
                output.append(item)
            return output

    def grade(self, query_id, case_id, grade, reviewer, note):
        if grade not in {0, 1, 2} or not reviewer.strip():
            raise ValueError("Choose grade 0, 1 or 2 and enter a reviewer name.")
        with self.db() as db:
            row = db.execute("SELECT hits FROM relevance_queries WHERE id=?", (query_id,)).fetchone()
            if row is None or case_id not in {h["case_id"] for h in json.loads(row["hits"])}:
                raise FileNotFoundError("Result not found in that saved evaluation query.")
            db.execute(
                "INSERT INTO relevance_grades(query_id,case_id,grade,reviewer,note,created_at) "
                "VALUES (?,?,?,?,?,?)",
                (query_id, case_id, grade, reviewer.strip(), note, now()),
            )
        return {"saved": True}

    def relevance_report(self):
        queries = self.queries()
        complete = []
        for query in queries:
            hits = query["hits"][:5]
            if not all(hit["case_id"] in query["grades"] for hit in hits):
                continue
            grades = [query["grades"][hit["case_id"]]["grade"] for hit in hits]
            dcg = sum((2**g - 1) / log2(i + 2) for i, g in enumerate(grades))
            ideal = sum((2**g - 1) / log2(i + 2) for i, g in enumerate(sorted(grades, reverse=True)))
            complete.append(
                {
                    "query_id": query["id"],
                    "precision_at_5": sum(g > 0 for g in grades) / 5,
                    "pooled_ndcg_at_5": dcg / ideal if ideal else 0,
                    "reciprocal_rank_at_5": next((1 / (i + 1) for i, g in enumerate(grades) if g > 0), 0),
                }
            )
        keys = ["precision_at_5", "pooled_ndcg_at_5", "reciprocal_rank_at_5"]
        return {
            "status": "measured" if complete else "awaiting_human_ratings",
            "queries_saved": len(queries),
            "queries_fully_judged": len(complete),
            "metrics": {k: sum(q[k] for q in complete) / len(complete) for k in keys} if complete else None,
            "per_query": complete,
            "recall": None,
            "definitions": {
                "relevant": "Human grade 1 (partial) or 2 (relevant).",
                "pooled_ndcg": "Ideal order is calculated within each saved top-five pool, not all corpus cases.",
                "coverage": "Only queries with every top-five result graded contribute to metrics.",
                "recall": "Unavailable without an exhaustive relevance ground truth.",
                "reviewers": "Names are self-declared; these are local reviewer judgments.",
            },
        }

    def save_metadata(self, case_id, fields, reviewer, note):
        fields = {k: v for k, v in fields.items() if v is not None and v != ""}
        if not fields or not reviewer.strip() or not note.strip():
            raise ValueError("Provide source details, a reviewer name and how you checked them.")
        with self.db() as db:
            db.execute(
                "INSERT INTO source_metadata(case_id,payload,reviewer,note,created_at) VALUES (?,?,?,?,?)",
                (case_id, json.dumps(fields), reviewer.strip(), note.strip(), now()),
            )
        return {"saved": True, "status": "reviewer_supplied"}

    def metadata_for(self, case_ids):
        if not self.path.is_file():
            return {}
        output = {}
        with self.db() as db:
            for case_id in case_ids:
                rows = db.execute("SELECT * FROM source_metadata WHERE case_id=? ORDER BY seq", (case_id,))
                merged = {}
                field_sources = {}
                for row in rows:
                    payload = json.loads(row["payload"])
                    merged.update(payload)
                    for field in payload:
                        field_sources[field] = {
                            "reviewer": row["reviewer"],
                            "note": row["note"],
                            "recorded_at": row["created_at"],
                        }
                    merged["metadata_provenance"] = {
                        "status": "reviewer_supplied",
                        "fields": dict(field_sources),
                        "reviewer": row["reviewer"],
                        "note": row["note"],
                        "recorded_at": row["created_at"],
                    }
                if merged:
                    output[case_id] = merged
        return output
