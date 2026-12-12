"""Persistent local library of uploaded PDFs, separate from training data."""

import hashlib
import os
import re
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

import pymupdf

from legal_intelligence.pdf_processing import PDFError


class JudgmentStore:
    def __init__(self, settings):
        self.settings = settings
        self.directory = settings.judgment_dir
        self.database = self.directory / "library.sqlite3"

    @contextmanager
    def _connect(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.database)) as db:
            db.row_factory = sqlite3.Row
            with db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS judgments ("
                    "id TEXT PRIMARY KEY, filename TEXT NOT NULL, saved_at TEXT NOT NULL, "
                    "size_bytes INTEGER NOT NULL, page_count INTEGER NOT NULL)"
                )
                yield db

    def pdf_path(self, judgment_id):
        if not re.fullmatch(r"[0-9a-f]{64}", judgment_id):
            raise FileNotFoundError("Saved judgment not found.")
        return self.directory / f"{judgment_id}.pdf"

    def get(self, judgment_id):
        path = self.pdf_path(judgment_id)
        if not self.database.is_file() or not path.is_file():
            raise FileNotFoundError("Saved judgment not found.")
        with self._connect() as db:
            row = db.execute("SELECT * FROM judgments WHERE id = ?", (judgment_id,)).fetchone()
        if row is None:
            raise FileNotFoundError("Saved judgment not found.")
        return dict(row)

    def read(self, judgment_id):
        self.get(judgment_id)
        return self.pdf_path(judgment_id).read_bytes()

    def list(self):
        if not self.database.is_file():
            return []
        with self._connect() as db:
            rows = db.execute("SELECT * FROM judgments ORDER BY saved_at DESC, id").fetchall()
        return [dict(row) for row in rows if self.pdf_path(row["id"]).is_file()]

    def save(self, content, filename):
        if len(content) > self.settings.max_upload_bytes:
            raise PDFError("PDF exceeds configured upload limit.", "oversized_upload", 413)
        if not content.startswith(b"%PDF-"):
            raise PDFError("Invalid PDF header.")
        try:
            with pymupdf.open(stream=content, filetype="pdf") as document:
                if document.needs_pass:
                    raise PDFError("Password-protected PDFs are not supported.")
                page_count = len(document)
                if not page_count:
                    raise PDFError("PDF has no pages.")
                if page_count > self.settings.max_pdf_pages:
                    raise PDFError("PDF exceeds configured page limit.", "too_many_pages", 413)
        except PDFError:
            raise
        except Exception as exc:
            raise PDFError("The upload could not be read as a PDF.") from exc

        judgment_id = hashlib.sha256(content).hexdigest()
        path = self.pdf_path(judgment_id)
        name = (filename or "judgment.pdf").replace("\\", "/").rsplit("/", 1)[-1]
        name = "".join(char for char in name if char.isprintable()).strip(" .")
        stem = name[:-4] if name.lower().endswith(".pdf") else name
        name = (stem[:196] or "judgment") + ".pdf"
        self.directory.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=self.directory, suffix=".tmp", delete=False) as handle:
                    temporary = Path(handle.name)
                    handle.write(content)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, path)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        with self._connect() as db:
            db.execute(
                "INSERT OR IGNORE INTO judgments VALUES (?, ?, ?, ?, ?)",
                (judgment_id, name, datetime.now(UTC).isoformat(), len(content), page_count),
            )
        return self.get(judgment_id)
