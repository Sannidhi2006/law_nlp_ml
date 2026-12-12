import hashlib
import re
from collections import Counter

import pymupdf

from legal_intelligence.preprocessing import normalize_text, text_passages


class PDFError(ValueError):
    def __init__(self, message, code="invalid_pdf", status_code=422):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


def page_text(page, remove_margins=True):
    """Keep wrapped lines together; positional text mode may insert a paragraph per line."""
    blocks = []
    for block in page.get_text("blocks", sort=True):
        if block[6] != 0:
            continue
        text = block[4].strip()
        if not text:
            continue
        if remove_margins:
            at_edge = block[1] < page.rect.height * 0.1 or block[3] > page.rect.height * 0.92
            if at_edge and re.fullmatch(r"\d+|(?:Page\s+)?\d+\s+(?:of|/)\s+\d+", text, re.IGNORECASE):
                continue
            signature = text.startswith(("Signature Not Verified", "Digitally signed by"))
            if signature and block[2] - block[0] < page.rect.width / 3:
                continue
        blocks.append(text)
    text = "\n".join(blocks)
    # Numbered judicial paragraphs begin a paragraph; ordinary line wraps do not.
    return re.sub(r"(?m)^(?=\d{1,3}\.\s+(?:[A-Z]|\n))", "\n", text)


def extract_pdf(content, settings):
    if len(content) > settings.max_upload_bytes:
        raise PDFError("PDF exceeds configured upload limit.", "oversized_upload", 413)
    if not content.startswith(b"%PDF-"):
        raise PDFError("Invalid PDF header.")
    warnings, ocr_pages = [], []
    ocr_attempts = 0
    try:
        with pymupdf.open(stream=content, filetype="pdf") as document:
            if document.needs_pass:
                raise PDFError("Password-protected PDFs are not supported.")
            if len(document) > settings.max_pdf_pages:
                raise PDFError("PDF exceeds configured page limit.", "too_many_pages", 413)
            pages = []
            ready = settings.ocr_enabled and (settings.ocr_tessdata_dir / "eng.traineddata").is_file()
            for number, page in enumerate(document, 1):
                text = page_text(page, settings.remove_pdf_margins)
                image_area = sum(
                    r.width * r.height
                    for image in page.get_image_info()
                    for r in [pymupdf.Rect(image["bbox"])]
                )
                needs_ocr = len(re.sub(r"\s", "", text)) < 80 or (
                    len(text) < 500 and image_area > page.rect.width * page.rect.height * 0.5
                )
                if ready and needs_ocr and ocr_attempts < settings.ocr_max_pages:
                    ocr_attempts += 1
                    pixels = page.rect.width * page.rect.height * (settings.ocr_dpi / 72) ** 2
                    if pixels > 20000000:
                        warnings.append(f"OCR skipped on page {number}: render exceeds the pixel limit.")
                    else:
                        try:
                            textpage = page.get_textpage_ocr(
                                language="eng",
                                dpi=settings.ocr_dpi,
                                full=True,
                                tessdata=str(settings.ocr_tessdata_dir.resolve()),
                            )
                            recognized = page.get_text("text", textpage=textpage)
                            if len(recognized.strip()) > len(text.strip()):
                                text = recognized
                                ocr_pages.append(number)
                        except (RuntimeError, ValueError, OSError):
                            warnings.append(f"OCR failed on page {number}; only native text is available.")
                elif ready and needs_ocr:
                    warnings.append(f"OCR page limit reached; page {number} may be incomplete.")
                pages.append(text)
    except PDFError:
        raise
    except Exception as exc:
        raise PDFError("The upload could not be read as a PDF.") from exc
    repeated = set()
    if settings.remove_pdf_margins and len(pages) >= 3:
        counts = Counter()
        for text in pages:
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            if len(lines) > 6:
                counts.update(set(lines[:2] + lines[-2:]))
        repeated = {line for line, n in counts.items() if n >= max(3, len(pages) * 0.6)}
    cleaned = []
    for text in pages:
        lines = text.splitlines()
        nonempty = [i for i, line in enumerate(lines) if line.strip()]
        edges = set(nonempty[:2] + nonempty[-2:]) if len(nonempty) > 6 else set()
        # Remove repeated margin lines only at page edges, not matching body text.
        cleaned.append(
            normalize_text(
                "\n".join(
                    line for i, line in enumerate(lines) if not (i in edges and line.strip() in repeated)
                )
            )
        )
    if sum(len(re.sub(r"\s", "", t)) for t in cleaned) < settings.pdf_min_text_chars:
        raise PDFError(
            "OCR required: insufficient extractable text. Run OCR locally and upload the searchable PDF.",
            "ocr_required",
        )
    if sum(map(len, cleaned)) > settings.max_text_chars:
        raise PDFError("Extracted PDF text exceeds configured analysis limit.", "oversized_text", 413)
    source_id = "upload:" + hashlib.sha256(content).hexdigest()[:20]
    passages = [
        p.model_copy(
            update={"extraction_method": "ocr_tesseract_eng" if number in ocr_pages else "native_pdf"}
        )
        for number, text in enumerate(cleaned, 1)
        for p in text_passages(text, source_id=source_id, page=number)
    ]
    if ocr_pages:
        warnings.append(
            f"English OCR applied on pages {ocr_pages}. Check names, amounts and dates against the original PDF."
        )
    empty_pages = [i for i, text in enumerate(cleaned, 1) if len(re.sub(r"\s", "", text)) < 30]
    if empty_pages:
        warnings.append(f"OCR may be required on pages {empty_pages}; only extractable text is analyzed.")
    if repeated:
        warnings.append(f"Removed {len(repeated)} repeated margin strings; this is configurable.")
    return passages, warnings
