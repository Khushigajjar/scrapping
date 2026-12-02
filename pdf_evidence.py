"""Extract page evidence for document-scoped questions."""

import base64
from functools import lru_cache
import os
from pathlib import Path

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf


def page_count(path):
    with pymupdf.open(path) as document:
        return 0 if document.needs_pass else len(document)


@lru_cache(maxsize=8)
def read_pages(path, modified_ns, ocr_language, page_number=None):
    pages = []
    with pymupdf.open(path) as document:
        for page in document if page_number is None else [document[page_number - 1]]:
            text = page.get_text(sort=True)
            ocr_used = False
            if ocr_language and len(" ".join(text.split())) < 150 and page.get_images():
                text_page = page.get_textpage_ocr(language=ocr_language, dpi=200, full=True)
                text = page.get_text(textpage=text_page, sort=True)
                ocr_used = True

            tables = []
            if text.strip() and hasattr(page, "find_tables"):
                for table in page.find_tables().tables:
                    rows = [
                        " | ".join(" ".join((cell or "").split()) for cell in row)
                        for row in table.extract()
                    ]
                    tables.extend(rows)

            evidence = "\n".join(tables + [text]).strip()
            if evidence:
                pages.append({
                    "text": evidence,
                    "page_start": page.number + 1,
                    "page_end": page.number + 1,
                    "source": Path(path).name,
                    "category": "PDF",
                    "section": "Page evidence",
                    "ocr_used": ocr_used,
                })
    return pages


@lru_cache(maxsize=8)
def index_page_passages(path, modified_ns, language, embedder):
    pages = read_pages(path, modified_ns, language)
    passages = []
    for page in pages:
        words = page["text"].split()
        passages.append([" ".join(words[start:start + 90]) for start in range(0, len(words), 70)])
    if not passages:
        return []
    vectors = embedder.encode([text for group in passages for text in group], normalize_embeddings=True)
    indexed = []
    offset = 0
    for page, group in zip(pages, passages):
        end = offset + len(group)
        indexed.append((page, vectors[offset:end]))
        offset = end
    return indexed


def retrieve_pages(path, question, embedder, limit, page_number=None):
    language = os.environ.get("PDF_OCR_LANG", "")
    modified_ns = path.stat().st_mtime_ns
    if page_number is not None:
        return [
            dict(page, score=None)
            for page in read_pages(str(path), modified_ns, language, page_number)
        ]
    indexed = index_page_passages(str(path), modified_ns, language, embedder)
    if not indexed:
        return []
    query_vector = embedder.encode(question, normalize_embeddings=True)
    ranked = [
        dict(page, score=round(float((vectors @ query_vector).max()), 3))
        for page, vectors in indexed
    ]
    return sorted(ranked, key=lambda page: page["score"], reverse=True)[:limit]


def encode_page_images(path, pages):
    with pymupdf.open(path) as document:
        return [
            base64.b64encode(
                document[number - 1].get_pixmap(dpi=120, alpha=False).tobytes("png")
            ).decode("ascii")
            for number in pages
        ]
