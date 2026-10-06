# -*- coding: utf-8 -*-
"""
Step 1 - Chunker
=================
Reads all .txt files from issy_data_bilingual/ AND/OR all .pdf files from
the same input directory.
Splits them into overlapping chunks
Saves chunks to chunks.json

PDF chunks additionally carry real page numbers (page_start/page_end),
a detected section heading (if the PDF uses a "N.0 SECTION TITLE" pattern,
else "General"), and an auto-detected language instead of a hardcoded one.

Run: python chunker.py

Install (new, for PDF support):
    pip install pymupdf langdetect
"""

import os
import sys
import json
import re
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8")

# ---- Auto-install if needed (new deps for PDF support) -----------------------
for pkg, imp in [("pymupdf", "pymupdf"), ("langdetect", "langdetect")]:
    try:
        __import__(imp)
    except ImportError:
        print(f"[!] Installing {pkg}...")
        os.system(f"pip install {pkg}")

try:
    import pymupdf as fitz      # newer PyMuPDF
except ImportError:
    import fitz                 # older PyMuPDF
from langdetect import detect, LangDetectException

# ---- CONFIG ------------------------------------------------------------------

INPUT_DIR   = "issy_data_pdf"        # folder with .pdf and/or .txt files
                                     # (use "issy_data_bilingual" for the original scraped data)
OUTPUT_FILE = "chunks.json"          # where chunks will be saved
CHUNK_SIZE  = 500                    # words per chunk (used for sectioned PDF content and .txt files)
OVERLAP     = 50                     # words overlap between chunks
GENERAL_CHUNK_SIZE = 150             # smaller window for PDFs with NO detected section headers
GENERAL_OVERLAP     = 30             # (e.g. the Issy brochure). A 500-word window on a dense,
                                      # multi-topic info page mixes several unrelated facts into one
                                      # embedding, diluting it. Confirmed: the creche price and the
                                      # SIP address were each buried in an unrelated 500-word chunk
                                      # and lost to cross-document noise at retrieval time.
USE_ENGLISH = True                   # True = use [ENGLISH] blocks only
                                     # False = use [ORIGINAL] blocks only

# Numbered section headers like "1.0 AFTER HOURS CALLS" (title can be any case/length).
# A "N.0" line only counts as a header if N is the NEXT expected section number,
# so numbers inside body text can't create false sections.
SECTION_HEADER_PATTERN      = re.compile(r'^\s*(\d{1,2})\.0\s+(\S.{2,100}?)\s*$')   # number + title, one line
SECTION_NUMBER_ONLY_PATTERN = re.compile(r'^\s*(\d{1,2})\.0\s*$')                  # number alone; title on next line
MAX_SECTION_JUMP            = 3   # tolerate up to 2 headers that failed to extract

# ---- HELPERS -----------------------------------------------------------------

def extract_english_blocks(text):
    """
    From a bilingual file, extract only the [ENGLISH] blocks.
    Returns a list of (section_label, english_text) tuples.
    """
    blocks  = []
    # Split on section headers to preserve context labels
    sections = re.split(r'(SUBCATEGORY:.*?\n|>> ARTICLE:.*?\n|>>>> DEEP ARTICLE:.*?\n)',
                        text, flags=re.DOTALL)

    current_label = "General"
    for part in sections:
        # Update label when we hit a section header
        if part.startswith(("SUBCATEGORY:", ">> ARTICLE:", ">>>> DEEP")):
            current_label = part.strip().replace("SUBCATEGORY:", "").replace(">> ARTICLE:", "").replace(">>>> DEEP ARTICLE:", "").strip()
            continue

        # Extract [ENGLISH] blocks from this part
        matches = re.findall(r'\[ENGLISH\]\n(.*?)(?=\[ORIGINAL\]|\[ENGLISH\]|SUBCATEGORY:|>> ARTICLE:|>>>> DEEP|$)',
                             part, flags=re.DOTALL)
        for match in matches:
            cleaned = match.strip()
            if cleaned and len(cleaned) > 50:  # skip tiny fragments
                blocks.append((current_label, cleaned))

    return blocks


def extract_original_blocks(text):
    """
    From a bilingual file, extract only the [ORIGINAL] blocks.
    """
    blocks   = []
    sections = re.split(r'(SUBCATEGORY:.*?\n|>> ARTICLE:.*?\n|>>>> DEEP ARTICLE:.*?\n)',
                        text, flags=re.DOTALL)

    current_label = "General"
    for part in sections:
        if part.startswith(("SUBCATEGORY:", ">> ARTICLE:", ">>>> DEEP")):
            current_label = part.strip()
            continue

        matches = re.findall(r'\[ORIGINAL\]\n(.*?)(?=\[ENGLISH\]|\[ORIGINAL\]|SUBCATEGORY:|>> ARTICLE:|>>>> DEEP|$)',
                             part, flags=re.DOTALL)
        for match in matches:
            cleaned = match.strip()
            if cleaned and len(cleaned) > 50:
                blocks.append((current_label, cleaned))

    return blocks


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    """
    Split text into overlapping chunks of ~chunk_size words.
    Overlap ensures context is not lost at chunk boundaries.
    """
    words  = text.split()
    chunks = []
    start  = 0

    while start < len(words):
        end        = min(start + chunk_size, len(words))
        chunk_words = words[start:end]
        chunks.append(" ".join(chunk_words))
        # Move forward by (chunk_size - overlap) so chunks overlap
        start += chunk_size - overlap
        if end == len(words):
            break

    return chunks


def get_category_from_filename(fname):
    """Infer a human-readable category name from the filename."""
    mapping = {
        "decouvrir_issy":          "Decouvrir Issy",
        "equipements_services":    "Equipements et Services",
        "vivre_issy":              "Vivre a Issy",
        "vie_citoyenne":           "Vie Citoyenne",
    }
    base = fname.replace("_bilingual.txt", "").replace(".txt", "").replace(".pdf", "")
    return mapping.get(base, base.replace("_", " ").title())


def detect_language_safe(text):
    """Real language detection (was previously hardcoded to 'en'/'fr')."""
    sample = text[:500].strip()
    if len(sample) < 20:
        return "unknown"
    try:
        return detect(sample)
    except LangDetectException:
        return "unknown"


# ---- PDF HELPERS ---------------------------------------------------------------

def extract_pdf_words_with_metadata(pdf_path):
    """
    Opens a PDF page-by-page (PyMuPDF) and returns a flat list of word records:
        {"word": ..., "page": <1-indexed page number>, "section": <detected label>}

    Section headers are numbered lines like "1.0 AFTER HOURS CALLS". Two layouts
    are handled: number+title on one line, or the number alone with the title on
    the NEXT line (confirmed to happen with PyMuPDF on real PDFs). A number only
    counts as a header if it is the next expected section number, so the title
    may be any case or length. PDFs with no such headers (e.g. the Issy brochure)
    stay "General".
    """
    doc = fitz.open(pdf_path)
    word_records    = []
    current_section = "General"
    last_num        = 0      # number of the last accepted section header
    pending         = None   # (number, page, words) while waiting for a title line

    def is_next_section(num):
        if last_num == 0:
            return num == 1
        return last_num < num <= last_num + MAX_SECTION_JUMP

    def add_words(words, page, section):
        for w in words:
            word_records.append({"word": w, "page": page, "section": section})

    def flush_pending():
        """Number line was not followed by a title: it was ordinary text."""
        nonlocal pending
        if pending:
            add_words(pending[2], pending[1], current_section)
            pending = None

    for page_num, page in enumerate(doc, start=1):
        for line in page.get_text().split("\n"):
            stripped = line.strip()

            # Title line right after a held number (any non-empty line)
            if pending and stripped:
                num = pending[0]
                current_section = f"{num}.0 {stripped}"
                last_num = num
                add_words(pending[2], pending[1], current_section)
                add_words(line.split(), page_num, current_section)
                pending = None
                continue

            # "1.0 AFTER HOURS CALLS" on one line
            one_line = SECTION_HEADER_PATTERN.match(stripped)
            if one_line and is_next_section(int(one_line.group(1))):
                flush_pending()
                last_num = int(one_line.group(1))
                current_section = f"{last_num}.0 {one_line.group(2).strip()}"
                add_words(line.split(), page_num, current_section)
                continue

            # Bare "1.0" -- hold it, the title should follow on the next line
            num_only = SECTION_NUMBER_ONLY_PATTERN.match(stripped)
            if num_only and is_next_section(int(num_only.group(1))):
                flush_pending()
                pending = (int(num_only.group(1)), page_num, line.split())
                continue

            flush_pending()
            add_words(line.split(), page_num, current_section)

    flush_pending()
    return word_records


def chunk_pdf_words(word_records, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    """
    SECTION-AWARE chunking.
      1. Group consecutive words that share the same section label.
      2. A section that fits in chunk_size words becomes exactly ONE chunk,
         so its label is always true.
      3. A longer section (or a PDF with no headers, i.e. "General") is split
         with the usual sliding window + overlap, keeping the same label.
         Continuation pieces get the section label prepended so they still
         carry their context when embedded.
    Every chunk carries real page_start / page_end.
    """
    # 1. group into (label, [records]) segments
    segments = []
    for r in word_records:
        if segments and segments[-1][0] == r["section"]:
            segments[-1][1].append(r)
        else:
            segments.append((r["section"], [r]))

    chunks = []
    for label, recs in segments:
        n     = len(recs)
        start = 0
        first = True

        # Unsectioned ("General") content gets a much smaller window so a
        # single chunk stays about one fact instead of several unrelated ones.
        size, overlap = (chunk_size, overlap) if label != "General" else (GENERAL_CHUNK_SIZE, GENERAL_OVERLAP)

        while start < n:
            end   = min(start + size, n)
            piece = recs[start:end]
            text  = " ".join(r["word"] for r in piece)

            if not first and label != "General":
                text = f"{label}: {text}"

            pages = [r["page"] for r in piece]
            chunks.append({
                "text":       text,
                "page_start": min(pages),
                "page_end":   max(pages),
                "section":    label,
            })

            first = False
            if end == n:
                break
            start += size - overlap

    return chunks


def chunk_single_pdf(pdf_path, fname=None):
    """
    Chunk ONE PDF file and return its chunk dicts directly (no 'id' field --
    the caller assigns ids). Uses the exact same extraction/chunking logic as
    the batch main() loop below, factored out so app.py's live PDF-upload
    endpoint can reuse it without duplicating the logic.
    """
    fname    = fname or os.path.basename(pdf_path)
    category = get_category_from_filename(fname)

    word_records = extract_pdf_words_with_metadata(pdf_path)
    pdf_chunks   = chunk_pdf_words(word_records)

    results = []
    for chunk in pdf_chunks:
        if not chunk["text"].strip():
            continue
        results.append({
            "text":       chunk["text"],
            "source":     fname,
            "category":   category,
            "section":    chunk["section"],
            "page_start": chunk["page_start"],
            "page_end":   chunk["page_end"],
            "language":   detect_language_safe(chunk["text"]),
        })
    return results


# ---- MAIN --------------------------------------------------------------------

def main():
    global INPUT_DIR
    print("\n[START] Chunker")
    print(f"  Input  : {INPUT_DIR}/")
    print(f"  Output : {OUTPUT_FILE}")
    print(f"  Mode   : {'English blocks only' if USE_ENGLISH else 'Original blocks only'}")
    print(f"  Chunk  : {CHUNK_SIZE} words, {OVERLAP} word overlap\n")

    if not os.path.exists(INPUT_DIR):
        # Fallback: try non-bilingual files
        print(f"[!] '{INPUT_DIR}/' not found, trying 'issy_data/'...")
        INPUT_DIR = "issy_data"
        if not os.path.exists(INPUT_DIR):
            print("[ERROR] No data folder found. Run the scraper first.")
            return

    txt_files = sorted(f for f in os.listdir(INPUT_DIR) if f.endswith(".txt"))
    pdf_files = sorted(f for f in os.listdir(INPUT_DIR) if f.endswith(".pdf"))

    if not txt_files and not pdf_files:
        print(f"[ERROR] No .txt or .pdf files found in {INPUT_DIR}/")
        return

    print(f"[INFO] Found {len(txt_files)} .txt file(s), {len(pdf_files)} .pdf file(s)\n")

    all_chunks = []
    chunk_id   = 0

    # ---- .txt files: unchanged logic (bilingual scrape output) ----
    for fname in txt_files:
        fpath    = os.path.join(INPUT_DIR, fname)
        category = get_category_from_filename(fname)

        print(f"  Processing: {fname}")

        with open(fpath, "r", encoding="utf-8") as f:
            full_text = f.read()

        if "_bilingual" in fname:
            if USE_ENGLISH:
                blocks = extract_english_blocks(full_text)
            else:
                blocks = extract_original_blocks(full_text)
        else:
            blocks = [("General", full_text)]

        file_chunks = 0
        for section_label, block_text in blocks:
            text_chunks = chunk_text(block_text)

            for chunk in text_chunks:
                if not chunk.strip():
                    continue
                all_chunks.append({
                    "id":         chunk_id,
                    "text":       chunk,
                    "source":     fname,
                    "category":   category,
                    "section":    section_label[:100],
                    "page_start": None,   # .txt files have no page concept
                    "page_end":   None,
                    "language":   "en" if USE_ENGLISH else "fr",
                })
                chunk_id   += 1
                file_chunks += 1

        print(f"    -> {file_chunks} chunks from {len(blocks)} sections")

    # ---- .pdf files: new page/section/language-aware logic ----
    for fname in pdf_files:
        fpath    = os.path.join(INPUT_DIR, fname)
        category = get_category_from_filename(fname)

        print(f"  Processing: {fname}")

        word_records = extract_pdf_words_with_metadata(fpath)
        pdf_chunks   = chunk_pdf_words(word_records)

        for chunk in pdf_chunks:
            if not chunk["text"].strip():
                continue
            all_chunks.append({
                "id":         chunk_id,
                "text":       chunk["text"],
                "source":     fname,
                "category":   category,
                "section":    chunk["section"],
                "page_start": chunk["page_start"],
                "page_end":   chunk["page_end"],
                "language":   detect_language_safe(chunk["text"]),
            })
            chunk_id += 1

        print(f"    -> {len(pdf_chunks)} chunks from {len(set(w['page'] for w in word_records))} pages")

    # Save to JSON
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    total_words = sum(len(c["text"].split()) for c in all_chunks)
    print(f"\n[DONE] {len(all_chunks)} chunks saved to {OUTPUT_FILE}")
    print(f"       Total words across all chunks: {total_words:,}")
    print(f"\nNext step: run  python embedder.py")


if __name__ == "__main__":
    main()