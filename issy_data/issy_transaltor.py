import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")

# ---- Auto-install dependencies -----------------------------------------------
for pkg in ["deep-translator", "langdetect"]:
    try:
        if pkg == "deep-translator":
            from deep_translator import GoogleTranslator
        else:
            from langdetect import detect
    except ImportError:
        print(f"[!] Installing {pkg}...")
        os.system(f"pip install {pkg}")

from deep_translator import GoogleTranslator
from langdetect import detect, LangDetectException

# ---- CONFIG ------------------------------------------------------------------

INPUT_DIR    = "issy_data"            # folder with scraped .txt files
OUTPUT_DIR   = "issy_data_bilingual"  # folder for bilingual output
TARGET_LANG  = "en"                   # translate everything TO English
CHUNK_SIZE   = 4500                   # max chars per Google Translate call
CALL_DELAY   = 0.5                    # seconds between API calls
MAX_RETRIES  = 3                      # retries per failed translation chunk

os.makedirs(OUTPUT_DIR, exist_ok=True)

translator = GoogleTranslator(source="auto", target=TARGET_LANG)

# ---- HELPERS -----------------------------------------------------------------

# Lines we never translate (structural markers, URLs, separators)
SKIP_PREFIXES = (
    "CATEGORY:",
    "SUBCATEGORY:",
    "URL:",
    "-- Article:",
    "=== Category",
    "[FAILED",
    "[ORIGINAL]",
    "[ENGLISH]",
)

def is_structural_line(line):
    """Return True for lines that should be kept as-is (no translation needed)."""
    s = line.strip()
    if not s:
        return True
    if s.startswith("http"):
        return True
    if all(c in "=-_ " for c in s) and len(s) > 3:
        return True
    if s.startswith(SKIP_PREFIXES):
        return True
    return False


def detect_language(text):
    """Detect language of a text block. Returns 'fr', 'en', etc."""
    # Use first 500 chars for speed
    sample = " ".join(text.split()[:80])
    try:
        return detect(sample)
    except LangDetectException:
        return "unknown"


def translate_chunk(text, retries=MAX_RETRIES):
    """Translate a single text chunk with retry + exponential backoff."""
    if not text.strip():
        return text
    for attempt in range(1, retries + 1):
        try:
            result = translator.translate(text)
            time.sleep(CALL_DELAY)
            return result if result else text
        except Exception as e:
            wait = 2 ** attempt
            print(f"    [!] Translate attempt {attempt}/{retries} failed: {e}. Waiting {wait}s...")
            time.sleep(wait)
    print("    [X] All retries failed. Keeping original text.")
    return text


def translate_content_block(content):
    """
    Translate a content block (multi-line text) in chunks.
    - Structural lines (URLs, separators) are passed through unchanged
    - Content lines are batched up to CHUNK_SIZE and translated together
    - Preserves line order and structure
    """
    lines       = content.splitlines(keepends=True)
    output      = list(lines)           # will be filled with translated text
    buffer      = []                    # accumulates lines to translate
    buf_indices = []                    # tracks original line positions

    def flush_buffer():
        if not buffer:
            return
        chunk      = "".join(buffer)
        translated = translate_chunk(chunk)
        # Split back into lines and map to original positions
        trans_lines = translated.splitlines(keepends=True)
        for j, idx in enumerate(buf_indices):
            if j < len(trans_lines):
                output[idx] = trans_lines[j]
            # If translated has fewer lines, remaining originals stay
        buffer.clear()
        buf_indices.clear()

    for i, line in enumerate(lines):
        if is_structural_line(line):
            flush_buffer()          # flush before any structural line
            # output[i] stays as original (no change needed)
        else:
            buffer.append(line)
            buf_indices.append(i)
            # Flush when chunk is big enough
            if sum(len(l) for l in buffer) >= CHUNK_SIZE:
                flush_buffer()

    flush_buffer()  # final flush
    return "".join(output)


def split_into_sections(text):
    """
    Split the full file text into sections, where each section is either:
    - A structural marker block (SUBCATEGORY:, -- Article: --, separators)
    - A content block (the actual scraped text between markers)

    Returns list of (section_type, text) tuples:
      ("structural", "SUBCATEGORY: Ville numerique\nURL: ...\n")
      ("content",    "Qu'est-ce que la Smart city ?...")
    """
    sections    = []
    current_type = None
    current_buf  = []

    for line in text.splitlines(keepends=True):
        if is_structural_line(line):
            # If we were accumulating content, save it
            if current_type == "content" and current_buf:
                sections.append(("content", "".join(current_buf)))
                current_buf = []
            current_type = "structural"
            current_buf.append(line)
        else:
            # If we were accumulating structural, save it
            if current_type == "structural" and current_buf:
                sections.append(("structural", "".join(current_buf)))
                current_buf = []
            current_type = "content"
            current_buf.append(line)

    # Save last buffer
    if current_buf:
        sections.append((current_type or "content", "".join(current_buf)))

    return sections


# ---- MAIN FILE PROCESSOR ----------------------------------------------------

def process_file(input_path, output_path):
    fname = os.path.basename(input_path)
    print(f"\n{'='*60}")
    print(f"  Processing : {fname}")
    print(f"  Output     : {os.path.basename(output_path)}")
    print(f"{'='*60}")

    with open(input_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    total_chars = len(raw_text)
    print(f"  File size  : {total_chars:,} characters\n")

    sections = split_into_sections(raw_text)
    print(f"  Sections   : {len(sections)} (structural + content blocks)")

    content_sections = [s for s in sections if s[0] == "content"]
    print(f"  To translate: {len(content_sections)} content blocks\n")

    translated_count = 0

    with open(output_path, "w", encoding="utf-8") as out:

        for sec_type, sec_text in sections:

            if sec_type == "structural":
                # Write structural lines as-is (no translation)
                out.write(sec_text)

            else:
                # Detect language of this block
                lang = detect_language(sec_text)
                translated_count += 1

                print(f"  [{translated_count}/{len(content_sections)}] "
                      f"Translating block ({len(sec_text)} chars, detected: {lang})...",
                      end=" ")

                # Always translate regardless of detected language
                # (handles mixed French/English pages uniformly)
                translated_text = translate_content_block(sec_text)

                print("done")

                # Write ORIGINAL block
                out.write("\n[ORIGINAL]\n")
                out.write(sec_text.strip())
                out.write("\n\n")

                # Write ENGLISH block
                out.write("[ENGLISH]\n")
                out.write(translated_text.strip())
                out.write("\n\n")

    final_size = os.path.getsize(output_path)
    print(f"\n  [DONE] Saved {final_size:,} bytes --> {os.path.basename(output_path)}")


# ---- ENTRY POINT ------------------------------------------------------------

def main():
    print("\n[START] Issy.com Bilingual Translator")
    print(f"        Input  : {INPUT_DIR}/")
    print(f"        Output : {OUTPUT_DIR}/")
    print(f"        Mode   : Original (any language) + English side by side\n")

    # Find all .txt files
    if not os.path.exists(INPUT_DIR):
        print(f"[ERROR] Folder '{INPUT_DIR}/' not found.")
        print("        Run issy_scraper.py first to generate the scraped files.")
        return

    txt_files = sorted(f for f in os.listdir(INPUT_DIR) if f.endswith(".txt"))

    if not txt_files:
        print(f"[ERROR] No .txt files found in '{INPUT_DIR}/'.")
        print("        Run issy_scraper.py first.")
        return

    print(f"[INFO] Found {len(txt_files)} file(s): {txt_files}\n")

    for fname in txt_files:
        input_path  = os.path.join(INPUT_DIR,  fname)
        output_name = fname.replace(".txt", "_bilingual.txt")
        output_path = os.path.join(OUTPUT_DIR, output_name)
        process_file(input_path, output_path)

    # Summary
    print(f"\n{'='*60}")
    print(f"[COMPLETE] All files saved to: {OUTPUT_DIR}/")
    print(f"{'='*60}")
    for fname in sorted(os.listdir(OUTPUT_DIR)):
        size = os.path.getsize(os.path.join(OUTPUT_DIR, fname))
        print(f"  {fname:<45}  {size:>10,} bytes")


if __name__ == "__main__":
    main()