# -*- coding: utf-8 -*-
"""
Step 2 - Embedder
==================
Reads chunks.json
Converts each chunk to a vector using sentence-transformers
Stores everything in ChromaDB (local, on disk)

Run: python embedder.py

Install:
    pip install chromadb sentence-transformers
"""

import os
import sys
import json

sys.stdout.reconfigure(encoding="utf-8")

# ---- Auto-install if needed --------------------------------------------------
for pkg, imp in [("chromadb", "chromadb"), ("sentence-transformers", "sentence_transformers")]:
    try:
        __import__(imp)
    except ImportError:
        print(f"[!] Installing {pkg}...")
        os.system(f"pip install {pkg}")

import chromadb
from sentence_transformers import SentenceTransformer

# ---- CONFIG ------------------------------------------------------------------

CHUNKS_FILE     = "chunks.json"
CHROMA_DIR      = "chroma_db_pdf"      # separate from "chroma_db" so your scraped-data index is NOT overwritten
COLLECTION_NAME = "issy_chatbot"       # name of the collection inside ChromaDB
EMBED_MODEL     = "paraphrase-multilingual-MiniLM-L12-v2"  # multilingual, handles French + English
BATCH_SIZE      = 64                   # embed this many chunks at once

# ---- MAIN --------------------------------------------------------------------

def main():
    print("\n[START] Embedder")
    print(f"  Chunks    : {CHUNKS_FILE}")
    print(f"  ChromaDB  : {CHROMA_DIR}/")
    print(f"  Model     : {EMBED_MODEL}")
    print(f"  Batch size: {BATCH_SIZE}\n")

    # Load chunks
    if not os.path.exists(CHUNKS_FILE):
        print(f"[ERROR] {CHUNKS_FILE} not found. Run chunker.py first.")
        return

    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"[INFO] Loaded {len(chunks)} chunks\n")

    # Load embedding model
    print(f"[*] Loading embedding model '{EMBED_MODEL}'...")
    print("    (First run will download ~90MB, then cached locally)\n")
    model = SentenceTransformer(EMBED_MODEL)
    print("[+] Model loaded\n")

    # Setup ChromaDB
    print(f"[*] Setting up ChromaDB at '{CHROMA_DIR}/'...")
    client     = chromadb.PersistentClient(path=CHROMA_DIR)

    # Delete existing collection to start fresh (comment out to append instead)
    try:
        client.delete_collection(COLLECTION_NAME)
        print(f"    Deleted existing collection '{COLLECTION_NAME}'")
    except Exception:
        pass

    collection = client.create_collection(
        name     = COLLECTION_NAME,
        metadata = {"hnsw:space": "cosine"}  # cosine similarity for text
    )
    print(f"[+] Collection '{COLLECTION_NAME}' ready\n")

    # Embed and store in batches
    total    = len(chunks)
    inserted = 0

    for batch_start in range(0, total, BATCH_SIZE):
        batch       = chunks[batch_start : batch_start + BATCH_SIZE]
        batch_end   = min(batch_start + BATCH_SIZE, total)

        print(f"  Embedding batch {batch_start+1}-{batch_end} / {total}...", end=" ")

        # Extract text for embedding
        texts = [c["text"] for c in batch]

        # Generate embeddings
        embeddings = model.encode(
            texts,
            show_progress_bar = False,
            # convert_to_list   = True,
        )

        # Prepare for ChromaDB
        ids        = [str(c["id"])   for c in batch]
        metadatas  = []
        for c in batch:
            meta = {
                "source":   c["source"],
                "category": c["category"],
                "section":  c["section"],
                "language": c["language"],
            }
            # PDF chunks carry page numbers; .txt chunks have None.
            # ChromaDB rejects None metadata values, so only add them when present.
            if c.get("page_start") is not None:
                meta["page_start"] = int(c["page_start"])
                meta["page_end"]   = int(c["page_end"])
            metadatas.append(meta)

        # Insert into ChromaDB
        collection.add(
            ids        = ids,
            embeddings = embeddings,
            documents  = texts,
            metadatas  = metadatas,
        )

        inserted += len(batch)
        print(f"done ({inserted}/{total} total)")

    print(f"\n[DONE] {inserted} chunks embedded and stored in ChromaDB")
    print(f"       Database location: {os.path.abspath(CHROMA_DIR)}/")
    print(f"\nNext step: run  python app.py")


if __name__ == "__main__":
    main()