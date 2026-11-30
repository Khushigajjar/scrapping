# Bilingual Municipal Services Assistant

**Industry** · Local government and public services

**Use case** · Help residents find fees, contact details, and other facts in municipal documents, in French or English.

Residents may have to search several webpages, brochures, and scanned notices to find a single answer. We built a self-service assistant that retrieves evidence, answers in the language of the question, and shows the source pages so residents can verify the answer. Issy-les-Moulineaux is the case study. The benchmark uses a historical 2019 brochure.

## What we built

The project started by scraping municipal webpages with Selenium and Beautiful Soup, cleaning the text, and preparing French and English versions. That work produced a separate website index. The current demo serves a PDF index and lets users upload a document, choose how to read it, and ask a question about the whole document or a specific page in the document modes.

```mermaid
flowchart LR
    A[French or English question] --> B{Evidence mode}
    P[Municipal PDF] --> I[Chunk and index text in ChromaDB]
    I --> C[Retrieve indexed passages]
    P --> D[Extract page text and tables]
    D --> E[Add OCR when enabled]
    P --> F[Render page images]
    B --> C
    B --> D
    B --> F
    C --> G[Text model]
    E --> G
    F --> H[Vision model]
    G --> J[Answer and source pages]
    H --> J
```

| Mode | What the model sees |
| --- | --- |
| **Indexed text** | Up to five passages retrieved from ChromaDB using multilingual MiniLM embeddings. |
| **PDF text and tables** | Up to two ranked pages with extracted text and detected table rows. Optional Tesseract OCR reads image pages with little embedded text. Users can also supply a page number. |
| **PDF vision** | Retrieved page images and available page text, or the image alone when the user supplies a page number. |

## Visual evidence from the source document

The 2019 brochure includes a scanned sample tax notice. Page 11 prints **781** next to *Montant de votre impôt*. The amount was absent from the embedded text. Tesseract recovered it for Qwen, and SmolVLM read it from the page image in the completed French test. [Full page image](docs/assets/issy-tax-notice-page-11.png) · [Source brochure](issy_data_pdf/190925IssyQuiCompte2019-web.pdf#page=11)

![Crop of the actual Issy tax notice showing Montant de votre impôt and the printed amount 781](docs/assets/issy-tax-amount-detail.png)

> **Demo question** · Quel montant figure dans la case « Montant de votre impôt » sur l’avis SPECIMEN ?

## Model results

![Benchmark chart showing page hits and answer matches for indexed text and text plus tables, and answer matches for OCR and vision on the supplied scan](docs/assets/municipal-benchmark.png)

### Generation and OCR

| Model or pipeline | Test | Expected pages | Answer matches | Latency on CPU |
| --- | --- | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct | Indexed text, 3 French + 3 English | 6/6 | 2/6 | 149.0 s median |
| Qwen2.5-0.5B-Instruct | PDF text and tables, same six questions, OCR disabled | 5/6 | 2/6 | 383.8 s median |
| Tesseract `fra+eng` + Qwen2.5-0.5B-Instruct | Page 11 supplied, one French and one English question | Supplied | 2/2 | 168.5 s median |
| SmolVLM-256M-Instruct | Page 11 supplied as an image, one French question | Supplied | 1/1 | 303.4 s |
| Mistral via Ollama | Earlier nine-question run across mixed documents | 7/9 evidence hits | Generation unavailable | Chat endpoint rejected the configured model |
| Phi-3 Mini via Ollama | Default text model in the code | — | No saved benchmark | — |

[Qwen raw answers](municipal_offline_results.json) · [OCR run](municipal_ocr_results.json) · [SmolVLM run](municipal_vision_cpu_result.json) · [Earlier Mistral run](eval_results.json)

### Embedding retrieval

Both embedding models ranked the same extracted PDF pages for the same six questions. The table measures whether the expected page appeared in the first two results.

| Embedding model | French | English | Total | Missed question |
| --- | ---: | ---: | ---: | --- |
| paraphrase-multilingual-MiniLM-L12-v2 | 3/3 | 2/3 | 5/6 | English childcare fee |
| all-MiniLM-L6-v2 | 3/3 | 2/3 | 5/6 | English property tax rate |

[Per-question retrieval results](municipal_retrieval_results.json)

### What we learned

- **Retrieval and answer quality diverged.** The indexed text pipeline found the childcare fee page in both languages. Qwen still gave the wrong amount. The PDF text-and-tables pipeline also gave the wrong figure in French, picking the leisure centre fee from the same page.
- **OCR and vision made the scan answerable.** Both paths read the printed amount. Supplying page 11 tests whether each path can read the scan when its location is known. The completed vision test covers one French question.
- **The results are diagnostic.** The main suite covers three facts from one brochure, phrased in two languages. Answer matching checks for expected values or text and can miss nuances. The two Qwen modes use different retrieval limits, and CPU timings reflect this local run.

## Run the demo

From the project directory, install the dependencies and start the Flask app with an available model. The existing PDF index is in `chroma_db_pdf/`.

```powershell
python -m pip install -r requirements.txt
$env:LOCAL_TEXT_MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
$env:LOCAL_VISION_MODEL = (Resolve-Path .bench_vision_model).Path
$env:TESSDATA_PREFIX = (Resolve-Path .bench_tessdata).Path
$env:PDF_OCR_LANG = 'fra+eng'
python app.py
```

The local commands assume cached Qwen and embedding weights. The workspace used `.bench_vision_model` for SmolVLM weights and `.bench_tessdata` for the French and English Tesseract files. Both folders are ignored by Git. On a fresh checkout, download those dependencies or point the environment variables at existing local copies. For standard text retrieval, you can omit the vision and OCR variables. To use Ollama, leave the `LOCAL_*_MODEL` variables unset, start Ollama, and set `OLLAMA_MODEL` and optionally `OLLAMA_VISION_MODEL` to installed model tags. [SmolVLM weights](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) · [Tesseract language files](https://github.com/tesseract-ocr/tessdata_fast) · [PyMuPDF OCR setup](https://pymupdf.readthedocs.io/en/latest/installation.html#enabling-integrated-ocr-support)

1. Open `http://127.0.0.1:7860` and select the 2019 Issy brochure.
2. Select **PDF text and tables**, enter page **11**, and ask the demo question above.
3. Repeat in **PDF vision** to send the page image to the vision model. Inspect the returned page reference.

## Reproduce the benchmarks

Run these in a second terminal with the app running. The `--in-process` option runs the same Flask routes without an HTTP server.

```powershell
python benchmark_municipal.py --mode text --mode document
python benchmark_municipal.py --visual --output municipal_visual_results.json
python benchmark_municipal.py --abstention --mode text --output municipal_abstention_results.json
python benchmark_municipal.py --embedding-model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 --embedding-model sentence-transformers/all-MiniLM-L6-v2 --output municipal_retrieval_results.json
```

The visual command runs both languages in both scan modes. To compare two generation models while holding retrieval fixed, start two app instances with different `PORT` and model settings, repeat `--api` for their URLs, and use the same mode, source, and OCR settings.

## Code and API

| File | Role |
| --- | --- |
| [`issy_scrapper.py`](issy_scrapper.py) | Collects and cleans city website text for the original website corpus. |
| [`chunker.py`](chunker.py) and [`embedder.py`](embedder.py) | Create passage records with page metadata and index them in ChromaDB. To rebuild the PDF index, run them in that order. The embedder replaces the existing PDF collection. |
| [`pdf_evidence.py`](pdf_evidence.py) | Extracts and ranks PDF evidence, runs OCR, and renders page images. |
| [`app.py`](app.py) and [`templates/index.html`](templates/index.html) | Serve the API and browser chat, including document uploads and source display. |
| [`benchmark_municipal.py`](benchmark_municipal.py) | Evaluates municipal page retrieval, expected answer matches, and CPU latency. |

`POST /chat` accepts `question`, an optional `source` filename, and a `mode` of `text`, `document`, or `vision`. The last two modes require a PDF source and accept an optional `page` number. The response includes the answer, model, and source pages. Use `GET /documents` to list sources, `POST /upload` to add a PDF, and `GET /health` or `GET /stats` to inspect the running app.
