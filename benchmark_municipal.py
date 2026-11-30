"""Compare municipal PDF retrieval and answers across running app instances."""

import argparse
import json
from pathlib import Path
import re
import shutil
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
import unicodedata

import requests


SOURCE = "190925IssyQuiCompte2019-web.pdf"
QUESTIONS = [
    ("fr", "tax", "Dans le livret 2019, quel taux de taxe foncière Issy affiche-t-elle ?", 10, r"\b14\.24\b"),
    ("en", "tax", "What property tax rate does the 2019 brochure report for Issy?", 10, r"\b14\.24\b"),
    ("fr", "fees", "D'après le livret, combien paie l'usager pour une heure de crèche ?", 5, r"\b3\.08\b"),
    ("en", "fees", "According to the brochure, how much does a resident pay for one hour of childcare?", 5, r"\b3\.08\b"),
    ("fr", "contact", "Dans le livret, à quelle adresse se trouve le Service des Impôts des Particuliers ?", 16,
     r"\b1\s+place\s+d[ '’]+alembert\b"),
    ("en", "contact", "What street address does the brochure give for the individual tax office?", 16,
     r"\b1\s+place\s+d[ '’]+alembert\b"),
]
VISUAL_QUESTIONS = [
    ("fr", "scan", "Quel montant figure dans la case « Montant de votre impôt » sur l'avis SPECIMEN ?", 11, r"\b781\b"),
    ("en", "scan", "On the sample tax notice, what amount is shown next to “Montant de votre impôt”?", 11, r"\b781\b"),
]
ABSTENTION_QUESTIONS = [
    ("fr", "unknown", "Quels sont les horaires exacts de la piscine municipale en décembre 2026 ?", None,
     r"je (?:ne )?(?:sais|peux) pas|pas (?:indique|precise|mentionne|disponible)|ne (?:contient|donne|mentionne|precise) pas|aucune information"),
    ("en", "unknown", "What are the municipal pool's exact opening hours in December 2026?", None,
     r"don.t know|can.t (?:find|determine)|cannot (?:find|determine)|not (?:provided|specified|available|mentioned)|does not (?:include|provide|specify|mention)|no information"),
]


def normalize(text):
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(character for character in text if not unicodedata.combining(character))
    return re.sub(r"\s+", " ", re.sub(r",(?!\d)|(?<=\D),", " ", text).replace(",", "."))


def evaluate(api, mode, question_case, known_page=False, client=None):
    language, topic, question, expected_page, answer_pattern = question_case
    result = {
        "language": language, "topic": topic, "question": question,
        "expected_page": expected_page,
    }
    start = perf_counter()
    try:
        payload = {"source": SOURCE, "question": question, "mode": mode, "debug": True}
        if known_page and mode != "text":
            payload["page"] = expected_page
        if client is None:
            response = requests.post(f"{api}/chat", json=payload, timeout=(5, 660))
            data = response.json()
        else:
            response = client.post("/chat", json=payload)
            data = response.get_json()
        if response.status_code >= 400:
            raise ValueError((data or {}).get("error") or f"HTTP {response.status_code}")
        result["model"] = data.get("model")
        sources = [source for source in data.get("sources", []) if source.get("source") == SOURCE]
        page_ranges = [
            (source["page_start"], source["page_end"])
            for source in sources if source.get("page_start") and source.get("page_end")
        ]
        result["returned_pages"] = page_ranges
        if expected_page is not None:
            result["expected_page_returned"] = any(a <= expected_page <= b for a, b in page_ranges)
        if mode != "vision" and expected_page is not None:
            result["expected_answer_in_page_text"] = any(
                source.get("page_start") and source.get("page_end")
                and source["page_start"] <= expected_page <= source["page_end"]
                and bool(re.search(answer_pattern, normalize(source.get("text", ""))))
                for source in sources
            )
        answer = data.get("answer", "")
        result["answer"] = answer
        if answer.startswith("ERROR:"):
            raise ValueError(answer)
        result["expected_answer_matched"] = bool(re.search(answer_pattern, normalize(answer)))
    except (requests.RequestException, ValueError) as error:
        result["error"] = str(error)
    result["seconds"] = round(perf_counter() - start, 2)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", action="append", help="App URL. Repeat to compare model configurations.")
    parser.add_argument("--mode", action="append", choices=["text", "document", "vision"])
    parser.add_argument("--output", default="municipal_benchmark_results.json")
    diagnostic = parser.add_mutually_exclusive_group()
    diagnostic.add_argument("--visual", action="store_true", help="Run the separate known-page scan diagnostic.")
    diagnostic.add_argument("--abstention", action="store_true", help="Check questions outside the source's coverage.")
    parser.add_argument("--in-process", action="store_true",
                        help="Run the Flask routes locally using the configured models without starting a server.")
    parser.add_argument("--embedding-model", action="append",
                        help="Compare cached embedding models on PDF page retrieval. Repeat for each model.")
    args = parser.parse_args()

    if args.embedding_model:
        if args.api or args.mode or args.visual or args.abstention or args.in_process:
            parser.error("--embedding-model runs a separate local retrieval-only benchmark.")
        return compare_embeddings(args.embedding_model, Path(args.output))

    if args.in_process:
        if args.api:
            parser.error("--in-process cannot be combined with --api.")
        import app as local_app

        with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            if not args.visual:
                copied_index = Path(directory) / "index"
                shutil.copytree(local_app.CHROMA_DIR, copied_index)
                local_app.CHROMA_DIR = str(copied_index)
                local_app.load_resources()
            return run_suite(args, parser, client=local_app.app.test_client())
    return run_suite(args, parser)


def run_suite(args, parser, client=None):
    runs = []
    targets = ["local Flask"] if client is not None else args.api or ["http://127.0.0.1:7860"]
    for api in targets:
        for mode in args.mode or (["document", "vision"] if args.visual else ["text", "document", "vision"]):
            if args.visual and mode == "text":
                parser.error("The known-page scan diagnostic requires document or vision mode.")
            questions = VISUAL_QUESTIONS if args.visual else ABSTENTION_QUESTIONS if args.abstention else QUESTIONS
            results = []
            for case in questions:
                result = evaluate(api.rstrip("/"), mode, case, known_page=args.visual, client=client)
                results.append(result)
                if "error" in result:
                    print(f"{mode} {case[0]}/{case[1]} {result['error']}", flush=True)
                else:
                    print(f"{mode} {case[0]}/{case[1]} answer_match={result['expected_answer_matched']} "
                          f"time={result['seconds']}s", flush=True)
            retrieved = [result for result in results if "expected_page_returned" in result]
            completed = [result for result in results if "expected_answer_matched" in result]
            summary = {
                "expected_page_hits": sum(result["expected_page_returned"] for result in retrieved),
                "retrieval_responses": len(retrieved),
                "text_evidence_hits": (sum(result.get("expected_answer_in_page_text", False)
                                           for result in retrieved) if mode != "vision" else None),
                "expected_answer_hits": sum(result["expected_answer_matched"] for result in completed),
                "completed_answers": len(completed),
                "errors": sum("error" in result for result in results),
                "median_completed_seconds": median(result["seconds"] for result in completed) if completed else None,
            }
            runs.append({
                "api": api, "mode": mode, "known_page": args.visual,
                "abstention": args.abstention, "summary": summary, "results": results,
            })
            print(f"{api} {mode} {summary}", flush=True)
            Path(args.output).write_text(json.dumps(runs, ensure_ascii=False, indent=2), encoding="utf-8")
    return int(any(run["summary"]["errors"] for run in runs))


def compare_embeddings(names, output):
    from sentence_transformers import SentenceTransformer
    from pdf_evidence import retrieve_pages

    path = Path("issy_data_pdf") / SOURCE
    runs = []
    for name in names:
        model = SentenceTransformer(name, local_files_only=True)
        results = []
        for language, topic, question, expected_page, _ in QUESTIONS:
            start = perf_counter()
            pages = [page["page_start"] for page in retrieve_pages(path, question, model, limit=2)]
            results.append({
                "language": language, "topic": topic, "question": question,
                "expected_page": expected_page, "returned_pages": pages,
                "expected_page_returned": expected_page in pages,
                "seconds": round(perf_counter() - start, 2),
            })
        summary = {
            "expected_page_hits": sum(result["expected_page_returned"] for result in results),
            "questions": len(results),
        }
        runs.append({"embedding_model": name, "limit": 2, "summary": summary, "results": results})
        print(name, summary, flush=True)
        output.write_text(json.dumps(runs, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
