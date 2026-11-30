# -*- coding: utf-8 -*-
"""
Evaluation script - V1 baseline (custom RAG pipeline)
======================================================
Run this while app.py (and Ollama) are running in other terminals.

    python test_chatbot.py

For each question it measures TWO things separately, because they fail for
different reasons:

  RETRIEVAL : does the text that holds the answer appear inside one of the
              chunks the retriever returned? (checked on the full chunk text,
              not just on page numbers)
  ANSWER    : does the generated answer contain an expected keyword?

Reading the two together tells you what to fix:
  retrieval OK + answer FAIL  -> GENERATOR problem: the model had the answer
                                 in its context and still got it wrong
                                 (try a stronger model, a better prompt)
  retrieval MISS              -> RETRIEVER problem: chunking or embedding

Every run is saved to eval_results.json together with the model name, so the
LangChain / LlamaIndex versions can later be compared against this baseline.
"""

import re
import sys
import json
import time
import statistics
import requests

sys.stdout.reconfigure(encoding="utf-8")

API_URL = "http://localhost:7860"

ISSY  = "190925IssyQuiCompte2019-web.pdf"
RULES = "Company-Rules.pdf"
TP2   = "TDTPSP2_RDF_RDFS.pdf"

# (question, source file, answer keywords [any one = pass], evidence text that
#  must appear in a retrieved chunk). Facts were checked against the PDFs.
TEST_QUESTIONS = [
    # --- Issy financial brochure (French) ---
    ("Quel est le taux de la taxe foncière à Issy en 2019 ?",       ISSY,  ["14,24"],                      "14,24"),
    ("Combien je paie pour une heure de crèche ?",                   ISSY,  ["3,08"],                       "3,08"),
    ("Où est le Service des Impôts des Particuliers d'Issy ?",       ISSY,  ["Alembert"],                   "Alembert"),
    # --- Company rules (English) ---
    ("By what time must daily timesheets be handed to the manager?", RULES, ["8.30", "8:30"],               "8.30 am"),
    ("Who is the HR Manager?",                                       RULES, ["Galbraith"],                  "Galbraith"),
    ("For projects of four weeks or less, what is the maximum number of consecutive days that can be worked before a day off?",
                                                                     RULES, ["thirteen", "13"],             "thirteen"),
    ("What is the Quit Line phone number?",                          RULES, ["0800778778", "0800 778 778"], "0800778778"),
    # --- Semantic Web TP (English) ---
    ("What namespace is used for the temporary s2a: prefix?",        TP2,   ["example.org/s2a"],            "example.org/s2a"),
    ("When is the final version of the TP due?",                     TP2,   ["friday"],                     "Friday midnight"),
]


def norm(s):
    """Lowercase, collapse whitespace, and treat decimal commas like dots
    ("14,24" == "14.24": small models often switch French decimal commas)."""
    return re.sub(r"\s+", " ", s.lower().replace(",", ".")).strip()


def check_health():
    print("[*] Checking /health ...")
    try:
        data = requests.get(f"{API_URL}/health", timeout=5).json()
        print(f"    status    : {data.get('status')}")
        print(f"    model     : {data.get('model')}")
        print(f"    db chunks : {data.get('db_chunks')}\n")
        return data
    except Exception as e:
        print(f"[X] Cannot reach {API_URL}: {e}")
        print("    Is app.py running, and is API_URL the right port?\n")
        return None


def run_question(question, source, keywords, evidence):
    t0 = time.perf_counter()
    try:
        r = requests.post(
            f"{API_URL}/chat",
            json={"question": question, "source": source, "debug": True},
            timeout=180,
        )
        data = r.json()
    except Exception as e:
        return {"question": question, "source": source, "error": str(e),
                "retrieval_ok": False, "answer_ok": False,
                "latency": time.perf_counter() - t0, "answer": "", "pages_returned": []}
    latency = time.perf_counter() - t0

    answer  = data.get("answer", "") or ""
    sources = data.get("sources", []) or []

    retrieval_ok = any(
        s.get("source") == source and norm(evidence) in norm(s.get("text", ""))
        for s in sources
    )
    answer_ok = any(norm(k) in norm(answer) for k in keywords)

    return {"question": question, "source": source,
            "retrieval_ok": retrieval_ok, "answer_ok": answer_ok,
            "latency": latency, "answer": answer,
            "pages_returned": [(s.get("page_start"), s.get("page_end")) for s in sources]}


def main():
    health = check_health()
    if not health:
        return

    results = []
    for q, src, kws, evidence in TEST_QUESTIONS:
        res = run_question(q, src, kws, evidence)
        results.append(res)

        if res["retrieval_ok"] and res["answer_ok"]:
            verdict = "PASS"
        elif res["retrieval_ok"]:
            verdict = "FAIL generator (answer was in the context)"
        else:
            verdict = "FAIL retriever (answer not in returned chunks)"
        print(f"[{verdict}] {q[:60]} ({res['latency']:.1f}s)")

        if res.get("error"):
            print(f"      error  : {res['error']}")
        elif verdict != "PASS":
            print(f"      pages  : {res['pages_returned']}")
            print(f"      answer : {res['answer'][:220].strip()!r}")

    n      = len(results)
    r_hits = sum(r["retrieval_ok"] for r in results)
    a_hits = sum(r["answer_ok"] for r in results)
    gen_misses = sum(r["retrieval_ok"] and not r["answer_ok"] for r in results)
    lats   = [r["latency"] for r in results]

    print("\n" + "=" * 62)
    print(f"Model                          : {health.get('model')}")
    print(f"Answer text in retrieved chunks: {r_hits}/{n}")
    print(f"Correct answers                : {a_hits}/{n}")
    print(f"Generator misses (had context) : {gen_misses}")
    print(f"Latency                        : median {statistics.median(lats):.1f}s, max {max(lats):.1f}s")
    print("=" * 62)

    with open("eval_results.json", "w", encoding="utf-8") as f:
        json.dump({"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "model": health.get("model"),
                   "retrieval_hits": r_hits, "answer_hits": a_hits, "total": n,
                   "results": results}, f, ensure_ascii=False, indent=2)
    print("Saved details to eval_results.json")


if __name__ == "__main__":
    main()
