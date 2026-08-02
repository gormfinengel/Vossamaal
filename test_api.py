"""
test_api.py
-----------
Quick regression/evaluation harness for the Vossamål API.

Usage:
    python test_api.py            # run all tests against http://localhost:8000
    python test_api.py --url ...  # run against a deployed URL
    python test_api.py --search   # use /search instead of /ask (faster, no LLM)
"""

import argparse
import json
import sys
import httpx

BASE = "http://localhost:8000"

# ── Test cases ────────────────────────────────────────────────────────────────
# Format: (query, [expected_words_in_results], comment)
# expected_words: at least ONE of these should appear as a source word.
# Leave empty [] to just show results without asserting.
TESTS = [
    # ── Answer quality: known words ────────────────────────────────────────
    ("kva tyder addlu",                         ["addlu"],              "definition of known word"),
    ("kva tyder aoabur",                        ["aoabur"],             "definition of dialect word"),
    ("kva tyder aksjon",                        ["aksjon"],             "dialect word = auksjon"),

    # ── Answer quality: reverse lookup ────────────────────────────────────
    ("finn eit vossamål-ord for nedbør",        ["aoabur"],             "reverse: Nynorsk→dialect"),
    ("kva heiter ekko på vossamål",             ["attuljom"],           "reverse: ekko→attuljom"),
    ("korleis seier ein trøytt på vossamål",    [],                     "reverse: tired"),

    # ── Answer quality: comparison ────────────────────────────────────────
    ("kva er forskjellen på akla og aka",       ["akla(-a)", "aka(ók)"],"compare two similar words"),

    # ── Answer quality: nothing found ─────────────────────────────────────
    ("kva tyder pizza",                         [],                     "word not in dictionary"),
    ("kva er hovudstaden i Noreg",              [],                     "out-of-scope question"),

    # ── Answer quality: examples ───────────────────────────────────────────
    ("gi meg eit eksempel på korleis ein brukar addlu", ["addlu"],      "example usage"),

    # ── Answer quality: grammar ────────────────────────────────────────────
    ("er addlu eit verb, substantiv eller adjektiv",    ["addlu"],      "grammar question"),
]


def run_tests(base: str, use_search: bool) -> None:
    endpoint = f"{base}/search" if use_search else f"{base}/ask"
    passed = failed = 0

    for query, expected, comment in TESTS:
        try:
            resp = httpx.post(endpoint, json={"query": query, "top_k": 5}, timeout=60)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            print(f"  ERROR  {query!r}: {e}")
            failed += 1
            continue

        sources = data.get("results" if use_search else "sources", [])
        found_words  = [s["word"] for s in sources]
        method       = sources[0].get("search_method", "?") if sources else "none"
        answer_snip  = "" if use_search else f"  → {data.get('answer','')[:80]}..."

        ok = not expected or any(w in found_words for w in expected)
        status = "  OK  " if ok else " FAIL "
        if ok:
            passed += 1
        else:
            failed += 1

        print(f"{status} [{method:10}] {query!r}")
        print(f"         sources : {', '.join(found_words[:5])}")
        if not use_search:
            print(f"         answer  : {answer_snip}")
        if not ok:
            print(f"         EXPECTED one of: {expected}")
        print()

    total = passed + failed
    print(f"{'='*60}")
    print(f"Results: {passed}/{total} passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=BASE)
    parser.add_argument("--search", action="store_true",
                        help="Use /search (no LLM, faster)")
    args = parser.parse_args()

    print(f"Testing {args.url}  ({'search' if args.search else 'ask'})\n{'='*60}\n")
    run_tests(args.url, args.search)
