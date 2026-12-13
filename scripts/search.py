"""
Search the corpus from the command line and see why each result was chosen.

    python scripts/search.py "Which trial compared tirzepatide with semaglutide?"
    python scripts/search.py "stomach side effects" --strategy dense
    python scripts/search.py "Wegovy dose in the EU" --compare     # all strategies side by side
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.retrieval.retriever import Retriever  # noqa: E402


def show(hits, plan):
    print(f"  router: {plan['why']}")
    print(f"  filters: molecules={plan['molecules']} regions={plan['regions']} years={plan['years']}")
    if plan.get("graph"):
        print(f"  graph: {plan['graph']}")
    for i, h in enumerate(hits, 1):
        where = f"p.{h['page']}" if h["page"] else h["section"][:25]
        print(f"  {i}. [{h['doc_id']} | {where}] ranks={h['ranks']}\n     {h['text'][:220]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--strategy", default="auto", choices=["auto", "bm25", "dense", "hybrid"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--compare", action="store_true", help="run bm25, dense and hybrid side by side")
    a = ap.parse_args()
    r = Retriever.load()
    for s in (["bm25", "dense", "hybrid", "auto"] if a.compare else [a.strategy]):
        print(f"\n=== {s} ===")
        show(*r.search(a.query, k=a.k, strategy=s))
