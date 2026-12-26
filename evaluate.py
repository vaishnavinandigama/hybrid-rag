"""Compare BM25, vector, hybrid and re-ranked retrieval on the labelled questions."""
import argparse
import math
import time

from data import DOCS, QUERIES
from rag import HybridRAG


def metrics(ranked_ids, relevant):
    """One relevant doc per query. Duplicate chunks of a doc count once."""
    ids = list(dict.fromkeys(ranked_ids))[:5]
    rank = ids.index(relevant) + 1 if relevant in ids else None
    return {"hit@1": float(rank == 1), "recall@3": float(bool(rank and rank <= 3)),
            "mrr@5": 1 / rank if rank else 0.0, "ndcg@5": 1 / math.log2(rank + 1) if rank else 0.0}


def mean(rows, key):
    return sum(r[key] for r in rows) / len(rows)


def run(backend):
    rag = HybridRAG(DOCS, backend)
    results = {}
    for method in rag.METHODS:
        rows = []
        for question, relevant, kind in QUERIES:
            start = time.perf_counter()
            hits = rag.search(question, method, top_k=5)
            ms = (time.perf_counter() - start) * 1000
            ids = [d for d, _ in hits]
            rows.append({**metrics(ids, relevant), "ms": ms, "kind": kind,
                         "q": question, "want": relevant, "got": ids[0] if ids else "-"})
        results[method] = rows
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["neural", "lite"], default="neural")
    args = ap.parse_args()
    results = run(args.backend)
    keys = ["hit@1", "recall@3", "mrr@5", "ndcg@5"]
    print(f"backend={args.backend}  queries={len(QUERIES)}\n")
    print(f"{'method':8}" + "".join(f"{k:>10}" for k in keys) + f"{'ms/query':>10}")
    for m, rows in results.items():
        print(f"{m:8}" + "".join(f"{mean(rows, k):10.2f}" for k in keys) + f"{mean(rows, 'ms'):10.2f}")
    print("\nmrr@5 by question type")
    for m, rows in results.items():
        parts = [f"{kind}={mean([r for r in rows if r['kind'] == kind], 'mrr@5'):.2f}"
                 for kind in ("paraphrase", "exact")]
        print(f"{m:8}" + "  ".join(parts))
    print("\nre-ranked misses at rank 1")
    for r in results["rerank"]:
        if not r["hit@1"]:
            print(f"  {r['q']!r}: wanted {r['want']}, got {r['got']}")
