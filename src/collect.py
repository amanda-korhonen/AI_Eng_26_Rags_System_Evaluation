"""
Step 5: collect the endpoint's responses for the test set.

Sub-commands:

    python src/collect.py run       # every test question -> /v1/chat/completions and /v1/context
    python src/collect.py repeats   # re-ask a stratified subset (fresh requests) for consistency

Both accept --dry-run, which only counts how many new (uncached) endpoint
requests would be sent. All calls go through RAGClient (budget, cache, max 2 in
parallel, backoff on 429/5xx).

Output (raw responses, deliverable 4):
    data/raw/responses.jsonl  one line per test question: answer, the contexts the
                              chat route used, the /v1/context result, status,
                              latency, errors, and the full raw bodies
    data/raw/repeats.jsonl    one line per repeated chat request (fresh, not cached)
    data/raw/cache/*.json     the client's cache (one file per unique request)

`run` is idempotent: re-running reads everything from the cache and sends no
requests. `repeats` only sends the repeats that are still missing from
repeats.jsonl, so it can be resumed but never repeats work.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import CACHE_DIR, ROUTE_CHAT, ROUTE_CONTEXT, RAGClient, _cache_key  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TESTSET = PROJECT_ROOT / "data" / "testset.json"
RESPONSES = PROJECT_ROOT / "data" / "raw" / "responses.jsonl"
REPEATS = PROJECT_ROOT / "data" / "raw" / "repeats.jsonl"
SEED = 42


def load_testset() -> list[dict[str, Any]]:
    return json.loads(TESTSET.read_text(encoding="utf-8"))


def is_cached(route: str, payload: dict) -> bool:
    # Same key as RAGClient.request() uses for normal calls (api_key=None).
    return (CACHE_DIR / f"{_cache_key(route, payload, None)}.json").exists()


def chat_payload(q: str) -> dict:
    return {"messages": [{"role": "user", "content": q}]}


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

def cmd_run(args: argparse.Namespace) -> None:
    items = load_testset()
    if args.limit:
        items = items[: args.limit]
    todo = sum(not is_cached(ROUTE_CHAT, chat_payload(i["question"])) for i in items) + \
        sum(not is_cached(ROUTE_CONTEXT, {"query": i["question"]}) for i in items)
    print(f"{len(items)} questions -> {todo} new endpoint requests needed (rest cached)")
    if args.dry_run:
        return

    rag = RAGClient(max_parallel=args.workers)
    print(f"Requests used before: {rag.requests_used}")

    def one(item: dict) -> dict:
        q = item["question"]
        chat = rag.chat(q)
        ctx = rag.context(q)
        return {
            "id": item["id"],
            "question": q,
            "question_type": item["question_type"],
            "answer": chat["answer"],
            "chat_contexts": chat["contexts"],
            "chat_sources": chat["sources"],
            "chat_status": chat["status"],
            "chat_latency_s": chat["latency_s"],
            "chat_error": chat["error"],
            "chat_usage": (chat["raw"] or {}).get("usage") if isinstance(chat["raw"], dict) else None,
            "context_contexts": ctx["contexts"],
            "context_sources": ctx["sources"],
            "context_status": ctx["status"],
            "context_latency_s": ctx["latency_s"],
            "context_error": ctx["error"],
            "from_cache": {"chat": chat["from_cache"], "context": ctx["from_cache"]},
            "chat_raw": chat["raw"],
            "context_raw": ctx["raw"],
        }

    # Results are written in test-set order; the client caps parallelism at `workers`.
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(one, items))
    rag.close()

    with RESPONSES.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    ok = sum(r["chat_status"] == 200 for r in results)
    ok_ctx = sum(r["context_status"] == 200 for r in results)
    print(f"chat OK: {ok}/{len(results)}, context OK: {ok_ctx}/{len(results)}")
    errs = Counter(r["chat_error"] or r["context_error"] for r in results if r["chat_error"] or r["context_error"])
    if errs:
        print(f"errors: {dict(errs)}")
    print(f"Requests used after: {rag.requests_used}")
    print(f"Wrote {RESPONSES.relative_to(PROJECT_ROOT)}")


# ---------------------------------------------------------------------------
# repeats
# ---------------------------------------------------------------------------

def pick_subset(items: list[dict], n: int, seed: int) -> list[dict]:
    """Stratified pick: round-robin over question types (seeded order within each
    type), so every type is represented. Robustness variants are skipped: they
    are already a consistency test (same content, different wording)."""
    rng = random.Random(seed)
    by_type: dict[str, list[dict]] = defaultdict(list)
    for i in items:
        if i["question_type"] != "robustness":
            by_type[i["question_type"]].append(i)
    for v in by_type.values():
        rng.shuffle(v)
    types = sorted(by_type)
    picked: list[dict] = []
    while len(picked) < n and any(by_type.values()):
        for t in types:
            if by_type[t] and len(picked) < n:
                picked.append(by_type[t].pop())
    return picked


def cmd_repeats(args: argparse.Namespace) -> None:
    items = load_testset()
    subset = pick_subset(items, args.n, args.seed)
    done = Counter()
    if REPEATS.exists():
        for line in filter(str.strip, REPEATS.read_text(encoding="utf-8").split("\n")):
            done[json.loads(line)["id"]] += 1
    jobs = [(i, k) for i in subset for k in range(done[i["id"]] + 1, args.times + 1)]
    print(f"Subset: {len(subset)} questions ({dict(Counter(i['question_type'] for i in subset))})")
    print(f"{args.times} fresh repeats each -> "
          f"{len(jobs)} new endpoint requests needed")
    if args.dry_run or not jobs:
        return

    rag = RAGClient(max_parallel=args.workers)
    print(f"Requests used before: {rag.requests_used}")

    def one(job: tuple[dict, int]) -> dict:
        item, k = job
        r = rag.chat(item["question"], use_cache=False)  # fresh request on purpose
        return {
            "id": item["id"], "question_type": item["question_type"], "repeat": k,
            "question": item["question"], "answer": r["answer"],
            "chat_contexts": r["contexts"], "chat_sources": r["sources"],
            "status": r["status"], "latency_s": r["latency_s"], "error": r["error"],
            "raw": r["raw"],
        }

    with ThreadPoolExecutor(max_workers=args.workers) as pool, REPEATS.open("a", encoding="utf-8") as f:
        for rec in pool.map(one, jobs):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {rec['id']} #{rec['repeat']}: {rec['status']} {rec['latency_s']}s")
    rag.close()
    print(f"Requests used after: {rag.requests_used}")
    print(f"Wrote {REPEATS.relative_to(PROJECT_ROOT)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="ask every test question on both routes (cached)")
    r.add_argument("--limit", type=int, default=0, help="only the first N questions (trial run)")
    r.add_argument("--workers", type=int, default=2, help="parallel requests (max 3, default 2)")
    r.add_argument("--dry-run", action="store_true", help="only count uncached requests")
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("repeats", help="re-ask a stratified subset with fresh requests")
    s.add_argument("--n", type=int, default=15, help="number of questions (default 15)")
    s.add_argument("--times", type=int, default=3, help="fresh repeats per question (default 3)")
    s.add_argument("--seed", type=int, default=SEED)
    s.add_argument("--workers", type=int, default=2, help="parallel requests (max 3, default 2)")
    s.add_argument("--dry-run", action="store_true", help="only count the requests needed")
    s.set_defaults(func=cmd_repeats)

    args = p.parse_args()
    if args.workers > 3:
        sys.exit("--workers must be at most 3 (endpoint rule).")
    args.func(args)


if __name__ == "__main__":
    main()
