"""
Step 7: Ragas evaluation of the collected endpoint responses.

Scores the answers and contexts already saved in data/raw/responses.jsonl with
Ragas, using the Lehmus models as judges. Sends NO requests to the RAG endpoint.

    python src/ragas_eval.py run --judge fast --limit 5   # trial run with the small model
    python src/ragas_eval.py run --judge judge            # full run with the main judge
    python src/ragas_eval.py agree                        # second judge on a 20-question subset
    python src/ragas_eval.py spotcheck                    # export 10 verdicts for hand checking
    python src/ragas_eval.py report                       # offline: data/meta/ragas_report.md

`run` and `agree` need the Lehmus models (university network / VPN); `spotcheck`
and `report` are offline.

Outputs (data/eval/):
    scores_<judge>_<metric>.csv   one row per question: id, question_type, is_refusal, score
                                  (empty score = failed judgment / NaN)
    run_meta.json                 model names and settings used per judge
    agreement_subset.json         ids of the judge-agreement subset
    spot_check.json               10 verdicts with fields for the hand check
    llm_cache/<judge>/            Ragas disk cache of judge calls (not committed)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import statistics as st
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import ANSWERABLE, TYPES, refusal_kind  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TESTSET = ROOT / "data" / "testset.json"
RESPONSES = ROOT / "data" / "raw" / "responses.jsonl"
EVAL = ROOT / "data" / "eval"
LLM_CACHE = EVAL / "llm_cache"
RUN_META = EVAL / "run_meta.json"
SUBSET = EVAL / "agreement_subset.json"
SPOT = EVAL / "spot_check.json"
REPORT = ROOT / "data" / "meta" / "ragas_report.md"

SEED = 42
JUDGES = {"judge": "JUDGE_MODEL", "fast": "FAST_MODEL"}
MAIN_JUDGE = "judge"

# metric key -> (question types it is run on, short description)
REF_TYPES = set(ANSWERABLE)
METRICS: dict[str, tuple[set[str], str]] = {
    "faithfulness": (set(TYPES), "answer supported by the retrieved contexts"),
    "answer_relevancy": (set(TYPES), "answer addresses the question"),
    "context_precision": (REF_TYPES, "relevant chunks ranked high (vs. reference)"),
    "context_recall": (REF_TYPES, "reference claims covered by the retrieved chunks"),
    "factual_correctness": (REF_TYPES | {"false_premise"}, "answer vs. reference answer (F1 over claims)"),
}
METRIC_ORDER = list(METRICS)


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def load_rows() -> list[dict]:
    """Test-set items joined with their collected chat responses."""
    items = json.loads(TESTSET.read_text(encoding="utf-8"))
    resp = {}
    for line in filter(str.strip, RESPONSES.read_text(encoding="utf-8").split("\n")):
        r = json.loads(line)
        resp[r["id"]] = r
    rows = []
    for it in items:
        r = resp.get(it["id"])
        if r is None or r.get("answer") is None:
            print(f"WARNING: no collected answer for {it['id']}; skipped (run collect.py run)")
            continue
        rows.append({
            "id": it["id"],
            "question_type": it["question_type"],
            "question": it["question"],
            "answer": r["answer"],
            "contexts": r.get("chat_contexts") or [],
            "reference": it.get("reference_answer") or "",
            "reference_contexts": it.get("reference_contexts") or [],
            "source_documents": it.get("source_documents") or [],
            "is_refusal": refusal_kind(r["answer"]) is not None,
        })
    return rows


def scores_path(judge: str, metric: str) -> Path:
    return EVAL / f"scores_{judge}_{metric}.csv"


def read_scores(judge: str, metric: str) -> dict[str, dict]:
    p = scores_path(judge, metric)
    if not p.exists():
        return {}
    out = {}
    with p.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            r["score"] = float(r["score"]) if r["score"] not in ("", "nan", "NaN") else None
            r["is_refusal"] = r["is_refusal"] == "True"
            out[r["id"]] = r
    return out


def write_scores(judge: str, metric: str, rows: dict[str, dict], order: list[str]) -> None:
    EVAL.mkdir(parents=True, exist_ok=True)
    with scores_path(judge, metric).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "question_type", "is_refusal", "score"])
        w.writeheader()
        for qid in sorted(rows, key=lambda q: order.index(q) if q in order else 10**6):
            r = rows[qid]
            s = r["score"]
            w.writerow({"id": qid, "question_type": r["question_type"], "is_refusal": r["is_refusal"],
                        "score": "" if s is None else f"{s:.4f}"})


def applicable(rows: list[dict], metric: str) -> list[dict]:
    types = METRICS[metric][0]
    return [r for r in rows if r["question_type"] in types]


def pick_subset(rows: list[dict], n: int, seed: int) -> list[str]:
    """Stratified pick: round-robin over all question types, seeded order within each."""
    rng = random.Random(seed)
    by_type: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        by_type[r["question_type"]].append(r["id"])
    for v in by_type.values():
        v.sort()
        rng.shuffle(v)
    picked: list[str] = []
    while len(picked) < n and any(by_type.values()):
        for t in TYPES:
            if by_type[t] and len(picked) < n:
                picked.append(by_type[t].pop())
    return picked


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

def make_metric(metric: str, llm, emb):
    from ragas.metrics import (FactualCorrectness, Faithfulness, LLMContextPrecisionWithReference,
                               LLMContextRecall, ResponseRelevancy)
    if metric == "faithfulness":
        return Faithfulness(llm=llm)
    if metric == "answer_relevancy":
        return ResponseRelevancy(llm=llm, embeddings=emb)
    if metric == "context_precision":
        return LLMContextPrecisionWithReference(llm=llm)
    if metric == "context_recall":
        return LLMContextRecall(llm=llm)
    if metric == "factual_correctness":
        return FactualCorrectness(llm=llm, mode="f1")
    raise ValueError(metric)


def judge_models(judge: str, max_tokens: int, timeout: int):
    from lehmus import lehmus_models
    return lehmus_models(JUDGES[judge], LLM_CACHE / judge, temperature=0.0,
                         max_tokens=max_tokens, timeout=timeout)


def save_meta(judge: str, args: argparse.Namespace) -> None:
    meta = json.loads(RUN_META.read_text(encoding="utf-8")) if RUN_META.exists() else {}
    meta[judge] = {
        "model": os.environ.get(JUDGES[judge], "?"),
        "embedding_model": os.environ.get("EMBED_MODEL", "?"),
        "temperature": 0.0, "max_tokens": args.max_tokens, "timeout_s": args.timeout,
        "max_workers": args.workers, "updated": datetime.now().isoformat(timespec="seconds"),
    }
    EVAL.mkdir(parents=True, exist_ok=True)
    RUN_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def run_judge(judge: str, metrics: list[str], ids: list[str] | None, args: argparse.Namespace) -> None:
    """Score the selected questions for each metric; only missing (or forced / NaN-retry)
    questions are sent to the judge. Results are merged into the per-metric CSV."""
    from ragas import EvaluationDataset, RunConfig, evaluate

    rows = load_rows()
    order = [r["id"] for r in rows]
    if ids is not None:
        wanted = set(ids)
        rows = [r for r in rows if r["id"] in wanted]
    if args.limit:
        rows = rows[: args.limit]

    llm = emb = None
    for metric in metrics:
        existing = read_scores(judge, metric)
        todo = [r for r in applicable(rows, metric)
                if args.force or r["id"] not in existing
                or (args.retry_nan and existing[r["id"]]["score"] is None)]
        print(f"[{judge}] {metric}: {len(applicable(rows, metric))} applicable, {len(todo)} to score")
        if not todo:
            continue
        if llm is None:
            llm, emb = judge_models(judge, args.max_tokens, args.timeout)
            save_meta(judge, args)
        ds = EvaluationDataset.from_list([{
            "user_input": r["question"], "response": r["answer"],
            "retrieved_contexts": r["contexts"], "reference": r["reference"],
        } for r in todo])
        m = make_metric(metric, llm, emb)
        res = evaluate(ds, metrics=[m], llm=llm, embeddings=emb, raise_exceptions=False,
                       run_config=RunConfig(max_workers=args.workers, timeout=args.timeout, max_retries=3),
                       show_progress=True)
        df = res.to_pandas()
        # FactualCorrectness names its column e.g. "factual_correctness(mode=f1)"
        col = m.name if m.name in df.columns else next(c for c in df.columns if c.startswith(m.name))
        for r, s in zip(todo, df[col].tolist()):
            s = None if s is None or (isinstance(s, float) and math.isnan(s)) else float(s)
            existing[r["id"]] = {"id": r["id"], "question_type": r["question_type"],
                                 "is_refusal": r["is_refusal"], "score": s}
        write_scores(judge, metric, existing, order)
        sc = [existing[r["id"]]["score"] for r in todo]
        ok = [s for s in sc if s is not None]
        print(f"[{judge}] {metric}: scored {len(ok)}/{len(sc)}, failed (NaN) {len(sc) - len(ok)}"
              + (f", mean {st.mean(ok):.3f}" if ok else ""))


def cmd_run(args: argparse.Namespace) -> None:
    ids = [i.strip() for i in args.ids.split(",")] if args.ids else None
    run_judge(args.judge, args.metrics or METRIC_ORDER, ids, args)


def cmd_agree(args: argparse.Namespace) -> None:
    rows = load_rows()
    if SUBSET.exists() and not args.force_subset:
        ids = json.loads(SUBSET.read_text(encoding="utf-8"))["ids"]
    else:
        ids = pick_subset(rows, args.n, args.seed)
        EVAL.mkdir(parents=True, exist_ok=True)
        SUBSET.write_text(json.dumps({"seed": args.seed, "n": len(ids), "ids": ids}, indent=2), encoding="utf-8")
    print(f"Agreement subset: {len(ids)} questions")
    args.limit = None
    for judge in (MAIN_JUDGE, "fast"):   # main judge first (no-op if the full run is done)
        run_judge(judge, args.metrics or METRIC_ORDER, ids, args)
    for line in agreement_lines(ids):
        print(line)


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------

def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None
    from scipy.stats import spearmanr
    rho = spearmanr(x, y).statistic
    return None if rho is None or math.isnan(rho) else float(rho)


def agreement_lines(ids: list[str]) -> list[str]:
    L = ["| Metric | n (both scored) | Mean main judge | Mean fast judge | Mean abs. diff | Spearman | Agreement (≥0.5) |",
         "|---|---|---|---|---|---|---|"]
    for metric in METRIC_ORDER:
        a, b = read_scores(MAIN_JUDGE, metric), read_scores("fast", metric)
        pairs = [(a[i]["score"], b[i]["score"]) for i in ids
                 if i in a and i in b and a[i]["score"] is not None and b[i]["score"] is not None]
        if not pairs:
            L.append(f"| {metric} | 0 | – | – | – | – | – |")
            continue
        x, y = [p[0] for p in pairs], [p[1] for p in pairs]
        mad = st.mean(abs(p - q) for p, q in pairs)
        agree = sum((p >= 0.5) == (q >= 0.5) for p, q in pairs) / len(pairs)
        rho = spearman(x, y)
        L.append(f"| {metric} | {len(pairs)} | {st.mean(x):.2f} | {st.mean(y):.2f} | {mad:.2f} | "
                 f"{'–' if rho is None else f'{rho:.2f}'} | {agree:.0%} |")
    return L


def fmt(xs: list[float]) -> str:
    return f"{st.mean(xs):.2f} ({len(xs)})" if xs else "–"


# ---------------------------------------------------------------------------
# spot check
# ---------------------------------------------------------------------------

SPOT_METRICS = ["faithfulness", "factual_correctness", "context_recall", "faithfulness", "factual_correctness"]


def cmd_spotcheck(args: argparse.Namespace) -> None:
    if SPOT.exists() and not args.force:
        print(f"{SPOT.relative_to(ROOT)} exists (it may hold your verdicts); use --force to overwrite.")
        return
    rows = {r["id"]: r for r in load_rows()}
    rng = random.Random(args.seed)
    picked: list[tuple[str, str]] = []
    used_ids: set[str] = set()
    # one low and one high score per slot, alternating metrics, avoiding repeated questions
    for k in range(args.n):
        metric = SPOT_METRICS[(k // 2) % len(SPOT_METRICS)]
        sc = [s for s in read_scores(MAIN_JUDGE, metric).values() if s["score"] is not None and s["id"] not in used_ids]
        if not sc:
            continue
        sc.sort(key=lambda s: (s["score"], rng.random()))
        third = max(1, len(sc) // 3)
        pool = sc[:third] if k % 2 == 0 else sc[-third:]
        # prefer question types not picked yet
        seen_types = {rows[i]["question_type"] for _, i in picked}
        fresh = [s for s in pool if s["question_type"] not in seen_types] or pool
        choice = rng.choice(fresh)
        picked.append((metric, choice["id"]))
        used_ids.add(choice["id"])

    out = []
    for metric, qid in picked:
        r = rows[qid]
        out.append({
            "id": qid, "question_type": r["question_type"], "metric": metric,
            "judge_score": read_scores(MAIN_JUDGE, metric)[qid]["score"],
            "question": r["question"], "answer": r["answer"], "reference": r["reference"],
            "source_documents": r["source_documents"], "retrieved_contexts": r["contexts"],
            "human_verdict": "", "note": "",
        })
    SPOT.write_text(json.dumps({
        "instructions": ("For each item, read the answer, the retrieved contexts and the source paper, "
                         "and decide whether the judge's score is right. human_verdict: 'agree' (score is "
                         "about right), 'partly' (right direction, off by a lot) or 'disagree' (wrong). "
                         "Add a one-line reason in note."),
        "items": out}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(out)} verdicts to {SPOT.relative_to(ROOT)}: "
          + ", ".join(f"{i['id']}/{i['metric']}={i['judge_score']:.2f}" for i in out))


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

EXCLUDED = [
    ("Noise Sensitivity", "Optional; needs one judgment per claim per chunk, so it is expensive with "
     "open-weight judges. Faithfulness and the refusal analysis already cover robustness to irrelevant context."),
    ("Topic Adherence, Tool Call Accuracy, Agent Goal Accuracy (multi-turn / agent metrics)",
     "The system is single-turn and uses no tools."),
    ("SQL and summarization metrics", "Wrong task: the system answers questions, it does not write SQL or summaries."),
    ("BLEU / ROUGE / exact match", "Answers are free-form text; string overlap with the reference says little about correctness."),
    ("Context Entities Recall, non-LLM context precision/recall", "Need exact reference chunks from the index, which a black-box test cannot know."),
]

WHY = {
    "faithfulness": "Core hallucination check: is every claim in the answer supported by what was retrieved?",
    "answer_relevancy": "Does the answer address the question? Penalises refusals, so refused answers are reported separately.",
    "context_precision": "Are the relevant chunks ranked high among the 5 retrieved?",
    "context_recall": "Did retrieval find what the reference needs? Separates retrieval failures from generation failures.",
    "factual_correctness": "End-to-end correctness of the answer against the reference answer.",
}
RAGAS_NAME = {
    "faithfulness": "Faithfulness", "answer_relevancy": "ResponseRelevancy",
    "context_precision": "LLMContextPrecisionWithReference", "context_recall": "LLMContextRecall",
    "factual_correctness": "FactualCorrectness (F1)",
}


def cmd_report(args: argparse.Namespace) -> None:
    rows = load_rows()
    by_id = {r["id"]: r for r in rows}
    meta = json.loads(RUN_META.read_text(encoding="utf-8")) if RUN_META.exists() else {}
    main = {m: read_scores(MAIN_JUDGE, m) for m in METRIC_ORDER}
    fast = {m: read_scores("fast", m) for m in METRIC_ORDER}
    if not any(main.values()):
        print("No main-judge scores yet; run `python src/ragas_eval.py run --judge judge` first.")
    L: list[str] = []
    w = L.append

    def vals(scores: dict, pred=lambda r: True) -> list[float]:
        return [s["score"] for i, s in scores.items() if s["score"] is not None and i in by_id and pred(by_id[i])]

    w("# Ragas evaluation report")
    w("")
    w(f"Generated {datetime.now():%Y-%m-%d %H:%M} by `python src/ragas_eval.py report` from `data/eval/`. "
      "No endpoint requests: the scores are computed from the saved responses in `data/raw/responses.jsonl`.")
    w("")
    for j, label in ((MAIN_JUDGE, "Main judge"), ("fast", "Second judge")):
        if j in meta:
            mj = meta[j]
            w(f"- **{label}:** `{mj['model']}` (temperature {mj['temperature']}, max_tokens {mj['max_tokens']}, "
              f"{mj['max_workers']} workers); embeddings `{mj['embedding_model']}`.")
    w("- Contexts are the 5 chunks returned with the chat answer (`chat_contexts`), i.e. what the generator actually saw.")
    w("")

    w("## 1. Metric selection")
    w("")
    w("| Metric (Ragas class) | Used | Question types | Why |")
    w("|---|---|---|---|")
    for m in METRIC_ORDER:
        types = METRICS[m][0]
        tdesc = "all" if types == set(TYPES) else ", ".join(t for t in TYPES if t in types)
        w(f"| {RAGAS_NAME[m]} | yes | {tdesc} | {WHY[m]} |")
    for name, why in EXCLUDED:
        w(f"| {name} | no | – | {why} |")
    w("")
    w("Reference-based metrics are not run on unanswerable questions: there is no relevant passage to retrieve, "
      "and the expected behaviour (a refusal) is measured in `response_report.md`.")
    w("")

    w("## 2. Failed judgments (NaN)")
    w("")
    w("| Metric | Main judge: failed / run | Second judge: failed / run |")
    w("|---|---|---|")
    for m in METRIC_ORDER:
        cells = []
        for sc in (main[m], fast[m]):
            n = len(sc)
            nan = sum(s["score"] is None for s in sc.values())
            cells.append(f"{nan} / {n}" + (f" ({nan / n:.0%})" if n else ""))
        w(f"| {m} | {cells[0]} | {cells[1]} |")
    w("")

    w("## 3. Scores by question type (main judge)")
    w("")
    w("Mean score, with the number of scored questions in brackets. Failed judgments are excluded.")
    w("")
    w("| Question type | " + " | ".join(METRIC_ORDER) + " |")
    w("|---|" + "---|" * len(METRIC_ORDER))
    for t in TYPES:
        w(f"| {t} | " + " | ".join(fmt(vals(main[m], lambda r, t=t: r["question_type"] == t)) for m in METRIC_ORDER) + " |")
    w("| **all answerable** | " + " | ".join(fmt(vals(main[m], lambda r: r["question_type"] in ANSWERABLE)) for m in METRIC_ORDER) + " |")
    w("| **overall** | " + " | ".join(fmt(vals(main[m])) for m in METRIC_ORDER) + " |")
    w("")
    w("Median per metric (all scored questions): " + ", ".join(
        f"{m} {st.median(v):.2f}" for m in METRIC_ORDER if (v := vals(main[m]))) + ".")
    w("")

    w("## 4. Refused vs. answered")
    w("")
    w("Refusals are detected with the same rule as `analyze.py` (full \"I don't know\" or a partial \"does not provide\").")
    w("")
    w("| Group | n | faithfulness | answer_relevancy | factual_correctness |")
    w("|---|---|---|---|---|")
    groups = [
        ("answerable, answered", lambda r: r["question_type"] in ANSWERABLE and not r["is_refusal"]),
        ("answerable, refused", lambda r: r["question_type"] in ANSWERABLE and r["is_refusal"]),
        ("unanswerable, refused", lambda r: r["question_type"] == "unanswerable" and r["is_refusal"]),
        ("unanswerable, answered", lambda r: r["question_type"] == "unanswerable" and not r["is_refusal"]),
        ("false premise", lambda r: r["question_type"] == "false_premise"),
    ]
    for name, pred in groups:
        n = sum(pred(r) for r in rows)
        w(f"| {name} | {n} | " + " | ".join(fmt(vals(main[m], pred)) for m in
                                           ("faithfulness", "answer_relevancy", "factual_correctness")) + " |")
    w("")
    w("A low answer_relevancy on a correct refusal is expected (Ragas scores noncommittal answers as 0), so the "
      "overall relevancy mean should be read from the \"answered\" rows. The same holds for faithfulness: a bare "
      "\"I don't know\" contains no supported claims and scores near 0, although it is not a hallucination. "
      "Faithfulness of answered questions only (all types): "
      + fmt(vals(main["faithfulness"], lambda r: not r["is_refusal"])) + ".")
    w("")

    w("## 5. Retrieval vs. generation failures (answerable questions, main judge)")
    w("")
    rec, fc = main["context_recall"], main["factual_correctness"]
    quad = defaultdict(list)
    for i, r in by_id.items():
        if r["question_type"] in ANSWERABLE and i in rec and i in fc and rec[i]["score"] is not None and fc[i]["score"] is not None:
            quad[(rec[i]["score"] >= 0.5, fc[i]["score"] >= 0.5)].append(i)
    w("| | factual_correctness ≥ 0.5 | factual_correctness < 0.5 |")
    w("|---|---|---|")
    w(f"| **context_recall ≥ 0.5** | {len(quad[(True, True)])} (works) | {len(quad[(True, False)])} (generation failure) |")
    w(f"| **context_recall < 0.5** | {len(quad[(False, True)])} (answered without the evidence) | {len(quad[(False, False)])} (retrieval failure) |")
    w("")
    if quad[(True, False)]:
        w(f"Generation failures: {', '.join(sorted(quad[(True, False)]))}.")
    if quad[(False, False)]:
        w(f"Retrieval failures: {', '.join(sorted(quad[(False, False)]))}.")
    w("")

    w("## 6. Judge validation")
    w("")
    w("### 6.1 Agreement between the two judges")
    w("")
    if SUBSET.exists():
        ids = json.loads(SUBSET.read_text(encoding="utf-8"))["ids"]
        w(f"Stratified subset of {len(ids)} questions (round-robin over question types, seed {SEED}): {', '.join(ids)}.")
        w("")
        L.extend(agreement_lines(ids))
        w("")
        w("Agreement = both judges on the same side of 0.5.")
    else:
        w("Not run yet (`python src/ragas_eval.py agree`).")
    w("")
    w("### 6.2 Hand spot-check of the main judge")
    w("")
    if SPOT.exists():
        items = json.loads(SPOT.read_text(encoding="utf-8"))["items"]
        done = [i for i in items if i.get("human_verdict")]
        if done:
            cnt = defaultdict(int)
            for i in done:
                cnt[i["human_verdict"].strip().lower()] += 1
            w(f"{len(done)}/{len(items)} verdicts checked against the source paper: "
              + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items())) + ".")
            w("")
            w("| id | type | metric | judge score | verdict | note |")
            w("|---|---|---|---|---|---|")
            for i in done:
                w(f"| {i['id']} | {i['question_type']} | {i['metric']} | {i['judge_score']:.2f} | "
                  f"{i['human_verdict']} | {i.get('note', '').replace('|', '/')} |")
        else:
            w(f"{len(items)} verdicts exported to `data/eval/spot_check.json`; none filled in yet.")
    else:
        w("Not exported yet (`python src/ragas_eval.py spotcheck`).")
    w("")

    w("## 7. Lowest-scoring questions (main judge)")
    w("")
    for m in ("faithfulness", "factual_correctness", "context_recall"):
        sc = sorted((s for s in main[m].values() if s["score"] is not None), key=lambda s: s["score"])[:5]
        if sc:
            w(f"- **{m}:** " + ", ".join(f"{s['id']} ({s['question_type']}, {s['score']:.2f})" for s in sc))
    w("")

    REPORT.write_text("\n".join(L), encoding="utf-8")
    print(f"Wrote {REPORT.relative_to(ROOT)}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def add_judge_opts(p: argparse.ArgumentParser) -> None:
    p.add_argument("--metrics", nargs="+", choices=METRIC_ORDER, help="metrics to run (default: all)")
    p.add_argument("--workers", type=int, default=4, help="parallel judge calls (default 4)")
    p.add_argument("--max-tokens", type=int, default=8192,
                   help="max output tokens per judge call (default 8192; gpt-oss spends tokens on reasoning)")
    p.add_argument("--timeout", type=int, default=300, help="seconds per judge call (default 300)")
    p.add_argument("--force", action="store_true", help="re-score questions that already have a score")
    p.add_argument("--retry-nan", action="store_true", help="re-score only questions whose judgment failed (NaN)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="score the responses with one judge (Lehmus VPN)")
    r.add_argument("--judge", choices=list(JUDGES), default=MAIN_JUDGE,
                   help="'judge' = JUDGE_MODEL (main), 'fast' = FAST_MODEL (default: judge)")
    r.add_argument("--ids", help="comma-separated question ids to score (default: all)")
    r.add_argument("--limit", type=int, help="score only the first N questions (trial run)")
    add_judge_opts(r)
    r.set_defaults(func=cmd_run)

    a = sub.add_parser("agree", help="both judges on a stratified subset + agreement table (Lehmus VPN)")
    a.add_argument("--n", type=int, default=20, help="subset size (default 20)")
    a.add_argument("--seed", type=int, default=SEED, help=f"subset seed (default {SEED})")
    a.add_argument("--force-subset", action="store_true", help="re-draw the subset even if it exists")
    add_judge_opts(a)
    a.set_defaults(func=cmd_agree)

    s = sub.add_parser("spotcheck", help="export main-judge verdicts for a hand check (offline)")
    s.add_argument("--n", type=int, default=10, help="number of verdicts (default 10)")
    s.add_argument("--seed", type=int, default=SEED, help=f"seed (default {SEED})")
    s.add_argument("--force", action="store_true", help="overwrite an existing spot_check.json")
    s.set_defaults(func=cmd_spotcheck)

    p = sub.add_parser("report", help="write data/meta/ragas_report.md (offline)")
    p.set_defaults(func=cmd_report)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
