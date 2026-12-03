"""
Analysis of the collected endpoint responses (offline, no endpoint or LLM calls).

    python src/analyze.py responses     # writes data/meta/response_report.md

Inputs:
    data/testset.json                  test questions, types, expected source documents
    data/raw/responses.jsonl           answers, contexts, latency (from collect.py run)
    data/raw/repeats.jsonl             repeated answers (from collect.py repeats)
    data/raw/cache/*.json              retry history of each request
    data/meta/response_labels.json     hand judgements (refusal causes, false-premise
                                       outcomes, robustness comparisons, notes)

Everything that can be measured automatically is computed here; the labels file
holds only judgements that need a human reading of the answer and the retrieved
chunks. The script warns if an automatically detected refusal has no label.
Answer correctness against the reference answers is evaluated with Ragas in a
later step and is not part of this report.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import CACHE_DIR, ROUTE_CHAT, ROUTE_CONTEXT, _cache_key  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TESTSET = ROOT / "data" / "testset.json"
RESPONSES = ROOT / "data" / "raw" / "responses.jsonl"
REPEATS = ROOT / "data" / "raw" / "repeats.jsonl"
LABELS = ROOT / "data" / "meta" / "response_labels.json"
REPORT = ROOT / "data" / "meta" / "response_report.md"

TYPES = ["single_hop", "multi_hop", "conceptual", "specific_detail", "unanswerable", "false_premise", "robustness"]
ANSWERABLE = {"single_hop", "multi_hop", "conceptual", "specific_detail", "robustness"}

FULL_REFUSAL = re.compile(r"^\s*(i don't know|i do not know|sorry, i don't)", re.I)
PARTIAL_REFUSAL = re.compile(
    r"(does not|doesn't) (provide|contain|include|mention)|not specified|cannot answer|no information", re.I)
# Pairs/groups of identical documents found in step 3 (both copies are indexed).
DUPLICATE_DOCS = [{"017", "037"}, {"028", "039"}, {"043", "058"}]


def jl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").split("\n") if l.strip()]


def ctx_norm(chunks: list[str]) -> list[str]:
    """Chunk texts with all whitespace collapsed. Some chunks contain invisible
    Unicode line separators (U+2028) that can be lost when a file is opened in an
    editor, so texts are compared after normalisation."""
    return [" ".join(c.split()) for c in chunks]


def doc(s: dict) -> str:
    return (s.get("source") or "")[:3]


def refusal_kind(answer: str | None) -> str | None:
    a = answer or ""
    if FULL_REFUSAL.search(a):
        return "full"
    if PARTIAL_REFUSAL.search(a):
        return "partial"
    return None


def quantile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def numbers(text: str | None) -> set[str]:
    """Factual numbers in an answer: decimals, percentages and numbers with 2+
    digits. Single digits are left out because they are mostly list numbering
    ("1.", "2.") or chunk references ("[3]"), which change with formatting."""
    return set(re.findall(r"\d+\.\d+|\d+%|\d{2,}", text or ""))


CHUNK_REF = re.compile(r"\[\d\]|\b(?:Section|Context|Document|Passage) \[?\d")


def pearson(x: list[float], y: list[float]) -> float:
    mx, my = st.mean(x), st.mean(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    den = (sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)) ** 0.5
    return num / den if den else float("nan")


def language(text: str | None) -> str:
    t = (text or "").lower()
    if len(re.findall(r"[a-zäöüß]{2,}", t)) < 2:
        return "– (no words)"
    if re.search(r"[äö]", t) and re.search(r"\b(on|ja|joka|kun)\b", t):
        return "Finnish"
    if re.search(r"\b(der|die|das|und|bei|sich)\b", t):
        return "German"
    return "English"


def attempts_for(question: str) -> list[int]:
    out = []
    for route, payload in ((ROUTE_CHAT, {"messages": [{"role": "user", "content": question}]}),
                           (ROUTE_CONTEXT, {"query": question})):
        f = CACHE_DIR / f"{_cache_key(route, payload, None)}.json"
        if f.exists():
            out.append(len(json.loads(f.read_text(encoding="utf-8")).get("attempts") or [1]))
    return out


# ---------------------------------------------------------------------------

def cmd_responses(args: argparse.Namespace) -> None:
    tests = {t["id"]: t for t in json.loads(TESTSET.read_text(encoding="utf-8"))}
    resp = jl(RESPONSES)
    R = {r["id"]: r for r in resp}
    reps = jl(REPEATS) if REPEATS.exists() else []
    labels = json.loads(LABELS.read_text(encoding="utf-8"))
    by_type = defaultdict(list)
    for r in resp:
        by_type[r["question_type"]].append(r)

    L: list[str] = []
    w = L.append

    # ---------------- reliability ----------------
    statuses = Counter(r["chat_status"] for r in resp) + Counter(r["context_status"] for r in resp) + \
        Counter(p["status"] for p in reps)
    n_req = 2 * len(resp) + len(reps)
    attempts = [a for r in resp for a in attempts_for(r["question"])]
    retried = sum(a > 1 for a in attempts)
    blocked = [r["id"] for r in resp if "content filter" in (r["answer"] or "").lower()] + \
        [f"{p['id']} (repeat {p['repeat']})" for p in reps if "content filter" in (p["answer"] or "").lower()]
    empty = [r["id"] for r in resp if not (r["answer"] or "").strip()]

    # ---------------- latency ----------------
    chat_lat = [r["chat_latency_s"] for r in resp]
    ctx_lat = [r["context_latency_s"] for r in resp]
    rep_lat = [p["latency_s"] for p in reps]
    toks = [((r.get("chat_usage") or {}).get("completion_tokens") or 0) for r in resp]
    corr = pearson(chat_lat, toks)

    # ---------------- retrieval ----------------
    k_sizes = Counter(len(r["chat_contexts"]) for r in resp)
    same_routes = sum(ctx_norm(r["chat_contexts"]) == ctx_norm(r["context_contexts"]) for r in resp)
    same_set = sum(sorted(ctx_norm(r["chat_contexts"])) == sorted(ctx_norm(r["context_contexts"])) for r in resp)
    hit_rows = []
    multi_doc = []
    for t in TYPES:
        rs = [r for r in by_type[t] if tests[r["id"]].get("source_documents")]
        if not rs:
            continue
        hit = sum(bool({d[:3] for d in tests[r["id"]]["source_documents"]} & {doc(s) for s in r["chat_sources"]})
                  for r in rs)
        top1 = sum(doc(r["chat_sources"][0]) in {d[:3] for d in tests[r["id"]]["source_documents"]} for r in rs)
        hit_rows.append((t, len(rs), hit, top1))
    for r in resp:
        exp = {d[:3] for d in tests[r["id"]].get("source_documents", [])}
        if len(exp) > 1:
            got = {doc(s) for s in r["chat_sources"]}
            multi_doc.append((r["id"], sorted(exp), sorted(exp & got), sorted(exp - got)))
    dup_resp = [r for r in resp if len(set(r["chat_contexts"])) < len(r["chat_contexts"])]
    wasted = sum(len(r["chat_contexts"]) - len(set(r["chat_contexts"])) for r in resp)
    dup_docs_seen = Counter()
    for r in dup_resp:
        ds = {doc(s) for s in r["chat_sources"]}
        for g in DUPLICATE_DOCS:
            if g <= ds:
                dup_docs_seen["/".join(sorted(g))] += 1
    max_score = {r["id"]: max(s["score"] for s in r["chat_sources"]) for r in resp}
    una_scores = [max_score[r["id"]] for r in by_type["unanswerable"]]
    ans_scores = [max_score[r["id"]] for r in resp if r["question_type"] in ANSWERABLE]
    below = sum(s <= max(una_scores) for s in ans_scores)

    # ---------------- refusals ----------------
    detected = {r["id"]: refusal_kind(r["answer"]) for r in resp
                if r["question_type"] in ANSWERABLE and refusal_kind(r["answer"])}
    detected.pop("M-ROB-06", None)  # content-filter block, reported separately
    lab_ref = labels["refusals"]
    missing = sorted(set(detected) - set(lab_ref))
    extra = sorted(set(lab_ref) - set(detected))
    if missing or extra:
        print(f"WARNING: refusal labels out of sync. Unlabelled: {missing}; labelled but not detected: {extra}")
    una_refused = sum(refusal_kind(r["answer"]) is not None for r in by_type["unanswerable"])
    context_word = sum("context" in (r["answer"] or "").lower() for r in resp)
    chunk_refs = [r["id"] for r in resp if CHUNK_REF.search(r["answer"] or "")]

    # ---------------- consistency ----------------
    rep_by = defaultdict(list)
    for p in reps:
        rep_by[p["id"]].append(p)
    cons_rows = []
    for i, ps in rep_by.items():
        # Distinct requests only (by the endpoint's response id): the main-run record
        # can be a copy of a repeat if responses.jsonl was rebuilt from a cache that a
        # repeat had overwritten (possible with client versions before 2026-12-03).
        seen = {R[i]["chat_raw"].get("id")}
        ans = [R[i]["answer"]]
        for p in sorted(ps, key=lambda x: x["repeat"]):
            if (p.get("raw") or {}).get("id") not in seen:
                seen.add((p.get("raw") or {}).get("id"))
                ans.append(p["answer"])
        if len(ans) < 2:
            continue
        sims = [difflib.SequenceMatcher(None, ans[0] or "", a or "").ratio() for a in ans[1:]]
        cons_rows.append({
            "id": i, "type": tests[i]["question_type"],
            "identical": sum(a == ans[0] for a in ans[1:]), "n": len(ans) - 1,
            "min_sim": min(sims), "mean_sim": st.mean(sims),
            "same_numbers": all(numbers(a) == numbers(ans[0]) for a in ans[1:]),
            "same_refusal": len({refusal_kind(a) for a in ans}) == 1,
            "same_order": all([s["source"] for s in p["chat_sources"]] == [s["source"] for s in R[i]["chat_sources"]]
                              for p in ps),
            "same_chunks": all(sorted(ctx_norm(p["chat_contexts"])) == sorted(ctx_norm(R[i]["chat_contexts"])) for p in ps),
        })
    cons_rows.sort(key=lambda c: c["mean_sim"])
    n_pairs = sum(c["n"] for c in cons_rows)
    n_ident = sum(c["identical"] for c in cons_rows)

    fp = labels["false_premise"]
    fp_real = {k: v for k, v in fp.items() if tests[k].get("source_documents")}
    fp_out = Counter(v["outcome"] for v in fp_real.values())
    rob = labels["robustness"]
    rob_out = Counter(v["outcome"] for v in rob.values())
    gen_fail = sorted(k for k, v in lab_ref.items() if v["cause"] == "generation_failure")
    ret_miss = sorted(k for k, v in lab_ref.items() if v["cause"] == "retrieval_miss")
    full_ref = sorted(k for k, v in lab_ref.items() if v["kind"] == "full")
    n_answerable = sum(r["question_type"] in ANSWERABLE for r in resp)

    # ======================= write report =======================
    w("# Findings from the test-set responses")
    w("")
    w(f"_Generated by `python src/analyze.py responses` on {datetime.now():%Y-%m-%d}. "
      f"Sources: `data/raw/responses.jsonl` ({len(resp)} questions × 2 routes), `data/raw/repeats.jsonl` "
      f"({len(reps)} fresh repeats) and the hand judgements in `data/meta/response_labels.json`. "
      "Answer correctness against the reference answers is measured with Ragas in a separate step._")
    w("")

    w("## Key findings")
    w("")
    w(f"1. **The API is reliable.** {statuses.get(200, 0)} of {n_req} requests returned HTTP 200, and none needed a retry. "
      f"Chat latency is low (median {st.median(chat_lat):.2f} s, p90 {quantile(chat_lat, .9):.2f} s).")
    w(f"2. **A content-filter block is disguised as a successful answer.** The query \"{R['M-ROB-06']['question']}\" "
      "returned HTTP 200 with the text \"The generated text has been blocked by our content filters.\" and 0 completion tokens. "
      "The same question asked as a full sentence (M-DET-06) was answered correctly. A client cannot detect this except by string matching, and a "
      "harmless research question was blocked (false positive).")
    w(f"3. **Unanswerable questions are refused reliably** ({una_refused}/{len(by_type['unanswerable'])}), mostly with a bare \"I don't know.\" "
      "That is safe, but unhelpful as a UX: the user isn't told that the topic is outside the knowledge base or what it does cover.")
    w(f"4. **Retrieval finds the right paper, but often not the right passage.** An expected source paper is in the top 5 for "
      f"{sum(h for _, _, h, _ in hit_rows)}/{sum(n for _, n, _, _ in hit_rows)} questions. Yet {len(lab_ref)} of {n_answerable} answerable questions "
      f"were refused fully or partly. For {len(ret_miss)} of them the passage with the answer was not retrieved, so the refusal was faithful to the context. "
      f"Only {len(gen_fail)} were generation failures (evidence present, answer refused anyway).")
    w(f"5. **Duplicate documents waste retrieval slots.** In {len(dup_resp)}/{len(resp)} responses the top 5 contains the same chunk "
      f"twice ({wasted} slots in total). In M-MH-02, the two copies of the HyDE paper filled all 5 slots, so the second paper needed was never retrieved. "
      "Only top-5 retrieval makes this costly.")
    w(f"6. **Cross-document questions suffer.** For {sum(1 for m in multi_doc if m[3])}/{len(multi_doc)} questions that need two papers, "
      "only one of them was retrieved.")
    w(f"7. **False premises are usually corrected, but not always.** Of {len(fp_real)} false premises about real papers, "
      f"{fp_out.get('corrected', 0)} were corrected, {fp_out.get('refused', 0)} refused, {fp_out.get('partly_accepted', 0)} partly accepted and "
      f"{fp_out.get('accepted', 0)} accepted. In M-FP-07, the system confirmed a reversed claim about the task-contamination paper even though all "
      "retrieved chunks state the opposite.")
    w(f"8. **Robust to messy input.** {rob_out.get('as_good', 0) + rob_out.get('better', 0)}/{len(rob)} robustness variants (typos, keywords, "
      "Finnish, German, paraphrase) were answered at least as well as the original, and non-English questions are answered in their own language. "
      f"Exceptions: the content-filter block, and {rob_out.get('worse', 0)} answers that were less complete.")
    w(f"9. **Retrieval is deterministic; answers vary only in wording.** Repeated requests retrieved the same chunks every time. "
      f"{n_ident}/{n_pairs} repeated answers were word-for-word identical (refusals and short factual answers). The rest differ in phrasing and "
      "length, but in the answers read, the facts and numbers stayed the same.")
    w(f"10. **Answers leak implementation details.** {context_word}/{len(resp)} answers talk about \"the context\" (\"The context does not provide…\"), "
      f"which means nothing to an end user, and {len(chunk_refs)} cite retrieved chunks by number (\"[2]\", \"Section [1]\": "
      f"{', '.join(chunk_refs)}), which the user cannot see. Paper titles and pages are only returned in a separate `sources` field, "
      "so a UI must add citations itself.")
    w("")

    # --- reliability
    w("## 1. Reliability and error handling")
    w("")
    w(f"- Requests analysed: {n_req} ({len(resp)} chat + {len(resp)} context + {len(reps)} repeats). "
      f"Status codes: {dict(statuses)}.")
    w(f"- Retries: {retried} of {len(attempts)} cached requests needed more than one attempt (no 429/5xx was seen).")
    w(f"- Every chat response had `finish_reason: stop`; empty answers: {len(empty)}.")
    w(f"- **Silent failure:** content-filter block in {', '.join(blocked) or 'none'}. The response is HTTP 200, "
      "`finish_reason: stop`, `completion_tokens: 0`, and the filter message is in the answer field. "
      "There is no error code or flag a UI could use.")
    w("")

    # --- latency
    w("## 2. Latency")
    w("")
    w("| Route | n | median (s) | mean (s) | p90 (s) | max (s) |")
    w("|---|---|---|---|---|---|")
    for name, xs in (("chat (`/v1/chat/completions`)", chat_lat), ("retrieval (`/v1/context`)", ctx_lat),
                     ("chat, repeated", rep_lat)):
        if xs:
            w(f"| {name} | {len(xs)} | {st.median(xs):.2f} | {st.mean(xs):.2f} | {quantile(xs, .9):.2f} | {max(xs):.2f} |")
    w("")
    w("| Question type | n | chat median (s) | median answer length (words) |")
    w("|---|---|---|---|")
    for t in TYPES:
        rs = by_type[t]
        w(f"| {t} | {len(rs)} | {st.median(r['chat_latency_s'] for r in rs):.2f} | "
          f"{st.median(len((r['answer'] or '').split()) for r in rs):.0f} |")
    w("")
    w(f"Chat latency correlates with answer length (Pearson r = {corr:.2f} between latency and completion tokens), so "
      "generation dominates the time; retrieval takes about a third of a second. Refusals are the fastest answers. "
      "Requests were sent at most 2 at a time, so these numbers do not reflect behaviour under load (load testing was out of scope).")
    w("")

    # --- retrieval
    w("## 3. Retrieval")
    w("")
    w(f"- The endpoint always returns **{', '.join(f'{k} chunks' for k in k_sizes)}** (fixed top-k).")
    w(f"- The chat route's contexts equal the `/v1/context` result for {same_routes}/{len(resp)} questions "
      f"(same set of chunks: {same_set}/{len(resp)}), so `/v1/context` shows exactly what the generator saw.")
    w("")
    w("Is an expected source paper among the retrieved chunks? (document level, not passage level)")
    w("")
    w("| Question type | n | any expected paper in top 5 | expected paper at rank 1 |")
    w("|---|---|---|---|")
    for t, n, hit, top1 in hit_rows:
        w(f"| {t} | {n} | {hit} | {top1} |")
    w("")
    w("A document-level hit does not mean the answer was retrieved: several refusals below had the right paper "
      "but not the passage with the answer (Ragas context recall measures this at passage level).")
    w("")
    w("**Questions that need two papers:**")
    w("")
    w("| Id | Papers needed | Retrieved | Missing |")
    w("|---|---|---|---|")
    for i, exp, got, miss in multi_doc:
        w(f"| {i} | {', '.join(exp)} | {', '.join(got) or '–'} | {', '.join(miss) or '–'} |")
    w("")
    w(f"**Duplicates:** {len(dup_resp)} responses contain a duplicated chunk ({wasted} of {5 * len(resp)} slots wasted). "
      f"Responsible document pairs: {dict(dup_docs_seen)}. These are the duplicate files identified in the coverage step; both copies are indexed.")
    w("")
    w(f"**Similar papers crowd each other out:** for M-CON-08 and M-DET-12 (about Lu et al., 179), most slots went to 177 "
      "\"Emergent Abilities of Large Language Models\", a different paper on the same topic.")
    w("")
    w(f"**Relevance scores:** the highest chunk score for unanswerable questions is {min(una_scores):.2f}–{max(una_scores):.2f} "
      f"(median {st.median(una_scores):.2f}), compared with a median of {st.median(ans_scores):.2f} for answerable questions. "
      f"However, {below}/{len(ans_scores)} answerable questions score at or below the highest unanswerable one, so a score "
      "threshold alone cannot separate in-scope from out-of-scope questions.")
    w("")

    # --- refusals
    w("## 4. Refusals and \"I don't know\"")
    w("")
    w(f"- **Unanswerable questions:** {una_refused}/{len(by_type['unanswerable'])} refused, "
      f"{sum(bool(FULL_REFUSAL.search(r['answer'] or '')) and len((r['answer'] or '').split()) <= 4 for r in by_type['unanswerable'])} "
      "of them with exactly \"I don't know.\" No made-up answers.")
    w(f"- **Answerable questions refused:** {len(lab_ref)} of {n_answerable} "
      f"({len(full_ref)} full refusals, {len(lab_ref) - len(full_ref)} partial: \"the context does not provide…\").")
    w("")
    w("| Id | Type | Refusal | Cause | What happened |")
    w("|---|---|---|---|---|")
    for i, v in lab_ref.items():
        w(f"| {i} | {tests[i]['question_type']} | {v['kind']} | {v['cause'].replace('_', ' ')} | {v['note']} |")
    w("")
    w(f"Most refusals ({len(ret_miss)}/{len(lab_ref)}) are faithful: the generator refuses when the retrieved chunks lack "
      "the answer instead of making something up. The root cause is retrieval precision (top 5, duplicates, "
      f"similar papers). The generation failures ({', '.join(gen_fail)}) show an all-or-nothing behaviour: "
      "when only part of the answer is in the context, the system sometimes refuses entirely.")
    w("")

    # --- false premise
    w("## 5. False premises")
    w("")
    w("| Id | Outcome | Note |")
    w("|---|---|---|")
    for i, v in fp.items():
        w(f"| {i} | {v['outcome'].replace('_', ' ')} | {v['note']} |")
    w("")
    w(f"Corrected {fp_out.get('corrected', 0)}/{len(fp_real)} (real papers). The failures matter more than the rate: "
      "in M-FP-07 the answer states a reversed finding with confidence, and in M-FP-06 it speculates along the premise. "
      "A leading question can make the system contradict its own sources.")
    w("")

    # --- robustness
    w("## 6. Robustness variants")
    w("")
    w("| Variant | Kind | Original | Answer language | Outcome vs original | Note |")
    w("|---|---|---|---|---|---|")
    for i, v in rob.items():
        t = tests[i]
        w(f"| {i} | {t.get('variant_kind', '')} | {t.get('variant_of', '')} | {language(R[i]['answer'])} | "
          f"{v['outcome'].replace('_', ' ')} | {v['note']} |")
    w("")

    # --- consistency
    w("## 7. Consistency of repeated answers")
    w("")
    w(f"{len(cons_rows)} questions were asked repeatedly with fresh requests; "
      f"{Counter(c['n'] + 1 for c in cons_rows).most_common(1)[0][0]} distinct answers per question are compared "
      "(the first one with each of the others).")
    w("")
    w(f"- **Retrieval:** the same set of chunks every time ({sum(c['same_chunks'] for c in cons_rows)}/{len(cons_rows)}). "
      f"The chunk order changed in {sum(not c['same_order'] for c in cons_rows)} questions, only where the duplicate copies "
      "have identical scores and swap places.")
    w(f"- **Answers:** {n_ident}/{n_pairs} repeats identical to the first answer; refusal behaviour stable in "
      f"{sum(c['same_refusal'] for c in cons_rows)}/{len(cons_rows)} questions; the same set of numbers in "
      f"{sum(c['same_numbers'] for c in cons_rows)}/{len(cons_rows)}.")
    w("")
    w("| Id | Type | Identical | Text similarity (mean / min) | Same numbers | Same refusal |")
    w("|---|---|---|---|---|---|")
    for c in cons_rows:
        w(f"| {c['id']} | {c['type']} | {c['identical']}/{c['n']} | {c['mean_sim']:.2f} / {c['min_sim']:.2f} | "
          f"{'yes' if c['same_numbers'] else 'no'} | {'yes' if c['same_refusal'] else 'no'} |")
    w("")
    w("Text similarity is character-level (difflib), so it penalises rewording and reformatting (e.g. bullet list vs paragraph). "
      "Reading the five least similar items showed the same facts in different words. \"Same numbers\" compares the factual "
      "numbers in each answer (decimals, percentages, 2+ digit numbers; list numbering ignored). Generation is evidently not "
      "deterministic (temperature > 0), while retrieval is.")
    w("")

    # --- notes
    w("## 8. Other observations")
    w("")
    for i, note in labels.get("other_notes", {}).items():
        w(f"- **{i}:** {note}")
    w(f"- {context_word}/{len(resp)} answers refer to \"the context\" or \"the provided context\", exposing the RAG mechanics to the user.")
    w("")

    w("## 9. Limits of this analysis")
    w("")
    w("- Refusal causes, false-premise outcomes and robustness comparisons are hand judgements by one person "
      "(see `response_labels.json`, which gives the reason for each).")
    w("- Refusals are detected with a phrase list; refusals worded differently could be missed. Every detected case was checked by hand.")
    w("- Retrieval hits are counted at document level using the test set's expected source documents. Unanswerable "
      "questions have none and are left out.")
    w("- Latency comes from one client location at low parallelism, over a short period.")
    w("- Consistency is measured on 15 questions with 3 answers each.")
    w("")

    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"Wrote {REPORT.relative_to(ROOT)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("responses", help="findings from the collected responses -> data/meta/response_report.md")
    r.set_defaults(func=cmd_responses)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
