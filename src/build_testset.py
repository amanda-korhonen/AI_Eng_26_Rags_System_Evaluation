"""
Step 4: build the evaluation test set.

The test set mixes Ragas-generated questions (single-hop and multi-hop, generated
from a stratified sample of papers and then filtered) with hand-written questions
(conceptual, specific detail, cross-document, unanswerable, false premise and
robustness variants).

None of the sub-commands call the RAG endpoint. `generate` and `critique` use the
Lehmus models (university network / VPN only); everything else is offline.

Sub-commands (run in this order):

    python src/build_testset.py sample      # pick 20 papers (stratified), chunk them
    python src/build_testset.py generate    # Ragas TestsetGenerator (FAST_MODEL)
    python src/build_testset.py critique    # LLM critique of generated items (JUDGE_MODEL)
    python src/build_testset.py assemble    # apply hand review + merge manual items

Intermediate files live in data/testset_build/:
    sample.csv              the sampled papers and why they were chosen
    chunks.jsonl            the chunks given to Ragas (with document + position)
    ragas_raw.json          raw TestsetGenerator output (with source mapping)
    critique.jsonl          JUDGE_MODEL verdict per generated item (cached)
    review.json             hand-review decisions (keep/drop/edit + reason)
    manual_questions.json   hand-written questions
The final set is written to data/testset.json and summarised in
data/meta/testset_summary.md.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

META = PROJECT_ROOT / "data" / "meta"
TEXT_DIR = META / "text"
INVENTORY = META / "inventory.csv"
COVERAGE = PROJECT_ROOT / "data" / "raw" / "coverage_results.jsonl"
BUILD = PROJECT_ROOT / "data" / "testset_build"
SAMPLE_CSV = BUILD / "sample.csv"
CHUNKS = BUILD / "chunks.jsonl"
RAGAS_RAW = BUILD / "ragas_raw.json"
CRITIQUE = BUILD / "critique.jsonl"
REVIEW = BUILD / "review.json"
MANUAL = BUILD / "manual_questions.json"
LLM_CACHE = BUILD / "llm_cache"
TESTSET = PROJECT_ROOT / "data" / "testset.json"
SUMMARY = META / "testset_summary.md"

SEED = 42

# Documents that cannot be used as sources for answerable questions:
# 012 contains the wrong document; the others were never retrieved in the
# coverage test (not in the index). See data/meta/coverage_report.md.
WRONG_FILE = {12}
NOT_INDEXED = {72, 82, 106, 114, 122}

# The 28 sheet categories merged into 10 topic groups for stratification.
TOPIC_GROUPS = {
    "Foundations": ["Fundamentals", "Emergent Abilities and World Models"],
    "Building agents": ["Building Agents", "AI Agent Frameworks", "Self-improvement/Evolution"],
    "Evaluating agents": ["Evaluating Agents"],
    "Prompt/context engineering": ["Prompt Engineering/Context Engineering"],
    "Retrieval (RAG)": ["Retrieval-Augmented Generation"],
    "Human-AI interaction": ["(Design for) Human-AI Interaction"],
    "Safety, ethics, challenges": ["Challenges: Safety and Security", "Challenges: Other", "Ethics"],
    "Applications: science": ["Applications: Science"],
    "Applications: simulations": ["Applications: Simulations"],
    "Applications: other": [],  # every other "Applications: ..." category
}


def topic_group(category: str) -> str:
    for group, cats in TOPIC_GROUPS.items():
        if category in cats:
            return group
    if category.startswith("Applications"):
        return "Applications: other"
    return "Foundations"


def year_bucket(year: Any) -> str:
    try:
        y = int(float(year))
    except (TypeError, ValueError):
        return "unknown"
    if y <= 2022:
        return "<=2022"
    if y <= 2024:
        return "2023-2024"
    return str(y)


def read_inventory() -> list[dict[str, Any]]:
    with INVENTORY.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def doc_label(num: int, title: str) -> str:
    return f"{num:03d} - {title}"


# ---------------------------------------------------------------------------
# sample
# ---------------------------------------------------------------------------

def cmd_sample(args: argparse.Namespace) -> None:
    rows = read_inventory()
    eligible = []
    for r in rows:
        num = int(r["num"])
        if num in WRONG_FILE or num in NOT_INDEXED:
            continue
        if int(r["canonical"]) != num:  # duplicate copy, keep only the canonical one
            continue
        if float(r["chars_per_page"] or 0) < 500:  # too little extractable text
            continue
        if not (TEXT_DIR / f"{num:03d}.txt").exists():
            continue
        r["num"] = num
        r["size_mb"] = float(r["size_mb"])
        r["group"] = topic_group(r["category"])
        r["ybucket"] = year_bucket(r["year"])
        eligible.append(r)

    median_size = sorted(r["size_mb"] for r in eligible)[len(eligible) // 2]
    for r in eligible:
        r["size_class"] = "large" if r["size_mb"] >= median_size else "small"

    rng = random.Random(args.seed)
    rng.shuffle(eligible)

    # Per topic group: one small and one large file. Among the candidates of a
    # size class, prefer a year bucket that is still under-represented.
    by_group: dict[str, list[dict]] = defaultdict(list)
    for r in eligible:
        by_group[r["group"]].append(r)

    year_counts: Counter = Counter()
    chosen: list[dict] = []
    for group in TOPIC_GROUPS:
        cands = by_group.get(group, [])
        for size_class in ("small", "large"):
            pool = [r for r in cands if r["size_class"] == size_class and r not in chosen]
            if not pool:  # e.g. a group with only large files
                pool = [r for r in cands if r not in chosen]
            if not pool:
                continue
            pick = min(pool, key=lambda r: year_counts[r["ybucket"]])  # stable: first of ties
            year_counts[pick["ybucket"]] += 1
            pick["reason"] = f"{group} / {pick['size_class']} file / year {pick['ybucket']}"
            chosen.append(pick)

    chosen.sort(key=lambda r: r["num"])
    BUILD.mkdir(parents=True, exist_ok=True)
    cols = ["num", "title", "category", "group", "year", "ybucket", "size_mb", "size_class", "pages", "reason"]
    with SAMPLE_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(chosen)

    # Chunk the sampled documents.
    n_chunks = 0
    with CHUNKS.open("w", encoding="utf-8") as f:
        for r in chosen:
            text = (TEXT_DIR / f"{r['num']:03d}.txt").read_text(encoding="utf-8", errors="ignore")
            chunks = chunk_document(clean_text(text), args.chunk_words)
            picked = spread_sample(chunks, args.chunks_per_doc)
            for idx, (pos, chunk) in picked:
                rec = {
                    "chunk_id": f"{r['num']:03d}-{idx:04d}",
                    "doc_num": r["num"],
                    "document": doc_label(r["num"], r["title"]),
                    "position": round(pos, 3),  # 0 = start of document, 1 = end
                    "text": chunk,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_chunks += 1

    print(f"Eligible documents: {len(eligible)} (median size {median_size:.2f} MB)")
    print(f"Sampled {len(chosen)} documents -> {SAMPLE_CSV.relative_to(PROJECT_ROOT)}")
    for r in chosen:
        print(f"  {r['num']:03d}  {r['size_mb']:6.2f} MB  {r['ybucket']:>9}  {r['group']:<28} {r['title'][:60]}")
    print(f"Years: {dict(year_counts)}")
    print(f"Wrote {n_chunks} chunks -> {CHUNKS.relative_to(PROJECT_ROOT)}")


REF_HEADING = re.compile(r"^\s*(references|bibliography|reference)\s*$", re.I | re.M)


def clean_text(text: str) -> str:
    # Drop the reference list (the last "References" heading in the second
    # half of the document) up to an appendix, if any.
    matches = [m for m in REF_HEADING.finditer(text) if m.start() > len(text) * 0.4]
    if matches:
        start = matches[-1].start()
        appendix = re.search(r"^\s*(appendix|appendices|supplementary material)\b", text[start:], re.I | re.M)
        text = text[:start] + (text[start + appendix.start():] if appendix else "")
    text = unicodedata.normalize("NFKC", text)              # ligatures (ﬁ -> fi) etc.
    text = re.sub(r"([a-z])- ?\n([a-z])", r"\1\2", text)   # hyphenation at line breaks
    text = re.sub(r"([a-z]) - ([a-z])", r"\1\2", text)      # "dis - tributed" artefacts
    text = re.sub(r"[ \t]+", " ", text)
    return text


def chunk_document(text: str, max_words: int) -> list[str]:
    """Greedy paragraph/sentence packing into chunks of at most max_words words
    (~1.4 tokens per word, so 250 words stays well below the 512-token limit)."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paras) < 5:  # pypdf often has no blank lines: fall back to lines
        paras = [p.strip() for p in text.split("\n") if p.strip()]
    sentences: list[str] = []
    for p in paras:
        p = re.sub(r"\s*\n\s*", " ", p)
        sentences.extend(s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", p) if s)
    chunks, cur, cur_n = [], [], 0
    for s in sentences:
        n = len(s.split())
        if n > max_words:  # pathological sentence (tables): hard-split
            words = s.split()
            for i in range(0, len(words), max_words):
                sentences_part = " ".join(words[i:i + max_words])
                if cur:
                    chunks.append(" ".join(cur)); cur, cur_n = [], 0
                chunks.append(sentences_part)
            continue
        if cur_n + n > max_words and cur:
            chunks.append(" ".join(cur)); cur, cur_n = [], 0
        cur.append(s); cur_n += n
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def good_chunk(c: str) -> bool:
    if len(c) < 600:
        return False
    letters = sum(ch.isalpha() for ch in c)
    if letters / len(c) < 0.6:  # mostly numbers/symbols (garbled tables, equations)
        return False
    if len(re.findall(r"et al\.|\(\d{4}\)|arXiv|In Proceedings|\bpp\.|Conference on|doi", c)) > 5:  # citation lists
        return False
    words = c.lower().split()
    if sum(len(w) > 20 for w in words) / len(words) > 0.03:  # glued/garbled tokens
        return False
    if sum(w in STOPWORDS for w in words) / len(words) < 0.08:  # garbled font encoding, tables
        return False
    return True


STOPWORDS = {"the", "of", "and", "to", "a", "in", "is", "for", "that", "with", "on", "as", "are", "by", "we", "this"}


def spread_sample(chunks: list[str], k: int) -> list[tuple[int, tuple[float, str]]]:
    """Pick k usable chunks evenly spread over the whole document (not just the
    abstract/introduction), returned as (index, (relative position, text))."""
    usable = [(i, c) for i, c in enumerate(chunks) if good_chunk(c)]
    if not usable:
        return []
    if len(usable) <= k:
        sel = usable
    else:
        step = len(usable) / k
        sel = [usable[int(step * j + step / 2)] for j in range(k)]
    total = max(len(chunks) - 1, 1)
    return [(i, (i / total, c)) for i, c in sel]


# ---------------------------------------------------------------------------
# Lehmus models
# ---------------------------------------------------------------------------

def lehmus_models(model_env: str):
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas.cache import DiskCacheBackend
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    base_url = os.environ["LEHMUS_BASE_URL"]
    api_key = os.environ["LEHMUS_API_KEY"]
    cache = DiskCacheBackend(cache_dir=str(LLM_CACHE))
    chat = ChatOpenAI(model=os.environ[model_env], base_url=base_url, api_key=api_key,
                      temperature=0.3, timeout=180, max_retries=3)
    emb = OpenAIEmbeddings(model=os.environ["EMBED_MODEL"], base_url=base_url, api_key=api_key,
                           check_embedding_ctx_length=False)  # send raw strings, not tiktoken ids
    return LangchainLLMWrapper(chat, cache=cache), LangchainEmbeddingsWrapper(emb, cache=cache)


# ---------------------------------------------------------------------------
# generate
# ---------------------------------------------------------------------------

PERSONAS = [
    ("Junior developer learning AI engineering",
     "A software developer new to LLMs who wants to understand core concepts and how techniques work."),
    ("ML engineer building an agent system",
     "An engineer designing and shipping LLM agents who needs concrete design choices, results and numbers."),
    ("Technical lead evaluating approaches",
     "A team lead comparing methods and papers to decide what to adopt, interested in trade-offs and limitations."),
]

LLM_CONTEXT = (
    "The questions are asked to a literature knowledge base on AI engineering by developers. "
    "Each question must be self-contained: never refer to 'the context', 'the passage', 'the text', "
    "'the document', 'this paper' or 'the authors' without naming the paper or method. "
    "Do not copy long phrases from the source into the question."
)


def cmd_generate(args: argparse.Namespace) -> None:
    if RAGAS_RAW.exists() and not args.force:
        print(f"{RAGAS_RAW.relative_to(PROJECT_ROOT)} exists; use --force to regenerate.")
        return

    from langchain_core.documents import Document
    from ragas.run_config import RunConfig
    from ragas.testset import TestsetGenerator
    from ragas.testset.persona import Persona
    from ragas.testset.synthesizers.multi_hop import (
        MultiHopAbstractQuerySynthesizer, MultiHopSpecificQuerySynthesizer)
    from ragas.testset.synthesizers.single_hop.specific import SingleHopSpecificQuerySynthesizer

    chunks = [json.loads(l) for l in CHUNKS.read_text(encoding="utf-8").split("\n") if l.strip()]
    if args.limit_docs:
        keep = sorted({c["doc_num"] for c in chunks})[: args.limit_docs]
        chunks = [c for c in chunks if c["doc_num"] in keep]
    docs = [Document(page_content=c["text"], metadata={"chunk_id": c["chunk_id"], "document": c["document"]})
            for c in chunks]
    print(f"{len(docs)} chunks from {len({c['doc_num'] for c in chunks})} documents")

    llm, emb = lehmus_models("FAST_MODEL")
    gen = TestsetGenerator(llm=llm, embedding_model=emb,
                           persona_list=[Persona(name=n, role_description=d) for n, d in PERSONAS],
                           llm_context=LLM_CONTEXT)
    dist = [
        (SingleHopSpecificQuerySynthesizer(llm=llm, llm_context=LLM_CONTEXT), 0.5),
        (MultiHopSpecificQuerySynthesizer(llm=llm, llm_context=LLM_CONTEXT), 0.25),
        (MultiHopAbstractQuerySynthesizer(llm=llm, llm_context=LLM_CONTEXT), 0.25),
    ]
    run_config = RunConfig(max_workers=args.workers, timeout=300, max_retries=5, seed=SEED)
    testset = gen.generate_with_chunks(docs, testset_size=args.size, query_distribution=dist,
                                       transforms=prechunked_transforms(llm, emb),
                                       run_config=run_config, raise_exceptions=False)

    kg = gen.knowledge_graph
    rel_types = Counter(r.type for r in kg.relationships)
    cross = sum(1 for r in kg.relationships
                if r.source.properties["document_metadata"].get("document")
                != r.target.properties["document_metadata"].get("document"))
    print(f"Knowledge graph: {len(kg.nodes)} chunks, {len(kg.relationships)} relationships "
          f"{dict(rel_types)}, {cross} between different papers")

    by_text = {c["text"]: c for c in chunks}
    items = []
    for i, s in enumerate(testset.samples, 1):
        e = s.eval_sample
        ctxs = list(e.reference_contexts or [])
        src = [match_chunk(ctx, by_text, chunks) for ctx in ctxs]
        items.append({
            "gen_id": f"R{i:03d}",
            "question": e.user_input,
            "reference_answer": e.reference,
            "reference_contexts": ctxs,
            "source_chunks": [m["chunk_id"] if m else None for m in src],
            "source_documents": sorted({m["document"] for m in src if m}),
            "chunk_positions": [m["position"] if m else None for m in src],
            "synthesizer": s.synthesizer_name,
            "persona": getattr(e, "persona_name", None),
        })
    RAGAS_RAW.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generated {len(items)} items -> {RAGAS_RAW.relative_to(PROJECT_ROOT)}")
    print(Counter(i["synthesizer"] for i in items))


def prechunked_transforms(llm, emb):
    """Ragas' default_transforms_for_prechunked without its CustomNodeFilter.

    That filter scores each chunk against its *parent document's* summary and
    drops chunks that do not reflect the document's main themes. With
    pre-chunked input there is no parent, so Ragas skips it anyway (with a
    warning per chunk). We leave it out on purpose: keeping only chunks that
    resemble the abstract would bias the test set toward central, easy content
    and remove the result tables and appendix details we want to test.
    Junk chunks are removed by good_chunk() in `sample` instead.
    """
    from ragas.testset.graph import NodeType
    from ragas.testset.transforms.engine import Parallel
    from ragas.testset.transforms.extractors import EmbeddingExtractor, SummaryExtractor
    from ragas.testset.transforms.extractors.llm_based import NERExtractor, ThemesExtractor
    from ragas.testset.transforms.relationship_builders import CosineSimilarityBuilder, OverlapScoreBuilder

    def is_chunk(node):
        return node.type == NodeType.CHUNK

    return [
        SummaryExtractor(llm=llm, filter_nodes=is_chunk),
        Parallel(
            EmbeddingExtractor(embedding_model=emb, property_name="summary_embedding",
                               embed_property_name="summary", filter_nodes=is_chunk),
            ThemesExtractor(llm=llm, filter_nodes=is_chunk),
            NERExtractor(llm=llm, filter_nodes=is_chunk),
        ),
        Parallel(
            CosineSimilarityBuilder(property_name="summary_embedding", new_property_name="summary_similarity",
                                    threshold=0.7, filter_nodes=is_chunk),
            OverlapScoreBuilder(threshold=0.01, filter_nodes=is_chunk),
        ),
    ]


def match_chunk(ctx: str, by_text: dict, chunks: list[dict]) -> dict | None:
    if ctx in by_text:
        return by_text[ctx]
    # Multi-hop contexts may be prefixed ("<1-hop>\n\n...") or trimmed.
    stripped = re.sub(r"^<\d+-hop>\s*", "", ctx).strip()
    if stripped in by_text:
        return by_text[stripped]
    probe = stripped[:200]
    for c in chunks:
        if probe and probe in c["text"]:
            return c
    return None


# ---------------------------------------------------------------------------
# critique
# ---------------------------------------------------------------------------

CRITIQUE_PROMPT = """You are reviewing automatically generated test questions for evaluating a RAG system \
over a collection of AI-engineering papers. Judge the item strictly.

QUESTION: {question}

REFERENCE ANSWER: {reference}

SOURCE PASSAGES (the question was generated from these):
{contexts}

GENERATOR TYPE: {synth}

Answer these checks:
- self_contained: can a user ask this question without having seen the passages? (false if it says "the context", \
"the passage", "this study", "the authors" etc. without naming the paper/method, or depends on unstated details)
- answerable: is the question fully answerable from the passages?
- reference_correct: is the reference answer correct and supported by the passages, without invented facts?
- leaky: does the question give away its own answer?
- genuine_multi_hop: (only for multi-hop generators) does answering really require combining information from more \
than one passage? Use null for single-hop.
- specificity: 1 (vague/trivial/generic) to 5 (precise, non-trivial, clearly answerable)
- verdict: "keep" or "drop"
- reason: one short sentence

Return ONLY a JSON object with exactly these keys."""


def cmd_critique(args: argparse.Namespace) -> None:
    from openai import OpenAI

    items = json.loads(RAGAS_RAW.read_text(encoding="utf-8"))
    done = {}
    if CRITIQUE.exists():
        for line in filter(str.strip, CRITIQUE.read_text(encoding="utf-8").split("\n")):
            rec = json.loads(line)
            done[rec["key"]] = rec
    client = OpenAI(base_url=os.environ["LEHMUS_BASE_URL"], api_key=os.environ["LEHMUS_API_KEY"],
                    timeout=300, max_retries=3)
    model = os.environ["JUDGE_MODEL"]

    from concurrent.futures import ThreadPoolExecutor

    def judge(item: dict) -> dict:
        ctx = "\n\n".join(f"[{j + 1}] {c}" for j, c in enumerate(item["reference_contexts"]))
        prompt = CRITIQUE_PROMPT.format(question=item["question"], reference=item["reference_answer"],
                                        contexts=ctx, synth=item["synthesizer"])
        key = hashlib.sha256((model + prompt).encode()).hexdigest()[:24]
        if key in done:
            return done[key]
        result, raw = None, ""
        for _ in range(3):
            r = client.chat.completions.create(model=model, temperature=0,
                                               messages=[{"role": "user", "content": prompt}])
            raw = r.choices[0].message.content or ""
            m = re.search(r"\{.*\}", raw, re.S)
            if m:
                try:
                    result = json.loads(m.group(0)); break
                except json.JSONDecodeError:
                    pass
        return {"key": key, "gen_id": item["gen_id"], "model_env": "JUDGE_MODEL", "result": result,
                "raw": None if result else raw}

    todo = [i for i in items]
    with ThreadPoolExecutor(max_workers=args.workers) as pool, CRITIQUE.open("a", encoding="utf-8") as f:
        for rec in pool.map(judge, todo):
            if rec["key"] not in done:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
                done[rec["key"]] = rec
            res = rec["result"] or {}
            print(f"{rec['gen_id']}: {res.get('verdict', 'PARSE-ERROR'):5}  spec={res.get('specificity')}  "
                  f"{(res.get('reason') or '')[:90]}")
    verdicts = Counter((d["result"] or {}).get("verdict", "error") for d in done.values()
                       if d["gen_id"] in {i["gen_id"] for i in items})
    print(f"Verdicts: {dict(verdicts)} -> {CRITIQUE.relative_to(PROJECT_ROOT)}")


def latest_critiques() -> dict[str, dict]:
    out = {}
    if CRITIQUE.exists():
        for line in filter(str.strip, CRITIQUE.read_text(encoding="utf-8").split("\n")):
            rec = json.loads(line)
            out[rec["gen_id"]] = rec["result"] or {}
    return out


# ---------------------------------------------------------------------------
# assemble
# ---------------------------------------------------------------------------

REQUIRED = ["id", "question", "question_type", "reference_answer", "reference_contexts",
            "source_documents", "generated_by"]
TYPES = ["single_hop", "multi_hop", "conceptual", "specific_detail", "unanswerable",
         "false_premise", "robustness"]


def cmd_assemble(args: argparse.Namespace) -> None:
    raw = json.loads(RAGAS_RAW.read_text(encoding="utf-8"))
    review = json.loads(REVIEW.read_text(encoding="utf-8"))
    manual = json.loads(MANUAL.read_text(encoding="utf-8"))
    crit = latest_critiques()

    missing = [i["gen_id"] for i in raw if i["gen_id"] not in review]
    if missing:
        sys.exit(f"No hand-review decision for: {', '.join(missing)} (add them to {REVIEW.name})")

    final: list[dict] = []
    dropped: list[dict] = []
    for item in raw:
        dec = review[item["gen_id"]]
        if dec["decision"] == "drop":
            dropped.append({"gen_id": item["gen_id"], "question": item["question"],
                            "reason_category": dec["category"], "reason": dec["reason"],
                            "judge_verdict": crit.get(item["gen_id"], {}).get("verdict")})
            continue
        qtype = "single_hop" if item["synthesizer"].startswith("single_hop") else "multi_hop"
        final.append({
            "id": item["gen_id"],
            "question": dec.get("question", item["question"]),
            "question_type": dec.get("question_type", qtype),
            "reference_answer": dec.get("reference_answer", item["reference_answer"]),
            "reference_contexts": item["reference_contexts"],
            "source_documents": dec.get("source_documents", item["source_documents"]),
            "generated_by": "ragas",
            "ragas_synthesizer": item["synthesizer"],
            "edited_by_hand": dec["decision"] == "edit",
            "chunk_positions": item["chunk_positions"],
            "notes": dec.get("reason", ""),
        })
    for m in manual:
        m = dict(m)
        m.setdefault("reference_contexts", [])
        m.setdefault("source_documents", [])
        m["generated_by"] = "manual"
        final.append(m)

    # Validation
    ids = Counter(i["id"] for i in final)
    dup = [k for k, v in ids.items() if v > 1]
    if dup:
        sys.exit(f"Duplicate ids: {dup}")
    all_ids = set(ids)
    for i in final:
        for k in REQUIRED:
            if k not in i:
                sys.exit(f"{i.get('id')}: missing field {k}")
        if i["question_type"] not in TYPES:
            sys.exit(f"{i['id']}: unknown question_type {i['question_type']}")
        if i.get("variant_of") and i["variant_of"] not in all_ids:
            sys.exit(f"{i['id']}: variant_of {i['variant_of']} is not in the final set")

    TESTSET.write_text(json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8")
    write_summary(final, raw, dropped, crit)
    print(f"Final test set: {len(final)} items -> {TESTSET.relative_to(PROJECT_ROOT)}")
    print(dict(Counter(i["question_type"] for i in final)))
    print(f"Ragas items: {len(raw)} generated, {len(dropped)} dropped by hand review")
    print(f"Summary -> {SUMMARY.relative_to(PROJECT_ROOT)}")


def write_summary(final: list[dict], raw: list[dict], dropped: list[dict], crit: dict) -> None:
    with SAMPLE_CSV.open(encoding="utf-8") as f:
        sample = list(csv.DictReader(f))
    L = ["# Test set summary", ""]
    L.append(f"Final test set: **{len(final)} questions** (`data/testset.json`).")
    L.append("")
    L.append("## By question type")
    L.append("")
    L.append("| Type | Ragas | Manual | Total |")
    L.append("|---|---|---|---|")
    for t in TYPES:
        r = sum(1 for i in final if i["question_type"] == t and i["generated_by"] == "ragas")
        m = sum(1 for i in final if i["question_type"] == t and i["generated_by"] == "manual")
        L.append(f"| {t} | {r} | {m} | {r + m} |")
    L.append("")

    L.append("## Sampled papers (stratified)")
    L.append("")
    L.append("Two papers per topic group: one below and one above the median file size, "
             "preferring under-represented year buckets (seeded random order, seed 42). "
             "Excluded: duplicates, the wrong file (012) and the 5 documents not in the index.")
    L.append("")
    L.append("| # | Title | Topic group | Year | Size MB | Questions |")
    L.append("|---|---|---|---|---|---|")
    per_doc = Counter(d[:3] for i in final for d in i["source_documents"])
    for s in sample:
        n3 = f"{int(s['num']):03d}"
        L.append(f"| {n3} | {s['title'][:60]} | {s['group']} | {s['year'][:4]} | "
                 f"{s['size_mb']} | {per_doc.get(n3, 0)} |")
    other = {d for d in per_doc if d not in {f"{int(s['num']):03d}" for s in sample}}
    if other:
        L.append("")
        L.append(f"Hand-written questions also use these documents outside the sample: {', '.join(sorted(other))}.")
    L.append("")

    pos = [p for i in final for p in (i.get("chunk_positions") or []) if p is not None]
    if pos:
        bins = Counter(min(int(p * 4), 3) for p in pos)
        L.append("## Where in the papers the Ragas contexts come from")
        L.append("")
        L.append("Relative position of each reference chunk in its paper (0 = start, 1 = end):")
        L.append("")
        for b, name in enumerate(["0-25% (abstract/intro)", "25-50%", "50-75%", "75-100% (results/appendix)"]):
            L.append(f"- {name}: {bins.get(b, 0)}")
        L.append("")

    L.append("## Filtering of Ragas-generated questions")
    L.append("")
    jv = Counter((crit.get(i["gen_id"]) or {}).get("verdict", "n/a") for i in raw)
    L.append(f"- Generated: {len(raw)} ({dict(Counter(i['synthesizer'] for i in raw))})")
    L.append(f"- LLM critique (JUDGE_MODEL) verdicts: {dict(jv)}. The critique was advisory; the final decision was made by hand.")
    L.append(f"- Removed by hand: **{len(dropped)}**; kept: {len(raw) - len(dropped)} "
             f"(of which edited: {sum(1 for i in final if i.get('edited_by_hand'))})")
    L.append("")
    L.append("| Reason | Removed |")
    L.append("|---|---|")
    for cat, n in Counter(d["reason_category"] for d in dropped).most_common():
        L.append(f"| {cat} | {n} |")
    L.append("")
    L.append("<details><summary>Removed questions</summary>")
    L.append("")
    for d in dropped:
        L.append(f"- **{d['gen_id']}** ({d['reason_category']}): {d['question']} — {d['reason']}")
    L.append("")
    L.append("</details>")
    SUMMARY.write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sample", help="stratified sample of papers + chunking (offline)")
    s.add_argument("--seed", type=int, default=SEED)
    s.add_argument("--chunks-per-doc", type=int, default=8, help="chunks per paper given to Ragas (default 8)")
    s.add_argument("--chunk-words", type=int, default=250, help="max words per chunk (default 250, ~350 tokens)")
    s.set_defaults(func=cmd_sample)

    g = sub.add_parser("generate", help="Ragas TestsetGenerator with FAST_MODEL (Lehmus)")
    g.add_argument("--size", type=int, default=60, help="number of questions to generate (default 60)")
    g.add_argument("--workers", type=int, default=4, help="parallel LLM calls (default 4)")
    g.add_argument("--limit-docs", type=int, default=0, help="use only the first N sampled papers (trial run)")
    g.add_argument("--force", action="store_true", help="overwrite an existing ragas_raw.json")
    g.set_defaults(func=cmd_generate)

    c = sub.add_parser("critique", help="LLM critique of generated items with JUDGE_MODEL (Lehmus, cached)")
    c.add_argument("--workers", type=int, default=3)
    c.set_defaults(func=cmd_critique)

    a = sub.add_parser("assemble", help="apply hand review, merge manual questions, write data/testset.json")
    a.set_defaults(func=cmd_assemble)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
