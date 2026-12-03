# LiteratureExplorer RAG Evaluation

This project evaluates **LiteratureExplorer**, a RAG system built by XYZ Inc. that answers questions about a collection of AI-engineering papers. It is a black-box evaluation: the system is tested only through its public API.

The work is done in steps. Step numbers follow the assignment plan (steps 1–2 were reading and planning, with no code). This README covers the steps implemented so far:

| Step | Command | What it does | Endpoint requests | Needs |
|---|---|---|---|---|
| – | `src/client.py` | Shared client for the RAG endpoint (caching, retries, rate limit, request budget) | – | – |
| 3 | `src/coverage.py inventory` / `run` / `report` | Analyses the document collection and tests whether every document can be retrieved | ~190 (run) | PDFs (inventory), endpoint (run) |
| 4 | `src/build_testset.py sample` / `generate` / `critique` / `assemble` | Builds the test set (Ragas generation + hand-written questions, filtered by hand) | none | extracted texts (sample), Lehmus VPN (generate, critique) |
| 5 | `src/collect.py run` / `repeats` | Asks every test question on both routes and re-asks a subset for consistency | 170 + 45 | endpoint |
| 6 | `src/analyze.py responses` | Findings from the collected responses (reliability, latency, retrieval, refusals, false premises, robustness, consistency) | none | nothing |

Endpoint requests used so far: **403 of the 950-request budget** (`python src/client.py --stats`).

Ragas version: 0.4.4

---

## 1. Setup

**Requirements:** Python 3.10 or newer (developed with 3.10.7).

```bash
# Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux

# Install the dependencies
pip install -r requirements.txt
```

### API keys (`.env`)

The API URLs and keys are **not** included in this repository. Create a file called `.env` in the project root with the following content and fill in the values you were given:

```ini
# The RAG system under test
RAG_BASE_URL=https://...
RAG_API_KEY=...

# Lehmus AI models (judge and embeddings; university network or VPN only)
LEHMUS_BASE_URL=https://...
LEHMUS_API_KEY=...
JUDGE_MODEL=...
FAST_MODEL=...
EMBED_MODEL=...
```

- `RAG_BASE_URL` and `RAG_API_KEY` are only needed to send **new** requests to the endpoint (`coverage.py run`, `collect.py`, `client.py`). Without them, the scripts still run from the cached responses (see section 3).
- The `LEHMUS_*` and model variables are needed for `build_testset.py generate` and `critique` (university network or VPN).
- `.env` is listed in `.gitignore` and must never be committed.

### Source documents (only needed to rerun steps 3–4 from scratch)

The papers are not in the repository because they total over 1 GB. To run `coverage.py inventory` yourself, download `papers.zip` from the link in the assignment and extract the PDFs into `data/papers/`, so that the files are named like `data/papers/001 - Attention Is All You Need.pdf`. `inventory` also extracts each PDF's text into `data/meta/text/`. That folder is not committed either, and `build_testset.py sample` and `generate` need it.

The document list (an export of the shared Google Sheet) is included as `data/meta/document_list.csv`.

---

## 2. Running the scripts

Run all commands from the project root with the virtual environment activated.

### Check that the endpoint works

```bash
python src/client.py "What is WOLF?"              # both routes: retrieval and answer
python src/client.py --route context "..."        # retrieval only
python src/client.py --route chat "..."           # answer only
python src/client.py --no-cache "..."             # force a fresh request (counts toward the budget)
python src/client.py --stats                      # how many endpoint requests have been used
```

### Step 3: Document collection and coverage

Run the three sub-commands in this order:

```bash
python src/coverage.py inventory    # offline, about 1-2 minutes (needs data/papers/)
python src/coverage.py run          # calls the endpoint, about 30 seconds
python src/coverage.py report       # offline, writes the summary
```

**`inventory`** reads every PDF in `data/papers/` and the document list. It makes no endpoint requests. For each document it records the size, page count, how much text could be extracted, the year and the category, and it flags:

- **duplicates** (identical files, same title, same URL, or near-identical text)
- **wrong files** (the title from the document list does not appear in the PDF)
- **likely scanned PDFs** or files with many pages without text
- **possibly non-English** documents
- **possibly not a research paper** (blog posts, guides, news articles)
- **very large, very long, very short, or truncated** files

Option: `--workers N` sets the number of parallel processes for reading PDFs (default 4).

**`run`** is the coverage test. For each unique document (duplicates are tested once), it sends the paper's title to `/v1/context` and checks whether any returned chunk comes from that document. If not, it retries once with a phrase from the paper's abstract. This uses about 180–190 endpoint requests the first time; reruns are served from the cache.

Options:
- `--limit N` tests only the first N documents (useful for a quick trial)
- `--no-retry` skips the second attempt with the abstract phrase

**`report`** combines the results into `data/meta/coverage_report.md`: how many documents are retrievable, which are missing, and what else was found (duplicates in the index, wrong files, problems with the document list).

### Step 4: Build the test set

`build_testset.py` sends **no requests to the RAG endpoint**. Only `generate` and `critique` call the Lehmus models (university network or VPN). `sample` and `generate` need the extracted texts in `data/meta/text/` (created by `coverage.py inventory`).

```bash
python src/build_testset.py sample      # offline: stratified sample of 20 papers, chunking
python src/build_testset.py generate    # Ragas TestsetGenerator with FAST_MODEL (~10 min)
python src/build_testset.py critique    # each generated item judged by JUDGE_MODEL (cached)
python src/build_testset.py assemble    # offline: apply hand review + merge manual questions
```

To rebuild `data/testset.json` from the committed intermediate files, only `assemble` is needed. It runs offline, with no keys, VPN or PDFs. Rerunning `generate` gives different questions because the LLM is not deterministic, so the committed `ragas_raw.json` is the record of the generation that was used.

**`sample`** picks 2 papers from each of 10 topic groups (the sheet's categories merged): one below and one above the median file size, preferring year buckets that are still under-represented (seeded shuffle). It excludes duplicates, the wrong file (012) and the 5 documents that are not in the index. Each paper is cut into chunks of at most 250 words (the Lehmus embedding model accepts at most 512 tokens), with the reference list removed. 8 usable chunks per paper are taken evenly from the whole paper, not just the abstract. Garbled text, tables of numbers and citation lists are filtered out.
Options: `--seed` (default 42), `--chunks-per-doc` (default 8), `--chunk-words` (default 250).

**`generate`** runs the Ragas `TestsetGenerator` on these chunks with the fast model: 50% single-hop specific, 25% multi-hop specific and 25% multi-hop abstract questions. It uses three fixed personas (developers learning AI engineering) and an instruction to write self-contained questions. Ragas' `CustomNodeFilter` is left out on purpose: it keeps only chunks that resemble the document summary, which would bias the set toward easy, abstract-level content. LLM calls are cached in `data/testset_build/llm_cache/` (not committed).
Options: `--size N` (default 60), `--workers N` (default 4), `--limit-docs N` (trial run on the first N papers), `--force` (overwrite an existing `ragas_raw.json`).

**`critique`** asks the large model to check each generated item (is it self-contained, answerable, correct, leaky, genuinely multi-hop; specificity 1–5) and suggest keep/drop. Results are cached in `critique.jsonl`, so rerunning only judges new items. The critique is advisory; the final decision is the hand review.
Option: `--workers N` (default 3).

**`assemble`** applies the hand-review decisions in `data/testset_build/review.json` (keep/drop/edit, with a reason category for each removal) to the Ragas items. It then adds the hand-written questions from `data/testset_build/manual_questions.json`, validates the result, and writes `data/testset.json` (85 questions) and `data/meta/testset_summary.md` (counts by type, sampled papers, removal reasons).

**Test-set fields:** `id`, `question`, `question_type` (`single_hop`, `multi_hop`, `conceptual`, `specific_detail`, `unanswerable`, `false_premise`, `robustness`), `reference_answer`, `reference_contexts`, `source_documents`, `generated_by` (`ragas`/`manual`). Optional fields: `variant_of` and `variant_kind` (robustness variants point to the original question), `expected_behavior` (unanswerable/false premise), `ragas_synthesizer`, `chunk_positions`, `edited_by_hand`, `notes`.

### Step 5: Collect the endpoint's responses

```bash
python src/collect.py run --dry-run       # how many new requests would be sent (0 if all cached)
python src/collect.py run                 # 85 questions x 2 routes = 170 requests (first run only)
python src/collect.py repeats --dry-run
python src/collect.py repeats             # 15 questions x 3 fresh repeats = 45 requests (first run only)
```

**`run`** sends each question in `data/testset.json` to `/v1/chat/completions` (answer plus the contexts it used) and to `/v1/context` (retrieval only). It writes one line per question to `data/raw/responses.jsonl`: answer, contexts and sources for both routes, HTTP status, latency, errors, token usage, and the full raw response bodies. Responses are cached, so running it again sends no requests and rebuilds the same file.
Options: `--limit N` (first N questions only), `--workers N` (parallel requests, at most 3, default 2), `--dry-run`.

**`repeats`** re-asks a stratified subset of questions with fresh (uncached) chat requests to measure answer consistency. The subset uses round-robin over question types with a seeded order, and robustness variants are skipped. Every repeat is appended to `data/raw/repeats.jsonl`. Only missing repeats are sent, so the command can be resumed without spending extra requests. Fresh requests never overwrite the cache, which always keeps the first response.
Options: `--n` (questions, default 15), `--times` (fresh repeats each, default 3), `--seed` (default 42), `--workers`, `--dry-run`.

Note on the data: the repeats were collected in two rounds (2 + 1). Before a client fix, fresh requests overwrote the cache, so for these 15 questions `responses.jsonl` holds the answer from repeat 2 rather than the original main-run answer. The original main-run answers were lost. The consistency analysis therefore counts distinct requests (by the endpoint's response id): 3 distinct answers per question.

### Step 6: Findings from the responses

```bash
python src/analyze.py responses    # offline, a few seconds
```

Reads `data/raw/responses.jsonl`, `data/raw/repeats.jsonl`, the cache's retry history and the hand judgements in `data/meta/response_labels.json`, and writes `data/meta/response_report.md`. The report covers: HTTP status and retries, silent failures (a content-filter block returned as HTTP 200), latency per route and question type, document-level retrieval hits, duplicate chunks, refusals on answerable and unanswerable questions, false-premise handling, robustness variants compared with their originals, and consistency across repeated requests. It sends no requests to the endpoint or to Lehmus.

`response_labels.json` holds the judgements that need a person to read the answer and the retrieved chunks: the cause of each refusal (retrieval miss or generation failure), the outcome of each false-premise question, and how each robustness variant compares with its original, each with a short reason. The script warns if it detects a refusal that has no label.

---

## 3. Reproducing the results without the endpoint

Every endpoint response is cached in `data/raw/cache/`, and every intermediate file is committed. The following commands reproduce all outputs **without API keys, VPN or the PDFs** (no `.env` needed):

```bash
python src/coverage.py report          # data/meta/coverage_report.md
python src/build_testset.py assemble   # data/testset.json, data/meta/testset_summary.md
python src/collect.py run              # data/raw/responses.jsonl (from the cache)
python src/analyze.py responses        # data/meta/response_report.md
```

`coverage.py run` and `collect.py repeats` also work offline: they find everything in the cache or in `repeats.jsonl` and send nothing. If a request is not in the cache and no keys are set, the client stops with a clear error instead of sending it.

To force fresh requests (for example, to measure latency again), use `--no-cache` with `client.py`. Fresh requests count toward the budget.

---

## 4. Output files

| File | Contents |
|---|---|
| `data/meta/document_list.csv` | The document list as exported from the Google Sheet |
| `data/meta/inventory.csv` | Step 3: one row per PDF, with all measurements and flags |
| `data/meta/duplicates.json` | Step 3: duplicate groups, by detection method |
| `data/meta/coverage_report.md` | Step 3: human-readable summary of the coverage test |
| `data/raw/coverage_results.jsonl` | Step 3: coverage test result per document, including the queries and returned chunks |
| `data/testset.json` | Step 4: the final, filtered test set (85 questions) |
| `data/meta/testset_summary.md` | Step 4: test set composition, sampled papers, and how many generated questions were removed and why |
| `data/testset_build/` | Step 4 intermediate files: `sample.csv`, `chunks.jsonl`, `ragas_raw.json`, `critique.jsonl`, `review.json`, `manual_questions.json` |
| `data/raw/responses.jsonl` | Step 5: answer, contexts (both routes), latency and status per test question |
| `data/raw/repeats.jsonl` | Step 5: fresh repeated answers for the consistency subset |
| `data/meta/response_report.md` | Step 6: findings from the test-set responses |
| `data/meta/response_labels.json` | Step 6: hand judgements used by the report |
| `data/raw/cache/*.json` | Raw endpoint responses, one file per unique request (request, response, status, latency, timestamp, retries) |
| `data/raw/request_log.jsonl` | One line per real request sent to the endpoint (the budget counter) |
| `data/meta/text/*.txt` | Extracted full text of each PDF (not committed; recreated by `inventory`) |
| `data/testset_build/llm_cache/` | Lehmus LLM cache for `generate` (not committed) |

---

## 5. How the client respects the endpoint's usage rules

All scripts call the endpoint through `src/client.py`, which enforces the assignment's rules:

- **At most 2 requests in parallel** by default; scripts allow at most 3 (`--workers`).
- **Retries with increasing waits** (about 2, 4, 8 and 16 seconds) on HTTP 429, 502, 503, 504 or network errors. It never retries immediately in a loop.
- **Request budget:** every real request is logged, and the client refuses to send more than 950 in total across all runs. Check usage with `python src/client.py --stats`.
- **Caching:** an identical request is never sent twice unless a fresh request is asked for explicitly, and the cache always keeps the first response.
- **No hard-coded secrets:** the URLs and keys are read from `.env`. API keys are never written to the cache or the log.

---

## 6. Project structure

```
.
├── src/
│   ├── client.py          # RAG endpoint client (used by all scripts)
│   ├── coverage.py        # Step 3: document inventory and coverage test
│   ├── build_testset.py   # Step 4: test set construction
│   ├── collect.py         # Step 5: response collection
│   ├── analyze.py         # Step 6: findings from the responses
│   ├── ragas_eval.py      # placeholder: Ragas evaluation (next step)
│   └── system_tests.py    # placeholder: system tests (next step)
├── data/
│   ├── papers/            # source PDFs (not committed, download separately)
│   ├── meta/              # document list, inventory, reports, hand labels
│   ├── testset_build/     # test set intermediate files
│   ├── raw/               # raw endpoint responses, cache and request log
│   └── testset.json       # the final test set
├── requirements.txt
└── README.md
```
