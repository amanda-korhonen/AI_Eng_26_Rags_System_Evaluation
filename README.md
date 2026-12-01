# LiteratureExplorer RAG Evaluation

This project evaluates **LiteratureExplorer**, a RAG system built by XYZ Inc. that answers questions about a collection of AI-engineering papers. It is a black-box evaluation: the system is tested only through its public API.

The work is done in steps. This README covers the steps implemented so far:

| Step | Script | What it does | Endpoint requests |
|---|---|---|---|
| – | `src/client.py` | Shared client for the RAG endpoint (caching, retries, rate limit, request budget) | – |
| 3 | `src/coverage.py` | Analyses the document collection and tests whether every document can be retrieved | ~1 per document |
| 4 | `src/build_testset.py` | Builds the test set (Ragas generation + hand-written questions, filtered by hand) | none |

Ragas version: 0.4.4

---

## 1. Setup

**Requirements:** Python 3.10 or newer.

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

# Lehmus AI models (used as judge/embeddings in later steps; university network or VPN only)
LEHMUS_BASE_URL=https://...
LEHMUS_API_KEY=...
JUDGE_MODEL=...
FAST_MODEL=...
EMBED_MODEL=...
```

`RAG_BASE_URL` and `RAG_API_KEY` are needed for step 3; the `LEHMUS_*` and model variables are needed for `build_testset.py generate` and `critique` (university network or VPN). `.env` is listed in `.gitignore` and must never be committed.

### Source documents (only needed for the inventory step)

The papers are not in the repository because they total over 1 GB. To run the inventory step yourself, download `papers.zip` from the link in the assignment and extract the PDFs into `data/papers/`, so that the files are named like `data/papers/001 - Attention Is All You Need.pdf`.

The document list (an export of the shared Google Sheet) is included as `data/meta/document_list.csv`.

---

## 2. Running the scripts

Run all commands from the project root with the virtual environment activated.

### Check that the endpoint works

```bash
python src/client.py "What is WOLF?"         # both routes: retrieval and answer
python src/client.py --route context "..."   # retrieval only
python src/client.py --route chat "..."      # answer only
python src/client.py --stats                 # how many endpoint requests have been used
```

### Step 3: Document collection and coverage

Run the three sub-commands in this order:

```bash
python src/coverage.py inventory    # offline, about 1-2 minutes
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

**`run`** is the coverage test. For each unique document (duplicates are tested once), it sends the paper's title to `/v1/context` and checks whether any returned chunk comes from that document. If not, it retries once with a phrase from the paper's abstract. This uses about 180–190 endpoint requests.

Options:
- `--limit N` tests only the first N documents (useful for a quick trial)
- `--no-retry` skips the second attempt with the abstract phrase

**`report`** combines the results into `data/meta/coverage_report.md`: how many documents are retrievable, which are missing, and what else was found (duplicates in the index, wrong files, problems with the document list).

### Step 4: Build the test set

`build_testset.py` sends **no requests to the RAG endpoint**. Only `generate` and `critique` call the Lehmus models (university network or VPN). It needs the extracted texts in `data/meta/text/` (created by `coverage.py inventory`).

```bash
python src/build_testset.py sample      # offline: stratified sample of 20 papers, chunking
python src/build_testset.py generate    # Ragas TestsetGenerator with FAST_MODEL (~10 min)
python src/build_testset.py critique    # each generated item judged by JUDGE_MODEL (cached)
python src/build_testset.py assemble    # offline: apply hand review + merge manual questions
```

To rebuild `data/testset.json` from the committed intermediate files, only `assemble` is needed (offline).

**`sample`** picks 2 papers from each of 10 topic groups (the sheet's categories merged): one below and one above the median file size, preferring year buckets that are still under-represented (seeded shuffle). It excludes duplicates, the wrong file (012) and the 5 documents that are not in the index. Each paper is cut into chunks of at most 250 words (the Lehmus embedding model accepts at most 512 tokens), with the reference list removed. 8 usable chunks per paper are taken evenly from the whole paper, not just the abstract. Garbled text, tables of numbers and citation lists are filtered out.
Options: `--seed` (default 42), `--chunks-per-doc` (default 8), `--chunk-words` (default 250).

**`generate`** runs the Ragas `TestsetGenerator` on these chunks with the fast model: 50% single-hop specific, 25% multi-hop specific and 25% multi-hop abstract questions. It uses three fixed personas (developers learning AI engineering) and an instruction to write self-contained questions. Ragas' `CustomNodeFilter` is left out on purpose: it keeps only chunks that resemble the document summary, which would bias the set toward easy, abstract-level content. LLM calls are cached in `data/testset_build/llm_cache/` (not committed).
Options: `--size N` (default 60), `--workers N` (default 4), `--limit-docs N` (trial run on the first N papers), `--force` (overwrite an existing `ragas_raw.json`).

**`critique`** asks the large model to check each generated item (is it self-contained, answerable, correct, leaky, genuinely multi-hop; specificity 1–5) and suggest keep/drop. Results are cached in `critique.jsonl`, so rerunning only judges new items. The critique is advisory; the final decision is the hand review.
Option: `--workers N` (default 3).

**`assemble`** applies the hand-review decisions in `data/testset_build/review.json` (keep/drop/edit, with a reason category for each removal) to the Ragas items. It then adds the hand-written questions from `data/testset_build/manual_questions.json`, validates the result, and writes `data/testset.json` and `data/meta/testset_summary.md` (counts by type, sampled papers, removal reasons).

**Test-set fields:** `id`, `question`, `question_type` (`single_hop`, `multi_hop`, `conceptual`, `specific_detail`, `unanswerable`, `false_premise`, `robustness`), `reference_answer`, `reference_contexts`, `source_documents`, `generated_by` (`ragas`/`manual`). Optional fields: `variant_of` and `variant_kind` (robustness variants point to the original question), `expected_behavior` (unanswerable/false premise), `ragas_synthesizer`, `chunk_positions`, `edited_by_hand`, `notes`.

---

## 3. Re-running without calling the endpoint

Every endpoint response is cached in `data/raw/cache/`. Running a script again reads the saved responses instead of sending new requests, so **the results can be reproduced without access to the endpoint** (and without an API key, as long as the cache is complete).

To force fresh requests (for example, to measure latency again), delete the relevant cache files or use `--no-cache` with `client.py`.

---

## 4. Output files

| File | Contents |
|---|---|
| `data/meta/document_list.csv` | The document list as exported from the Google Sheet |
| `data/meta/inventory.csv` | One row per PDF, with all measurements and flags |
| `data/meta/duplicates.json` | Duplicate groups, by detection method |
| `data/meta/coverage_report.md` | Human-readable summary of step 3 |
| `data/raw/coverage_results.jsonl` | Coverage test result per document, including the queries and returned chunks |
| `data/raw/cache/*.json` | Raw endpoint responses (request, response, status, latency, timestamp) |
| `data/raw/request_log.jsonl` | One line per real request sent to the endpoint |
| `data/testset.json` | The final, filtered test set |
| `data/meta/testset_summary.md` | Test set composition, sampled papers, and how many generated questions were removed and why |
| `data/testset_build/` | Intermediate test-set files: `sample.csv`, `chunks.jsonl`, `ragas_raw.json`, `critique.jsonl`, `review.json`, `manual_questions.json` |
| `data/meta/text/*.txt` | Extracted full text of each PDF (not committed; recreated by `inventory`) |

---

## 5. How the client respects the endpoint's usage rules

All scripts call the endpoint through `src/client.py`, which enforces the assignment's rules:

- **At most 2 requests in parallel.**
- **Retries with increasing waits** (about 2, 4, 8 and 16 seconds) on HTTP 429, 502, 503, 504 or network errors. It never retries immediately in a loop.
- **Request budget:** every real request is logged, and the client refuses to send more than 950 in total across all runs. Check usage with `python src/client.py --stats`.
- **Caching:** an identical request is never sent twice.
- **No hard-coded secrets:** the URLs and keys are read from `.env`. API keys are never written to the cache or the log.

---

## 6. Project structure

```
.
├── src/
│   ├── client.py          # RAG endpoint client (used by all scripts)
│   ├── coverage.py        # Step 3: document inventory and coverage test
│   ├── build_testset.py   # Step 4: test set construction
│   └── ...                # further steps (test set, Ragas evaluation, system tests)
├── data/
│   ├── papers/            # source PDFs (not committed, download separately)
│   ├── meta/              # document list, inventory, reports
│   └── raw/               # raw endpoint responses and request log
├── requirements.txt
└── README.md
```
