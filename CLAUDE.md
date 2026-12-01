# CLAUDE.md

Project: AI Engineering assignment 2. You evaluate the **LiteratureExplorer** RAG endpoint (black-box) with Ragas, and you also test it as a system (latency, error handling, coverage).
The full brief is in `assignment-2.md`. It is gitignored because it contains the keys.

## 1. Keep the API keys secret (most important)

- API URLs and keys are loaded **only** from `.env` (via `python-dotenv`) or environment variables:
  `RAG_BASE_URL`, `RAG_API_KEY`, `LEHMUS_BASE_URL`, `LEHMUS_API_KEY`, `JUDGE_MODEL`, `FAST_MODEL`, `EMBED_MODEL`.
- **Never** hard-code a URL or key in code, tests, notebooks, README, report, or commit messages.
- **Never** commit `.env` or `assignment-2.md`. Both are in `.gitignore`; keep them there.
- Don't print or log keys. Make sure no request headers end up in cached responses or logs.
- Before any commit, check the staged diff for anything that looks like a key or the endpoint URL.
- The repo may be shared publicly as the submission, so treat everything committed as public.

## 2. Rules for the RAG endpoint (`/v1/chat/completions` and `/v1/context`)

- **At most 2–3 requests in parallel.** `RAGClient` defaults to 2. Don't raise it above 3.
- **On HTTP 429 or 502, wait a few seconds before retrying.** Never retry immediately in a loop. Use backoff (already in `src/client.py`).
- **Keep the total below about 1,000 requests**, including development and testing. `RAGClient` enforces a budget of 950 and logs every real call to `data/raw/request_log.jsonl`.
  - Check usage with `python src/client.py --stats` before running anything that sends many requests.
  - Don't raise the budget or bypass the client without asking the user first.
- **Cache every response** (`data/raw/cache/`) and reuse it. Never re-request something that's already cached, unless you mean to (e.g. latency tests with `use_cache=False`, which also count toward the budget).
- **No stress testing or load testing.** Don't try to overload the endpoint.
- Always send endpoint calls through `src/client.py` (`RAGClient`), never with raw `curl`/`httpx`/`openai` calls that skip the budget, cache, and rate limits.
- Before running a script that sends endpoint requests, estimate how many new (uncached) requests it will send and tell the user.

## 3. Rules for the Lehmus AI models (judge and embeddings)

- They're only reachable from the University of Oulu network or VPN.
- They don't count toward the 1,000 endpoint requests, but use them considerately:
  - Use the smaller model (`FAST_MODEL`, Gemma4 26B MoE) for bulk work, and the larger one (`JUDGE_MODEL`, GPT OSS 120B) where quality matters (main judge, or a subset).
  - Limit Ragas parallelism, e.g. `RunConfig(max_workers=4)`.
  - Cache judge outputs, and don't rerun evaluations that have already finished.
- Embedding model max input: **512 tokens**. It's not the endpoint's embedding model (the endpoint uses Titan Text Embeddings v2, and generation uses Amazon Nova Lite v1:0).

## 4. Scope

- Evaluate both the **RAG outputs** (Ragas metrics, chosen and justified for this system) and the **system end-to-end** (latency, error handling, document-collection coverage, etc.).
- Out of scope: human evaluation, log analysis (no logs exist), and any white-box access. Test only through the API.
- The test set must **not be biased toward easy questions**.

## 5. Deliverables (keep the repo in a state that produces these)

1. Report (PDF/DOCX, at most 3 pages plus optional appendix, using `Evaluation-report.docx`): Evaluation approach / Findings / Final verdict and areas to improve.
2. Code plus a `README.md` explaining how to run each script and its CLI parameters. Keep the README up to date when scripts change.
3. Test set file (`data/testset.json`): question, question type, reference answer, and source document where applicable. It's the final, filtered set.
4. Raw endpoint responses (`data/raw/`), so results can be checked without calling the endpoint again.

Reproducibility is graded: scripts must run from the README instructions.
