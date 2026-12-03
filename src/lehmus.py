"""
Shared setup for the Lehmus models (university network / VPN only).

Used by build_testset.py (test-set generation) and ragas_eval.py (judging).
URLs, keys and model names come only from .env / environment variables:
LEHMUS_BASE_URL, LEHMUS_API_KEY, JUDGE_MODEL, FAST_MODEL, EMBED_MODEL.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def lehmus_models(model_env: str, cache_dir: Path, temperature: float = 0.3,
                  max_tokens: int | None = None, timeout: int = 180):
    """Return (ragas LLM, ragas embeddings) for the model named in env var `model_env`.

    Both are wrapped with a Ragas DiskCacheBackend in `cache_dir`, so identical
    calls are answered from disk on reruns."""
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas.cache import DiskCacheBackend
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    missing = [v for v in ("LEHMUS_BASE_URL", "LEHMUS_API_KEY", model_env, "EMBED_MODEL")
               if not os.environ.get(v)]
    if missing:
        raise SystemExit(f"Missing environment variables (set them in .env): {', '.join(missing)}")

    base_url = os.environ["LEHMUS_BASE_URL"]
    api_key = os.environ["LEHMUS_API_KEY"]
    cache = DiskCacheBackend(cache_dir=str(cache_dir))
    kwargs = {"max_tokens": max_tokens} if max_tokens else {}
    chat = ChatOpenAI(model=os.environ[model_env], base_url=base_url, api_key=api_key,
                      temperature=temperature, timeout=timeout, max_retries=3, **kwargs)
    emb = OpenAIEmbeddings(model=os.environ["EMBED_MODEL"], base_url=base_url, api_key=api_key,
                           check_embedding_ctx_length=False)  # send raw strings, not tiktoken ids
    return LangchainLLMWrapper(chat, cache=cache), LangchainEmbeddingsWrapper(emb, cache=cache)
