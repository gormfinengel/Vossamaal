"""
api.py
------
FastAPI backend for the Vossamål dictionary chatbot.

Endpoints:
  GET  /                   health check
  POST /search             returns top matching dictionary entries
  POST /ask                returns an LLM-generated answer + source entries

Start with:
    uvicorn api:app --reload

Requires:
  OPENAI_API_KEY in environment or .env file
  embeddings.npy + entries_index.json (run embed.py first)
"""

import json
import os
from pathlib import Path
from typing import Optional

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from openai import OpenAI
from pydantic import BaseModel
from rapidfuzz import fuzz, process

load_dotenv()

# ── Paths ─────────────────────────────────────────────────────────────────────
JSONL_PATH       = Path("vossamaal.jsonl")
EMBEDDINGS_PATH  = Path("embeddings.npy")
ENTRIES_IDX_PATH = Path("entries_index.json")
EMBED_MODEL      = "text-embedding-3-small"
CHAT_MODEL       = "gpt-4o-mini"

# ── Load data at startup ───────────────────────────────────────────────────────
entries: list[dict] = [
    json.loads(line)
    for line in JSONL_PATH.read_text(encoding="utf-8").splitlines()
]
words: list[str] = [e["word"] for e in entries]

# Embeddings are optional (only needed for semantic search).
# If embed.py hasn't been run yet, semantic search is disabled.
_embeddings: Optional[np.ndarray] = None
if EMBEDDINGS_PATH.exists():
    _embeddings = np.load(EMBEDDINGS_PATH)

client: Optional[OpenAI] = None

def _get_client() -> OpenAI:
    """Lazy-initialise the OpenAI client so the module loads without a key."""
    global client
    if client is None:
        client = OpenAI()
    return client

# ── System prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert on Vossamål, the traditional dialect of Voss in western Norway.
You help users understand words and phrases from the Vossamål dialect dictionary.

When answering:
- Explain the meaning clearly in Norwegian (bokmål) or English depending on the question language
- State the grammatical category (noun, verb, adjective, ordlag/phrase, etc.)
- Quote any example phrases from the dictionary entries you were given
- If the user asks about a concept ("how do you say X?"), use the closest matching entry
- Base your answers strictly on the dictionary entries provided — do not invent meanings

Dictionary abbreviations used:
  m.      = masculine noun    f.     = feminine noun    n.   = neuter noun
  v.      = verb              adj.   = adjective         adv. = adverb
  ordlag  = fixed phrase      pron.  = pronoun           tal  = numeral
  tidsadv = time adverb       ub.pron = indefinite pronoun
"""


# ── Search helpers ─────────────────────────────────────────────────────────────

def _exact(query: str) -> list[dict]:
    q = query.lower().strip()
    return [e for e in entries if e["word"].lower() == q]


def _fuzzy(query: str, top_k: int) -> list[dict]:
    results = process.extract(query, words, scorer=fuzz.WRatio, limit=top_k * 2)
    seen: set[str] = set()
    out: list[dict] = []
    for _, score, idx in results:
        if score < 55:
            break
        word = words[idx]
        if word not in seen:
            seen.add(word)
            out.append(entries[idx])
        if len(out) >= top_k:
            break
    return out


def _semantic(query: str, top_k: int) -> list[dict]:
    if _embeddings is None:
        return []
    resp  = _get_client().embeddings.create(model=EMBED_MODEL, input=[query])
    qvec  = np.array(resp.data[0].embedding, dtype=np.float32)
    norms = np.linalg.norm(_embeddings, axis=1)
    sims  = _embeddings @ qvec / (norms * np.linalg.norm(qvec) + 1e-9)
    top   = np.argsort(sims)[-top_k:][::-1]
    return [entries[int(i)] for i in top]


def combined_search(query: str, top_k: int = 5) -> list[dict]:
    """Exact → fuzzy → semantic, deduplicated."""
    exact = _exact(query)
    if exact:
        # For exact hits also pull semantically similar entries as context
        extra = _semantic(query, top_k) if _embeddings is not None else []
        seen  = {e["word"] for e in exact}
        combined = exact + [e for e in extra if e["word"] not in seen]
        return combined[:top_k]

    fuzzy = _fuzzy(query, top_k)
    if fuzzy:
        return fuzzy

    return _semantic(query, top_k)


def _format_context(results: list[dict]) -> str:
    lines = []
    for e in results:
        line = f"• {e['word']} ({e['pos']}): {e['definition']}"
        if e.get("notes"):
            line += f"  [{e['notes']}]"
        if e.get("examples"):
            line += "  Eksempel: " + " / ".join(f"«{x}»" for x in e["examples"])
        lines.append(line)
    return "\n".join(lines)


# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(title="Vossamål Dictionary API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten this to your frontend domain in production
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    query: str
    top_k: int = 5


class SearchResponse(BaseModel):
    results: list[dict]
    semantic_available: bool


class AskResponse(BaseModel):
    answer: str
    sources: list[dict]


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/")
def health():
    return {
        "status": "ok",
        "entries": len(entries),
        "semantic_search": _embeddings is not None,
    }


@app.post("/search", response_model=SearchResponse)
def search(req: QueryRequest):
    results = combined_search(req.query, req.top_k)
    return {"results": results, "semantic_available": _embeddings is not None}


@app.post("/ask", response_model=AskResponse)
def ask(req: QueryRequest):
    results = combined_search(req.query, req.top_k)
    if not results:
        raise HTTPException(status_code=404, detail="No relevant entries found.")

    context  = _format_context(results)
    user_msg = f"Question: {req.query}\n\nRelevant dictionary entries:\n{context}"

    completion = _get_client().chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_msg},
        ],
        max_tokens=600,
        temperature=0.2,   # low temperature = more factual
    )

    return {
        "answer":  completion.choices[0].message.content,
        "sources": results,
    }


@app.post("/ask/stream")
def ask_stream(req: QueryRequest):
    """Streaming version of /ask — better UX for longer answers."""
    results = combined_search(req.query, req.top_k)
    if not results:
        raise HTTPException(status_code=404, detail="No relevant entries found.")

    context  = _format_context(results)
    user_msg = f"Question: {req.query}\n\nRelevant dictionary entries:\n{context}"

    def generate():
        stream = _get_client().chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_msg},
            ],
            max_tokens=600,
            temperature=0.2,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta

    return StreamingResponse(generate(), media_type="text/plain")
