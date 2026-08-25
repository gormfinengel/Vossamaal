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
import re
from pathlib import Path
from typing import Optional

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Header, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from openai import OpenAI
from pydantic import BaseModel
from rapidfuzz import fuzz, process

load_dotenv()

# ── Admin authentication ───────────────────────────────────────────────────────
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "")  # Set in .env file

def verify_admin(x_api_key: str = Header(None)) -> bool:
    """Require X-API-Key header matching ADMIN_API_KEY."""
    if not ADMIN_API_KEY:
        raise HTTPException(status_code=500, detail="Admin API key not configured")
    if x_api_key != ADMIN_API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")
    return True

# ── Paths ─────────────────────────────────────────────────────────────────────
JSONL_PATH       = Path("vossamaal.jsonl")
ENRICHED_PATH    = Path("enriched.json")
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

# AI-generated context (never shown to users, used for richer LLM answers)
_enriched: dict[str, dict] = {}
if ENRICHED_PATH.exists():
    _enriched = json.loads(ENRICHED_PATH.read_text(encoding="utf-8"))

# ── Definition vocabulary index (for fuzzy definition search) ─────────────────
# Maps every unique word in definitions to the list of entry indices that contain it.
# Built once at startup; allows O(1) lookup after fuzzy-matching a query token.
_def_word_to_idxs: dict[str, list[int]] = {}
for _i, _e in enumerate(entries):
    for _w in re.findall(r'\b\w+\b', _e["definition"].lower()):
        if len(_w) >= 3:
            _def_word_to_idxs.setdefault(_w, []).append(_i)
_def_vocab: list[str] = list(_def_word_to_idxs.keys())
_word_to_idx: dict[str, int] = {e["word"]: i for i, e in enumerate(entries)}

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


def _reload_data():
    """Reload all dictionary data from disk after editing entries."""
    global entries, words, _def_word_to_idxs, _def_vocab, _word_to_idx, _enriched
    
    # Reload entries
    entries = [
        json.loads(line)
        for line in JSONL_PATH.read_text(encoding="utf-8").splitlines()
    ]
    words = [e["word"] for e in entries]
    
    # Rebuild vocabulary index
    _def_word_to_idxs = {}
    for _i, _e in enumerate(entries):
        for _w in re.findall(r'\b\w+\b', _e["definition"].lower()):
            if len(_w) >= 3:
                _def_word_to_idxs.setdefault(_w, []).append(_i)
    _def_vocab = list(_def_word_to_idxs.keys())
    _word_to_idx = {e["word"]: i for i, e in enumerate(entries)}
    
    # Reload enriched data
    if ENRICHED_PATH.exists():
        _enriched = json.loads(ENRICHED_PATH.read_text(encoding="utf-8"))
    else:
        _enriched = {}


# ── System prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """Du er ein ekspert på vossamål, den tradisjonelle dialekten frå Voss i Vestland.
Du hjelper brukarar med å forstå ord og uttrykk frå vossamålsordboka.

Når du svarar:
- Forklar tyding klårt på norsk (bokmål eller nynorsk)
- Oppgje ordklasse (substantiv, verb, adjektiv, ordlag/fast uttrykk, osb.)
- Siter døme frå ordbokinngangane du fekk
- Dersom brukaren spør om eit omgrep ("korleis seier ein X?"), bruk næraste treff
- Baser svara dine strengt på ordbokinngangane som er gjevne — ikkje finn på tydingar

Dersom spørsmålet ikkje direkte gjeld vossamålsord, svar kort om du veit, og omdirriger:
føreslå å spørje om vossamålsord og framhev eit relevant eller interessant ord frå ordboka
som har samanheng med temaet i spørsmålet.

Forkortingar som blir brukte i ordboka:
  m.      = maskulint substantiv    f.     = feminint substantiv    n.   = nøytralt substantiv
  v.      = verb                     adj.   = adjektiv                adv. = adverb
  ordlag  = fast uttrykk             pron.  = pronomen                tal  = tal
  tidsadv = tidsadverb               ub.pron = ubestemt pronomen
"""


# ── Search helpers ─────────────────────────────────────────────────────────────

def _exact(query: str) -> list[dict]:
    q = query.lower().strip()
    return [e for e in entries if e["word"].lower() == q]


def _fuzzy(query: str, top_k: int) -> list[dict]:
    # For short queries use ratio (full-string) to avoid suffix-match false positives
    # e.g. "adlu" matching "beigadlu" instead of "addlu".
    scorer = fuzz.ratio if len(query) <= 6 else fuzz.WRatio
    results = process.extract(query, words, scorer=scorer, limit=top_k * 2)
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


def _definition_search(query: str, top_k: int) -> list[dict]:
    """Find entries whose definition contains a meaningful word from the query.

    Tokens are sorted by specificity (fewest definition matches first) so rare
    content words like 'addlu' or 'ekko' rank above common words like 'tyder'.
    """
    raw_tokens = [t.lower().strip(".,?!") for t in query.split() if len(t.strip(".,?!")) >= 2]
    if not raw_tokens:
        return []

    # Resolve each token to the best matching vocab word (exact or fuzzy).
    resolved: list[str] = []
    for tok in raw_tokens:
        if tok in _def_word_to_idxs:
            resolved.append(tok)
        else:
            hits = process.extract(tok, _def_vocab, scorer=fuzz.ratio, limit=1)
            if hits and hits[0][1] >= 82:
                resolved.append(hits[0][0])

    if not resolved:
        return []

    # Most specific (rarest) tokens first — stops common words from dominating.
    resolved.sort(key=lambda t: len(_def_word_to_idxs.get(t, [])))

    patterns = [re.compile(r'\b' + re.escape(tok) + r'\b') for tok in resolved]

    seen_idx: set[int] = set()
    ordered_idxs: list[int] = []
    for tok in resolved:
        for idx in _def_word_to_idxs.get(tok, []):
            if idx not in seen_idx:
                seen_idx.add(idx)
                ordered_idxs.append(idx)

    out: list[dict] = []
    seen_words: set[str] = set()
    for idx in ordered_idxs:
        e = entries[idx]
        defn = e["definition"].lower()
        if any(p.search(defn) for p in patterns) and e["word"] not in seen_words:
            seen_words.add(e["word"])
            out.append(e)
        if len(out) >= top_k:
            break
    return out


def _rewrite_query(query: str) -> str:
    """
    Strip meta-question framing so the embedding targets the concept, not the question.
    "korleis seier ein trøytt på vossamål?" → "trøytt trett sliten"
    Falls back to the original query on any error.
    """
    try:
        resp = _get_client().chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content":
                    "Extract the core concept(s) the user wants to look up in the Vossamål dialect "
                    "dictionary. Return only 1–4 keywords or short phrases (Norwegian or English), "
                    "space-separated. No explanation, no punctuation."},
                {"role": "user", "content": query},
            ],
            max_tokens=30,
            temperature=0,
        )
        rewritten = resp.choices[0].message.content.strip()
        return rewritten if rewritten else query
    except Exception:
        return query


def _semantic(query: str, top_k: int) -> list[dict]:
    if _embeddings is None:
        return []
    search_query = _rewrite_query(query)
    print(f"[semantic] rewritten: {search_query!r}")
    resp  = _get_client().embeddings.create(model=EMBED_MODEL, input=[search_query])
    qvec  = np.array(resp.data[0].embedding, dtype=np.float32)
    norms = np.linalg.norm(_embeddings, axis=1)
    sims  = _embeddings @ qvec / (norms * np.linalg.norm(qvec) + 1e-9)
    top   = np.argsort(sims)[-top_k:][::-1]
    print(f"[semantic] top scores: {[(entries[int(i)]['word'], round(float(sims[i]),3)) for i in top]}")
    results = []
    for i in top:
        entry = dict(entries[int(i)])
        entry["score"] = round(float(sims[i]), 4)
        entry["rewritten_query"] = search_query
        entry["search_method"] = "semantic"
        results.append(entry)
    return results


def _tag(results: list[dict], method: str) -> list[dict]:
    return [{**e, "search_method": method} for e in results]


def combined_search(query: str, top_k: int = 5) -> list[dict]:
    """Exact → token-exact → (fuzzy + definition) → semantic."""
    exact = _exact(query)
    if exact:
        extra = _semantic(query, top_k) if _embeddings is not None else []
        seen  = {e["word"] for e in exact}
        combined = _tag(exact, "exact") + _tag(
            [e for e in extra if e["word"] not in seen], "semantic"
        )
        return combined[:top_k]

    # If any individual token is a known headword, return it directly.
    # Handles "kva tyder aoabur" where "aoabur" doesn't appear in any definition.
    token_hits: list[dict] = []
    seen_tok: set[str] = set()
    for tok in query.lower().split():
        tok_clean = tok.strip(".,?!")
        if len(tok_clean) >= 3 and tok_clean in _word_to_idx:
            e = entries[_word_to_idx[tok_clean]]
            if e["word"] not in seen_tok:
                seen_tok.add(e["word"])
                token_hits.append(e)
    if token_hits:
        return _tag(token_hits[:top_k], "exact")

    # For short queries run both fuzzy (typo tolerance) and definition search,
    # then merge — definition hits come first as they're more meaningful.
    if len(query.split()) <= 2:
        fuzzy = _fuzzy(query, top_k)
        defn  = _definition_search(query, top_k)
        if fuzzy or defn:
            seen: set[str] = set()
            merged: list[dict] = []
            for e in _tag(defn, "definition") + _tag(fuzzy, "fuzzy"):
                if e["word"] not in seen:
                    seen.add(e["word"])
                    merged.append(e)
                if len(merged) >= top_k:
                    break
            if merged:
                return merged

    defn_hits = _definition_search(query, top_k)
    if defn_hits:
        return _tag(defn_hits, "definition")

    return _semantic(query, top_k)


def _format_context(results: list[dict]) -> str:
    lines = []
    for e in results:
        line = f"• {e['word']} ({e['pos']}): {e['definition']}"
        if e.get("notes"):
            line += f"  [{e['notes']}]"
        if e.get("examples"):
            line += "  Eksempel: " + " / ".join(f"«{x}»" for x in e["examples"])
        # Append AI context if available — not shown to users, but helps the LLM answer better
        ctx = _enriched.get(e["word"], {}).get("context", "")
        if ctx:
            line += f"\n  (kontekst: {ctx})"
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


class EntryUpdate(BaseModel):
    word: str
    pos: str
    definition: str
    notes: Optional[str] = None
    examples: list[str] = []


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/admin")
def admin_interface():
    """Serve the admin web interface."""
    return FileResponse("admin.html")


@app.get("/random")
def random_entry():
    import random as _random
    return _random.choice(entries)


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


# ── Admin Endpoints ────────────────────────────────────────────────────────────

@app.get("/admin/entries")
def list_entries(
    skip: int = 0,
    limit: int = 100,
    _auth: bool = Depends(verify_admin)
):
    """List all dictionary entries (paginated)."""
    return {
        "total": len(entries),
        "skip": skip,
        "limit": limit,
        "entries": entries[skip:skip + limit]
    }


@app.get("/admin/entries/{word}")
def get_entry(word: str, _auth: bool = Depends(verify_admin)):
    """Get a specific dictionary entry by word."""
    idx = _word_to_idx.get(word.lower())
    if idx is None:
        raise HTTPException(status_code=404, detail=f"Word '{word}' not found")
    return entries[idx]


@app.put("/admin/entries/{word}")
def update_entry(word: str, update: EntryUpdate, _auth: bool = Depends(verify_admin)):
    """Update an existing dictionary entry."""
    idx = _word_to_idx.get(word.lower())
    if idx is None:
        raise HTTPException(status_code=404, detail=f"Word '{word}' not found")
    
    # Build updated entry
    updated_entry = {
        "word": update.word,
        "pos": update.pos,
        "notes": update.notes,
        "definition": update.definition,
        "examples": update.examples,
        "full_entry": f"{update.word} ({update.pos}): {update.definition}"
    }
    
    # Update in-memory
    entries[idx] = updated_entry
    
    # Write to file
    JSONL_PATH.write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n",
        encoding="utf-8"
    )
    
    # Reload all data structures
    _reload_data()
    
    return {"message": "Entry updated successfully", "entry": updated_entry}


@app.post("/admin/entries")
def create_entry(entry: EntryUpdate, _auth: bool = Depends(verify_admin)):
    """Create a new dictionary entry."""
    if entry.word.lower() in _word_to_idx:
        raise HTTPException(status_code=400, detail=f"Word '{entry.word}' already exists")
    
    # Build new entry
    new_entry = {
        "word": entry.word,
        "pos": entry.pos,
        "notes": entry.notes,
        "definition": entry.definition,
        "examples": entry.examples,
        "full_entry": f"{entry.word} ({entry.pos}): {entry.definition}"
    }
    
    # Add to entries
    entries.append(new_entry)
    
    # Write to file
    JSONL_PATH.write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n",
        encoding="utf-8"
    )
    
    # Reload all data structures
    _reload_data()
    
    return {"message": "Entry created successfully", "entry": new_entry}


@app.delete("/admin/entries/{word}")
def delete_entry(word: str, _auth: bool = Depends(verify_admin)):
    """Delete a dictionary entry."""
    idx = _word_to_idx.get(word.lower())
    if idx is None:
        raise HTTPException(status_code=404, detail=f"Word '{word}' not found")
    
    deleted_entry = entries[idx]
    
    # Remove from entries
    entries.pop(idx)
    
    # Write to file
    JSONL_PATH.write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n",
        encoding="utf-8"
    )
    
    # Reload all data structures
    _reload_data()
    
    return {"message": "Entry deleted successfully", "entry": deleted_entry}
