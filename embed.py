"""
embed.py
--------
One-time script: generates embeddings for all dictionary entries and saves
them to embeddings.npy.

Run once before starting the API:
    python embed.py

Requires OPENAI_API_KEY in your environment (or a .env file).
Cost: ~3900 entries × ~30 tokens = ~117K tokens ≈ $0.002 with text-embedding-3-small
"""

import json
import os
import numpy as np
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

JSONL_PATH    = Path("vossamaal.jsonl")
EMBEDDINGS_PATH = Path("embeddings.npy")
ENTRIES_PATH  = Path("entries_index.json")   # ordered list of words (for lookup)
MODEL         = "text-embedding-3-small"
BATCH_SIZE    = 500                          # OpenAI allows up to 2048 per request


def main() -> None:
    client = OpenAI()

    # Load entries
    entries = [json.loads(line) for line in JSONL_PATH.read_text(encoding="utf-8").splitlines()]
    print(f"Loaded {len(entries)} entries from {JSONL_PATH}")

    # Build the text to embed for each entry.
    # full_entry is already "word (pos): definition" — good for semantic search.
    # We also prepend the word itself so exact-word queries rank it higher.
    texts = [e["full_entry"] for e in entries]

    # Embed in batches
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        resp  = client.embeddings.create(model=MODEL, input=batch)
        # Results come back in the same order
        all_embeddings.extend(r.embedding for r in resp.data)
        print(f"  embedded {min(i + BATCH_SIZE, len(texts))}/{len(texts)}")

    # Save as float32 array  (shape: n_entries × embedding_dim)
    matrix = np.array(all_embeddings, dtype=np.float32)
    np.save(EMBEDDINGS_PATH, matrix)
    print(f"Saved embeddings → {EMBEDDINGS_PATH}  shape={matrix.shape}")

    # Save a minimal index so the API can map row → entry without loading all JSON
    index = [{"word": e["word"], "pos": e["pos"]} for e in entries]
    ENTRIES_PATH.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    print(f"Saved entry index → {ENTRIES_PATH}")


if __name__ == "__main__":
    main()
