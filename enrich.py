"""
enrich.py
---------
Generates an AI-written `context` + `tags` for every dictionary entry.
Results are stored in enriched.json — vossamaal.json is never modified.

The context field is used only for embeddings/semantic search, not shown to users.
Run this once before (re-)running embed.py.

    python enrich.py

Resumable: already-enriched entries are skipped, progress is saved every 50 entries.
Cost: ~3900 entries × ~200 tokens ≈ $0.10-0.20 with gpt-4o-mini.
"""

import asyncio
import json
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

JSON_PATH    = Path("vossamaal.json")
ENRICHED_PATH = Path("enriched.json")
MODEL        = "gpt-4o-mini"
CONCURRENCY  = 12   # simultaneous requests
SAVE_EVERY   = 50   # write progress to disk this often

PROMPT_TEMPLATE = """\
Du er ekspert på Vossamål, ein tradisjonell dialekt frå Voss i Vestland, Noreg.

Eg vil at du utvidar dette ordbokoppslagets metadata med to felt:
1. "context": 1–2 setningar på bokmål som forklarar kva ordet tyder, kva det \
handlar om, og i kva samanheng det vert brukt. Skriv det slik at ein person som \
søkjer etter t.d. "dyr", "kjensler" eller "reiskap" vil finna ordet. Ver konkret \
og unngå å berre gjenta definisjonen.
2. "tags": ei liste med 1–4 norske emneord frå dette settet (bruk berre desse): \
dyr, natur, kropp, kjensler, gard, reiskap, mat, bygd, tid, vêr, handling, \
eigenskap, relasjon, stad, mengde, språk, anna.

Oppslagsord: {word} ({pos})
Definisjon: {definition}
{examples_line}
Svar KUN med gyldig JSON, ingen anna tekst:
{{"context": "...", "tags": ["..."]}}"""

VALID_TAGS = {
    "dyr", "natur", "kropp", "kjensler", "gard", "reiskap", "mat",
    "bygd", "tid", "vêr", "handling", "eigenskap", "relasjon",
    "stad", "mengde", "språk", "anna",
}


def _build_prompt(entry: dict) -> str:
    examples_line = ""
    if entry.get("examples"):
        examples_line = "Døme: " + " / ".join(f"«{ex}»" for ex in entry["examples"]) + "\n"
    return PROMPT_TEMPLATE.format(
        word=entry["word"],
        pos=entry["pos"],
        definition=entry["definition"],
        examples_line=examples_line,
    )


def _parse_response(text: str) -> dict | None:
    """Extract JSON from the model response, tolerating minor formatting noise."""
    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text.strip())
    try:
        data = json.loads(text)
        context = str(data.get("context", "")).strip()
        raw_tags = data.get("tags", [])
        tags = [t for t in raw_tags if t in VALID_TAGS]
        if not context:
            return None
        return {"context": context, "tags": tags}
    except (json.JSONDecodeError, TypeError):
        return None


async def _enrich_entry(
    client: AsyncOpenAI,
    entry: dict,
    sem: asyncio.Semaphore,
) -> tuple[str, dict | None]:
    """Return (word, result_dict_or_None)."""
    async with sem:
        try:
            resp = await client.chat.completions.create(
                model=MODEL,
                temperature=0.3,
                max_tokens=200,
                messages=[{"role": "user", "content": _build_prompt(entry)}],
            )
            result = _parse_response(resp.choices[0].message.content or "")
            return entry["word"], result
        except Exception as exc:
            print(f"  ERROR {entry['word']!r}: {exc}", file=sys.stderr)
            return entry["word"], None


async def main() -> None:
    entries: list[dict] = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    print(f"Loaded {len(entries)} entries from {JSON_PATH}")

    # Load existing progress
    enriched: dict[str, dict] = {}
    if ENRICHED_PATH.exists():
        enriched = json.loads(ENRICHED_PATH.read_text(encoding="utf-8"))
        print(f"Resuming — {len(enriched)} already enriched, {len(entries) - len(enriched)} remaining")

    todo = [e for e in entries if e["word"] not in enriched]
    if not todo:
        print("All entries already enriched.")
        return

    client = AsyncOpenAI()
    sem = asyncio.Semaphore(CONCURRENCY)

    done = 0
    errors = 0

    # Process in chunks so we can save progress regularly
    for chunk_start in range(0, len(todo), SAVE_EVERY):
        chunk = todo[chunk_start : chunk_start + SAVE_EVERY]
        tasks = [_enrich_entry(client, e, sem) for e in chunk]
        results = await asyncio.gather(*tasks)

        for word, data in results:
            if data:
                enriched[word] = data
                done += 1
            else:
                errors += 1

        # Save progress after each chunk
        ENRICHED_PATH.write_text(
            json.dumps(enriched, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        total_done = len(enriched)
        print(f"  {total_done}/{len(entries)} enriched  ({errors} errors so far)")

    print(f"\nDone. {done} new entries enriched, {errors} errors.")
    print(f"Saved → {ENRICHED_PATH}")
    print("\nNext step: re-run embed.py to regenerate embeddings with the new context.")


if __name__ == "__main__":
    asyncio.run(main())
