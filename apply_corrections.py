"""
apply_corrections.py
--------------------
Applies manual corrections from corrections.json to vossamaal.json,
then regenerates vossamaal.jsonl.

Run after parse_dictionary.py whenever corrections.json is updated:
    python apply_corrections.py

Corrections with action "NEEDS_CONFIRMATION" are skipped with a warning.
"""

import json
from pathlib import Path

JSON_PATH   = Path("vossamaal.json")
JSONL_PATH  = Path("vossamaal.jsonl")
CORR_PATH   = Path("corrections.json")


def apply(entries: list[dict], corrections: list[dict]) -> list[dict]:
    # Build a word → index map for fast lookup
    # (if multiple entries share a word, we take the first match)
    word_index: dict[str, int] = {}
    for i, e in enumerate(entries):
        if e["word"] not in word_index:
            word_index[e["word"]] = i

    to_delete: set[int] = set()

    for corr in corrections:
        action = corr["action"]
        word   = corr["word"]

        if action == "NEEDS_CONFIRMATION":
            print(f"  [SKIP] '{word}' — {corr.get('reason', '')}")
            continue

        idx = word_index.get(word)
        if idx is None:
            print(f"  [WARN] Word not found: '{word}'")
            continue

        if action == "delete":
            to_delete.add(idx)
            print(f"  [DELETE] '{word}'")

        elif action == "update":
            updates = corr.get("updates", {})
            old_word = entries[idx]["word"]
            entries[idx].update(updates)
            # Rebuild full_entry after any update
            e = entries[idx]
            e["full_entry"] = f"{e['word']} ({e['pos']}): {e['definition']}"
            # If the word itself changed, update the index
            if "word" in updates and updates["word"] != old_word:
                del word_index[old_word]
                word_index[updates["word"]] = idx
            print(f"  [UPDATE] '{old_word}'" +
                  (f" → '{updates['word']}'" if "word" in updates else "") +
                  (f"  def: {updates['definition'][:50]}..." if "definition" in updates else ""))

        else:
            print(f"  [WARN] Unknown action '{action}' for '{word}'")

    # Remove deleted entries (highest index first to preserve positions)
    result = [e for i, e in enumerate(entries) if i not in to_delete]
    return result


def save_jsonl(entries: list[dict]) -> None:
    with open(JSONL_PATH, "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")


def main() -> None:
    entries     = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    corrections = json.loads(CORR_PATH.read_text(encoding="utf-8"))["corrections"]

    print(f"Loaded {len(entries)} entries, {len(corrections)} corrections\n")
    result = apply(entries, corrections)
    print(f"\n{len(entries) - len(result)} entries deleted, "
          f"{len(result)} entries remain")

    JSON_PATH.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    save_jsonl(result)
    print(f"Saved → {JSON_PATH}  +  {JSONL_PATH}")


if __name__ == "__main__":
    main()
