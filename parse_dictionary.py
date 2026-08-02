"""
parse_dictionary.py
-------------------
Improved Vossamål dictionary parser.

Input : VossamaaletIOrdOgVendingar.docx
Output: vossamaal.json   — pretty-printed array of entry objects
        vossamaal.jsonl  — one JSON object per line (good for RAG / embeddings)

Each entry object:
  {
    "word":       headword (string),
    "pos":        part-of-speech abbreviation (string),
    "notes":      parenthesised note attached to POS, e.g. "(lang a)" (string|null),
    "definition": full definition text (string),
    "examples":   phrases found between «…» (list of strings),
    "full_entry": "word (pos): definition"  — ready for embedding
  }
"""

import re
import json
from docx import Document

# ── Part-of-speech markers ────────────────────────────────────────────────────
# Ordered longest → shortest so alternation never short-circuits a longer match.
POS_MARKERS = [
    "ub.pron", "tidsadv", "ordlag", "diftong",
    "adj", "adv", "pron", "tal",
    "f", "m", "n", "v",
]
_POS_INNER = "|".join(re.escape(p) for p in POS_MARKERS)

# ── Vossamål letter set ───────────────────────────────────────────────────────
# Vossamål uses grave-accented vowels (ò ù è à) in addition to standard
# Norwegian (æ ø å).  Include them wherever we test for "a lowercase letter".
_VOSS_LOWER = r"a-zæøåòùèàéóíáâêôûî"

# ── Regex: test whether a string STARTS with a dictionary entry ───────────────
# Used by the paren-aware split function below.
_ENTRY_START_RE = re.compile(
    r'^[' + _VOSS_LOWER + r'(]'       # lowercase letter or opening paren
    r'[^,\n]*'                         # rest of headword (anything but comma/newline)
    r',\s*'                            # comma separator
    r'(?:\([^)]+\)\s+)?'              # optional  (note)  after comma
    r'(?:' + _POS_INNER + r')\.'      # POS abbreviation + period
)

# ── Regex: extract example phrases ───────────────────────────────────────────
_EXAMPLE_RE = re.compile(r'«([^»]+)»')

# ── Regex: find POS inside an entry string ───────────────────────────────────
#
# Handles all three docx formats:
#   Format A:  word, POS. def
#   Format B:  word (note) POS. def        (no comma — common in OCR output)
#   Format C:  word (note), POS. def       (note before comma)
#
# Captures: (1) optional (note) after separator, (2) POS abbreviation
_POS_SEARCH_RE = re.compile(
    r'(?:,\s*|\s+)'                    # separator: comma+space  OR  whitespace
    r'(\([^)]+\))?\s*'                 # (1) optional  (note)  after separator
    r'(' + _POS_INNER + r')'           # (2) POS
    r'\.'
)


# ─────────────────────────────────────────────────────────────────────────────
# Text cleaning
# ─────────────────────────────────────────────────────────────────────────────

def clean(text: str) -> str:
    """Normalise text: fix soft hyphens, OCR artifacts, and whitespace."""
    # Soft hyphen (U+00AD) + any following space → remove entirely.
    # Rejoins words hyphenated across lines, e.g. "ord\xad lag" → "ordlag".
    text = re.sub(r'\u00ad\s*', '', text)
    # OCR artifact: '6' used as the letter 'ó' when adjacent to other letters.
    # e.g. "aka(6k)" → "aka(ók)",  "han 6k seg" → "han ók seg".
    # Safe: only fires when '6' is next to a letter, so "0,6275" stays unchanged.
    # Expanded to cover Vossamål accented letters as valid letter neighbours.
    _L = r'a-zA-ZæøåÆØÅòùèàéóíáâêôûî'
    text = re.sub(r'(?<=[' + _L + r'(])6|6(?=[' + _L + r')])', 'ó', text)
    # Collapse spaces and tabs
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()


# ─────────────────────────────────────────────────────────────────────────────
# Paragraph splitting
# ─────────────────────────────────────────────────────────────────────────────

def split_into_entries(text: str) -> list[str]:
    """
    Split a packed paragraph into individual dictionary entries.

    Two improvements over a plain regex approach:
    1. Parenthesis-aware: never splits at a period inside (...) notes,
       e.g. the '.' in '(tr. på 2 st.)' no longer triggers a false split.
    2. Section-header skipping: a single uppercase letter (A, B … T …)
       that acts as an alphabetical section header is skipped over so the
       first entry of that section is still split out correctly.
    """
    parts: list[str] = []
    seg_start = 0
    depth = 0

    for i, c in enumerate(text):
        if c == '(':
            depth += 1
        elif c == ')':
            depth = max(0, depth - 1)
        elif c in '.»' and depth == 0:
            # Find start of the next non-whitespace token
            j = i + 1
            while j < len(text) and text[j] in ' \t':
                j += 1
            # Skip a single-letter section header, e.g. "T " before "ta aott, …"
            if (j < len(text) - 1
                    and text[j].isupper()
                    and text[j + 1] == ' '):
                j += 2
                while j < len(text) and text[j] in ' \t':
                    j += 1
            # Only split if the remaining text starts a new entry
            if _ENTRY_START_RE.match(text[j:]):
                parts.append(text[seg_start:i + 1].strip())
                seg_start = j

    remaining = text[seg_start:].strip()
    if remaining:
        parts.append(remaining)

    return [p for p in parts if p]


# ─────────────────────────────────────────────────────────────────────────────
# Entry parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_entry(text: str) -> dict | None:
    """
    Parse one entry string into a structured dict.
    Returns None if the text does not look like a dictionary entry.

    Handles all docx formats:
      Format A:  word, POS. def
      Format B:  word (note) POS. def          (no comma)
      Format C:  word (note), POS. def         (note before comma)
    """
    m = _POS_SEARCH_RE.search(text)
    if not m:
        return None

    word       = text[:m.start()].strip()
    notes      = m.group(1)[1:-1].strip() if m.group(1) else None  # strip parens
    pos        = m.group(2)
    definition = text[m.end():].strip()

    if not word:
        return None

    # Reject fragments: an unmatched ')' means this is a mid-note continuation
    # from a previous paragraph that the OCR split, e.g. "på 3 st.), ordlag. …"
    if word.count(')') > word.count('('):
        return None

    # Format C: the note sat BEFORE the comma, so it ended up in 'word'.
    # Detect it: trailing parenthesised expression that contains spaces or
    # periods (grammatical notes), not just a word-form variant like "(-a)".
    if notes is None:
        trailing = re.search(r'\s*\(([^)]+)\)\s*$', word)
        if trailing:
            content = trailing.group(1)
            if ' ' in content or '.' in content:
                notes = content
                word  = word[:trailing.start()].strip()

    if not word:
        return None

    # ── Word-field OCR cleanup ────────────────────────────────────────────────
    # Strip stray trailing punctuation (period/comma left by line-break OCR)
    word = word.rstrip('.,')
    # Digit substitutions: in Vossamål words there are no digits — only OCR artifacts.
    #   6  →  ó   (most common; e.g. 61st → ólst, bó16 → bóló)
    #   1  →  l   (lowercase L misread as digit one)
    word = word.replace('6', 'ó').replace('1', 'l')
    if not word:
        return None

    # Reject words that are clearly definition text rather than headwords.
    # This check runs AFTER note extraction so entries whose note contains
    # '. ' (e.g. "dauadrepe (tr. på 1 og 3 st.)") are NOT wrongly rejected.
    # – angle-quote chars mean the "word" came from inside a definition
    #   (e.g. the «blota», f. pattern where f. marks feminine form)
    # – '. ' (period + space) means the string spans a sentence boundary
    if '«' in word or '»' in word or '. ' in word:
        return None

    # Example phrases
    examples = _EXAMPLE_RE.findall(definition)

    return {
        "word":       word,
        "pos":        pos,
        "notes":      notes,
        "definition": definition,
        "examples":   examples,
        "full_entry": f"{word} ({pos}): {definition}",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main extraction loop
# ─────────────────────────────────────────────────────────────────────────────

def extract_all(docx_path: str) -> list[dict]:
    """
    Read the docx and return a list of structured entry dicts.

    Key behaviours:
    - Paragraphs are split on '. headword, POS.' boundaries to separate
      entries that were packed into a single paragraph.
    - Text chunks that don't parse as an entry are appended to the
      previous entry's definition (handles definitions that wrap across
      paragraph boundaries in the docx).
    - Processing starts at the first paragraph beginning with 'abesa'
      (first real dictionary word) and runs to the end of the document.
    """
    doc = Document(docx_path)
    entries: list[dict] = []
    started = False
    pending_head: str | None = None   # headword text from a hanging-comma paragraph

    for para in doc.paragraphs:
        raw = clean(para.text)
        if not raw:
            continue

        # ── Combine a hanging headword from the previous paragraph ────────────
        # Some entries in the docx are split across two paragraphs:
        #   para N:   "granngjevele (tr.på 2 st.),"    ← headword, no POS
        #   para N+1: "adj. heilt tydeleg, …"          ← POS + definition
        # We save the headword line (including its trailing comma) and prepend
        # it to the next paragraph so the combined text parses correctly.
        if pending_head is not None:
            raw = pending_head + " " + raw
            pending_head = None

        # Skip everything before the first real entry
        if not started:
            if raw.lower().startswith("abesa"):
                started = True
            else:
                continue

        # ── Detect a hanging headword ─────────────────────────────────────────
        # A paragraph that ends with ',' and contains no POS is a headword
        # whose POS and definition are on the next paragraph.
        if raw.endswith(',') and not _POS_SEARCH_RE.search(raw):
            pending_head = raw
            continue

        parts = split_into_entries(raw)

        for part in parts:
            entry = parse_entry(part)
            if entry:
                entries.append(entry)
            elif entries:
                # Continuation of the previous entry (definition wrapped to
                # a new paragraph or was a dangling fragment after splitting)
                entries[-1]["definition"] += " " + part
                # Rebuild full_entry to include the appended text
                e = entries[-1]
                e["full_entry"] = f"{e['word']} ({e['pos']}): {e['definition']}"
                # Pick up any examples in the appended text
                entries[-1]["examples"] += _EXAMPLE_RE.findall(part)

    return entries


# ─────────────────────────────────────────────────────────────────────────────
# Output
# ─────────────────────────────────────────────────────────────────────────────

def save(entries: list[dict], base: str = "vossamaal") -> None:
    json_path  = f"{base}.json"
    jsonl_path = f"{base}.jsonl"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    print(f"Saved {len(entries)} entries → {json_path}  +  {jsonl_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    docx_path = sys.argv[1] if len(sys.argv) > 1 else "VossamaaletIOrdOgVendingar.docx"
    print(f"Reading: {docx_path}")
    entries = extract_all(docx_path)
    save(entries)
