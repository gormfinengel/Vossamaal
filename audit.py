import json, re
from pathlib import Path

entries = json.load(open('vossamaal.json', encoding='utf-8'))
issues = []

for i, e in enumerate(entries):
    w  = e['word']
    d  = e['definition'].strip()
    pos = e['pos']
    flags = []

    # ── Word-level checks ─────────────────────────────────────────────────
    if w.endswith('.') or w.endswith(','):
        flags.append('word ends with punctuation')

    # Digits in word that aren't part of a conjugation variant like (-1)
    if re.search(r'\d', w) and not re.search(r'\(.*\d.*\)', w):
        flags.append('digit in word')

    # Word contains sentence boundary (period + space outside parens)
    w_outside_parens = re.sub(r'\([^)]*\)', '', w)
    if '. ' in w_outside_parens:
        flags.append('word spans sentence boundary')

    # Word starts with quote or looks like a definition fragment
    if w.startswith('«'):
        flags.append('word starts with angle-quote')

    # Stray OCR artefacts: numbers standing in for letters
    if re.search(r'(?<=[a-zA-ZæøåÆØÅ])1(?=[a-zA-ZæøåÆØÅ])', w):
        flags.append('possible 1→l OCR in word')

    # ── Definition-level checks ───────────────────────────────────────────
    if not d:
        flags.append('EMPTY definition')
    elif len(d) < 4:
        flags.append(f'very short def: {d!r}')

    # Still-packed: another entry hiding in the definition
    if re.search(r'\.\s+[a-zæøå][^,\n]{2,25},\s*(?:\([^)]+\)\s+)?(?:adj|adv|ordlag|[fmnv])\.', d):
        flags.append('possibly still packed')

    # Stray OCR digit in definition
    if re.search(r'(?<=[a-zA-ZæøåÆØÅ])1(?=[a-zA-ZæøåÆØÅ])', d):
        flags.append('possible 1→l OCR in def')

    # Definition looks like it starts with a POS abbreviation (leftover header)
    if re.match(r'^(adj|adv|[fmnv])\.\s', d):
        flags.append('def starts with POS (orphan continuation?)')

    # ── Collect ───────────────────────────────────────────────────────────
    if flags:
        issues.append((i, w, pos, d, flags))

# Group by flag type for summary
from collections import Counter
all_flags = [f for _, _, _, _, fs in issues for f in fs]
summary = Counter(all_flags)

print(f"Total suspicious entries: {len(issues)} / {len(entries)}\n")
print("By type:")
for flag, count in summary.most_common():
    print(f"  {count:4}  {flag}")

print("\n" + "="*70)
print("FULL LIST")
print("="*70)
for i, w, pos, d, flags in issues:
    print(f'\n[{i:4}] {w!r} ({pos})')
    for f in flags:
        print(f'       ⚠  {f}')
    print(f'       def: {d[:80]!r}')
