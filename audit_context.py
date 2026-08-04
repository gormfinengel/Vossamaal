import json, re

entries = json.load(open('vossamaal.json', encoding='utf-8'))
words = {e['word']: e['definition'] for e in entries}

see_also = re.compile(r'sj\xe5\s*[\xab\"]([^\xbb\"]+)[\xbb\"]', re.IGNORECASE)

chains = []
for e in entries:
    m = see_also.search(e['definition'])
    if m:
        target = m.group(1).strip()
        target_def = words.get(target, '(NOT FOUND)')
        chains.append((e['word'], target, target_def))

print(f'Total see-also refs: {len(chains)}')
circular = [(w, t, td) for w, t, td in chains if see_also.search(td)]
print(f'Circular (A -> B -> sja A or C): {len(circular)}')
for w, t, td in circular:
    print(f'  {w!r} -> {t!r} -> {td[:80]!r}')
