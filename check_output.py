"""Show representative uncertain cases for human review."""
import json, re
from docx import Document

with open("vossamaal.json", encoding="utf-8") as f:
    entries = json.load(f)

PACKED = re.compile(r"\.\s+[a-zæøå][^,\n]+,\s*(?:\([^)]+\)\s+)?(?:adj|adv|ordlag|[fmnv])\.")
print("=== PACKED ===")
for e in entries:
    if PACKED.search(e["definition"]):
        print(f"\n  WORD: {e[chr(119)+chr(111)+chr(114)+chr(100)]!r}")
        print(f"  DEF : {e['definition']}")

print("\n\n=== EMPTY DEFINITIONS ===")
for i, e in enumerate(entries):
    if not e["definition"].strip():
        nxt = entries[i+1] if i+1 < len(entries) else None
        print(f"\n  WORD: {e['word']!r}  pos={e['pos']}")
        if nxt:
            print(f"  NEXT: word={nxt['word']!r}  pos={nxt['pos']}  def={nxt['definition'][:70]!r}")

doc = Document("VossamaaletIOrdOgVendingar.docx")
targets = {"blote", "fant", "kjyrkjesnik", "klurku", "korsin"}
print("\n\n=== RAW DOCX AROUND EMPTY-DEF ENTRIES ===")
buf = []
for para in doc.paragraphs:
    t = para.text.strip()
    if not t: continue
    buf.append(t)
    if len(buf) > 3: buf.pop(0)
    for target in targets:
        if target in t.lower():
            for line in buf: print(f"  {line!r}")
            print()
            break
