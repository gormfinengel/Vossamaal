import docx
import csv
import re

# List of words that start each alphabetical section
SECTION_STARTS = [
    "abesa", "baddla", "da va rao té dess", "eigast me", "fabrekk",
    "ga attu", "haddla me", "ia", "jamgjemling", "kabbe", "la",
    "madgjersausa", "nabb", "oddl", "rabb", "saddl", "ta aott"
]

elaboration = ["adj", "adv", "f", "m", "n", "ordlag", "v"]

def get_section_start(word):
    """Return the appropriate section start word for a given word"""
    word_lower = word.lower()
    for start in SECTION_STARTS:
        if word_lower < start.lower():
            return SECTION_STARTS[max(0, SECTION_STARTS.index(start) - 1)]
    return SECTION_STARTS[-1]

def extract_entries(doc_path):
    doc = docx.Document(doc_path)
    entries = []
    start_extracting = False
    current_word = None
    current_definition = None
    
    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
            
        if not start_extracting:
            # Start extracting when we see the first word "abesa"
            if text.lower().startswith("abesa"):
                start_extracting = True
            else:
                continue

        # Check if this is a new entry
        match = re.match(r'^(.+?),\s*(.+)$', text)
        
        if match:
            # If we have a previous entry, save it
            if current_word:
                entries.append([current_word, current_definition])
            
            # Start new entry
            word = match.group(1)
            definition = match.group(2)
            
            # Handle (tr. in the word part - it should be part of the definition
            tr_match = re.match(r'^(.*?)\s*\((tr\.[^)]+)\)\s*$', word)
            if tr_match:
                word = tr_match.group(1).strip()
                definition = f"({tr_match.group(2)}) {definition}"
            
            # Determine the elaboration type
            elaboration_type = next((el for el in elaboration if word.lower().startswith(el)), "f")
            current_word = word
            current_definition = f"{elaboration_type}. {definition}"
            
        elif current_word:  # This is a continuation of the previous definition
            # This is a continuation - append to current definition
            current_definition += " " + text
            
    # Don't forget to add the last entry
    if current_word:
        entries.append([current_word, current_definition])
            
    return entries

def save_to_csv(entries, csv_path):
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Word', 'Definition'])
        writer.writerows(entries)

if __name__ == "__main__":
    doc_path = "VossamaaletIOrdOgVendingar.docx"  # Change to your file name
    csv_path = "VossamaaletIOrdOgVendingar.csv"
    entries = extract_entries(doc_path)
    save_to_csv(entries, csv_path)
    print(f"Saved {len(entries)} entries to {csv_path}")
    
    

from collections import defaultdict

# Path to your CSV file
csv_path = '/Users/gorm/Downloads/Vossamaal/VossamaaletIOrdOgVendingar.csv'

# Dictionary to hold counts per letter
letter_counts = defaultdict(int)

with open(csv_path, encoding='utf-8') as f:
    reader = csv.reader(f)
    # Skip header if present
    header = next(reader)
    for row in reader:
        if not row or not row[0].strip():
            continue
        word = row[0].strip()
        first_letter = word[0].lower()
        if first_letter.isalpha():
            letter_counts[first_letter] += 1

# Print results
for letter in sorted(letter_counts):
    print(f"{letter.upper()}: {letter_counts[letter]}")
