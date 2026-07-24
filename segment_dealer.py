from docx import Document
import csv
import re

def process_document(input_docx, output_csv):
    # List of valid elaborations
    valid_elaborations = ["adj", "adv", "f", "m", "n", "ordlag", "v"]
    
    # Read the Word document
    doc = Document(input_docx)
    
    # Initialize variables
    entries = []
    start_processing = False
    
    # Process each paragraph in the document
    for para in doc.paragraphs:
        text = para.text.strip()
        
        # Skip empty lines
        if not text:
            continue
            
        # Start processing when we find "abesa"
        if text.lower().startswith("abesa"):
            start_processing = True
            
        if not start_processing:
            continue
            
        # Try to parse the line
        # Expected format: word elaboration. definition
        match = re.match(r'^(\w+)\s+([^.]+)\.\s*(.+)$', text)
        if match:
            word = match.group(1)
            elaboration = match.group(2).strip()
            definition = match.group(3).strip()
            
            # Check if elaboration is valid
            elab_found = False
            for valid_elab in valid_elaborations:
                if valid_elab in elaboration.lower():
                    elab_found = True
                    elaboration = valid_elab
                    break
            
            if elab_found:
                entries.append([word, f"{elaboration}. {definition}"])
    
    # Write to CSV file
    with open(output_csv, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        for entry in entries:
            writer.writerow(entry)

# Example usage
if __name__ == "__main__":
    input_file = "VossamaaletIOrdOgVendingar.docx"  # Replace with your input file path
    output_file = "ny.csv"       # Replace with desired output file path
    process_document(input_file, output_file)