
import pymupdf
import json
import re
import os
from datetime import datetime

# Open PDF
path = r"C:\Users\Dell\Desktop\Python\Week_6\sample.pdf"
doc = pymupdf.open(path)

chunks = []
chunk_size = 1000
chunk_index = 0
section = "Introduction"
created_date = datetime.now().strftime("%Y-%m-%d")

# Extract text and headings
for page_no, page in enumerate(doc, 1):
    data = page.get_text("dict")

    for block in data["blocks"]:
        if "lines" not in block:
            continue

        for line in block["lines"]:
            for span in line["spans"]:
                text = span["text"].strip()

                if not text:
                    continue

                # Detect heading using font size
                if span["size"] >= 16:
                    section = text

    # Create chunks
    text = page.get_text()
    words = text.split()

    for i in range(0, len(words), chunk_size // 5):
        content = " ".join(words[i:i + chunk_size // 5])

        if not content:
            continue

        chunk_index += 1

        chunk = {
            "chunk_id": f"{os.path.basename(path)}_{page_no}_{chunk_index}",
            "source_file": os.path.basename(path),
            "page": page_no,
            "section": section,
            "created_date": created_date,
            "chunk_index": chunk_index,
            "word_count": len(content.split()),
            "doc_type": "PDF",
            "ingested_at": datetime.now().isoformat(),
            "text": content
        }

        chunks.append(chunk)

# Save as JSON Lines
with open("chunks.jsonl", "w", encoding="utf-8") as f:
    for chunk in chunks:
        f.write(json.dumps(chunk) + "\n")

# Citation function
def describe_chunk(chunk):
    return f"{chunk['source_file']}, page {chunk['page']}, {chunk['section']}"

# Print 3 examples
for chunk in chunks[:3]:
    print(json.dumps(chunk, indent=2))
    print("Citation:", describe_chunk(chunk))
    print()

print("Total chunks:", len(chunks))
print("Saved successfully to chunks.jsonl")
