
import os
import json
import hashlib
import re

from extract import extract_text


# Chunk settings
CHUNK_SIZE = 500
OVERLAP = 50


# Function 1: Split text into chunks
def create_chunks(text):

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = start + CHUNK_SIZE

        chunk = " ".join(words[start:end])

        chunks.append(chunk)

        start += CHUNK_SIZE - OVERLAP

    return chunks


# Function 2: Create stable chunk ID
def create_chunk_id(filename, chunk_index, text):

    content = f"{filename}_{chunk_index}_{text}"

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()[:16]


# Main function
def main():

    folder = "data"

    all_chunks = []

    for filename in sorted(os.listdir(folder)):

        path = os.path.join(folder, filename)

        if not os.path.isfile(path):
            continue

        ext = os.path.splitext(filename)[1].lower()

        if ext not in [".pdf", ".docx", ".txt"]:
            continue

        # Extract document text
        sections = extract_text(path)

        document_chunks = []

        # Process each page or section separately
        for section_index, section in enumerate(sections):

            chunks = create_chunks(section)

            for chunk_index, chunk in enumerate(chunks):

                chunk_id = create_chunk_id(
                    filename,
                    len(document_chunks),
                    chunk
                )

                metadata = {
                    "chunk_id": chunk_id,
                    "document_name": filename,
                    "file_type": ext,
                    "page_or_section": section_index + 1,
                    "chunk_index": len(document_chunks),
                    "text": chunk,
                    "word_count": len(chunk.split())
                }

                document_chunks.append(metadata)

                all_chunks.append(metadata)

        print(
            f"{filename}: {len(document_chunks)} chunks"
        )

    # Save all chunks in JSONL format
    with open(
        "chunks.jsonl",
        "w",
        encoding="utf-8"
    ) as file:

        for chunk in all_chunks:

            file.write(
                json.dumps(chunk, ensure_ascii=False) + "\n"
            )

    # Statistics
    if all_chunks:

        word_counts = [
            chunk["word_count"]
            for chunk in all_chunks
        ]

        average = sum(word_counts) / len(word_counts)

        print("\nCHUNKING STATISTICS")
        print("---------------------------")

        print("Total chunks:", len(all_chunks))

        print("Average tokens/words per chunk:", round(average, 2))

        print("Smallest chunk:", min(word_counts))

        print("Largest chunk:", max(word_counts))

        print("Output saved: chunks.jsonl")

    else:
        print("No chunks created.")


if __name__ == "__main__":
    main()
