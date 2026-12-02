
import pymupdf
import chromadb
import uuid
import hashlib
import os

# Create database
client = chromadb.PersistentClient(path="./my_database")
collection = client.get_or_create_collection("documents")

NAMESPACE = uuid.NAMESPACE_DNS
path = r"C:\Users\Dell\Desktop\Python\Week_6\sample.pdf"
source = os.path.basename(path)

# Extract PDF into page-wise chunks
def get_chunks(edit=False):
    doc = pymupdf.open(path)
    chunks = []

    for page_no, page in enumerate(doc, 1):
        text = page.get_text().strip()

        # Simulate editing one paragraph
        if edit and page_no == 1:
            text = text.replace(
                "Machine learning",
                "Advanced machine learning", 1
            )

        if text:
            chunks.append({
                "id": str(uuid.uuid5(
                    NAMESPACE, f"{source}:{page_no}:0"
                )),
                "text": text,
                "source": source,
                "page": page_no,
                "chunk_index": 0
            })

    doc.close()
    return chunks

# Upsert and count changed chunks
def index_document(chunks):
    old = collection.get(
        where={"source": source},
        include=["documents"]
    )

    old_data = dict(zip(old["ids"], old["documents"]))

    changed = sum(
        old_data.get(c["id"]) != c["text"]
        for c in chunks
    )

    collection.upsert(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[{
            "source": c["source"],
            "page": c["page"],
            "chunk_index": c["chunk_index"]
        } for c in chunks]
    )

    return changed

# Run 1: First indexing
chunks = get_chunks()
index_document(chunks)
print("Run 1:", collection.count(), "points")

# Run 2: Same document
chunks = get_chunks()
index_document(chunks)
print("Run 2 (no change):", collection.count(), "points")

# Run 3: Edit and re-index
chunks = get_chunks(edit=True)
changed = index_document(chunks)
print("Run 3 (1 edit):", collection.count(),
      "points,", changed, "replaced")

# Delete all chunks of this file
collection.delete(where={"source": source})
print("After deletion:", collection.count(), "points")

# Bonus: Calculate file hash
def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

print("PDF SHA-256:", file_hash(path))
