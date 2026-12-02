
import json, uuid
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

# Load model and database
model = SentenceTransformer("all-MiniLM-L6-v2")
db = QdrantClient(path="qdrant_db")
NAME = "documents"

# Load chunks and embeddings
with open("chunks.jsonl", encoding="utf-8") as f:
    chunks = {c["chunk_id"]: c for c in map(json.loads, f)}

with open("embeddings.jsonl", encoding="utf-8") as f:
    vectors = [json.loads(line) for line in f]

# Create collection with HNSW index
if not db.collection_exists(NAME):
    db.create_collection(
        collection_name=NAME,
        vectors_config=models.VectorParams(
            size=len(vectors[0]["embedding"]),
            distance=models.Distance.COSINE
        )
    )

# Store vectors and metadata
points = []
for v in vectors:
    c = chunks[v["chunk_id"]]
    points.append(models.PointStruct(
        id=str(uuid.uuid5(uuid.NAMESPACE_DNS, v["chunk_id"])),
        vector=v["embedding"],
        payload={
            "source": c["document_name"],
            "page": c["page_or_section"],
            "doc_type": c["file_type"].replace(".", "").lower(),
            "text": c["text"]
        }
    ))

for i in range(0, len(points), 64):
    db.upsert(collection_name=NAME, points=points[i:i+64])

# Create metadata index for filtering
db.create_payload_index(
    collection_name=NAME,
    field_name="doc_type",
    field_schema=models.PayloadSchemaType.KEYWORD
)

print("Vectors stored:", len(points))


# Search function
def search(query, top_k=3, filters=None, threshold=0.35):

    query_vector = model.encode(
        query, normalize_embeddings=True
    ).tolist()

    conditions = [
        models.FieldCondition(
            key=key,
            match=models.MatchValue(value=value)
        )
        for key, value in (filters or {}).items()
    ]

    results = db.query_points(
        collection_name=NAME,
        query=query_vector,
        query_filter=models.Filter(must=conditions) if conditions else None,
        limit=top_k
    ).points

    found = False

    for r in results:
        if r.score < threshold:
            continue

        found = True
        p = r.payload

        print("\nSource:", p["source"])
        print("Page:", p["page"])
        print("Score:", round(r.score, 3))
        print("Snippet:", p["text"][:200])

    if not found:
        print("No relevant results found.")


# Test 10 queries manually
for i in range(10):
    q = input(f"\nEnter query {i+1}: ")
    print("\nTOP 3 RESULTS")
    search(q, top_k=3)

# Test metadata filter
print("\nPDF FILTER TEST")
search(
    "What are the main recommendations?",
    top_k=3,
    filters={"doc_type": "pdf"}
)

db.close()
