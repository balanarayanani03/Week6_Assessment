
import numpy as np
from qdrant_client import QdrantClient, models

# Connect to Qdrant
client = QdrantClient(url="http://localhost:6333")
collection = "documents"

# Create collection
client.recreate_collection(
    collection_name=collection,
    vectors_config=models.VectorParams(
        size=384, distance=models.Distance.COSINE
    )
)

# Insert 30 points
np.random.seed(42)
points = [
    models.PointStruct(
        id=i,
        vector=np.random.rand(384).tolist(),
        payload={
            "source": f"doc_{i}.pdf",
            "page": i + 1,
            "category": ["HR", "IT", "Sales"][i % 3],
            "text": f"Document number {i}"
        }
    )
    for i in range(1, 31)
]

client.upsert(collection_name=collection, points=points)
print("Points before re-upsert:", client.count(collection).count)

# 1. Filter search: category HR and page >= 3
result = client.query_points(
    collection_name=collection,
    query=np.random.rand(384).tolist(),
    query_filter=models.Filter(
        must=[
            models.FieldCondition(
                key="category",
                match=models.MatchValue(value="HR")
            ),
            models.FieldCondition(
                key="page",
                range=models.Range(gte=3)
            )
        ]
    ),
    limit=10,
    with_payload=True
)

print("\nFiltered search results:")
for p in result.points:
    print(p.id, p.score, p.payload)

# 2. Re-upsert same IDs with changed text
updated = [
    models.PointStruct(
        id=i,
        vector=np.random.rand(384).tolist(),
        payload={"source": f"doc_{i}.pdf",
                 "page": i + 1,
                 "category": ["HR", "IT", "Sales"][i % 3],
                 "text": "Updated document"}
    )
    for i in range(1, 31)
]

client.upsert(collection_name=collection, points=updated)
print("\nPoints after re-upsert:", client.count(collection).count)

# 3. Create payload index
client.create_payload_index(
    collection_name=collection,
    field_name="category",
    field_schema=models.PayloadSchemaType.KEYWORD
)
print("\nCategory index created!")

# 4. Delete HR points
client.delete(
    collection_name=collection,
    points_selector=models.FilterSelector(
        filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="category",
                    match=models.MatchValue(value="HR")
                )
            ]
        )
    )
)

print("Points after deletion:", client.count(collection).count)
