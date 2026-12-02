
import numpy as np
from qdrant_client import QdrantClient, models

# Connect to Qdrant
client = QdrantClient(url="http://localhost:6333")

# Create collection
client.recreate_collection(
    collection_name="documents",
    vectors_config=models.VectorParams(
        size=384,
        distance=models.Distance.COSINE
    )
)

# Generate 30 random vectors and payloads
np.random.seed(42)

points = [
    models.PointStruct(
        id=i,
        vector=np.random.rand(384).tolist(),
        payload={
            "source": f"document_{i}.pdf",
            "page": i + 1,
            "category": ["AI", "Python", "Database"][i % 3]
        }
    )
    for i in range(1, 31)
]

# Insert points
client.upsert(collection_name="documents", points=points)


# Search nearest 3 vectors
query = np.random.rand(384).tolist()

result = client.query_points(
    collection_name="documents",
    query=query,
    limit=3,
    with_payload=True
)

# Display results
print("\nTop 3 Search Results:")

for point in result.points:
    print("ID:", point.id)
    print("Score:", round(point.score, 4))
    print("Payload:", point.payload)
    print("-------------------")

