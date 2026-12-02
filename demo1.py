from qdrant_client import QdrantClient, models


client = QdrantClient(":memory:")


client.create_collection(
    collection_name="student_documents",
    vectors_config=models.VectorParams(
        size=3,
        distance=models.Distance.COSINE
    )
)


client.upsert(
    collection_name="student_documents",
    points=[
        models.PointStruct(
            id=1,
            vector=[0.2, 0.3, 0.5],
            payload={
                "subject": "Python",
                "level": "Beginner"
            }
        ),
        models.PointStruct(
            id=2,
            vector=[0.8, 0.1, 0.4],
            payload={
                "subject": "Java",
                "level": "Advanced"
            }
        )
    ]
)






results = client.query_points(
    collection_name="student_documents",
    query=[0.2, 0.3, 0.5],
    query_filter=models.Filter(
        must=[
            models.FieldCondition(
                key="level",
                match=models.MatchValue(value="Beginner")
            )
        ]
    ),
    limit=5
)


for result in results.points:
    print(result.payload)