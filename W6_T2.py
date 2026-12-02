
import psycopg2
import numpy as np
from sentence_transformers import SentenceTransformer
from pgvector.psycopg2 import register_vector

# Connect to PostgreSQL
conn = psycopg2.connect(
    host="localhost", database="postgres",
    user="postgres", password="1234", port=5432
)
register_vector(conn)
cur = conn.cursor()

# Create extension and table
cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
cur.execute("""
CREATE TABLE IF NOT EXISTS documents (
    id SERIAL PRIMARY KEY,
    content TEXT,
    category TEXT,
    embedding VECTOR(384)
)
""")

# 20 sample sentences
sentences = [
    ("Python is a programming language", "technology"),
    ("Machine learning helps computers learn", "technology"),
    ("Artificial intelligence is growing", "technology"),
    ("Deep learning uses neural networks", "technology"),
    ("Data science analyzes information", "technology"),
    ("Python is easy to learn", "technology"),
    ("Java is an object oriented language", "technology"),
    ("Database stores information", "technology"),
    ("Cloud computing provides online services", "technology"),
    ("Computer vision processes images", "technology"),
    ("I love playing cricket", "sports"),
    ("Football is a popular sport", "sports"),
    ("Basketball is played with a ball", "sports"),
    ("Exercise keeps our body healthy", "health"),
    ("Yoga improves physical fitness", "health"),
    ("Eating fruits is good for health", "health"),
    ("Music makes people happy", "entertainment"),
    ("Movies are a source of entertainment", "entertainment"),
    ("Reading books improves knowledge", "education"),
    ("Education is important for everyone", "education")
]

# Generate 384-dimensional embeddings
model = SentenceTransformer("all-MiniLM-L6-v2")
texts = [s[0] for s in sentences]
vectors = model.encode(texts).astype("float32")

# Insert sentences into database
cur.execute("DELETE FROM documents")

cur.executemany(
    "INSERT INTO documents (content, category, embedding) VALUES (%s,%s,%s)",
    [(s[0], s[1], v) for s, v in zip(sentences, vectors)]
)
conn.commit()

# Query vector
query = model.encode(
    ["Which technology helps computers learn?"]
).astype("float32")[0]

# 1. Exact search before HNSW index
sql = """
SELECT id, content, category
FROM documents
ORDER BY embedding <=> %s
LIMIT 3
"""

print("\nBEFORE HNSW INDEX:")
cur.execute("EXPLAIN ANALYZE " + sql, (query,))
print(*cur.fetchall(), sep="\n")

cur.execute(sql, (query,))
print("\nTop 3 results:")
print(*cur.fetchall(), sep="\n")

# 2. Create HNSW index
cur.execute("""
CREATE INDEX IF NOT EXISTS documents_hnsw
ON documents USING hnsw (embedding vector_cosine_ops)
""")
conn.commit()

# 3. Compare after HNSW index
cur.execute("ANALYZE documents")

print("\nAFTER HNSW INDEX:")
cur.execute("SET enable_seqscan = off")
cur.execute("EXPLAIN ANALYZE " + sql, (query,))
print(*cur.fetchall(), sep="\n")
cur.execute("RESET enable_seqscan")

# 4. Filtered search
print("\nFILTERED SEARCH:")
cur.execute("""
SELECT content, category
FROM documents
WHERE category = %s
ORDER BY embedding <=> %s
LIMIT 3
""", ("technology", query))
print(*cur.fetchall(), sep="\n")

# 5. Bonus: Compare distance operators
for op in ["<=>", "<->", "<#>"]:
    cur.execute(f"""
        SELECT content
        FROM documents
        ORDER BY embedding {op} %s
        LIMIT 3
    """, (query,))
    print("\nOperator", op, ":", cur.fetchall())

cur.close()
conn.close() 
