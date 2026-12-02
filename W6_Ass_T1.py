
import time
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cos
from sklearn.cluster import KMeans

# 1. Sample sentences
sentences = [
    "I love machine learning",
    "AI is very useful",
    "Python is a programming language",
    "I enjoy coding in Python",
    "The weather is sunny",
    "It is a bright sunny day",
    "Deep learning uses neural networks",
    "Neural networks are part of AI",
    "I like playing football",
    "Football is my favourite sport"
]

# 2. Local embeddings
model = SentenceTransformer("all-MiniLM-L6-v2")
start = time.time()
embeddings = model.encode(sentences)
print("Local dimensions:", embeddings.shape)
print("Local time:", round(time.time()-start, 3), "seconds")

# 3. API embeddings (OpenAI)
# Set OPENAI_API_KEY before running this section
from openai import OpenAI
client = OpenAI()

start = time.time()
api = client.embeddings.create(
    model="text-embedding-3-small",
    input=sentences
)
api_embeddings = np.array([x.embedding for x in api.data])
print("API dimensions:", api_embeddings.shape)
print("API time:", round(time.time()-start, 3), "seconds")

# 4. Own cosine similarity function
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

print("\nCosine Tests:")
for a, b in [([1,2,3],[2,4,6]), ([1,0],[0,1]), ([1,0],[-1,0])]:
    print(cosine_similarity(np.array(a), np.array(b)))

# Compare with sklearn
print("Sklearn:", sklearn_cos([[1,2,3]], [[2,4,6]])[0][0])

# 5. Similarity matrix
matrix = sklearn_cos(embeddings)
print("\nSimilarity Matrix:\n", np.round(matrix, 2))

# 6. Top 3 similar pairs
pairs = [(matrix[i,j], sentences[i], sentences[j])
         for i in range(10) for j in range(i+1,10)]

for score, a, b in sorted(pairs, reverse=True)[:3]:
    print(round(score, 3), ":", a, "<->", b)

# 7. Semantic search
queries = ["artificial intelligence", "coding", "sports"]
for q in queries:
    q_emb = model.encode([q])
    scores = sklearn_cos(q_emb, embeddings)[0]
    print("\nQuery:", q, "->", sentences[np.argmax(scores)])

# 8. Duplicate detection
print("\nDuplicate sentences:")
for score, a, b in pairs:
    if score > 0.75:
        print(a, "<->", b, ":", round(score, 2))

# 9. K-Means clustering
clusters = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(embeddings)

names = {0:"AI and Technology", 1:"Weather", 2:"Sports"}
for i, sentence in enumerate(sentences):
    print(names[clusters[i]], ":", sentence)
