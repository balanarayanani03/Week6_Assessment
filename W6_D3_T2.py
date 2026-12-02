
from annotated_types import doc
import pymupdf
import tiktoken
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer

# Read PDF
# doc = pymupdf.open("sample.pdf")
import os

path = r"C:\Users\Dell\Desktop\Python\Week_6\sample.pdf"

if os.path.exists(path):
    print("PDF found!")
else:
    print("PDF not found!")
enc = tiktoken.get_encoding("cl100k_base")
model = SentenceTransformer("all-MiniLM-L6-v2")

# 10 questions and their correct PDF page numbers
questions = [
    ("What is machine learning?", 1),
    ("What is artificial intelligence?", 2),
    ("What is natural language processing?", 3),
    ("What is data preprocessing?", 4),
    ("What is text chunking?", 5),
    ("What is information retrieval?", 6),
    ("What is deep learning?", 7),
    ("What is supervised learning?", 8),
    ("What is unsupervised learning?", 9),
    ("What is semantic search?", 10)
]

sizes = [128, 256, 512, 1024]
results = []

# Create chunks page by page
for size in sizes:
    chunks, pages = [], []

    for p, page in enumerate(doc):
        doc = pymupdf.open(path)
        tokens = enc.encode(page.get_text())

        for i in range(0, len(tokens), size - 30):
            chunk = enc.decode(tokens[i:i + size])
            if chunk.strip():
                chunks.append(chunk)
                pages.append(p + 1)

    # Generate embeddings
    embeddings = model.encode(chunks, normalize_embeddings=True)

    hits = 0

    # Retrieve top 3 for each question
    for question, correct_page in questions:
        q_emb = model.encode([question], normalize_embeddings=True)
        scores = embeddings @ q_emb[0]
        top3 = np.argsort(scores)[-3:][::-1]

        retrieved_pages = [pages[i] for i in top3]

        if correct_page in retrieved_pages:
            hits += 1

    hit_rate = hits / len(questions) * 100
    results.append([size, hits, hit_rate])

# Display results
df = pd.DataFrame(results, columns=["Chunk Size", "Hits", "Hit Rate (%)"])
print("\n----- HIT RATE TABLE -----")
print(df.to_string(index=False))

# Plot graph
plt.plot(df["Chunk Size"], df["Hit Rate (%)"], marker="o")
plt.xlabel("Chunk Size")
plt.ylabel("Hit Rate (%)")
plt.title("Chunk Size vs Retrieval Hit Rate")
plt.xticks(sizes)
plt.grid()
plt.show()

# Recommended chunk size
best = df.loc[df["Hit Rate (%)"].idxmax(), "Chunk Size"]
print("\nRecommended Chunk Size:", best)
