
import numpy as np
import faiss
import time
import matplotlib.pyplot as plt

# Generate 50000 vectors
np.random.seed(42)
data = np.random.rand(50000, 128).astype('float32')
query = np.random.rand(1, 128).astype('float32')

# Exact search using NumPy
start = time.time()
dist = np.sum((data - query) ** 2, axis=1)
exact = np.argsort(dist)[:10]
numpy_time = (time.time() - start) * 1000

# Exact search using FAISS
flat = faiss.IndexFlatL2(128)
flat.add(data)

start = time.time()
_, exact_ids = flat.search(query, 10)
flat_time = (time.time() - start) * 1000

# HNSW search
results = []

for M in [8, 16, 32]:
    index = faiss.IndexHNSWFlat(128, M)
    index.add(data)

    for ef in [16, 32, 64, 128]:
        index.hnsw.efSearch = ef

        start = time.time()
        _, ids = index.search(query, 10)
        elapsed = (time.time() - start) * 1000

        recall = len(set(ids[0]) & set(exact_ids[0])) / 10
        results.append((M, ef, elapsed, recall))

# Print results
print("NumPy Exact:", round(numpy_time, 2), "ms")
print("FAISS Exact:", round(flat_time, 2), "ms")
print("\nM\t efSearch\tTime\tRecall")

for M, ef, t, r in results:
    print(M, ef, round(t, 2), r)

# Plot Recall vs Time
for M in [8, 16, 32]:
    v = [x for x in results if x[0] == M]
    plt.plot([x[2] for x in v], [x[3] for x in v],
             'o-', label=f'M={M}')

plt.xlabel("Time (ms)")
plt.ylabel("Recall@10")
plt.title("HNSW Recall vs Time")
plt.legend()
plt.grid()
plt.show()
