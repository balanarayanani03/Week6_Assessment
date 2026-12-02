
import json, os, time, hashlib
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

BATCH_SIZE = 64
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load chunks
with open("chunks.jsonl", encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f]

# Load cache
cache = {}
if os.path.exists("embeddings_cache.json"):
    with open("embeddings_cache.json", encoding="utf-8") as f:
        cache = json.load(f)

# Generate stable cache keys
def get_key(c):
    return hashlib.sha256(
        (c["chunk_id"] + c["text"]).encode()
    ).hexdigest()

# Find new chunks
missing = [c for c in chunks if get_key(c) not in cache]
hits = len(chunks) - len(missing)

start = time.time()
failed = []

# Embed in batches
for i in tqdm(range(0, len(missing), BATCH_SIZE),
              desc="Embedding"):

    batch = missing[i:i + BATCH_SIZE]

    for attempt in range(3):
        try:
            vectors = model.encode(
                [c["text"] for c in batch],
                batch_size=BATCH_SIZE,
                normalize_embeddings=True
            )

            for c, v in zip(batch, vectors):
                cache[get_key(c)] = v.tolist()

            # Save cache after each successful batch
            with open("embeddings_cache.json", "w") as f:
                json.dump(cache, f)

            break

        except Exception as e:
            if attempt == 2:
                failed.append({
                    "batch": i // BATCH_SIZE,
                    "error": str(e)
                })

# Save failed batches
with open("failed_batches.log", "w") as f:
    json.dump(failed, f)

# Save final embeddings
count = 0

with open("embeddings.jsonl", "w") as f:
    for c in chunks:
        key = get_key(c)

        if key in cache:
            f.write(json.dumps({
                "chunk_id": c["chunk_id"],
                "embedding": cache[key]
            }) + "\n")
            count += 1

# Statistics
elapsed = round(time.time() - start, 2)

print("\n--- EMBEDDING SUMMARY ---")
print("Total chunks:", len(chunks))
print("Vectors created:", count)
print("Cache hits:", hits)
print("New embeddings:", len(missing) - len(failed) * BATCH_SIZE)
print("Failed batches:", len(failed))
print("Time:", elapsed, "seconds")
print("Cost: $0 (local model)")
print("Verification:", "PASSED" if count == len(chunks) else "FAILED")
