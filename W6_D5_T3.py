
import json, numpy as np
from sentence_transformers import SentenceTransformer

# Load indexed chunks
chunks = json.load(open("data/chunks.json"))

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# 20 evaluation questions
tests = [
    ("How many annual leave days?", "leave_policy.pdf", 4),
    ("What is sick leave?", "leave_policy.pdf", 5),
    ("Who can apply for leave?", "leave_policy.pdf", 3),
    ("How to request annual leave?", "leave_policy.pdf", 4),
    ("What is maternity leave?", "leave_policy.pdf", 6),
    ("What are working hours?", "employee_policy.pdf", 2),
    ("What is the attendance policy?", "employee_policy.pdf", 3),
    ("What is the salary payment date?", "salary_policy.pdf", 2),
    ("How is salary calculated?", "salary_policy.pdf", 3),
    ("What is overtime payment?", "salary_policy.pdf", 4),
    ("What is the resignation process?", "employee_policy.pdf", 5),
    ("What is the notice period?", "employee_policy.pdf", 6),
    ("What are company holidays?", "leave_policy.pdf", 7),
    ("How to apply for sick leave?", "leave_policy.pdf", 5),
    ("What is the work from home policy?", "employee_policy.pdf", 7),
    ("What are employee benefits?", "employee_policy.pdf", 8),
    ("When is the salary credited?", "salary_policy.pdf", 2),
    ("What happens during probation?", "employee_policy.pdf", 4),
    ("How many casual leaves are allowed?", "leave_policy.pdf", 4),
    ("What is the retirement policy?", "employee_policy.pdf", 9)
]

def evaluate(data, size):
    hits = {1: 0, 3: 0, 5: 0}
    reciprocal = []
    errors = []

    for query, source, page in tests:
        q = model.encode(query, normalize_embeddings=True)

        results = sorted(data, key=lambda c:
            np.dot(q, c["embedding"]), reverse=True)[:5]

        rank = next((i+1 for i, c in enumerate(results)
            if c["source"] == source and c["page"] == page), 0)

        for k in hits:
            if rank and rank <= k:
                hits[k] += 1

        reciprocal.append(1/rank if rank else 0)

        if rank == 0:
            errors.append((query, source, page))

    n = len(tests)
    return {
        "chunk_size": size,
        "hit@1": round(hits[1]/n, 2),
        "hit@3": round(hits[3]/n, 2),
        "hit@5": round(hits[5]/n, 2),
        "MRR": round(np.mean(reciprocal), 2),
        "worst": errors
    }

# Configuration A: existing chunks
A = evaluate(chunks, 500)

# Configuration B: smaller chunks (200 characters)
small = []
for c in chunks:
    text = c["text"]
    for i in range(0, len(text), 200):
        part = text[i:i+200].strip()
        if part:
            small.append({
                **c,
                "text": part,
                "embedding": model.encode(
                    part, normalize_embeddings=True
                ).tolist()
            })

B = evaluate(small, 200)

# Print comparison
print("\nEXPERIMENT RESULTS")
for result in [A, B]:
    print(result["chunk_size"], result["hit@1"],
          result["hit@3"], result["hit@5"], result["MRR"])

print("\nWORST QUERIES")
print(A["worst"][:3])
