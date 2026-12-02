import time, uuid, numpy as np
from qdrant_client import QdrantClient, models
import faiss, time, uuid, numpy as np

# 1. FAISS Exact vs. HNSW on 50,000 vectors (dim=384)
rng = np.random.default_rng(42)
xb = rng.random((50_000, 384), dtype="float32")
xq = rng.random((20, 384), dtype="float32")

exact = faiss.IndexFlatL2(384); exact.add(xb)
t0 = time.perf_counter()
_, gt_idx = exact.search(xq, 10)
exact_ms = (time.perf_counter() - t0) * 1000 / len(xq)

hnsw = faiss.IndexHNSWFlat(384, 32); hnsw.hnsw.efSearch = 64; hnsw.add(xb)
t0 = time.perf_counter()
_, ann_idx = hnsw.search(xq, 10)
hnsw_ms = (time.perf_counter() - t0) * 1000 / len(xq)
recall10 = np.mean([len(set(g) & set(a)) / 10 for g, a in zip(gt_idx, ann_idx)])
print(f"FAISS -> Exact: {exact_ms:.1f} ms | HNSW: {hnsw_ms:.1f} ms, recall@10 {recall10:.2f}")

# 2. Qdrant: Cosine + Payload + Index Status Before/After HNSW Threshold
qc = QdrantClient(":memory:")
col = "chunks"
qc.create_collection(col, vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
                     hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100))
print("Before index status:", qc.get_collection(col).status)

rows = [("guide.pdf", 1, "PDF"), ("guide.pdf", 3, "PDF"), ("guide.pdf", 4, "PDF"),
        ("policy.docx", 2, "DOCX"), ("runbook.txt", 3, "TXT"), ("faq.txt", 5, "TXT")]
mk_id = lambda s, p: str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{s}:{p}"))
pts = [models.PointStruct(id=mk_id(s, p), vector=rng.random(384).tolist(),
                          payload={"source": s, "page": p, "doc_type": dt}) for s, p, dt in rows]
qc.upsert(col, pts)
qc.update_collection(col, optimizers_config=models.OptimizersConfigDiff(indexing_threshold=1))
print("After index status:", qc.get_collection(col).status, "| Count:", qc.count(col).count)

# 3. Filtered Searches (doc_type=PDF and page >= 3)
qvec = rng.random(384).tolist()
pdf_hits = qc.query_points(col, query=qvec, query_filter=models.Filter(
    must=[models.FieldCondition(key="doc_type", match=models.MatchValue(value="PDF"))]), limit=10).points
p3_hits = qc.query_points(col, query=qvec, query_filter=models.Filter(
    must=[models.FieldCondition(key="page", range=models.Range(gte=3))]), limit=10).points
print(f"Filtered search (doc_type=PDF): {len(pdf_hits)} results | (page>=3): {len(p3_hits)} results")

# 4. Re-upsert (no count growth) & Delete by source filter
qc.upsert(col, pts)
print("After re-upsert count:", qc.count(col).count)
qc.delete(col, points_selector=models.FilterSelector(filter=models.Filter(
    must=[models.FieldCondition(key="source", match=models.MatchValue(value="guide.pdf"))])))
print("After deleting source=guide.pdf count:", qc.count(col).count)