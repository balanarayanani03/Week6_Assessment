import hashlib, math, os, re, tempfile, time, uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import docx, faiss, fitz, numpy as np, tiktoken
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.testclient import TestClient
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient, models

ENC = tiktoken.get_encoding("cl100k_base")
API_KEY = os.getenv("SEARCH_API_KEY", "dev-secret-key")
AUTH = {"X-API-Key": API_KEY}
META_F = ("source", "page", "section", "created_date", "doc_type")

@dataclass
class Chunk:
    id: str; text: str; meta: dict

def describe_chunk(c: Chunk) -> str:
    m = c.meta
    return f"[{m['source']} p.{m['page']} {m['section']} #{m['chunk_index']} {m['doc_type']} {m['created_date']}]"

def mk_c(r: dict, i: int, t: str) -> Chunk:
    h = hashlib.sha256(re.sub(r"\s+", " ", t.strip()).encode()).hexdigest()
    return Chunk(str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{r['source']}:{r['page']}:{i}:{h}")), t, {k: r[k] for k in META_F} | {"chunk_index": i})

def make_docs(d: str) -> list[str]:
    p1, p2 = os.path.join(d, "g.pdf"), os.path.join(d, "p.docx")
    doc = fitz.open()
    for h, b in [("Intro", "Chunking splits text. Overlap keeps context."), ("Caps", "Token limits matter. Small chunks pinpoint facts.")]:
        pg = doc.new_page(); pg.insert_text((72, 72), f"{h}\n{b}")
    doc.save(p1); doc.close()
    w = docx.Document()
    for h, b in [("Auth", "Tokens rotate every 30 days."), ("Sync", "Stable IDs block duplicates.")]:
        w.add_heading(h, 1); w.add_paragraph(b)
    w.save(p2)
    out = [p1, p2]
    for n, t in [("r.txt", "Ops\nLatency over 500ms alerts."), ("a.txt", "DB\nCosine ranks vectors."), ("f.txt", "FAQ\nFixed split cuts text.")]:
        p = os.path.join(d, n); open(p, "w").write(t); out.append(p)
    return out

def extract_all(paths: list[str]) -> list[dict]:
    dt, recs = datetime.now(timezone.utc).strftime("%Y-%m-%d"), []
    for p in paths:
        ext, src = os.path.splitext(p)[1].lower(), os.path.basename(p)
        if ext == ".pdf":
            doc = fitz.open(p)
            for i, pg in enumerate(doc, 1):
                ls = [x.strip() for x in pg.get_text().splitlines() if x.strip()]
                recs.append({"source": src, "page": i, "doc_type": "pdf", "section": ls[0] if ls else "Body", "text": " ".join(ls[1:]), "created_date": dt})
            doc.close()
        elif ext == ".docx":
            sec, ps = "Gen", []
            for para in docx.Document(p).paragraphs:
                t = para.text.strip()
                if not t: continue
                if para.style.name.startswith("Heading"):
                    if ps: recs.append({"source": src, "page": 1, "doc_type": "docx", "section": sec, "text": " ".join(ps), "created_date": dt}); ps = []
                    sec = t
                else: ps.append(t)
            if ps: recs.append({"source": src, "page": 1, "doc_type": "docx", "section": sec, "text": " ".join(ps), "created_date": dt})
        else:
            ls = [x.strip() for x in open(p).read().splitlines() if x.strip()]
            recs.append({"source": src, "page": 1, "doc_type": "txt", "section": ls[0] if ls else "Body", "text": " ".join(ls[1:]), "created_date": dt})
    return recs

def c_fixed(rs: list[dict], sz: int = 512, ov: int = 50) -> list[Chunk]:
    step, out = max(1, sz - ov), []
    for r in rs:
        toks = ENC.encode(r["text"])
        for i, s in enumerate(range(0, len(toks), step)):
            pc = ENC.decode(toks[s:s + sz]).strip()
            if pc: out.append(mk_c(r, i, pc))
    return out

def c_sent(rs: list[dict], mw: int = 7) -> list[Chunk]:
    out = []
    for r in rs:
        buf, idx = [], 0
        for s in [x.strip() for x in re.split(r"(?<=[.!?])\s+", r["text"]) if x.strip()]:
            if sum(len(x.split()) for x in buf) + len(s.split()) > mw and buf:
                out.append(mk_c(r, idx, " ".join(buf))); buf, idx = [s], idx + 1
            else: buf.append(s)
        if buf: out.append(mk_c(r, idx, " ".join(buf)))
    return out

def c_rec(rs: list[dict], sz: int = 512, ov: int = 50) -> list[Chunk]:
    sp = RecursiveCharacterTextSplitter(chunk_size=sz, chunk_overlap=ov, length_function=lambda t: len(ENC.encode(t)))
    return [mk_c(r, i, p) for r in rs for i, p in enumerate(sp.split_text(r["text"]))]

class Index:
    def __init__(self): self.db: dict[str, Chunk] = {}
    def upsert(self, cs: list[Chunk]) -> tuple[int, int]:
        by_s = {(c.meta["source"], c.meta["page"], c.meta["chunk_index"]): c for c in cs}
        old_s = {(c.meta["source"], c.meta["page"], c.meta["chunk_index"]): k for k, c in self.db.items()}
        chg = sum(1 for k, oid in old_s.items() if k in by_s and by_s[k].id != oid and not self.db.pop(oid, None))
        for c in cs:
            if c.id not in self.db: self.db[c.id] = c; chg += 1
        return len(self.db), chg

def emb(t: str, d: int = 384) -> list[float]:
    v = [0.0] * d
    for tok in t.lower().split():
        h = hashlib.sha256(tok.encode()).digest()
        v[int.from_bytes(h[:4], "little") % d] += 1.0 if h[4] % 2 == 0 else -1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]

def cos(a: list[float], b: list[float]) -> float: return round(sum(x * y for x, y in zip(a, b)), 4)
def auth_dep(x_api_key: str = Header(default="")):
    if x_api_key != API_KEY: raise HTTPException(401)

class DocIn(BaseModel):
    source: str; page: int = Field(ge=1); section: str = "Gen"; doc_type: str = "txt"; text: str
class SearchIn(BaseModel):
    query: str = Field(min_length=1); top_k: int = Field(default=5, ge=1, le=20)
    doc_type: str | None = None; min_score: float = Field(default=-1.0, ge=-1.0, le=1.0)

@asynccontextmanager
async def lifespan(app: FastAPI): app.state.docs = []; yield

app = FastAPI(lifespan=lifespan)
@app.get("/health")
def health(): return {"ok": True, "count": len(app.state.docs)}
@app.post("/documents", dependencies=[Depends(auth_dep)])
def add_docs(ds: list[DocIn]): app.state.docs.extend({**d.model_dump(), "vec": emb(d.text)} for d in ds); return {"count": len(app.state.docs)}
@app.post("/search", dependencies=[Depends(auth_dep)])
def search(q: SearchIn):
    qv = emb(q.query)
    hs = [{"source": x["source"], "page": x["page"], "section": x["section"], "score": cos(qv, x["vec"]), "text": x["text"]}
          for x in app.state.docs if not q.doc_type or x["doc_type"].lower() == q.doc_type.lower()]
    return {"results": sorted([r for r in hs if r["score"] >= q.min_score], key=lambda r: r["score"], reverse=True)[: q.top_k]}

def test_1():
    with TestClient(app) as c: assert c.get("/health").status_code == 200
def test_2():
    with TestClient(app) as c: assert c.post("/search", json={"query": "x"}).status_code == 401
def test_3():
    with TestClient(app) as c:
        assert c.post("/search", headers=AUTH, json={"query": "x", "top_k": 0}).status_code == 422
        assert c.post("/search", headers=AUTH, json={"query": "x", "top_k": 21}).status_code == 422
def test_4():
    with TestClient(app) as c:
        c.post("/documents", headers=AUTH, json=[{"source": "x.pdf", "page": 1, "doc_type": "pdf", "text": "hi"}])
        assert {"source", "page", "section", "score", "text"} <= set(c.post("/search", headers=AUTH, json={"query": "hi"}).json()["results"][0].keys())
def test_5():
    with TestClient(app) as c:
        c.post("/documents", headers=AUTH, json=[{"source": "1.txt", "page": 1, "doc_type": "txt", "text": "z"}, {"source": "2.pdf", "page": 1, "doc_type": "pdf", "text": "z"}])
        assert all(r["source"] == "2.pdf" for r in c.post("/search", headers=AUTH, json={"query": "z", "doc_type": "pdf"}).json()["results"])
def test_6():
    with TestClient(app) as c:
        c.post("/documents", headers=AUTH, json=[{"source": "m.txt", "page": 1, "doc_type": "txt", "text": "exact"}])
        assert len(c.post("/search", headers=AUTH, json={"query": "exact", "min_score": 0.99}).json()["results"]) >= 1

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        rs = extract_all(make_docs(tmp))
        f, s, rc = c_fixed(rs), c_sent(rs), c_rec(rs)
        print(f"Counts Fixed:{len(f)} Sent:{len(s)} Rec:{len(rc)} | Cite:{describe_chunk(f[0])}")
        t = c_fixed(rs, 5, 0); print("Split:", repr(t[0].text), repr(t[1].text))
        qas = [("g.pdf",1,"overlap"),("g.pdf",2,"pinpoint"),("p.docx",1,"30 days"),("p.docx",1,"duplicates"),("r.txt",1,"500ms"),
               ("r.txt",1,"alerts"),("a.txt",1,"cosine"),("a.txt",1,"vectors"),("f.txt",1,"fixed split"),("f.txt",1,"cuts text")]
        for sz in (128, 256, 512, 1024):
            cs = c_fixed(rs, sz, min(32, sz // 4))
            hs = sum(1 for sp, pg, nd in qas if any(c.meta["source"] == sp and c.meta["page"] == pg and nd in c.text.lower() for c in cs))
            print(f"sz={sz} chunks={len(cs)} rate={hs/10:.0%}")
        idx = Index(); n1, _ = idx.upsert(f); n2, _ = idx.upsert(f)
        rs[0]["text"] = "Edited chunking text. Overlap keeps context."
        n3, chg = idx.upsert(c_fixed(rs))
        print(f"Runs: {n1} -> {n2} -> {n3} ({chg} replaced)")
    rng = np.random.default_rng(42); xb, xq = rng.random((50_000, 384), "float32"), rng.random((20, 384), "float32")
    ex = faiss.IndexFlatL2(384); ex.add(xb); t0 = time.perf_counter(); _, gt = ex.search(xq, 10); ems = (time.perf_counter()-t0)*50
    hn = faiss.IndexHNSWFlat(384, 32); hn.hnsw.efSearch = 64; hn.add(xb); t0 = time.perf_counter(); _, an = hn.search(xq, 10); hms = (time.perf_counter()-t0)*50
    print(f"Exact:{ems:.1f}ms HNSW:{hms:.1f}ms r@10:{np.mean([len(set(g)&set(a))/10 for g,a in zip(gt,an)]):.2f}")
    qc = QdrantClient(":memory:"); qc.create_collection("c", vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE))
    print("Qdrant status:", qc.get_collection("c").status)
    pts = [models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{s}:{p}")), vector=rng.random(384).tolist(), payload={"source": s, "page": p, "doc_type": dt})
           for s, p, dt in [("g.pdf",1,"PDF"),("g.pdf",3,"PDF"),("p.docx",2,"DOCX"),("r.txt",4,"TXT")]]
    qc.upsert("c", pts); qc.update_collection("c", optimizers_config=models.OptimizersConfigDiff(indexing_threshold=1))
    qv = rng.random(384).tolist()
    print("PDF:", len(qc.query_points("c", query=qv, query_filter=models.Filter(must=[models.FieldCondition(key="doc_type", match=models.MatchValue(value="PDF"))]), limit=10).points),
          "p>=3:", len(qc.query_points("c", query=qv, query_filter=models.Filter(must=[models.FieldCondition(key="page", range=models.Range(gte=3))]), limit=10).points))
    qc.upsert("c", pts); n_up = qc.count("c").count
    qc.delete("c", points_selector=models.FilterSelector(filter=models.Filter(must=[models.FieldCondition(key="source", match=models.MatchValue(value="g.pdf"))])))
    print(f"Upsert:{n_up} AfterDel:{qc.count('c').count}")
    ds = [("g.pdf",1,"Vector indexes fast."),("g.pdf",2,"Small chunks keep facts."),("p.docx",1,"API keys auth header."),("r.txt",1,"Latency over 500ms."),("a.txt",1,"Cosine ranks vectors.")]
    qs = [("vector indexes fast",1,1),("indexes fast",1,1),("vector indexes",1,1),("small chunks facts",2,1),("chunks keep facts",2,1),
          ("small chunks",2,1),("api keys auth",3,1),("keys auth header",3,1),("api keys",3,1),("latency over 500ms",4,1),
          ("latency 500ms",4,1),("over 500ms",4,1),("cosine ranks vectors",5,1),("cosine ranks",5,1),("ranks vectors",5,1)]
    def ev(sz):
        cs = [(i, emb(" ".join(t.split()[k:k+sz]))) for i, (_, _, t) in enumerate(ds, 1) for k in range(0, len(t.split()), max(1, sz-1))]
        h1 = h3 = h5 = mrr = 0.0
        for q, es, _ in qs:
            qv = emb(q); top = sorted([(cos(qv, v), i) for i, v in cs], reverse=True)[:5]
            rk = next((j+1 for j, (_, doc_id) in enumerate(top) if doc_id == es), None)
            h1 += rk == 1; h3 += bool(rk and rk <= 3); h5 += bool(rk and rk <= 5); mrr += (1/rk if rk else 0)
        return {k: round(v/15, 2) for k, v in [("h1", h1), ("h3", h3), ("h5", h5), ("mrr", mrr)]}