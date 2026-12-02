
import os, json, io, numpy as np
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import *
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
from docx import Document
from dotenv import load_dotenv

load_dotenv()
DB = Path("data/chunks.json")
KEY = os.getenv("API_KEY", "mysecret123")
chunks = []

@asynccontextmanager
async def lifespan(app):
    global chunks
    DB.parent.mkdir(exist_ok=True)
    chunks = json.loads(DB.read_text()) if DB.exists() else []
    app.state.model = SentenceTransformer("all-MiniLM-L6-v2")
    yield

app = FastAPI(lifespan=lifespan)

class Search(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(5, ge=1, le=20)
    doc_type: str | None = None
    source: str | None = None
    min_score: float = 0

class Batch(BaseModel):
    queries: list[str] = Field(min_length=1, max_length=20)
    top_k: int = Field(5, ge=1, le=20)

def auth(key):
    if key != KEY:
        raise HTTPException(401, "Invalid API key")

def save():
    temp = DB.with_suffix(".tmp")
    temp.write_text(json.dumps(chunks))
    temp.replace(DB)

def search(q, k=5, source=None, doc_type=None, minimum=0):
    model = app.state.model
    vector = model.encode(q, normalize_embeddings=True)
    results = []
    for c in chunks:
        if source and c["source"] != source: continue
        if doc_type and c["doc_type"] != doc_type: continue
        score = float(np.dot(vector, c["embedding"]))
        if score >= minimum:
            results.append({x:c[x] for x in
                ["source","page","section","text"]} | {"score":round(score,3)})
    return sorted(results, key=lambda x:x["score"], reverse=True)[:k]

@app.post("/documents")
async def upload(file: UploadFile = File(...), x_api_key: str = Header(...)):
    auth(x_api_key)
    name = Path(file.filename or "").name
    ext = Path(name).suffix.lower()
    if ext not in [".pdf", ".docx", ".txt"]:
        raise HTTPException(415, "Unsupported file")
    try:
        data = await file.read()
        if not data: raise HTTPException(400, "Empty file")
        if ext == ".pdf":
            pages = [p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages]
        elif ext == ".docx":
            pages = ["\n".join(p.text for p in Document(io.BytesIO(data)).paragraphs)]
        else:
            pages = [data.decode("utf-8")]
        new = [{"source":name, "page":n, "section":"",
                "doc_type":ext[1:], "text":p[i:i+500].strip()}
               for n,p in enumerate(pages,1)
               for i in range(0,len(p),500) if p[i:i+500].strip()]
        if not new: raise HTTPException(400, "No readable text")
        embeddings = app.state.model.encode([c["text"] for c in new], normalize_embeddings=True)
        for c,e in zip(new,embeddings): c["embedding"] = e.tolist()
        old = chunks.copy()
        chunks[:] = [c for c in chunks if c["source"] != name] + new
        try: save()
        except Exception:
            chunks[:] = old
            raise HTTPException(503, "Storage failure")
        return {"source":name, "chunks":len(new)}
    except HTTPException: raise
    except Exception: raise HTTPException(503, "Processing failure")

@app.delete("/documents/{source}")
async def delete(source: str, x_api_key: str = Header(...)):
    auth(x_api_key)
    old = chunks.copy()
    chunks[:] = [c for c in chunks if c["source"] != source]
    if len(old) == len(chunks): raise HTTPException(404, "Not found")
    try: save()
    except Exception:
        chunks[:] = old
        raise HTTPException(503, "Storage failure")
    return {"message":"Deleted"}

@app.post("/search")
async def search_api(r: Search, x_api_key: str = Header(...)):
    auth(x_api_key)
    return {"results":search(r.query,r.top_k,r.source,r.doc_type,r.min_score)}

@app.post("/search/batch")
async def batch(r: Batch, x_api_key: str = Header(...)):
    auth(x_api_key)
    return {"results":[{"query":q,"results":search(q,r.top_k)} for q in r.queries]}

@app.get("/health")
async def health():
    return {"status":"healthy"}

@app.get("/documents")
async def documents(x_api_key: str = Header(...)):
    auth(x_api_key)
    return {"documents":sorted({c["source"] for c in chunks})}
