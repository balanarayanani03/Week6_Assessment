
from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from contextlib import asynccontextmanager
from typing import Optional
import numpy as np
import json
import os

# Load API key
API_KEY = os.getenv("API_KEY", "mysecret123")

# Load documents
with open("vector_store/chunks.json", "r") as f:
    chunks = json.load(f)

# Load model once at startup
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )
    yield

app = FastAPI(lifespan=lifespan)


# Request validation
class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    doc_type: Optional[str] = None
    source: Optional[str] = None
    min_score: float = 0.0


# API key verification
def verify_api_key(api_key):
    if api_key != API_KEY:
        raise HTTPException(
            status_code=401,
            detail="Invalid API key"
        )


# 1. Search API
@app.post("/search")
async def search(
    request: SearchRequest,
    x_api_key: str = Header(...)
):
    verify_api_key(x_api_key)

    # Convert query into embedding
    model = app.state.model
    query_embedding = model.encode(request.query)

    results = []

    for chunk in chunks:

        # Apply filters
        if request.doc_type and chunk.get("doc_type") != request.doc_type:
            continue

        if request.source and chunk.get("source") != request.source:
            continue

        # Get chunk embedding
        embedding = np.array(chunk["embedding"])

        # Calculate cosine similarity
        score = np.dot(query_embedding, embedding) / (
            np.linalg.norm(query_embedding) *
            np.linalg.norm(embedding)
        )

        # Minimum score filter
        if score < request.min_score:
            continue

        results.append({
            "source": chunk["source"],
            "page": chunk["page"],
            "section": chunk.get("section", ""),
            "score": round(float(score), 2),
            "text": chunk["text"]
        })

    # Sort by highest score
    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return {
        "results": results[:request.top_k]
    }


# 2. Health API
@app.get("/health")
async def health():
    return {
        "status": "healthy"
    }


# 3. Documents API
@app.get("/documents")
async def documents(
    x_api_key: str = Header(...)
):
    verify_api_key(x_api_key)

    documents = list(set(
        chunk["source"] for chunk in chunks
    ))

    return {
        "documents": documents,
        "total": len(documents)
    }
