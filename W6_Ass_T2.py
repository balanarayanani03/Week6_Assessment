import hashlib, os, re, tempfile, uuid
from dataclasses import dataclass
from datetime import datetime, timezone
import docx, fitz, tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

ENC = tiktoken.get_encoding("cl100k_base")
META_KEYS = ("source", "page", "section", "created_date", "doc_type")


@dataclass
class Chunk:
    id: str
    text: str
    meta: dict


def describe_chunk(c: Chunk) -> str:
    m = c.meta
    return f"[{m['source']} | p.{m['page']} | {m['section']} | idx={m['chunk_index']} | {m['doc_type']} | {m['created_date']}]"


def make_id(src: str, page: int, idx: int, text: str) -> str:
    h = hashlib.sha256(re.sub(r"\s+", " ", text.strip()).encode()).hexdigest()
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{src}:{page}:{idx}:{h}"))


def make_chunk(rec: dict, idx: int, piece: str) -> Chunk:
    return Chunk(make_id(rec["source"], rec["page"], idx, piece), piece, {**{k: rec[k] for k in META_KEYS}, "chunk_index": idx})


def create_docs(root: str) -> list[str]:
    pdf_p = os.path.join(root, "guide.pdf")
    doc = fitz.open()
    for h, b in [("Overview", "Chunking splits text. Overlap keeps context. Precision depends on chunk size."), ("Limits", "Token caps matter. Small chunks pinpoint facts; large chunks keep context.")]:
        pg = doc.new_page()
        pg.insert_text((72, 72), f"{h}\n{b}")
    doc.save(pdf_p); doc.close()

    docx_p = os.path.join(root, "policy.docx")
    w = docx.Document()
    for h, b in [("Auth", "Tokens rotate every 30 days. Least privilege limits read access."), ("Index", "Stable IDs block duplicates. Editing one paragraph updates matching chunks.")]:
        w.add_heading(h, level=1); w.add_paragraph(b)
    w.save(docx_p)

    txts = {"runbook.txt": "Alerts\nLatency over 500ms pages on-call. Rollbacks need two approvals.",
            "arch.txt": "Vector DB\nCosine ranks embeddings. Metadata filters narrow search.",
            "faq.txt": "FAQ\nSentence split respects periods. Fixed split can cut sentences."}
    out = [pdf_p, docx_p]
    for name, txt in txts.items():
        p = os.path.join(root, name); open(p, "w").write(txt); out.append(p)
    return out


def extract_pages(paths: list[str]) -> list[dict]:
    created, recs = datetime.now(timezone.utc).strftime("%Y-%m-%d"), []
    for p in paths:
        ext, src = os.path.splitext(p)[1].lower(), os.path.basename(p)
        if ext == ".pdf":
            doc = fitz.open(p)
            for i, pg in enumerate(doc, 1):
                lines = [x.strip() for x in pg.get_text().splitlines() if x.strip()]
                recs.append({"source": src, "page": i, "doc_type": "pdf", "section": lines[0] if lines else "Body", "text": " ".join(lines[1:]), "created_date": created})
            doc.close()
        elif ext == ".docx":
            sec, paras = "General", []
            for para in docx.Document(p).paragraphs:
                t = para.text.strip()
                if not t: continue
                if para.style.name.startswith("Heading"):
                    if paras: recs.append({"source": src, "page": 1, "doc_type": "docx", "section": sec, "text": " ".join(paras), "created_date": created}); paras = []
                    sec = t
                else: paras.append(t)
            if paras: recs.append({"source": src, "page": 1, "doc_type": "docx", "section": sec, "text": " ".join(paras), "created_date": created})
        else:
            lines = [x.strip() for x in open(p).read().splitlines() if x.strip()]
            recs.append({"source": src, "page": 1, "doc_type": "txt", "section": lines[0] if lines else "Body", "text": " ".join(lines[1:]), "created_date": created})
    return recs


def chunk_fixed(recs: list[dict], size: int = 512, overlap: int = 50) -> list[Chunk]:
    step, out = max(1, size - overlap), []
    for r in recs:
        toks = ENC.encode(r["text"])
        for i, s in enumerate(range(0, len(toks), step)):
            piece = ENC.decode(toks[s:s + size]).strip()
            if piece: out.append(make_chunk(r, i, piece))
    return out


def chunk_sentences(recs: list[dict], max_words: int = 12) -> list[Chunk]:
    out = []
    for r in recs:
        buf, idx = [], 0
        for s in [x.strip() for x in re.split(r"(?<=[.!?])\s+", r["text"]) if x.strip()]:
            if sum(len(x.split()) for x in buf) + len(s.split()) > max_words and buf:
                out.append(make_chunk(r, idx, " ".join(buf))); buf, idx = [s], idx + 1
            else: buf.append(s)
        if buf: out.append(make_chunk(r, idx, " ".join(buf)))
    return out


def chunk_recursive(recs: list[dict], size: int = 512, overlap: int = 50) -> list[Chunk]:
    sp = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap, length_function=lambda t: len(ENC.encode(t)))
    return [make_chunk(r, i, piece) for r in recs for i, piece in enumerate(sp.split_text(r["text"]))]


class Index:
    def __init__(self): self.db: dict[str, Chunk] = {}
    def upsert(self, chunks: list[Chunk]) -> tuple[int, int]:
        by_slot = {(c.meta["source"], c.meta["page"], c.meta["chunk_index"]): c for c in chunks}
        old_slots = {(c.meta["source"], c.meta["page"], c.meta["chunk_index"]): cid for cid, c in self.db.items()}
        changed = 0
        for slot, oid in old_slots.items():
            if slot in by_slot and by_slot[slot].id != oid: del self.db[oid]; changed += 1
        for c in chunks:
            if c.id not in self.db: self.db[c.id] = c; changed += 1
        return len(self.db), changed


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        recs = extract_pages(create_docs(tmp))
        fixed, sents, rec_c = chunk_fixed(recs, 512, 50), chunk_sentences(recs), chunk_recursive(recs, 512, 50)
        print(f"Counts -> Fixed: {len(fixed)} | Sentence: {len(sents)} | Recursive: {len(rec_c)}")
        tiny = chunk_fixed(recs, 8, 0)
        print(f"Split example -> A: {tiny[0].text!r} | B: {tiny[1].text!r}")
        print("Citation:", describe_chunk(fixed[0]))

        qas = [("guide.pdf", 1, "overlap"), ("guide.pdf", 2, "token caps"), ("policy.docx", 1, "30 days"), ("policy.docx", 1, "least privilege"),
               ("runbook.txt", 1, "500ms"), ("runbook.txt", 1, "two approvals"), ("arch.txt", 1, "cosine"), ("arch.txt", 1, "metadata"),
               ("faq.txt", 1, "periods"), ("faq.txt", 1, "cut sentences")]
        print("Size | Chunks | Hits | Rate")
        for sz in (128, 256, 512, 1024):
            cs = chunk_fixed(recs, sz, min(32, sz // 4))
            hits = sum(1 for s, p, n in qas if any(c.meta["source"] == s and c.meta["page"] == p and n in c.text.lower() for c in cs))
            print(f"{sz:<4} | {len(cs):<6} | {hits:<4} | {hits/len(qas):.0%}")

        idx = Index()
        n1, _ = idx.upsert(fixed); n2, _ = idx.upsert(fixed)
        recs[0]["text"] = "Chunking splits text into new pieces. Overlap keeps context."
        n3, chg = idx.upsert(chunk_fixed(recs, 512, 50))
        print(f"Runs -> Run 1: {n1} | Run 2: {n2} | Run 3 (1 edit): {n3}, {chg} changed")