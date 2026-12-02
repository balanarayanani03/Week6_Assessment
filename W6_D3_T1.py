
import fitz
import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter
import pymupdf

doc = pymupdf.open(
    r"C:\Users\Dell\Desktop\Python\Week_6\sample.pdf"
)

text = "".join(page.get_text() for page in doc[:100])

print(text)

# Extract text from 10-page PDF
doc = fitz.open("sample.pdf")
text = "".join(page.get_text() for page in doc[:10])

enc = tiktoken.get_encoding("cl100k_base")

# Fixed-size chunking
def fixed_chunks(text, size, overlap):
    tokens = enc.encode(text)
    return [enc.decode(tokens[i:i+size])
            for i in range(0, len(tokens), size-overlap)]

# Sentence chunking
def sentence_chunks(text, max_tokens):
    sentences = text.replace("!", ".").replace("?", ".").split(".")
    chunks, current = [], ""

    for s in sentences:
        if len(enc.encode(current + s)) > max_tokens:
            if current:
                chunks.append(current)
            current = s
        else:
            current += s + "."

    if current:
        chunks.append(current)

    return chunks

# Recursive chunking
splitter = RecursiveCharacterTextSplitter(
    chunk_size=512, chunk_overlap=50
)
recursive = splitter.split_text(text)

# Generate chunks
c1 = fixed_chunks(text, 256, 32)
c2 = fixed_chunks(text, 512, 50)
c3 = sentence_chunks(text, 256)

print("Fixed 256/32:", len(c1), "chunks")
print("Fixed 512/50:", len(c2), "chunks")
print("Sentence chunks:", len(c3), "chunks")
print("Recursive 512/50:", len(recursive), "chunks")

# Show sentence cut by fixed-size chunking
# print("\nFixed chunk example:\n", c1[0][-100:])
# print("\nNext chunk example:\n", c1[1][:100])
print("\nFixed chunk example:\n", c1[0][:100] if len(c1) > 0 else "No chunks")

print("\nNext chunk example:\n", c1[1][:100] if len(c1) > 1 else "Second chunk not available")


print("Total chunks:", len(c1))