"""Reads PDFs/text files, chunks them, computes embeddings, stores in ChromaDB."""

import os
import uuid
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
PDF_DIR = BASE_DIR / "data" / "pdfs"
CHROMA_DIR = BASE_DIR / "data" / "chroma"

COLLECTION_NAME = "sahayak_docs"
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 150


def extract_text_pdf(path):
    try:
        import fitz
    except ImportError:
        print("    [SKIP] PyMuPDF not available")
        return ""

    try:
        doc = fitz.open(path)
        parts = []
        for page in doc:
            text = page.get_text()
            if text and text.strip():
                parts.append(text.strip())
        doc.close()
        full = "\n".join(parts)
        if not full.strip():
            print(f"    [WARN] {path.name} — image-only PDF, no extractable text")
        return full
    except Exception as e:
        print(f"    [ERR] {path.name}: {e}")
        return ""


def extract_text_txt(path):
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        print(f"    [ERR] {path.name}: {e}")
        return ""


def collect_documents():
    docs = []
    for subdir in sorted(PDF_DIR.iterdir()):
        if not subdir.is_dir():
            continue
        for fpath in sorted(subdir.iterdir()):
            if not fpath.is_file():
                continue
            source = f"{subdir.name}/{fpath.name}"
            ext = fpath.suffix.lower()
            if ext == ".pdf":
                text = extract_text_pdf(fpath)
            elif ext == ".txt":
                text = extract_text_txt(fpath)
            else:
                continue
            if text.strip():
                docs.append((source, text))
            else:
                print(f"  {source} — skipped (empty)")
    return docs


def main():
    print("--- Collecting documents ---")
    docs = collect_documents()
    print(f"\nTotal source files with content: {len(docs)}")

    print("\n--- Chunking text ---")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""],
    )

    all_chunks = []
    all_sources = []
    for source, text in docs:
        chunks = splitter.split_text(text)
        all_chunks.extend(chunks)
        all_sources.extend([source] * len(chunks))
        print(f"  {source:55s} \u2192 {len(chunks):3d} chunks")

    total = len(all_chunks)
    print(f"\nTotal chunks: {total}")

    print("\n--- Loading embedding model (all-MiniLM-L6-v2) ---")
    t0 = time.time()
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    print("--- Computing embeddings ---")
    embeddings = model.encode(all_chunks, show_progress_bar=True).tolist()
    elapsed = time.time() - t0
    print(f"  Embedded {total} chunks in {elapsed:.0f}s ({total/elapsed:.0f} chunks/s)")

    print(f"--- Storing in ChromaDB ({COLLECTION_NAME}) ---")
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    ids = [str(uuid.uuid4()) for _ in range(total)]
    metadatas = [{"source": s} for s in all_sources]

    batch_size = 1000
    for i in range(0, total, batch_size):
        end = min(i + batch_size, total)
        collection.add(
            ids=ids[i:end],
            embeddings=embeddings[i:end],
            documents=all_chunks[i:end],
            metadatas=metadatas[i:end],
        )
        print(f"    Inserted {end}/{total}")

    count = collection.count()
    print(f"\nDone. '{COLLECTION_NAME}' saved to {CHROMA_DIR}")
    print(f"ChromaDB reports {count} chunks.")


if __name__ == "__main__":
    main()