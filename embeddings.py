"""Reads PDFs/text files, chunks them, computes embeddings, stores in ChromaDB."""

import gc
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
CHUNK_SIZE = 3000
CHUNK_OVERLAP = 200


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


def build_index(model):
    """Build ChromaDB index using a pre-loaded model (same-process, no extra memory)."""
    print("--- Collecting documents ---")
    docs = collect_documents()
    print(f"\nTotal source files with content: {len(docs)}")

    print(f"\n--- Opening ChromaDB ({COLLECTION_NAME}) ---")
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    print("\n--- Chunking, embedding & storing one document at a time ---")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""],
    )

    total_chunks = 0
    t_start = time.time()
    for source, text in docs:
        chunks = splitter.split_text(text)
        if not chunks:
            print(f"  {source:55s} → 0 chunks (skipped)")
            continue

        # Embed this document's chunks immediately
        embeddings = model.encode(chunks, show_progress_bar=False,
                                  normalize_embeddings=True).tolist()
        ids = [str(uuid.uuid4()) for _ in chunks]
        metadatas = [{"source": source} for _ in chunks]

        # Store immediately — frees embedding memory
        collection.add(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)
        total_chunks += len(chunks)
        print(f"  {source:55s} → {len(chunks):3d} chunks  (total: {total_chunks})")

    elapsed = time.time() - t_start
    count = collection.count()
    print(f"\nDone in {elapsed:.0f}s. '{COLLECTION_NAME}' saved to {CHROMA_DIR}")
    print(f"ChromaDB reports {count} chunks.")


def main():
    """CLI entry point (standalone usage: python embeddings.py)."""
    print("--- Loading embedding model (paraphrase-MiniLM-L3-v2, half precision) ---")
    model = SentenceTransformer("sentence-transformers/paraphrase-MiniLM-L3-v2")
    model.half()  # float16 — halves memory usage
    gc.collect()  # free float32 memory immediately
    build_index(model)


if __name__ == "__main__":
    main()
