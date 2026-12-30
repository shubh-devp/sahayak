"""Re-chunks existing PDFs/texts with new chunk size and re-embeds into ChromaDB."""

import os
import re
import uuid
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from PyPDF2 import PdfReader
import chromadb

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
PDF_DIR = BASE_DIR / "data" / "pdfs"
CHROMA_DIR = BASE_DIR / "data" / "chroma"

COLLECTION_NAME = "sahayak_docs"
CHUNK_SIZE = 200
CHUNK_OVERLAP = 40


def extract_text_pdf(path):
    try:
        reader = PdfReader(str(path))
        parts = []
        for page in reader.pages:
            t = page.extract_text()
            if t and t.strip():
                parts.append(t.strip())
        full = "\n".join(parts)
        if not full.strip():
            print(f"  [WARN] {path.name} — image-only PDF, no extractable text")
        return full
    except Exception as e:
        print(f"  [ERR] {path.name}: {e}")
        return ""


def extract_text_txt(path):
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        print(f"  [ERR] {path.name}: {e}")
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
    print("--- Step 1: Connect to ChromaDB ---")
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    old_count = collection.count()
    print(f"  Existing collection 'sahayak_docs' has {old_count} chunks.")

    if old_count > 0:
        print("  Fetching all existing chunk IDs ...")
        all_ids = collection.get(limit=old_count)["ids"]
        print(f"  Deleting {len(all_ids)} chunks ...")
        collection.delete(ids=all_ids)
        after = collection.count()
        print(f"  Deleted. Count now: {after}")

    print("\n--- Step 2: Read PDFs (PyPDF2) ---")
    docs = collect_documents()
    print(f"\n  Total source files with content: {len(docs)}")

    print("\n--- Step 3: Chunking (500 chars, 100 overlap) ---")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""],
    )

    all_chunks = []
    all_sources = []
    all_indices = []
    for source, text in docs:
        chunks = splitter.split_text(text)
        all_chunks.extend(chunks)
        all_sources.extend([source] * len(chunks))
        all_indices.append((source, len(chunks)))

    total = len(all_chunks)
    print(f"  Total chunks: {total}")

    print("\n--- Step 4: Load embedding model ---")
    t0 = time.time()
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")

    print("--- Step 5: Compute embeddings ---")
    embeddings = model.encode(all_chunks, show_progress_bar=True).tolist()
    elapsed = time.time() - t0
    print(f"  Embedded {total} chunks in {elapsed:.0f}s ({total/elapsed:.0f} chunks/s)")

    print("\n--- Step 6: Insert into ChromaDB ---")
    ids = [str(uuid.uuid4()) for _ in range(total)]
    metadatas = []
    idx_counter = {}
    for s in all_sources:
        idx_counter[s] = idx_counter.get(s, -1) + 1
        ci = idx_counter[s]
        metadatas.append({
            "source": s,
            "chunk_index": ci,
            "text_preview": all_chunks[len(metadatas)][:100],
        })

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

    new_count = collection.count()
    print(f"\n  ChromaDB confirms {new_count} chunks.")

    print("\n--- Step 7: Top-3 sources by chunk count ---")
    all_indices.sort(key=lambda x: x[1], reverse=True)
    for source, cnt in all_indices[:3]:
        print(f"  {source:55s} {cnt} chunks")


if __name__ == "__main__":
    main()