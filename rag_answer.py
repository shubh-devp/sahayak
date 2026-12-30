"""Retrieves relevant chunks from ChromaDB, then answers via Gemini API."""

import os
from pathlib import Path

from dotenv import load_dotenv
import chromadb

from router import classify_intent

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = BASE_DIR / "data" / "chroma"
COLLECTION_NAME = "sahayak_docs"
N_RESULTS = 3
CONFIDENCE_THRESHOLD = 0.3

# Cache heavy objects at module level so they load once at startup
_collection = None
_embedder = None


def _get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        try:
            _collection = client.get_collection(COLLECTION_NAME)
        except Exception:
            return None
    return _collection


def reset_collection_cache():
    """Force re-fetch on next call — used after background index build."""
    global _collection
    _collection = None


def _get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2", device="cpu"
        )
        _embedder.half()  # float16 — halves memory usage
    return _embedder


def _l2_to_score(distance: float) -> float:
    """Convert L2 distance to a 0-1 similarity score."""
    return 1.0 / (1.0 + distance)


def retrieve_chunks(question: str, n: int = 3) -> list[dict]:
    """Query ChromaDB for the top-n most similar chunks."""
    embedder = _get_embedder()
    collection = _get_collection()
    if collection is None:
        return []

    q_emb = embedder.encode([question]).tolist()
    results = collection.query(
        query_embeddings=q_emb,
        n_results=n,
    )

    chunks = []
    for i in range(len(results["ids"][0])):
        chunks.append(
            {
                "text": results["documents"][0][i],
                "source": results["metadatas"][0][i]["source"],
                "chunk_index": results["metadatas"][0][i].get("chunk_index", -1),
                "score": _l2_to_score(results["distances"][0][i]),
            }
        )
    return chunks


def answer_from_docs(question: str) -> dict:
    """Full RAG pipeline: retrieve context, call Gemini, return answer."""
    try:
        chunks = retrieve_chunks(question, n=N_RESULTS)
    except Exception:
        return {
            "answer": "The document search is temporarily unavailable.",
            "refused": True,
            "error": "chroma_unavailable",
        }

    top_score = chunks[0]["score"] if chunks else 0.0

    if top_score < CONFIDENCE_THRESHOLD:
        return {
            "answer": None,
            "refused": True,
            "reason": "low_confidence",
        }

    context = "\n\n---\n\n".join(
        [f"[{c['source']}] {c['text']}" for c in chunks]
    )
    sources = list({c["source"] for c in chunks})

    prompt = (
        "Answer the question using the provided context when it is relevant. "
        "You may also draw on your general knowledge to give a complete answer. "
        "If you are genuinely unsure or the context contradicts your knowledge, "
        'say "I cannot find this in the available documents."\n\n'
        f"Context:\n{context}\n\n"
        f"Question: {question}"
    )

    try:
        from google import genai
        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config={
                "temperature": 0.3,
                "max_output_tokens": 500,
            },
        )
        answer = response.text.strip()
    except Exception:
        return {
            "answer": "The document search is temporarily unavailable.",
            "refused": True,
            "error": "gemini_unavailable",
        }

    if top_score >= 0.7:
        confidence = "high"
    elif top_score >= 0.5:
        confidence = "medium"
    else:
        confidence = "low"

    return {
        "answer": answer,
        "refused": False,
        "sources": sources,
        "confidence": confidence,
    }