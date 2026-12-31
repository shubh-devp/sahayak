"""Retrieves relevant chunks from ChromaDB, then answers via Gemini API."""

import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from dotenv import load_dotenv
import chromadb

from router import classify_intent

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = BASE_DIR / "data" / "chroma"
ONNX_DIR = BASE_DIR / "data" / "onnx_model"
COLLECTION_NAME = "sahayak_docs"
N_RESULTS = 3
CONFIDENCE_THRESHOLD = 0.35
ANSWER_PROMPT_TEMPLATE = (
    "Answer only from the context. If the answer isn't there, say you cannot find it.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}"
)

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


def _get_embedder():
    global _embedder
    if _embedder is None:
        from transformers import AutoTokenizer
        _embedder = {
            "session": ort.InferenceSession(
                str(ONNX_DIR / "model.onnx"),
                providers=["CPUExecutionProvider"],
            ),
            "tokenizer": AutoTokenizer.from_pretrained(str(ONNX_DIR)),
        }
    return _embedder


def _mean_pooling(last_hidden_state: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    """Mean pooling — average non-padded token vectors."""
    mask = np.expand_dims(attention_mask, axis=-1).astype(np.float32)
    summed = np.sum(last_hidden_state * mask, axis=1)
    counts = np.clip(np.sum(mask, axis=1), a_min=1e-9, a_max=None)
    return summed / counts


def _l2_normalize(embedding: np.ndarray) -> np.ndarray:
    """L2-normalize the embedding vector."""
    norm = np.linalg.norm(embedding, axis=-1, keepdims=True)
    return embedding / np.clip(norm, a_min=1e-12, a_max=None)


def _encode(question: str) -> list[list[float]]:
    """Encode a question into a normalized embedding via ONNX Runtime."""
    embedder = _get_embedder()
    tokenizer = embedder["tokenizer"]
    session = embedder["session"]

    encoded = tokenizer(
        [question],
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="np",
    )

    last_hidden_state = session.run(
        ["last_hidden_state"],
        {
            "input_ids": encoded["input_ids"].astype(np.int64),
            "attention_mask": encoded["attention_mask"].astype(np.int64),
        },
    )[0]

    pooled = _mean_pooling(last_hidden_state, encoded["attention_mask"])
    normalized = _l2_normalize(pooled)
    return normalized.tolist()


def _l2_to_score(distance: float) -> float:
    """Convert L2 distance to a 0-1 similarity score."""
    return 1.0 / (1.0 + distance)


def retrieve_chunks(question: str, n: int = 3) -> list[dict]:
    """Query ChromaDB for the top-n most similar chunks."""
    collection = _get_collection()
    if collection is None:
        return []

    q_emb = _encode(question)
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
            "top_score": round(top_score, 4),
        }

    context = "\n\n---\n\n".join(
        [f"[{c['source']}] {c['text']}" for c in chunks]
    )
    sources = list({c["source"] for c in chunks})

    prompt = (
        "Answer only from the context. If the answer isn't there, say you cannot find it.\n\n"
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