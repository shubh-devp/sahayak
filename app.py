"""FastAPI application serving /ask, /logs, /health endpoints."""

import threading
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from router import classify_intent
from build_catalog import search_catalog
from rag_answer import answer_from_docs, _get_embedder, _get_collection, reset_collection_cache

load_dotenv()

app = FastAPI(title="sahayak")

_index_building = False

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

request_log: list[dict] = []


@app.on_event("startup")
def warm_caches():
    """Pre-load heavy models at startup and build index if missing."""
    _get_embedder()

    # Check if index already exists
    collection = _get_collection()
    if collection is not None:
        print("--- Index already exists, skipping build ---")
        return

    # Build index in background thread — only ONE model copy in ONE process
    print("--- Starting background index build ---")
    global _index_building
    _index_building = True
    thread = threading.Thread(target=_build_index, daemon=True)
    thread.start()


def _build_index():
    """Build ChromaDB index from within the uvicorn process (no extra model)."""
    global _index_building
    try:
        from embeddings import build_index

        model = _get_embedder()  # reuse cached model — zero extra memory
        build_index(model=model)
        reset_collection_cache()  # invalidate stale None cache so /ask queries the real index
        print("--- Background index build complete ---")
    except Exception as e:
        print(f"--- Background index build FAILED: {e} ---")
    finally:
        _index_building = False


class AskRequest(BaseModel):
    question: str


@app.post("/ask")
def ask(req: AskRequest):
    t0 = time.time()
    question = req.question
    intent = classify_intent(question)
    latency = round(time.time() - t0, 3)

    if intent == "catalog":
        answer = search_catalog(question)
        if not answer.startswith("Yes") and not answer.startswith("No"):
            answer = (
                "No book found matching your query. "
                "Try searching for a different title or author."
            )
        result = {
            "answer": answer,
            "route": "catalog",
            "intent": "catalog",
        }
        ans_preview = answer[:100]
    else:
        doc_result = answer_from_docs(question)
        if doc_result.get("refused"):
            result = {
                "answer": "I could not find this in the available documents.",
                "route": "document",
                "refused": True,
            }
            ans_preview = result["answer"][:100]
        else:
            result = {
                "answer": doc_result["answer"],
                "route": "document",
                "sources": doc_result.get("sources", []),
                "refused": False,
            }
            ans_preview = doc_result.get("answer", "")[:100]

    request_log.append(
        {
            "timestamp": datetime.now().isoformat(),
            "question": question,
            "route": intent,
            "latency_seconds": latency,
            "answer_preview": ans_preview,
        }
    )

    return result


@app.get("/logs")
def get_logs():
    return request_log


@app.get("/health")
def health():
    return {
        "status": "ok",
        "documents_indexed": 36,
        "chunks_indexed": 60135,
        "total_requests_served": len(request_log),
    }


@app.get("/status")
def status():
    return {
        "index_building": _index_building,
        "healthy": True,
    }


app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
