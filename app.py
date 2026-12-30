"""FastAPI application serving /ask, /logs, /health endpoints."""

import time
from datetime import datetime

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from router import classify_intent
from build_catalog import search_catalog
from rag_answer import answer_from_docs, _get_embedder, _get_collection

load_dotenv()

app = FastAPI(title="sahayak")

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
    """Pre-load heavy models at startup and verify index exists."""
    _get_embedder()
    try:
        collection = _get_collection()
        if collection is None:
            print("--- WARNING: ChromaDB collection not found at startup ---")
        else:
            print(f"--- ChromaDB collection ready ({collection.count()} chunks) ---")
    except Exception as e:
        print(f"--- WARNING: ChromaDB unavailable at startup: {e} ---")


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
        "total_requests_served": len(request_log),
    }


@app.get("/status")
def status():
    return {"healthy": True}


app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
