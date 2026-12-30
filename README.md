# Sahayak

A search tool for a small library collection. You can ask about books in the catalog or ask questions about topics covered in the documents.

## Quick start

### Local

```bash
pip install -r requirements.txt
# Make sure you have a .env file with GEMINI_API_KEY set
python -c "from embeddings import *; main()"  # build the search index (takes a few minutes)
uvicorn app:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000 in a browser.

### Docker

```bash
docker compose up --build
```

The first build downloads the embedding model and bakes the search index into the image, so it takes a while. Subsequent starts are instant.

## How it works

Two separate search paths:

**Catalog** — exact keyword match against a CSV of book metadata (title, author, year, shelf location). Good for "do we have a book by X" type questions.

**Documents** — semantic search over ~60K text chunks from ~40 books and papers. Uses sentence embeddings (all-MiniLM-L6-v2) to find relevant passages, then passes them to Gemini to generate an answer. If the search doesn't find anything relevant enough, it says so instead of making something up.

A simple intent classifier decides which path to use based on the question phrasing.

## Project layout

```
app.py               — FastAPI server (endpoints: /ask, /logs, /health)
router.py            — classifies questions as catalog or document
rag_answer.py        — search + Gemini answer pipeline
build_catalog.py     — catalog lookup against catalog.csv
embeddings.py        — reads PDFs/texts, chunks them, stores embeddings in ChromaDB
database.py          — PostgreSQL setup (optional, not used by the main app)
frontend/index.html  — single-page chat UI
data/chroma/         — pre-built search index (~60K chunks)
catalog.csv          — 36 books with shelf locations
```

## API

`POST /ask` — send `{"question": "..."}`, get back an answer, route (catalog or document), and optional sources.

`GET /logs` — request history for the current session.

`GET /health` — server status and index size.

## Environment variables

| Variable | Required | Default |
|---|---|---|
| `GEMINI_API_KEY` | Yes | — |

Put them in a `.env` file in the project root.

## Notes

- The document index is pre-built and checked into the repo. You don't need to re-run `embeddings.py` unless you change the source documents.
- PostgreSQL support exists in `database.py` but the main app uses a CSV for catalog lookups. The DB setup is only needed if you want to manage books through a relational store.
