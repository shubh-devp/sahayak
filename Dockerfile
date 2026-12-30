FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y gcc git && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

COPY app.py router.py build_catalog.py rag_answer.py embeddings.py ./
COPY frontend/ frontend/
COPY data/pdfs/ data/pdfs/

# Build the search index from source PDFs/texts
RUN python embeddings.py

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
