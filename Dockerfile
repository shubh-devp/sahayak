# ---- single-stage: no PyTorch, pre-built ONNX model + ChromaDB ----
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends gcc git && rm -rf /var/lib/apt/lists/*

# Lightweight runtime dependencies only
COPY requirements-runtime.txt .
RUN pip install --no-cache-dir --prefer-binary -r requirements-runtime.txt

COPY app.py router.py build_catalog.py rag_answer.py embeddings.py entrypoint.sh ./
COPY frontend/ frontend/
COPY data/pdfs/ data/pdfs/
COPY data/chroma/ data/chroma/
COPY data/onnx_model/ data/onnx_model/

RUN chmod +x entrypoint.sh

EXPOSE 8000

CMD ["./entrypoint.sh"]
