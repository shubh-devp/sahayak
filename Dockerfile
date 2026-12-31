# ---- builder stage: install PyTorch, export ONNX model, build ChromaDB ----
FROM python:3.11-slim AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends gcc git && rm -rf /var/lib/apt/lists/*

# Full requirements for build (includes PyTorch + sentence-transformers)
COPY requirements.txt .
RUN pip install --no-cache-dir --prefer-binary -r requirements.txt

# Export MiniLM-L3-v2 to ONNX (build-time only, needs PyTorch)
COPY export_onnx.py .
RUN python export_onnx.py

# Build ChromaDB index from PDFs
COPY data/pdfs/ data/pdfs/
COPY embeddings.py .
RUN python embeddings.py

# ---- runtime stage: only onnxruntime, no PyTorch ----
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends gcc git && rm -rf /var/lib/apt/lists/*

# Only lightweight runtime dependencies
COPY requirements-runtime.txt .
RUN pip install --no-cache-dir --prefer-binary -r requirements-runtime.txt

COPY app.py router.py build_catalog.py rag_answer.py embeddings.py entrypoint.sh ./
COPY frontend/ frontend/
COPY data/pdfs/ data/pdfs/
COPY --from=builder /app/data/chroma/ data/chroma/
COPY --from=builder /app/data/onnx_model/ data/onnx_model/

RUN chmod +x entrypoint.sh

EXPOSE 8000

CMD ["./entrypoint.sh"]
