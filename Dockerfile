FROM python:3.11-slim AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends gcc git && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --prefer-binary -r requirements.txt

COPY data/pdfs/ data/pdfs/
COPY embeddings.py .
RUN python embeddings.py

# ---- runtime stage ----
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends gcc git && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --prefer-binary -r requirements.txt

COPY app.py router.py build_catalog.py rag_answer.py embeddings.py entrypoint.sh ./
COPY frontend/ frontend/
COPY data/pdfs/ data/pdfs/
COPY --from=builder /app/data/chroma/ data/chroma/

RUN chmod +x entrypoint.sh

EXPOSE 8000

CMD ["./entrypoint.sh"]
