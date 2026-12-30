FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y gcc git && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --only-binary :all: -r requirements.txt

COPY app.py router.py build_catalog.py rag_answer.py embeddings.py entrypoint.sh ./
COPY frontend/ frontend/
COPY data/pdfs/ data/pdfs/

RUN chmod +x entrypoint.sh

EXPOSE 8000

CMD ["./entrypoint.sh"]
