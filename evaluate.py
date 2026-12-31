"""Evaluate 4 retrieval configurations (BM25, Vector, Hybrid, Router) against the test set."""

import json
import os
import sys
import time
import random
from collections import defaultdict
from threading import Lock

import chromadb
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from rank_bm25 import BM25Okapi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import from rag_answer.py instead of redefining (Fix 2)
from rag_answer import (
    CONFIDENCE_THRESHOLD,
    ANSWER_PROMPT_TEMPLATE,
    retrieve_chunks,
    _encode,
)

load_dotenv()

GEMINI_MODEL = "gemini-3.5-flash-lite"

# ---------------------------------------------------------------------------
# Rate limiter — simple fixed delay (5 s between calls = 12 RPM)
# ---------------------------------------------------------------------------

class RateLimiter:
    """Guarantees at least `delay_seconds` between API calls."""
    def __init__(self, delay_seconds=5.0):
        self.delay = delay_seconds
        self.last_call = 0.0
        self.lock = Lock()

    def wait(self):
        with self.lock:
            now = time.time()
            since_last = now - self.last_call
            if since_last < self.delay:
                time.sleep(self.delay - since_last)
            self.last_call = time.time()

_ratelimiter = RateLimiter(delay_seconds=5.0)


# ---------------------------------------------------------------------------
# data loading
# ---------------------------------------------------------------------------

def load_ground_truth(path="data/test_set/ground_truth.json"):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_all_questions():
    """Return list of (qid, question_text, is_answerable, expected_route)."""
    gt = load_ground_truth()
    rows = []
    for item in gt:
        rows.append((
            item["id"],
            item["question"],
            item["is_answerable"],
            item["expected_route"],
        ))
    return rows


# ---------------------------------------------------------------------------
# ChromaDB helpers
# ---------------------------------------------------------------------------

CHROMA_PATH = "data/chroma"
COLLECTION_NAME = "sahayak_docs"

def get_chroma_collection():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_collection(COLLECTION_NAME)


def get_all_chunks(collection, batch_size=10000):
    """Retrieve all chunk texts + metadata from ChromaDB (batched to avoid SQL variable limit)."""
    count = collection.count()
    result = []
    offset = 0
    while offset < count:
        batch = collection.get(limit=min(batch_size, count - offset), offset=offset)
        for i, meta in enumerate(batch["metadatas"]):
            result.append({
                "text": batch["documents"][i],
                "source": meta.get("source", ""),
                "chunk_index": meta.get("chunk_index", 0),
                "id": batch["ids"][i],
            })
        offset += len(batch["ids"])
        print(f"  Loaded {offset}/{count} chunks")
    return result


# ---------------------------------------------------------------------------
# BM25 index
# ---------------------------------------------------------------------------

class BM25Index:
    def __init__(self, chunks):
        self.chunks = chunks
        self.tokenized = [c["text"].lower().split() for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized)
        self.ids = list(range(len(chunks)))

    def query(self, question, n=3):
        tokenized_q = question.lower().split()
        scores = self.bm25.get_scores(tokenized_q)
        top_indices = np.argsort(scores)[::-1][:n]
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append({
                    "text": self.chunks[idx]["text"],
                    "source": self.chunks[idx]["source"],
                    "chunk_index": self.chunks[idx]["chunk_index"],
                    "score": float(scores[idx]),
                })
        return results


# ---------------------------------------------------------------------------
# Embedding retriever — uses ONNX encoder from rag_answer.py (Fix 2)
# ---------------------------------------------------------------------------

class EmbeddingRetriever:
    def __init__(self, collection):
        self.collection = collection

    def query(self, question, n=3):
        q_emb = _encode(question)
        results = self.collection.query(
            query_embeddings=q_emb,
            n_results=n,
        )
        items = []
        for i in range(len(results["ids"][0])):
            dist = results["distances"][0][i]
            score = 1.0 / (1.0 + dist)
            items.append({
                "text": results["documents"][0][i],
                "source": results["metadatas"][0][i].get("source", ""),
                "chunk_index": results["metadatas"][0][i].get("chunk_index", 0),
                "score": score,
            })
        return items


# ---------------------------------------------------------------------------
# Hybrid retriever — rank-based fusion (Fix 3)
# ---------------------------------------------------------------------------

class HybridRetriever:
    def __init__(self, bm25_index, embedding_retriever):
        self.bm25 = bm25_index
        self.emb = embedding_retriever

    def query(self, question, n=3):
        bm25_results = self.bm25.query(question, n=n)
        emb_results = self.emb.query(question, n=n)

        scores, items = {}, {}
        for results in (bm25_results, emb_results):
            for rank, r in enumerate(results, 1):
                key = (r["source"], r["chunk_index"])
                scores[key] = scores.get(key, 0) + 1 / (60 + rank)
                items[key] = r
        return [items[k] for k in sorted(scores, key=scores.get, reverse=True)[:n]]


# ---------------------------------------------------------------------------
# LLM answer generation
# ---------------------------------------------------------------------------

def ask_gemini(prompt, max_retries=15):
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    _ratelimiter.wait()
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config={"temperature": 0.2, "max_output_tokens": 512},
            )
            return response.text.strip()
        except genai_errors.ClientError as e:
            err_str = str(e)
            if "RESOURCE_EXHAUSTED" in err_str or "429" in err_str:
                import re
                match = re.search(r"retry\s+delay[:\s]+(\d+)", err_str, re.IGNORECASE)
                match2 = re.search(r"in\s+(\d+)\s*seconds?", err_str, re.IGNORECASE)
                if match:
                    delay = float(match.group(1)) + random.uniform(2, 5)
                elif match2:
                    delay = float(match2.group(1)) + random.uniform(2, 5)
                else:
                    delay = 60 + random.uniform(5, 15)
                print(f"    [rate limited, waiting {delay:.0f}s...]")
                time.sleep(delay)
                continue
            raise
        except genai_errors.APIError as e:
            if "UNAVAILABLE" in str(e) or "503" in str(e):
                delay = min(2 ** (attempt + 1) + random.uniform(1, 3), 30)
                print(f"    [service unavailable, waiting {delay:.0f}s...]")
                time.sleep(delay)
                continue
            raise
    raise RuntimeError(f"Failed after {max_retries} retries")


def llm_answer(question, context_chunks):
    context = "\n\n---\n\n".join(
        f"[Source: {c['source']}] {c['text']}" for c in context_chunks
    )
    prompt = ANSWER_PROMPT_TEMPLATE.format(context=context, question=question)
    answer = ask_gemini(prompt)
    sources = list(dict.fromkeys(c["source"] for c in context_chunks if c["source"]))
    return answer, sources


def estimate_cost(prompt_text, answer_text):
    """Rough estimate: GPT-4o-mini $0.15/1M input, $0.60/1M output."""
    input_tokens = len(prompt_text) / 4
    output_tokens = len(answer_text) / 4
    cost = (input_tokens / 1_000_000 * 0.15) + (output_tokens / 1_000_000 * 0.60)
    return cost


# ---------------------------------------------------------------------------
# Query expansion — add likely context terms for vague questions
# ---------------------------------------------------------------------------

EXPANSION_MAP = {
    "subtitle": "subtitle alternative description",
    "edition": "edition version publication",
    "author": "author writer",
    "title": "title name heading",
    "published": "published publication date year",
    "societies": "societies fellow membership institution",
    "according to": "states says writes explains",
    "difference between": "difference between vs compared",
    "describe": "describe explanation overview",
    "explain": "explain description meaning",
    "who wrote": "who wrote author",
    "what does": "what does meaning definition",
}

def expand_query(question: str) -> str:
    """Append relevant expansion terms for vague/short questions."""
    q_lower = question.lower()
    extra_terms = []
    for trigger, expansion in EXPANSION_MAP.items():
        if trigger in q_lower:
            extra_terms.append(expansion)
    if extra_terms:
        expanded = question + " " + " ".join(extra_terms)
        if len(expanded) < len(question) + 100:
            return expanded
    return question


# ---------------------------------------------------------------------------
# Answer correctness check using ground-truth labels (Fix 4)
# ---------------------------------------------------------------------------

def is_correct(system_answer, is_answerable, ground_truth_answer=None):
    """
    Determine correctness using ground-truth labels.
    - Unanswerable: correct if system refuses.
    - Answerable: check key information overlap with correct_answer.
    """
    refused = (
        "cannot find" in system_answer.lower()
        or "not find" in system_answer.lower()
        or "no book found" in system_answer.lower()
    )

    if not is_answerable:
        return refused

    if refused:
        return False

    # Compare against ground-truth correct_answer
    if ground_truth_answer and len(ground_truth_answer) > 5:
        gt_lower = ground_truth_answer.lower()
        sys_lower = system_answer.lower()

        # Extract meaningful words (>= 3 chars) from ground truth
        gt_words = [w for w in gt_lower.split() if len(w) >= 3]

        # Require at least 40% of meaningful ground-truth words to appear
        if gt_words:
            matches = sum(1 for w in gt_words if w in sys_lower)
            ratio = matches / len(gt_words)
            return ratio >= 0.4

    # Fallback: answer is substantive and not a refusal
    return len(system_answer) >= 20


# ---------------------------------------------------------------------------
# Config runners
# ---------------------------------------------------------------------------

def run_bm25(question, bm25_index):
    t0 = time.time()
    expanded = expand_query(question)
    chunks = bm25_index.query(expanded, n=12)
    if not chunks:
        dt = time.time() - t0
        return {"answer": "I cannot find this in the available documents.", "sources": [], "latency": dt, "cost": 0.0}
    answer, sources = llm_answer(question, chunks)
    dt = time.time() - t0
    cost = estimate_cost(
        ANSWER_PROMPT_TEMPLATE.format(context="\n".join(c["text"] for c in chunks), question=question),
        answer,
    )
    return {"answer": answer, "sources": sources, "latency": dt, "cost": cost}


def run_vector(question, emb_retriever):
    t0 = time.time()
    expanded = expand_query(question)
    chunks = emb_retriever.query(expanded, n=12)
    if not chunks:
        dt = time.time() - t0
        return {"answer": "I cannot find this in the available documents.", "sources": [], "latency": dt, "cost": 0.0}
    answer, sources = llm_answer(question, chunks)
    dt = time.time() - t0
    cost = estimate_cost(
        ANSWER_PROMPT_TEMPLATE.format(context="\n".join(c["text"] for c in chunks), question=question),
        answer,
    )
    return {"answer": answer, "sources": sources, "latency": dt, "cost": cost}


def run_hybrid(question, hybrid_retriever):
    t0 = time.time()
    expanded = expand_query(question)
    chunks = hybrid_retriever.query(expanded, n=12)
    if not chunks:
        dt = time.time() - t0
        return {"answer": "I cannot find this in the available documents.", "sources": [], "latency": dt, "cost": 0.0}
    answer, sources = llm_answer(question, chunks)
    dt = time.time() - t0
    cost = estimate_cost(
        ANSWER_PROMPT_TEMPLATE.format(context="\n".join(c["text"] for c in chunks), question=question),
        answer,
    )
    return {"answer": answer, "sources": sources, "latency": dt, "cost": cost}


def run_router(question, bm25_index, emb_retriever, hybrid_retriever):
    from router import classify_intent
    from build_catalog import search_catalog

    t0 = time.time()
    intent = classify_intent(question)

    if intent == "catalog":
        catalog_answer = search_catalog(question)
        dt = time.time() - t0
        refused = catalog_answer.startswith("No book found")
        return {
            "answer": catalog_answer,
            "route": "catalog",
            "sources": [],
            "latency": dt,
            "cost": 0.0,
            "refused": refused,
        }

    expanded = expand_query(question)
    chunks = hybrid_retriever.query(expanded, n=12)
    if not chunks:
        dt = time.time() - t0
        return {"answer": "I cannot find this in the available documents.", "route": "document", "sources": [], "latency": dt, "cost": 0.0, "refused": True}

    answer, sources = llm_answer(question, chunks)
    dt = time.time() - t0
    cost = estimate_cost(
        ANSWER_PROMPT_TEMPLATE.format(context="\n".join(c["text"] for c in chunks), question=question),
        answer,
    )
    refused = "cannot find" in answer.lower() or "not find" in answer.lower()
    return {"answer": answer, "route": "document", "sources": sources, "latency": dt, "cost": cost, "refused": refused}


# ---------------------------------------------------------------------------
# Recall@5 evaluation (Fix 4)
# ---------------------------------------------------------------------------

def recall_at_5(question, source_pdf, retrieval_fn):
    """
    Check if the source_pdf appears in the top-5 retrieved chunks.
    Returns 1 if found, 0 if not, None if no source_pdf (catalog questions).
    """
    if not source_pdf:
        return None
    chunks = retrieval_fn(question, n=5)
    retrieved_sources = {c["source"] for c in chunks}
    # Normalize paths for comparison
    norm_source = source_pdf.replace("\\", "/").lower()
    norm_retrieved = {s.replace("\\", "/").lower() for s in retrieved_sources}
    return int(norm_source in norm_retrieved)


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def main():
    print("Loading ground truth...")
    gt_items = load_ground_truth()
    questions = load_all_questions()

    gt_by_id = {item["id"]: item for item in gt_items}

    print("Loading ChromaDB...")
    collection = get_chroma_collection()
    all_chunks = get_all_chunks(collection)
    print(f"  {len(all_chunks)} chunks loaded")

    print("Building BM25 index...")
    bm25_index = BM25Index(all_chunks)

    print("Loading embedding model (via rag_answer ONNX)...")
    emb_retriever = EmbeddingRetriever(collection)

    print("Setting up hybrid...")
    hybrid_retriever = HybridRetriever(bm25_index, emb_retriever)

    configs = [
        ("BM25", run_bm25, {"bm25_index": bm25_index}),
        ("Vector only", run_vector, {"emb_retriever": emb_retriever}),
        ("Hybrid", run_hybrid, {"hybrid_retriever": hybrid_retriever}),
    ]

    all_config_results = {}

    for config_name, runner, kwargs in configs:
        print(f"\n{'='*60}")
        print(f"Running Config: {config_name}")
        print(f"{'='*60}")

        results = []
        for i, (qid, question, is_answerable, expected_route) in enumerate(questions):
            gt_item = gt_by_id.get(qid, {})
            gt_answer = gt_item.get("correct_answer", "")

            try:
                if (i + 1) % 5 == 0 or i == 0:
                    print(f"  [{i+1}/{len(questions)}] Q{qid} ...", flush=True)
                result = runner(question, **kwargs)
                answer = result["answer"]
                sources = result.get("sources", [])
                latency = result.get("latency", 0)
                cost = result.get("cost", 0.0)
            except Exception as e:
                print(f"  [{i+1}/{len(questions)}] Q{qid} ERROR: {e}", flush=True)
                answer = f"[error] {e}"
                sources = []
                latency = 0
                cost = 0

            correct = is_correct(answer, is_answerable, gt_answer)
            results.append({
                "qid": qid,
                "question": question,
                "is_answerable": is_answerable,
                "expected_route": expected_route,
                "system_answer": answer[:200],
                "sources": sources,
                "correct": correct,
                "latency": round(latency, 3),
                "cost": round(cost, 6),
                "error": answer.startswith("[error]"),
            })

            if (i + 1) % 25 == 0:
                print(f"  [{i+1}/{len(questions)}] done", flush=True)

        all_config_results[config_name] = results
        time.sleep(2)

    # ------------------------------------------------------------------
    # Router config
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"Running Config: Router")
    print(f"{'='*60}")

    router_results = []
    misrouted = 0
    for i, (qid, question, is_answerable, expected_route) in enumerate(questions):
        gt_item = gt_by_id.get(qid, {})
        gt_answer = gt_item.get("correct_answer", "")

        if (i + 1) % 5 == 0 or i == 0:
            print(f"  [{i+1}/{len(questions)}] Q{qid} ...", flush=True)

        try:
            result = run_router(question, bm25_index, emb_retriever, hybrid_retriever)
            answer = result["answer"]
            route = result.get("route", "document")
            sources = result.get("sources", [])
            latency = result.get("latency", 0)
            cost = result.get("cost", 0.0)
        except Exception as e:
            print(f"  [{i+1}/{len(questions)}] Q{qid} ERROR: {e}", flush=True)
            answer = f"[error] {e}"
            route = "error"
            sources = []
            latency = 0
            cost = 0

        correct = is_correct(answer, is_answerable, gt_answer)
        if route != expected_route:
            misrouted += 1

        router_results.append({
            "qid": qid,
            "question": question,
            "is_answerable": is_answerable,
            "expected_route": expected_route,
            "actual_route": route,
            "system_answer": answer[:200],
            "sources": sources,
            "correct": correct,
            "latency": round(latency, 3),
            "cost": round(cost, 6),
            "error": answer.startswith("[error]"),
        })

        if (i + 1) % 25 == 0:
            print(f"  [{i+1}/{len(questions)}] done", flush=True)

    all_config_results["Router"] = router_results

    # ------------------------------------------------------------------
    # Recall@5 evaluation (Fix 4)
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("RECALL@5 EVALUATION")
    print(f"{'='*60}")

    recall_configs = {
        "BM25": bm25_index.query,
        "Vector only": emb_retriever.query,
        "Hybrid": hybrid_retriever.query,
    }

    all_recall = {}
    for config_name, retrieval_fn in recall_configs.items():
        hits = 0
        total = 0
        for qid, question, is_answerable, expected_route in questions:
            gt_item = gt_by_id.get(qid, {})
            source_pdf = gt_item.get("source_pdf")
            if not source_pdf:
                continue
            total += 1
            hits += recall_at_5(question, source_pdf, retrieval_fn)

        all_recall[config_name] = (hits, total)
        print(f"  {config_name:<15}: Recall@5 = {hits}/{total} ({100*hits/max(total,1):.1f}%)")

    # Router recall (uses hybrid retriever)
    router_hits = 0
    router_total = 0
    for qid, question, is_answerable, expected_route in questions:
        gt_item = gt_by_id.get(qid, {})
        source_pdf = gt_item.get("source_pdf")
        if not source_pdf:
            continue
        router_total += 1
        router_hits += recall_at_5(question, source_pdf, hybrid_retriever.query)
    all_recall["Router"] = (router_hits, router_total)
    print(f"  {'Router':<15}: Recall@5 = {router_hits}/{router_total} ({100*router_hits/max(router_total,1):.1f}%)")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("EVALUATION RESULTS")
    print(f"{'='*60}")
    print(f"Test set: {len(questions)} questions")
    print()

    header = f"{'Config':<15} | {'Answer Acc':>11} | {'Refusal Rate':>13} | {'Avg Latency':>11} | {'Est Cost/q':>10} | {'Recall@5':>9}"
    print(header)
    print("-" * len(header))

    for config_name in ["BM25", "Vector only", "Hybrid", "Router"]:
        results = all_config_results[config_name]
        n = len(results)
        correct_count = sum(1 for r in results if r["correct"])
        refused_count = sum(
            1 for r in results
            if "cannot find" in r["system_answer"].lower()
            or "not find" in r["system_answer"].lower()
        )
        avg_latency = sum(r["latency"] for r in results) / max(n, 1)
        avg_cost = sum(r["cost"] for r in results) / max(n, 1)
        r_hits, r_total = all_recall.get(config_name, (0, 0))
        recall_str = f"{r_hits}/{r_total} ({100*r_hits/max(r_total,1):.1f}%)" if r_total > 0 else "N/A"

        print(
            f"{config_name:<15} | {correct_count}/{n:<5} {100*correct_count/max(n,1):5.1f}% | "
            f"{refused_count}/{n:<5} {100*refused_count/max(n,1):5.1f}% | "
            f"{avg_latency:8.2f}s | "
            f"${avg_cost:.6f} | "
            f"{recall_str}"
        )

    # Router breakdown
    rr = all_config_results["Router"]
    catalog_qs = [r for r in rr if r["expected_route"] == "catalog"]
    doc_qs = [r for r in rr if r["expected_route"] == "document"]
    unans_qs = [r for r in rr if not r["is_answerable"]]

    print()
    print(f"Router breakdown:")
    if catalog_qs:
        cat_correct = sum(1 for r in catalog_qs if r["correct"])
        print(f"  Catalog questions ({len(catalog_qs)}):     {cat_correct}/{len(catalog_qs)} ({100*cat_correct/len(catalog_qs):.1f}%)")
    if doc_qs:
        doc_correct = sum(1 for r in doc_qs if r["correct"])
        print(f"  Document questions ({len(doc_qs)}):    {doc_correct}/{len(doc_qs)} ({100*doc_correct/len(doc_qs):.1f}%)")
    if unans_qs:
        unans_correct = sum(1 for r in unans_qs if r["correct"])
        print(f"  Unanswerable ({len(unans_qs)}):          {unans_correct}/{len(unans_qs)} ({100*unans_correct/len(unans_qs):.1f}%)")

    # Real vs synthetic
    synth_qs = [r for r in rr if r["qid"] <= 50]
    real_qs = [r for r in rr if r["qid"] > 50]
    if synth_qs:
        syn_correct = sum(1 for r in synth_qs if r["correct"])
        print(f"  Synthetic questions ({len(synth_qs)}):     {syn_correct}/{len(synth_qs)} ({100*syn_correct/len(synth_qs):.1f}%)")
    if real_qs:
        re_correct = sum(1 for r in real_qs if r["correct"])
        print(f"  Real questions ({len(real_qs)}):           {re_correct}/{len(real_qs)} ({100*re_correct/len(real_qs):.1f}%)")

    print(f"  Misrouted: {misrouted}/{len(rr)}")

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    output = {
        "configs": all_config_results,
        "recall_at_5": all_recall,
        "total_questions": len(questions),
        "misrouted": misrouted,
    }
    with open("evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"\nFull results saved to evaluation_results.json")


if __name__ == "__main__":
    main()
