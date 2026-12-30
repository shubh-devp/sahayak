"""Quick test of evaluate.py on a small subset."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Patch to only run first 3 questions
from evaluate import (
    load_ground_truth, get_chroma_collection, get_all_chunks,
    BM25Index, EmbeddingRetriever, HybridRetriever,
    run_bm25, run_vector, run_hybrid, run_router,
)

gt = load_ground_truth()
print(f"Ground truth has {len(gt)} questions")

# Load just 3
test_qs = gt[:3]
for item in test_qs:
    print(f"  Q{item['id']}: {item['question'][:60]}...  type={item['type']}  answerable={item['is_answerable']}")

print("\nLoading ChromaDB...")
collection = get_chroma_collection()
all_chunks = get_all_chunks(collection)
print(f"  {len(all_chunks)} chunks")

print("Building BM25 index...")
bm25 = BM25Index(all_chunks)

print("Loading embedding model...")
emb = EmbeddingRetriever(collection)

print("Setting up hybrid...")
hybrid = HybridRetriever(bm25, emb)

# Test BM25
print("\n--- Testing BM25 on Q1 ---")
result = run_bm25(test_qs[0]["question"], bm25)
print(f"  Answer: {result['answer'][:100]}...")
print(f"  Sources: {result['sources']}")
print(f"  Latency: {result['latency']:.2f}s")
print(f"  Cost: ${result['cost']:.6f}")

# Test Vector
print("\n--- Testing Vector on Q1 ---")
result = run_vector(test_qs[0]["question"], emb)
print(f"  Answer: {result['answer'][:100]}...")
print(f"  Sources: {result['sources']}")
print(f"  Latency: {result['latency']:.2f}s")

# Test Hybrid
print("\n--- Testing Hybrid on Q1 ---")
result = run_hybrid(test_qs[0]["question"], hybrid)
print(f"  Answer: {result['answer'][:100]}...")
print(f"  Sources: {result['sources']}")
print(f"  Latency: {result['latency']:.2f}s")

# Test Router
print("\n--- Testing Router on Q1 ---")
result = run_router(test_qs[0]["question"], bm25, emb, hybrid)
print(f"  Route: {result.get('route', 'N/A')}")
print(f"  Answer: {result['answer'][:100]}...")
print(f"  Sources: {result.get('sources', [])}")
print(f"  Latency: {result['latency']:.2f}s")

print("\n=== ALL TESTS PASSED ===")
