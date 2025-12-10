"""
Qwen3 Embeddings LITE Demo - Faster, Smaller Model
===================================================
Uses a smaller GTE model that runs faster on CPU.
Same functionality as the full demo but quicker to test.

Requirements:
    pip install sentence-transformers torch numpy
"""

import numpy as np
from sentence_transformers import SentenceTransformer
import time

# ============================================================
# SMALLER MODEL - Faster for demo/testing
# ============================================================
MODEL_NAME = "Alibaba-NLP/gte-base-en-v1.5"  # ~140MB, fast on CPU


def main():
    print("=" * 70)
    print("QWEN/GTE EMBEDDINGS LITE DEMO")
    print("=" * 70)

    # Load model
    print(f"\n[1/4] Loading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME, trust_remote_code=True)
    dim = model.get_sentence_embedding_dimension()
    print(f"      [OK] Loaded! Embedding dimension: {dim}")

    # --------------------------------------------------------
    # 10 Sample Texts
    # --------------------------------------------------------
    texts = [
        "The cat sat on the mat.",                          # 0 - Animals
        "A dog is playing in the garden.",                  # 1 - Animals
        "Machine learning is transforming technology.",     # 2 - Tech/ML
        "Artificial intelligence powers modern apps.",      # 3 - Tech/AI
        "The weather is sunny and warm today.",             # 4 - Weather
        "It's raining heavily outside.",                    # 5 - Weather
        "Python is great for data science.",                # 6 - Programming
        "JavaScript runs in web browsers.",                 # 7 - Programming
        "I love eating pizza for dinner.",                  # 8 - Food
        "Spaghetti with tomato sauce is delicious.",        # 9 - Food
    ]

    # --------------------------------------------------------
    # Generate Embeddings
    # --------------------------------------------------------
    print(f"\n[2/4] Generating embeddings for {len(texts)} texts...")
    start = time.time()
    embeddings = model.encode(texts, normalize_embeddings=True)
    print(f"      [OK] Done in {time.time() - start:.2f}s | Shape: {embeddings.shape}")

    # --------------------------------------------------------
    # Cosine Similarity Matrix
    # --------------------------------------------------------
    print("\n[3/4] COSINE SIMILARITY MATRIX")
    print("-" * 70)

    # Compute similarity (normalized vectors: sim = dot product)
    sim_matrix = np.dot(embeddings, embeddings.T)

    # Print texts
    print("\nTexts:")
    for i, t in enumerate(texts):
        print(f"  [{i}] {t}")

    # Print matrix header
    print("\n       ", end="")
    for i in range(10):
        print(f"  [{i}] ", end="")
    print()

    # Print matrix
    for i in range(10):
        print(f"  [{i}]  ", end="")
        for j in range(10):
            val = sim_matrix[i][j]
            if i == j:
                print(f" 1.00 ", end="")  # Self-similarity
            else:
                print(f" {val:.2f} ", end="")
        print()

    # Find top similar pairs
    print("\n  TOP 5 MOST SIMILAR PAIRS:")
    pairs = []
    for i in range(10):
        for j in range(i + 1, 10):
            pairs.append((i, j, sim_matrix[i][j]))
    pairs.sort(key=lambda x: x[2], reverse=True)

    for rank, (i, j, score) in enumerate(pairs[:5], 1):
        print(f"    {rank}. [{i}] + [{j}] = {score:.4f}")
        print(f"       \"{texts[i][:40]}...\"")
        print(f"       \"{texts[j][:40]}...\"")

    # --------------------------------------------------------
    # Semantic Search
    # --------------------------------------------------------
    print("\n[4/4] SEMANTIC SEARCH DEMO")
    print("-" * 70)

    knowledge_base = [
        "Python is a programming language for data science and AI.",
        "Neural networks learn patterns from training data.",
        "The Eiffel Tower is located in Paris, France.",
        "Climate change affects global weather patterns.",
        "Vector databases enable fast similarity search.",
        "Electric cars reduce carbon emissions.",
        "JavaScript powers interactive websites.",
        "Deep learning requires large datasets and GPUs.",
    ]

    print("\n  Knowledge Base:")
    for i, doc in enumerate(knowledge_base):
        print(f"    [{i}] {doc}")

    # Embed knowledge base
    kb_embeddings = model.encode(knowledge_base, normalize_embeddings=True)

    # Test queries
    queries = [
        "How do machines learn?",
        "What city has the Eiffel Tower?",
        "What languages are used for web development?",
    ]

    print("\n  Search Results:")
    for query in queries:
        print(f"\n  >> \"{query}\"")
        q_emb = model.encode([query], normalize_embeddings=True)[0]
        scores = np.dot(kb_embeddings, q_emb)
        top_idx = np.argsort(scores)[::-1][:3]

        for rank, idx in enumerate(top_idx, 1):
            print(f"      {rank}. [{scores[idx]:.3f}] {knowledge_base[idx]}")

    print("\n" + "=" * 70)
    print("DEMO COMPLETE!")
    print("=" * 70)


if __name__ == "__main__":
    main()
