"""
Qwen3 Embeddings Demo - Local Vector Embeddings
================================================
Demonstrates:
1. Loading Qwen3 embedding model locally
2. Generating embeddings for text
3. Cosine similarity between 10 strings
4. Semantic search functionality

Requirements:
    pip install sentence-transformers torch numpy
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Tuple
import time

# ============================================================
# CONFIGURATION
# ============================================================

# Qwen3 embedding model - smaller version for demo (runs on CPU)
# For better quality, use: "Alibaba-NLP/gte-Qwen2-1.5B-instruct"
# MODEL_NAME = "Alibaba-NLP/gte-Qwen2-7B-instruct"  # Best quality (requires compatible transformers)
# MODEL_NAME = "Alibaba-NLP/gte-Qwen2-1.5B-instruct"  # Balanced
MODEL_NAME = "BAAI/bge-m3"  # Stable alternative

# Fallback to smaller model if GPU memory is limited
FALLBACK_MODEL = "Alibaba-NLP/gte-base-en-v1.5"


# ============================================================
# PART 1: LOAD MODEL
# ============================================================

def load_model(model_name: str = MODEL_NAME) -> SentenceTransformer:
    """Load the embedding model locally."""
    print(f"Loading model: {model_name}")
    print("(First run will download the model - this may take a few minutes)")

    try:
        model = SentenceTransformer(model_name, trust_remote_code=True)
        print(f"[OK] Model loaded successfully!")
        print(f"  - Embedding dimension: {model.get_sentence_embedding_dimension()}")
        return model
    except Exception as e:
        print(f"Failed to load {model_name}, trying fallback...")
        model = SentenceTransformer(FALLBACK_MODEL, trust_remote_code=True)
        print(f"[OK] Fallback model loaded: {FALLBACK_MODEL}")
        return model


# ============================================================
# PART 2: GENERATE EMBEDDINGS
# ============================================================

def get_embeddings(model: SentenceTransformer, texts: List[str]) -> np.ndarray:
    """Generate embeddings for a list of texts."""
    print(f"\nGenerating embeddings for {len(texts)} texts...")
    start = time.time()

    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)

    elapsed = time.time() - start
    print(f"[OK] Generated {len(texts)} embeddings in {elapsed:.2f}s")
    print(f"  - Shape: {embeddings.shape}")

    return embeddings


# ============================================================
# PART 3: COSINE SIMILARITY
# ============================================================

def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """Calculate cosine similarity between two vectors."""
    # If vectors are normalized, dot product = cosine similarity
    return np.dot(vec1, vec2)


def compute_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Compute pairwise cosine similarity matrix."""
    # For normalized vectors: similarity = dot product
    return np.dot(embeddings, embeddings.T)


def display_similarity_matrix(texts: List[str], similarity_matrix: np.ndarray):
    """Display the similarity matrix in a readable format."""
    print("\n" + "=" * 80)
    print("COSINE SIMILARITY MATRIX")
    print("=" * 80)

    # Truncate texts for display
    short_texts = [t[:30] + "..." if len(t) > 30 else t for t in texts]

    # Print header
    print(f"\n{'':>35}", end="")
    for i in range(len(texts)):
        print(f" [{i}]  ", end="")
    print()

    # Print matrix
    for i, text in enumerate(short_texts):
        print(f"[{i}] {text:>30}: ", end="")
        for j in range(len(texts)):
            sim = similarity_matrix[i][j]
            print(f"{sim:.3f} ", end="")
        print()

    # Find most similar pairs (excluding self-similarity)
    print("\n" + "-" * 50)
    print("TOP 5 MOST SIMILAR PAIRS:")
    print("-" * 50)

    pairs = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            pairs.append((i, j, similarity_matrix[i][j]))

    pairs.sort(key=lambda x: x[2], reverse=True)

    for idx, (i, j, sim) in enumerate(pairs[:5]):
        print(f"\n{idx + 1}. Similarity: {sim:.4f}")
        print(f"   Text A: \"{texts[i]}\"")
        print(f"   Text B: \"{texts[j]}\"")


# ============================================================
# PART 4: SEMANTIC SEARCH
# ============================================================

def semantic_search(
    query: str,
    documents: List[str],
    doc_embeddings: np.ndarray,
    model: SentenceTransformer,
    top_k: int = 5
) -> List[Tuple[int, str, float]]:
    """
    Perform semantic search: find documents most similar to query.

    Returns: List of (index, document, similarity_score)
    """
    # Embed the query
    query_embedding = model.encode([query], normalize_embeddings=True)[0]

    # Calculate similarities
    similarities = np.dot(doc_embeddings, query_embedding)

    # Get top-k indices
    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []
    for idx in top_indices:
        results.append((idx, documents[idx], similarities[idx]))

    return results


def demo_semantic_search(model: SentenceTransformer):
    """Demonstrate semantic search with a knowledge base."""
    print("\n" + "=" * 80)
    print("SEMANTIC SEARCH DEMO")
    print("=" * 80)

    # Sample knowledge base (could be your documents, notes, etc.)
    knowledge_base = [
        "Python is a high-level programming language known for its simplicity.",
        "Machine learning models can be trained to recognize patterns in data.",
        "The capital of France is Paris, known for the Eiffel Tower.",
        "Neural networks are inspired by biological brain structures.",
        "JavaScript is commonly used for web development and browser scripting.",
        "Climate change is causing rising global temperatures worldwide.",
        "Deep learning uses multiple layers of neural networks.",
        "The Great Wall of China is one of the Seven Wonders of the World.",
        "Natural language processing helps computers understand human text.",
        "Electric vehicles are becoming more popular due to environmental concerns.",
        "Vector databases store embeddings for similarity search.",
        "GPUs accelerate machine learning training significantly.",
        "The Amazon rainforest is the largest tropical forest on Earth.",
        "Transformers revolutionized natural language processing in 2017.",
        "Renewable energy sources include solar, wind, and hydroelectric power.",
    ]

    print(f"\nKnowledge base: {len(knowledge_base)} documents")
    print("\nDocuments in knowledge base:")
    for i, doc in enumerate(knowledge_base):
        print(f"  [{i:2d}] {doc[:60]}...")

    # Pre-compute embeddings for all documents
    print("\nPre-computing document embeddings...")
    doc_embeddings = model.encode(knowledge_base, normalize_embeddings=True, show_progress_bar=True)

    # Demo queries
    queries = [
        "How do AI systems learn from data?",
        "What programming languages are good for beginners?",
        "Tell me about environmental issues",
        "What is used for storing vectors?",
    ]

    print("\n" + "-" * 50)
    print("SEARCH RESULTS")
    print("-" * 50)

    for query in queries:
        print(f"\n[Q] Query: \"{query}\"")
        print("   " + "-" * 40)

        results = semantic_search(query, knowledge_base, doc_embeddings, model, top_k=3)

        for rank, (idx, doc, score) in enumerate(results, 1):
            print(f"   {rank}. [{score:.4f}] {doc}")


# ============================================================
# MAIN DEMO
# ============================================================

def main():
    print("=" * 80)
    print("QWEN3 / GTE EMBEDDINGS DEMO - 100% LOCAL")
    print("=" * 80)

    # Load model
    model = load_model()

    # --------------------------------------------------------
    # Demo 1: Cosine Similarity for 10 Strings
    # --------------------------------------------------------
    print("\n" + "=" * 80)
    print("DEMO 1: COSINE SIMILARITY FOR 10 STRINGS")
    print("=" * 80)

    # 10 sample strings with varying semantic relationships
    sample_texts = [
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

    print("\nInput texts:")
    for i, text in enumerate(sample_texts):
        print(f"  [{i}] {text}")

    # Generate embeddings
    embeddings = get_embeddings(model, sample_texts)

    # Compute and display similarity matrix
    similarity_matrix = compute_similarity_matrix(embeddings)
    display_similarity_matrix(sample_texts, similarity_matrix)

    # --------------------------------------------------------
    # Demo 2: Semantic Search
    # --------------------------------------------------------
    demo_semantic_search(model)

    # --------------------------------------------------------
    # Interactive Mode (optional)
    # --------------------------------------------------------
    import sys
    import os

    # Skip interactive mode if running non-interactively or with --no-interactive flag
    if '--no-interactive' in sys.argv or os.environ.get('NONINTERACTIVE'):
        print("\n" + "=" * 80)
        print("Demo complete!")
        print("=" * 80)
        return

    print("\n" + "=" * 80)
    print("INTERACTIVE MODE")
    print("=" * 80)
    print("You can now enter your own queries (type 'quit' to exit)")

    # Reload knowledge base for interactive search
    knowledge_base = [
        "Python is a high-level programming language known for its simplicity.",
        "Machine learning models can be trained to recognize patterns in data.",
        "The capital of France is Paris, known for the Eiffel Tower.",
        "Neural networks are inspired by biological brain structures.",
        "JavaScript is commonly used for web development and browser scripting.",
        "Climate change is causing rising global temperatures worldwide.",
        "Deep learning uses multiple layers of neural networks.",
        "The Great Wall of China is one of the Seven Wonders of the World.",
        "Natural language processing helps computers understand human text.",
        "Electric vehicles are becoming more popular due to environmental concerns.",
        "Vector databases store embeddings for similarity search.",
        "GPUs accelerate machine learning training significantly.",
        "The Amazon rainforest is the largest tropical forest on Earth.",
        "Transformers revolutionized natural language processing in 2017.",
        "Renewable energy sources include solar, wind, and hydroelectric power.",
    ]
    doc_embeddings = model.encode(knowledge_base, normalize_embeddings=True)

    while True:
        try:
            query = input("\n[Q] Enter search query: ").strip()
            if query.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            if not query:
                continue

            results = semantic_search(query, knowledge_base, doc_embeddings, model, top_k=3)
            print("\nResults:")
            for rank, (idx, doc, score) in enumerate(results, 1):
                print(f"  {rank}. [{score:.4f}] {doc}")

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break


if __name__ == "__main__":
    main()
