"""
CLIP Image Embeddings Demo - Local Multimodal Embeddings
=========================================================
Demonstrates:
1. Loading OpenAI CLIP model locally via sentence-transformers
2. Generating embeddings for images
3. Generating embeddings for text
4. Image-to-Image similarity (find similar images)
5. Text-to-Image search (find images matching a description)

CLIP embeds both images AND text into the same vector space,
enabling cross-modal search!

Requirements:
    pip install sentence-transformers torch numpy pillow requests
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from PIL import Image
import requests
from io import BytesIO
import time
import os
from typing import List, Tuple

# ============================================================
# CONFIGURATION
# ============================================================

# CLIP model - works with both images and text
MODEL_NAME = "clip-ViT-B-32"  # ~340MB, good balance of speed/quality
# MODEL_NAME = "clip-ViT-L-14"  # Larger, better quality

# Directory to cache downloaded images
IMAGE_DIR = os.path.join(os.path.dirname(__file__), "demo_images")


# ============================================================
# SAMPLE IMAGES FROM THE WEB
# ============================================================

# Reliable public images from Unsplash (via their Source API - stable URLs)
SAMPLE_IMAGES = {
    "cat": "https://images.unsplash.com/photo-1514888286974-6c03e2ca1dba?w=512",
    "dog": "https://images.unsplash.com/photo-1587300003388-59208cc962cb?w=512",
    "car": "https://images.unsplash.com/photo-1494976388531-d1058494cdd8?w=512",
    "mountain": "https://images.unsplash.com/photo-1464822759023-fed622ff2c3b?w=512",
    "beach": "https://images.unsplash.com/photo-1507525428034-b723cf961d3e?w=512",
    "pizza": "https://images.unsplash.com/photo-1565299624946-b28f40a0ae38?w=512",
    "laptop": "https://images.unsplash.com/photo-1496181133206-80ce9b88a853?w=512",
    "flower": "https://images.unsplash.com/photo-1490750967868-88aa4486c946?w=512",
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def download_image(url: str, name: str) -> Image.Image:
    """Download an image from URL and return as PIL Image."""
    cache_path = os.path.join(IMAGE_DIR, f"{name}.jpg")

    # Check cache first
    if os.path.exists(cache_path):
        print(f"      [CACHED] {name}")
        return Image.open(cache_path).convert("RGB")

    print(f"      [DOWNLOADING] {name}...")
    try:
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        img = Image.open(BytesIO(response.content)).convert("RGB")

        # Resize to reasonable size for faster processing
        img.thumbnail((512, 512), Image.Resampling.LANCZOS)

        # Cache it
        img.save(cache_path, "JPEG")
        return img
    except Exception as e:
        print(f"      [ERROR] Failed to download {name}: {e}")
        return None


def load_all_images() -> Tuple[List[str], List[Image.Image]]:
    """Download/load all sample images."""
    os.makedirs(IMAGE_DIR, exist_ok=True)

    names = []
    images = []

    for name, url in SAMPLE_IMAGES.items():
        img = download_image(url, name)
        if img:
            names.append(name)
            images.append(img)

    return names, images


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# ============================================================
# MAIN DEMO
# ============================================================

def main():
    print("=" * 70)
    print("CLIP IMAGE EMBEDDINGS DEMO - Multimodal Search")
    print("=" * 70)
    print("\nCLIP can embed BOTH images and text into the same vector space!")
    print("This enables: Image<->Image similarity AND Text->Image search\n")

    # --------------------------------------------------------
    # Step 1: Load CLIP Model
    # --------------------------------------------------------
    print("[1/5] Loading CLIP model...")
    print(f"      Model: {MODEL_NAME}")

    start = time.time()
    model = SentenceTransformer(MODEL_NAME)
    print(f"      [OK] Loaded in {time.time() - start:.1f}s")
    print(f"      Embedding dimension: {model.get_sentence_embedding_dimension()}")

    # --------------------------------------------------------
    # Step 2: Download Sample Images
    # --------------------------------------------------------
    print("\n[2/5] Loading sample images...")

    names, images = load_all_images()
    print(f"      [OK] Loaded {len(images)} images: {', '.join(names)}")

    # --------------------------------------------------------
    # Step 3: Generate Image Embeddings
    # --------------------------------------------------------
    print("\n[3/5] Generating image embeddings...")

    start = time.time()
    image_embeddings = model.encode(images, show_progress_bar=True)
    print(f"      [OK] Generated {len(image_embeddings)} embeddings in {time.time() - start:.1f}s")
    print(f"      Shape: {image_embeddings.shape}")

    # --------------------------------------------------------
    # Step 4: Image-to-Image Similarity
    # --------------------------------------------------------
    print("\n[4/5] IMAGE-TO-IMAGE SIMILARITY")
    print("-" * 70)
    print("\nComparing all images to find which are most visually similar:\n")

    # Compute similarity matrix
    sim_matrix = np.dot(image_embeddings, image_embeddings.T)

    # Print matrix
    print("Similarity Matrix:")
    print(f"{'':>12}", end="")
    for name in names:
        print(f"{name:>10}", end="")
    print()

    for i, name in enumerate(names):
        print(f"{name:>12}", end="")
        for j in range(len(names)):
            if i == j:
                print(f"{'1.00':>10}", end="")
            else:
                print(f"{sim_matrix[i][j]:>10.2f}", end="")
        print()

    # Find top similar pairs
    print("\n  TOP 5 MOST SIMILAR IMAGE PAIRS:")
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            pairs.append((names[i], names[j], sim_matrix[i][j]))
    pairs.sort(key=lambda x: x[2], reverse=True)

    for rank, (n1, n2, score) in enumerate(pairs[:5], 1):
        print(f"    {rank}. {n1} <-> {n2} = {score:.4f}")

    # --------------------------------------------------------
    # Step 5: Text-to-Image Search
    # --------------------------------------------------------
    print("\n[5/5] TEXT-TO-IMAGE SEARCH")
    print("-" * 70)
    print("\nSearching images using natural language queries:")
    print("(CLIP embeds text and images in the SAME space!)\n")

    # Test queries
    queries = [
        "a cute furry animal",
        "food that you eat",
        "nature scenery with water",
        "technology and electronics",
        "a vehicle with wheels",
        "something yellow",
        "a pet at home",
        "vacation destination",
    ]

    for query in queries:
        print(f'  >> "{query}"')

        # Encode the text query
        query_embedding = model.encode(query)

        # Compute similarities with all images
        similarities = np.dot(image_embeddings, query_embedding)

        # Get top 3 matches
        top_indices = np.argsort(similarities)[::-1][:3]

        for rank, idx in enumerate(top_indices, 1):
            print(f"      {rank}. [{similarities[idx]:.3f}] {names[idx]}")
        print()

    # --------------------------------------------------------
    # Done!
    # --------------------------------------------------------
    print("=" * 70)
    print("DEMO COMPLETE!")
    print("=" * 70)
    print(f"\nImages cached in: {IMAGE_DIR}")
    print("You can add your own images to this folder and modify the script!")
    print("\nTo run interactive mode, run this script directly in a terminal.")


if __name__ == "__main__":
    main()
