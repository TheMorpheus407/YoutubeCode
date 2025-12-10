"""
CLIP Limitations Demo - Understanding What CLIP Can't Do Well
=============================================================
This demo exposes the weaknesses and edge cases of CLIP embeddings.

CLIP was trained on SHORT image captions (avg ~10 words), not paragraphs.
This creates interesting failure modes worth understanding.

Requirements:
    pip install sentence-transformers torch numpy pillow requests
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from PIL import Image
import requests
from io import BytesIO
import os
import time

# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "clip-ViT-B-32"
IMAGE_DIR = os.path.join(os.path.dirname(__file__), "demo_images")


def download_image(url: str, name: str) -> Image.Image:
    """Download an image from URL and return as PIL Image."""
    cache_path = os.path.join(IMAGE_DIR, f"{name}.jpg")
    if os.path.exists(cache_path):
        return Image.open(cache_path).convert("RGB")

    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        img = Image.open(BytesIO(response.content)).convert("RGB")
        img.thumbnail((512, 512), Image.Resampling.LANCZOS)
        os.makedirs(IMAGE_DIR, exist_ok=True)
        img.save(cache_path, "JPEG")
        return img
    except Exception as e:
        print(f"[ERROR] {name}: {e}")
        return None


def main():
    print("=" * 70)
    print("CLIP LIMITATIONS DEMO - Understanding Failure Modes")
    print("=" * 70)

    # Load model
    print("\n[Loading CLIP model...]")
    model = SentenceTransformer(MODEL_NAME)
    print("[OK] Model loaded\n")

    # Load cat image for tests
    cat_img = download_image(
        "https://images.unsplash.com/photo-1514888286974-6c03e2ca1dba?w=512",
        "cat"
    )
    cat_embedding = model.encode(cat_img)

    # ================================================================
    # LIMITATION 1: Short vs Long Text
    # ================================================================
    print("=" * 70)
    print("LIMITATION 1: Short Caption vs Long Paragraph")
    print("=" * 70)
    print("\nCLIP was trained on SHORT captions (~10 words average).")
    print("Long text degrades performance significantly.\n")

    short_caption = "a cat"

    medium_caption = "an orange tabby cat with green eyes sitting and looking at the camera"

    wikipedia_paragraph = """The cat (Felis catus), commonly referred to as the domestic cat
or house cat, is the only domesticated species in the family Felidae. Recent advances in
archaeology and genetics have shown that the domestication of the cat occurred in the
Near East around 7500 BC. It is commonly kept as a house pet and farm cat, but also
ranges freely as a feral cat avoiding human contact. It is valued by humans for
companionship and its ability to kill vermin. Because of its retractable claws it is
adapted to killing small prey like mice and rats."""

    even_longer = wikipedia_paragraph + """ The cat's anatomy is similar to that of other
felid species: it has a strong, flexible body, quick reflexes, sharp teeth, and retractable
claws adapted to killing small prey. Its night vision and sense of smell are well developed.
Cat communication includes vocalizations like meowing, purring, trilling, hissing, growling,
and grunting as well as cat-specific body language. Although the cat is a social species,
it is a solitary hunter. As a predator, it is crepuscular, meaning most active at dawn and dusk."""

    texts = [
        ("Short (2 words)", short_caption),
        ("Medium (15 words)", medium_caption),
        ("Wikipedia paragraph", wikipedia_paragraph),
        ("Even longer text", even_longer),
    ]

    print("Comparing text lengths against CAT IMAGE:\n")
    print(f"{'Description':<25} {'Length':<12} {'Similarity':<10}")
    print("-" * 50)

    for desc, text in texts:
        text_emb = model.encode(text)
        sim = np.dot(cat_embedding, text_emb)
        word_count = len(text.split())
        print(f"{desc:<25} {word_count:<12} {sim:.2f}")

    print("\n>> INSIGHT: Short captions often score HIGHER than detailed paragraphs!")
    print("   CLIP truncates text at 77 tokens and loses context.\n")

    # ================================================================
    # LIMITATION 2: Negation Blindness
    # ================================================================
    print("=" * 70)
    print("LIMITATION 2: Negation Blindness")
    print("=" * 70)
    print("\nCLIP struggles to understand negation (not, no, without).\n")

    negation_tests = [
        "a cat",
        "not a cat",
        "a photo without any cats",
        "anything but a cat",
        "a dog, not a cat",
    ]

    print(f"{'Text':<35} {'Similarity to CAT image':<10}")
    print("-" * 50)

    for text in negation_tests:
        text_emb = model.encode(text)
        sim = np.dot(cat_embedding, text_emb)
        print(f"{text:<35} {sim:.2f}")

    print("\n>> INSIGHT: 'not a cat' scores almost as high as 'a cat'!")
    print("   CLIP focuses on content words, ignores logical operators.\n")

    # ================================================================
    # LIMITATION 3: Counting and Quantities
    # ================================================================
    print("=" * 70)
    print("LIMITATION 3: Counting and Quantities")
    print("=" * 70)
    print("\nCLIP cannot reliably count objects in images.\n")

    # Download image with multiple items
    fruit_img = download_image(
        "https://images.unsplash.com/photo-1619566636858-adf3ef46400b?w=512",  # bowl of fruit
        "fruit_bowl"
    )

    if fruit_img:
        fruit_emb = model.encode(fruit_img)

        counting_tests = [
            "one apple",
            "two apples",
            "three apples",
            "five apples",
            "many apples",
            "a bowl of fruit",
        ]

        print(f"{'Text':<25} {'Similarity to fruit bowl':<10}")
        print("-" * 45)

        for text in counting_tests:
            text_emb = model.encode(text)
            sim = np.dot(fruit_emb, text_emb)
            print(f"{text:<25} {sim:.2f}")

        print("\n>> INSIGHT: Numbers barely affect the score!")
        print("   CLIP sees 'apples' but can't count them.\n")

    # ================================================================
    # LIMITATION 4: Spatial Relationships
    # ================================================================
    print("=" * 70)
    print("LIMITATION 4: Spatial Relationships")
    print("=" * 70)
    print("\nCLIP struggles with positions: left/right, above/below, etc.\n")

    # Use an image with clear spatial elements
    desk_img = download_image(
        "https://images.unsplash.com/photo-1496181133206-80ce9b88a853?w=512",  # laptop on desk
        "laptop"
    )

    if desk_img:
        desk_emb = model.encode(desk_img)

        spatial_tests = [
            "a laptop on a desk",
            "a desk under a laptop",
            "a laptop next to a desk",
            "a laptop above a desk",
            "a desk on a laptop",  # nonsensical
        ]

        print(f"{'Text':<30} {'Similarity':<10}")
        print("-" * 45)

        for text in spatial_tests:
            text_emb = model.encode(text)
            sim = np.dot(desk_emb, text_emb)
            print(f"{text:<30} {sim:.2f}")

        print("\n>> INSIGHT: 'desk on laptop' scores similar to 'laptop on desk'!")
        print("   CLIP detects objects but not their spatial arrangement.\n")

    # ================================================================
    # LIMITATION 5: Abstract Concepts vs Concrete Objects
    # ================================================================
    print("=" * 70)
    print("LIMITATION 5: Abstract vs Concrete Concepts")
    print("=" * 70)
    print("\nCLIP works best with concrete, visual concepts.\n")

    abstract_tests = [
        ("Concrete", "orange cat"),
        ("Concrete", "fluffy fur"),
        ("Abstract", "loneliness"),
        ("Abstract", "freedom"),
        ("Abstract", "independence"),
        ("Abstract", "curiosity"),
        ("Metaphor", "a free spirit"),
        ("Emotion", "happiness"),
    ]

    print(f"{'Type':<12} {'Text':<20} {'Similarity to CAT':<10}")
    print("-" * 50)

    for concept_type, text in abstract_tests:
        text_emb = model.encode(text)
        sim = np.dot(cat_embedding, text_emb)
        print(f"{concept_type:<12} {text:<20} {sim:.2f}")

    print("\n>> INSIGHT: Abstract concepts get unpredictable scores.")
    print("   'curiosity' might match cats (curious animals) but it's luck.\n")

    # ================================================================
    # LIMITATION 6: Text IN Images (OCR)
    # ================================================================
    print("=" * 70)
    print("LIMITATION 6: Text Recognition in Images (OCR)")
    print("=" * 70)
    print("\nCLIP has LIMITED ability to read text in images.\n")

    # Image with text
    sign_img = download_image(
        "https://images.unsplash.com/photo-1572670014853-1d3a3f22b40f?w=512",  # stop sign
        "stop_sign"
    )

    if sign_img:
        sign_emb = model.encode(sign_img)

        ocr_tests = [
            "a stop sign",
            "the word STOP",
            "red octagon",
            "traffic sign",
            "the word GO",
            "yield sign",
        ]

        print(f"{'Text':<25} {'Similarity':<10}")
        print("-" * 40)

        for text in ocr_tests:
            text_emb = model.encode(text)
            sim = np.dot(sign_emb, text_emb)
            print(f"{text:<25} {sim:.2f}")

        print("\n>> INSIGHT: CLIP recognizes 'stop sign' as a concept,")
        print("   but can't reliably READ arbitrary text in images.\n")

    # ================================================================
    # LIMITATION 7: Fine-Grained Distinctions
    # ================================================================
    print("=" * 70)
    print("LIMITATION 7: Fine-Grained Distinctions")
    print("=" * 70)
    print("\nCLIP struggles with subtle differences within categories.\n")

    dog_img = download_image(
        "https://images.unsplash.com/photo-1587300003388-59208cc962cb?w=512",
        "dog"
    )

    if dog_img:
        dog_emb = model.encode(dog_img)

        breed_tests = [
            "a dog",
            "a golden retriever",
            "a labrador",
            "a german shepherd",
            "a poodle",
            "a chihuahua",
            "a husky",
        ]

        print(f"{'Breed query':<25} {'Similarity':<10}")
        print("-" * 40)

        for text in breed_tests:
            text_emb = model.encode(text)
            sim = np.dot(dog_emb, text_emb)
            print(f"{text:<25} {sim:.2f}")

        print("\n>> INSIGHT: All dog breeds score similarly!")
        print("   CLIP knows it's a dog but can't reliably identify breeds.\n")

    # ================================================================
    # LIMITATION 8: Model Version Incompatibility (Embedding Drift)
    # ================================================================
    print("=" * 70)
    print("LIMITATION 8: Model Version Incompatibility (Embedding Drift)")
    print("=" * 70)
    print("\nDifferent model versions produce INCOMPATIBLE embeddings!")
    print("You cannot compare vectors from different models.\n")

    # Demonstrate with two different models
    print("Loading a second model for comparison...")
    model2 = SentenceTransformer("clip-ViT-L-14")  # Different CLIP variant

    test_text = "a beautiful orange cat"

    emb_v1 = model.encode(test_text)   # clip-ViT-B-32
    emb_v2 = model2.encode(test_text)  # clip-ViT-L-14

    print(f"\nSame text: '{test_text}'")
    print(f"\n  Model 1 (ViT-B-32): dim={len(emb_v1)}, first 5 values: {emb_v1[:5].round(4)}")
    print(f"  Model 2 (ViT-L-14): dim={len(emb_v2)}, first 5 values: {emb_v2[:5].round(4)}")

    # Try to compare (will fail or be meaningless)
    if len(emb_v1) == len(emb_v2):
        cross_sim = np.dot(emb_v1, emb_v2) / (np.linalg.norm(emb_v1) * np.linalg.norm(emb_v2))
        print(f"\n  Cross-model similarity: {cross_sim:.4f}")
        print("  (This number is MEANINGLESS - different vector spaces!)")
    else:
        print(f"\n  Cannot even compare - different dimensions! ({len(emb_v1)} vs {len(emb_v2)})")

    # Show same-model consistency
    emb_v1_again = model.encode(test_text)
    same_model_sim = np.dot(emb_v1, emb_v1_again)
    print(f"\n  Same model, same text similarity: {same_model_sim:.4f} (should be ~1.0)")

    print("\n>> CRITICAL INSIGHT:")
    print("   - If you upgrade your embedding model, ALL old vectors become INVALID")
    print("   - You must re-embed your entire database")
    print("   - Always store model version metadata with your vectors")
    print("   - Even minor model updates can shift the embedding space\n")

    # ================================================================
    # LIMITATION 9: Embeddings != Understanding (Factual Blindness)
    # ================================================================
    print("=" * 70)
    print("LIMITATION 9: Embeddings Capture Similarity, NOT Truth")
    print("=" * 70)
    print("\nEmbeddings measure DISTRIBUTIONAL similarity, not factual correctness.")
    print("False statements embed similarly to true ones if structured the same.\n")

    factual_tests = [
        # (statement, is_true)
        ("The Eiffel Tower is in Paris", True),
        ("The Eiffel Tower is in London", False),
        ("The Eiffel Tower is in Berlin", False),
        ("The Eiffel Tower is in Tokyo", False),
        ("The Eiffel Tower is in New York", False),
    ]

    # Get reference embedding
    reference = "The Eiffel Tower is located in Paris, France"
    ref_emb = model.encode(reference)

    print(f"Reference: '{reference}'\n")
    print(f"{'Statement':<40} {'True?':<8} {'Similarity'}")
    print("-" * 65)

    for statement, is_true in factual_tests:
        stmt_emb = model.encode(statement)
        sim = np.dot(ref_emb, stmt_emb) / (np.linalg.norm(ref_emb) * np.linalg.norm(stmt_emb))
        truth_str = "YES" if is_true else "NO"
        print(f"{statement:<40} {truth_str:<8} {sim:.4f}")

    print("\n--- Another example: Math ---\n")

    math_tests = [
        ("2 + 2 = 4", True),
        ("2 + 2 = 5", False),
        ("2 + 2 = 3", False),
        ("2 + 2 = 22", False),
    ]

    ref_math = "two plus two equals four"
    ref_math_emb = model.encode(ref_math)

    print(f"Reference: '{ref_math}'\n")
    print(f"{'Statement':<25} {'True?':<8} {'Similarity'}")
    print("-" * 50)

    for statement, is_true in math_tests:
        stmt_emb = model.encode(statement)
        sim = np.dot(ref_math_emb, stmt_emb) / (np.linalg.norm(ref_math_emb) * np.linalg.norm(stmt_emb))
        truth_str = "YES" if is_true else "NO"
        print(f"{statement:<25} {truth_str:<8} {sim:.4f}")

    print("\n--- Temporal blindness ---\n")

    temporal_tests = [
        "World War 2 ended in 1945",      # True
        "World War 2 ended in 1950",      # False
        "World War 2 ended in 1939",      # False
        "World War 2 ended in 2020",      # False
    ]

    ref_temporal = "The Second World War ended in 1945"
    ref_temporal_emb = model.encode(ref_temporal)

    print(f"Reference: '{ref_temporal}'\n")

    for statement in temporal_tests:
        stmt_emb = model.encode(statement)
        sim = np.dot(ref_temporal_emb, stmt_emb) / (np.linalg.norm(ref_temporal_emb) * np.linalg.norm(stmt_emb))
        print(f"  '{statement}' -> {sim:.4f}")

    print("\n>> CRITICAL INSIGHT:")
    print("   - Embeddings capture STRUCTURE and TOPIC, not TRUTH")
    print("   - 'Paris' and 'London' are both cities -> similar context")
    print("   - '1945' and '1950' are both years -> similar context")
    print("   - Embeddings CANNOT fact-check or reason about correctness")
    print("   - For factual tasks, you need additional verification!\n")

    # ================================================================
    # SUMMARY
    # ================================================================
    print("=" * 70)
    print("SUMMARY: CLIP LIMITATIONS")
    print("=" * 70)
    print("""
    1. TEXT LENGTH: Short captions work best (trained on ~10 word captions)
       - Long paragraphs get truncated at 77 tokens
       - Wikipedia-style text often performs WORSE than simple phrases

    2. NEGATION: Cannot understand "not", "without", "except"
       - "not a cat" matches cat images almost as well as "a cat"

    3. COUNTING: Cannot count objects
       - "one apple" vs "five apples" score nearly identical

    4. SPATIAL: Cannot understand positions/relationships
       - "cat on table" vs "table on cat" look the same to CLIP

    5. ABSTRACT: Best with concrete, visual concepts
       - Abstract ideas like "freedom" give unpredictable results

    6. OCR: Limited text reading ability
       - Recognizes signs as objects, but can't read arbitrary text

    7. FINE-GRAINED: Struggles with subtle within-category differences
       - Can tell dog from cat, but not retriever from shepherd

    8. MODEL VERSIONING: Different models = incompatible vectors
       - Upgrading model requires re-embedding everything
       - Always version your embeddings with model metadata

    9. FACTUAL BLINDNESS: Embeddings measure similarity, NOT truth
       - "Eiffel Tower in Paris" ~ "Eiffel Tower in London"
       - Cannot fact-check, verify dates, or do math
       - Structure matters more than correctness

    BEST PRACTICES:
    - Use short, descriptive phrases (5-15 words)
    - Focus on concrete, visible attributes
    - Don't rely on negation or counting
    - For fine-grained tasks, use specialized models
    - Version your embeddings with model info
    - Never trust embeddings for factual verification
    """)

    print("=" * 70)
    print("DEMO COMPLETE!")
    print("=" * 70)


if __name__ == "__main__":
    main()
