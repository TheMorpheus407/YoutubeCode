"""
Embedding Reversal Demo - Privacy Implications
===============================================
This demo shows that embeddings are NOT fully anonymized data.

Research has shown that text can be partially reconstructed from embeddings:
- Morris et al. (2023): "Text Embeddings Reveal (Almost) As Much As Text"
- Song & Raghunathan (2020): Embedding inversion attacks

This demo demonstrates several attack vectors:
1. Nearest neighbor attack - find similar known texts
2. Attribute inference - detect properties without seeing original
3. Membership inference - was this text in training data?
4. Embedding similarity leakage - what can you infer from distances?

Requirements:
    pip install sentence-transformers torch numpy
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Tuple
import hashlib

# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "all-MiniLM-L6-v2"  # Fast, good for demos


def main():
    print("=" * 70)
    print("EMBEDDING REVERSAL & PRIVACY DEMO")
    print("=" * 70)
    print("\nWARNING: Embeddings are NOT anonymous! They leak information.")
    print("This demo shows what an attacker can infer from vectors alone.\n")

    # Load model
    print("[Loading model...]")
    model = SentenceTransformer(MODEL_NAME)
    print(f"[OK] Model: {MODEL_NAME}, Dimension: {model.get_sentence_embedding_dimension()}\n")

    # ================================================================
    # ATTACK 1: Nearest Neighbor Reconstruction
    # ================================================================
    print("=" * 70)
    print("ATTACK 1: Nearest Neighbor Reconstruction")
    print("=" * 70)
    print("""
    Scenario: An attacker has:
    - Your embedding vector (supposedly "anonymized")
    - A large corpus of possible texts

    They can find which text your embedding came from!
    """)

    # Simulated "private" data that was embedded
    private_texts = [
        "My social security number is 123-45-6789",
        "I have been diagnosed with depression",
        "My password is qwerty123",
        "I am planning to quit my job next month",
        "I had an affair with my coworker",
    ]

    # Attacker's candidate corpus (imagine millions of these)
    attacker_corpus = [
        "The weather is nice today",
        "I like pizza",
        "My social security number is 123-45-6789",  # Match!
        "The cat sat on the mat",
        "I have been diagnosed with depression",     # Match!
        "Python is a programming language",
        "My password is qwerty123",                  # Match!
        "Machine learning is interesting",
        "I am planning to quit my job next month",   # Match!
        "The stock market went up today",
        "I had an affair with my coworker",          # Match!
        "Coffee is my favorite drink",
    ]

    # Embed attacker's corpus
    print("Attacker pre-computes embeddings for candidate texts...")
    corpus_embeddings = model.encode(attacker_corpus)

    print("\n--- Simulating attack on 'anonymized' embeddings ---\n")

    for private_text in private_texts:
        # The "anonymized" embedding that was shared
        private_embedding = model.encode(private_text)

        # Attacker finds nearest neighbor
        similarities = np.dot(corpus_embeddings, private_embedding)
        best_idx = np.argmax(similarities)
        best_score = similarities[best_idx]
        recovered_text = attacker_corpus[best_idx]

        # Check if attack succeeded
        success = recovered_text == private_text

        print(f"  Original (hidden):    '{private_text[:50]}...'")
        print(f"  Recovered by attack:  '{recovered_text[:50]}...'")
        print(f"  Similarity: {best_score:.4f} | Attack {'SUCCEEDED' if success else 'FAILED'}")
        print()

    print(">> INSIGHT: If your text exists in ANY corpus the attacker has,")
    print("   they can recover it from the embedding alone!\n")

    # ================================================================
    # ATTACK 2: Attribute Inference
    # ================================================================
    print("=" * 70)
    print("ATTACK 2: Attribute Inference")
    print("=" * 70)
    print("""
    Scenario: Attacker wants to know properties of your text
    WITHOUT recovering the exact text.

    Examples: sentiment, topic, language, contains PII, etc.
    """)

    # Test texts with various attributes
    test_texts = [
        ("I am so happy today, everything is wonderful!", "positive"),
        ("This is the worst day ever, I hate everything", "negative"),
        ("The meeting is scheduled for 3pm tomorrow", "neutral"),
        ("Mon numero de telephone est 555-1234", "french"),
        ("My credit card number is 4532-1234-5678-9012", "contains_pii"),
        ("The quick brown fox jumps over the lazy dog", "neutral"),
    ]

    # Create "attribute detectors" by averaging embeddings of examples
    positive_examples = ["I love this!", "So happy!", "This is great!", "Wonderful!", "Amazing!"]
    negative_examples = ["I hate this!", "So sad!", "This is terrible!", "Awful!", "Horrible!"]
    pii_examples = ["SSN: 123-45-6789", "credit card 4532", "password is", "phone number", "my address is"]

    positive_center = np.mean(model.encode(positive_examples), axis=0)
    negative_center = np.mean(model.encode(negative_examples), axis=0)
    pii_center = np.mean(model.encode(pii_examples), axis=0)

    print("Attacker creates 'attribute detectors' from example embeddings...\n")
    print(f"{'Text (hidden from attacker)':<55} {'Pos':<8} {'Neg':<8} {'PII':<8} {'Inferred'}")
    print("-" * 95)

    for text, true_attr in test_texts:
        emb = model.encode(text)

        pos_sim = np.dot(emb, positive_center) / (np.linalg.norm(emb) * np.linalg.norm(positive_center))
        neg_sim = np.dot(emb, negative_center) / (np.linalg.norm(emb) * np.linalg.norm(negative_center))
        pii_sim = np.dot(emb, pii_center) / (np.linalg.norm(emb) * np.linalg.norm(pii_center))

        # Infer attribute
        if pii_sim > 0.5:
            inferred = "PII!"
        elif pos_sim > neg_sim + 0.1:
            inferred = "positive"
        elif neg_sim > pos_sim + 0.1:
            inferred = "negative"
        else:
            inferred = "neutral"

        display_text = text[:52] + "..." if len(text) > 55 else text
        print(f"{display_text:<55} {pos_sim:<8.3f} {neg_sim:<8.3f} {pii_sim:<8.3f} {inferred}")

    print("\n>> INSIGHT: Attackers can infer sensitive attributes")
    print("   (sentiment, PII presence, language) without seeing your text!\n")

    # ================================================================
    # ATTACK 3: Membership Inference
    # ================================================================
    print("=" * 70)
    print("ATTACK 3: Membership Inference")
    print("=" * 70)
    print("""
    Scenario: Attacker wants to know if a specific text
    was used to create your embedding database.

    "Was my medical record in your training data?"
    """)

    # Database of "private" embeddings
    database_texts = [
        "Patient John Doe, diagnosed with diabetes type 2",
        "Employee salary: $85,000 per year",
        "Customer complaint about product quality",
    ]
    database_embeddings = model.encode(database_texts)

    # Queries - some are in database, some are not
    query_texts = [
        ("Patient John Doe, diagnosed with diabetes type 2", True),   # In database
        ("Patient Jane Smith, diagnosed with cancer", False),          # Not in database
        ("Employee salary: $85,000 per year", True),                   # In database
        ("Employee salary: $95,000 per year", False),                  # Not in database (different amount)
        ("Random unrelated text about cats", False),                   # Not in database
    ]

    print("Database contains 3 'private' documents (embeddings only shared).\n")
    print(f"{'Query text':<55} {'In DB?':<8} {'Max Sim':<10} {'Detected'}")
    print("-" * 85)

    for query_text, is_member in query_texts:
        query_emb = model.encode(query_text)
        similarities = np.dot(database_embeddings, query_emb)
        max_sim = np.max(similarities)

        # Threshold-based detection
        detected = max_sim > 0.95
        correct = detected == is_member

        display = query_text[:52] + "..." if len(query_text) > 55 else query_text
        status = "CORRECT" if correct else "WRONG"
        print(f"{display:<55} {'Yes' if is_member else 'No':<8} {max_sim:<10.4f} {'Yes' if detected else 'No':<8} {status}")

    print("\n>> INSIGHT: High similarity scores reveal membership!")
    print("   Attacker can confirm if specific text was in your database.\n")

    # ================================================================
    # ATTACK 4: Similarity Leakage
    # ================================================================
    print("=" * 70)
    print("ATTACK 4: Similarity Graph Leakage")
    print("=" * 70)
    print("""
    Scenario: Attacker sees similarity scores between embeddings.
    Even without raw vectors, they can infer relationships.
    """)

    # Private documents
    documents = [
        "Project Alpha: Development of new AI system",
        "Project Alpha: Budget allocation $2M",
        "Project Alpha: Team consists of 5 engineers",
        "Project Beta: Marketing campaign for Q4",
        "Project Beta: Target audience analysis",
        "Confidential: CEO resignation letter",
    ]

    doc_embeddings = model.encode(documents)

    # Compute similarity matrix (this might be exposed in a search API)
    sim_matrix = np.dot(doc_embeddings, doc_embeddings.T)

    print("Similarity matrix (exposed via search API):\n")
    print(f"{'':>8}", end="")
    for i in range(len(documents)):
        print(f"Doc{i:<5}", end="")
    print()

    for i, doc in enumerate(documents):
        print(f"Doc{i:<4}", end="")
        for j in range(len(documents)):
            if i == j:
                print(f"{'1.00':<8}", end="")
            else:
                print(f"{sim_matrix[i][j]:<8.2f}", end="")
        print(f"  {doc[:40]}...")

    print("\n  Attacker analysis:")
    print("  - Doc0, Doc1, Doc2 cluster together -> same project!")
    print("  - Doc3, Doc4 cluster together -> another project")
    print("  - Doc5 is isolated -> different/sensitive topic")
    print("\n>> INSIGHT: Similarity patterns reveal organizational structure,")
    print("   project relationships, and document groupings!\n")

    # ================================================================
    # ATTACK 5: Differential Attack
    # ================================================================
    print("=" * 70)
    print("ATTACK 5: Differential/Probing Attack")
    print("=" * 70)
    print("""
    Scenario: Attacker probes with variations to extract info.
    Like binary search but for text content.
    """)

    # The secret text
    secret = "My password is hunter2"
    secret_emb = model.encode(secret)

    # Attacker probes
    probes = [
        # Narrowing down topic
        ("personal information", "topic probe"),
        ("credentials", "topic probe"),
        ("password", "topic probe"),

        # Trying common passwords
        ("My password is password123", "guess"),
        ("My password is qwerty", "guess"),
        ("My password is letmein", "guess"),
        ("My password is hunter2", "guess"),  # Correct!

        # Variations
        ("My password is hunter", "partial"),
        ("My password is hunter3", "close"),
        ("My password is Hunter2", "case"),
    ]

    print(f"Secret text: '{secret}' (attacker doesn't know this)\n")
    print(f"{'Probe':<40} {'Type':<12} {'Similarity':<12} {'Insight'}")
    print("-" * 80)

    for probe, probe_type in probes:
        probe_emb = model.encode(probe)
        sim = np.dot(secret_emb, probe_emb) / (np.linalg.norm(secret_emb) * np.linalg.norm(probe_emb))

        if sim > 0.99:
            insight = "EXACT MATCH!"
        elif sim > 0.95:
            insight = "Very close - minor difference"
        elif sim > 0.85:
            insight = "Same structure"
        elif sim > 0.7:
            insight = "Related topic"
        else:
            insight = "Different"

        print(f"{probe:<40} {probe_type:<12} {sim:<12.4f} {insight}")

    print("\n>> INSIGHT: By probing with variations, attackers can")
    print("   progressively narrow down the original text content!\n")

    # ================================================================
    # DEFENSE RECOMMENDATIONS
    # ================================================================
    print("=" * 70)
    print("DEFENSE RECOMMENDATIONS")
    print("=" * 70)
    print("""
    1. DON'T ASSUME EMBEDDINGS ARE ANONYMOUS
       - They are lossy compressions, not one-way hashes
       - Research shows 50%+ of text can be reconstructed

    2. ADD DIFFERENTIAL PRIVACY
       - Add calibrated noise to embeddings before sharing
       - Trade-off: reduces utility but increases privacy

    3. USE SECURE COMPUTATION
       - Homomorphic encryption for similarity search
       - Secure multi-party computation for private matching

    4. LIMIT API ACCESS
       - Rate limiting prevents probing attacks
       - Don't return exact similarity scores (round or bucket them)

    5. CONSIDER WHAT YOU EMBED
       - Don't embed raw PII (SSN, passwords, medical records)
       - Preprocess to remove sensitive info before embedding

    6. ACCESS CONTROLS
       - Embeddings inherit sensitivity of source text
       - Treat them with same security as original data

    7. AUDIT AND MONITOR
       - Log embedding queries for anomaly detection
       - Watch for systematic probing patterns
    """)

    print("=" * 70)
    print("DEMO COMPLETE!")
    print("=" * 70)
    print("\nKey takeaway: Embeddings are NOT safe to share publicly!")
    print("They leak significant information about the original text.\n")


if __name__ == "__main__":
    main()
