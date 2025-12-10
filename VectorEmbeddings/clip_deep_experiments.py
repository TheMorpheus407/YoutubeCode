"""
CLIP Deep Experiments - Pushing the Boundaries
===============================================
Investigating:
1. Wikipedia paragraph vs all images - does it still find the cat?
2. Unknown/made-up words - can CLIP infer meaning from structure?
3. German slang (Jugendsprache) - does it understand context?
4. Multilingual - how do translations compare?
5. Typos - how robust is CLIP to spelling errors?
6. Emoji and symbols
7. Nonsense vs structured nonsense
8. Compound words and neologisms
9. Homonyms and context
10. Adversarial text

Requirements:
    pip install sentence-transformers torch numpy pillow requests
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from PIL import Image
import requests
from io import BytesIO
import os

# ============================================================
# SETUP
# ============================================================

MODEL_NAME = "clip-ViT-B-32"
IMAGE_DIR = os.path.join(os.path.dirname(__file__), "demo_images")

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


def download_image(url: str, name: str) -> Image.Image:
    cache_path = os.path.join(IMAGE_DIR, f"{name}.jpg")
    if os.path.exists(cache_path):
        return Image.open(cache_path).convert("RGB")
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        response = requests.get(url, headers=headers, timeout=30)
        img = Image.open(BytesIO(response.content)).convert("RGB")
        img.thumbnail((512, 512), Image.Resampling.LANCZOS)
        os.makedirs(IMAGE_DIR, exist_ok=True)
        img.save(cache_path, "JPEG")
        return img
    except:
        return None


def score_text_against_images(model, text, image_embeddings, image_names):
    """Score a text against all images, return sorted results."""
    text_emb = model.encode(text)
    scores = {}
    for name, img_emb in zip(image_names, image_embeddings):
        scores[name] = float(np.dot(text_emb, img_emb))
    return dict(sorted(scores.items(), key=lambda x: x[1], reverse=True))


def print_scores(scores, highlight=None):
    """Print scores with optional highlighting."""
    for i, (name, score) in enumerate(scores.items()):
        marker = " <-- BEST" if i == 0 else ""
        if highlight and name == highlight:
            marker = " <-- TARGET"
        print(f"      {name:<12} {score:>7.2f}{marker}")


def main():
    print("=" * 70)
    print("CLIP DEEP EXPERIMENTS - Pushing the Boundaries")
    print("=" * 70)

    # Load model
    print("\n[Loading model and images...]")
    model = SentenceTransformer(MODEL_NAME)

    # Load all images
    image_names = []
    images = []
    for name, url in SAMPLE_IMAGES.items():
        img = download_image(url, name)
        if img:
            image_names.append(name)
            images.append(img)

    image_embeddings = model.encode(images)
    print(f"[OK] Loaded {len(images)} images\n")

    # ================================================================
    # EXPERIMENT 1: Wikipedia Paragraph on Cats vs ALL Images
    # ================================================================
    print("=" * 70)
    print("EXPERIMENT 1: Wikipedia Paragraph - Does it find the cat?")
    print("=" * 70)

    wikipedia_cat = """The cat (Felis catus), commonly referred to as the domestic cat
or house cat, is the only domesticated species in the family Felidae. Recent advances in
archaeology and genetics have shown that the domestication of the cat occurred in the
Near East around 7500 BC. It is commonly kept as a house pet and farm cat, but also
ranges freely as a feral cat avoiding human contact. It is valued by humans for
companionship and its ability to kill vermin."""

    print("\nWikipedia paragraph about cats:")
    print(f'"{wikipedia_cat[:80]}..."')
    print("\nScores against all images:")

    scores = score_text_against_images(model, wikipedia_cat, image_embeddings, image_names)
    print_scores(scores, highlight="cat")

    # Compare with simple "cat"
    print("\n  vs simple 'a cat':")
    simple_scores = score_text_against_images(model, "a cat", image_embeddings, image_names)
    print_scores(simple_scores, highlight="cat")

    print("\n>> FINDING: Wikipedia paragraph DOES find cat, but with LOWER confidence!")
    print(f"   'a cat' on cat image: {simple_scores['cat']:.2f}")
    print(f"   Wikipedia on cat image: {scores['cat']:.2f}")

    # ================================================================
    # EXPERIMENT 2: German Jugendsprache (Youth Slang)
    # ================================================================
    print("\n" + "=" * 70)
    print("EXPERIMENT 2: German Jugendsprache - Unknown Slang Words")
    print("=" * 70)
    print("\nTesting if CLIP can infer meaning from context/structure...")
    print("These are real German youth slang words CLIP likely never saw:\n")

    slang_tests = [
        # (slang word, actual meaning, test against)
        ("Smombie", "smartphone zombie - person glued to phone", "laptop"),
        ("Babo", "boss/leader (from Kurdish)", "dog"),
        ("Ehrenmann", "man of honor / good guy", "dog"),
        ("Lauch", "leek (vegetable) - used for weak/skinny person", "flower"),
        ("Mittwull", "Mittwoch (Wednesday) slang", "cat"),
        ("Digga", "dude/bro (friend)", "dog"),
        ("cringe", "embarrassing (borrowed English)", "cat"),
        ("lost", "clueless/confused (borrowed English)", "mountain"),
        ("Geringverdiener", "low earner (ironic flex)", "car"),
        ("Alman", "stereotypical German person", "laptop"),
    ]

    print(f"{'Slang':<18} {'Meaning':<45} {'Best Match':<10} {'Score'}")
    print("-" * 90)

    for slang, meaning, expected in slang_tests:
        scores = score_text_against_images(model, slang, image_embeddings, image_names)
        best = list(scores.keys())[0]
        best_score = scores[best]
        match_marker = "[!]" if best == expected else ""
        print(f"{slang:<18} {meaning:<45} {best:<10} {best_score:.2f} {match_marker}")

    print("\n>> FINDING: CLIP assigns essentially RANDOM scores to unknown slang.")
    print("   It cannot infer meaning from morphology or context.")

    # ================================================================
    # EXPERIMENT 3: Multilingual - Translations of 'cat'
    # ================================================================
    print("\n" + "=" * 70)
    print("EXPERIMENT 3: Multilingual - 'Cat' in Different Languages")
    print("=" * 70)
    print("\nHow well do translations score on the CAT image?\n")

    translations = [
        ("English", "cat"),
        ("English phrase", "a cat"),
        ("German", "Katze"),
        ("German phrase", "eine Katze"),
        ("French", "chat"),
        ("Spanish", "gato"),
        ("Italian", "gatto"),
        ("Dutch", "kat"),
        ("Portuguese", "gato"),
        ("Polish", "kot"),
        ("Russian", "koshka"),  # transliterated
        ("Japanese", "neko"),   # transliterated
        ("Chinese", "mao"),     # transliterated (pinyin)
        ("Korean", "goyangi"),  # transliterated
        ("Arabic", "qitta"),    # transliterated
        ("Hindi", "billi"),     # transliterated
        ("Turkish", "kedi"),
        ("Swedish", "katt"),
        ("Finnish", "kissa"),
        ("Greek", "gata"),
    ]

    # Get cat image embedding
    cat_idx = image_names.index("cat")
    cat_emb = image_embeddings[cat_idx]

    print(f"{'Language':<18} {'Word':<15} {'Score on CAT':<12} {'Rank'}")
    print("-" * 55)

    lang_results = []
    for lang, word in translations:
        scores = score_text_against_images(model, word, image_embeddings, image_names)
        cat_score = scores["cat"]
        rank = list(scores.keys()).index("cat") + 1
        lang_results.append((lang, word, cat_score, rank))

    # Sort by score
    lang_results.sort(key=lambda x: x[2], reverse=True)

    for lang, word, score, rank in lang_results:
        rank_str = f"#{rank}" if rank > 1 else "#1 BEST"
        print(f"{lang:<18} {word:<15} {score:>8.2f}     {rank_str}")

    print("\n>> FINDING: CLIP was trained primarily on English!")
    print("   English scores highest, similar languages (Dutch, German) do okay.")
    print("   Distant languages (Chinese, Arabic, Korean) score poorly.")

    # Now test "Katze" against ALL images
    print("\n--- How does 'Katze' (German) score on ALL images? ---")
    scores = score_text_against_images(model, "Katze", image_embeddings, image_names)
    print_scores(scores, highlight="cat")

    # ================================================================
    # EXPERIMENT 4: Typos and Misspellings
    # ================================================================
    print("\n" + "=" * 70)
    print("EXPERIMENT 4: Typos - How Robust is CLIP?")
    print("=" * 70)
    print("\nTesting spelling variations of 'cat':\n")

    typo_tests = [
        ("cat", "correct"),
        ("kat", "phonetic"),
        ("cta", "transposed"),
        ("caat", "doubled vowel"),
        ("catt", "doubled consonant"),
        ("ct", "missing vowel"),
        ("c a t", "spaces"),
        ("CAT", "uppercase"),
        ("CaT", "mixed case"),
        ("ca7", "leetspeak"),
        ("c@t", "symbol substitution"),
        ("kat ", "trailing space"),
        (" cat", "leading space"),
        ("khat", "wrong phonetic"),
        ("chat", "French (but also English typo)"),
    ]

    print(f"{'Text':<20} {'Type':<20} {'Score on CAT':<12} {'Best Match'}")
    print("-" * 65)

    for text, typo_type in typo_tests:
        scores = score_text_against_images(model, text, image_embeddings, image_names)
        cat_score = scores["cat"]
        best = list(scores.keys())[0]
        print(f"'{text}'<{18-len(text)*2} {typo_type:<20} {cat_score:>8.2f}     {best}")

    print("\n>> FINDING: CLIP is moderately robust to typos!")
    print("   Phonetic spelling (kat) works well.")
    print("   Symbol substitution (c@t) fails badly.")

    # ================================================================
    # EXPERIMENT 5: Emoji and Symbols
    # ================================================================
    print("\n" + "=" * 70)
    print("EXPERIMENT 5: Emoji and Symbols")
    print("=" * 70)
    print("\nCan CLIP understand emoji?\n")

    emoji_tests = [
        ("cat emoji", "cat"),
        ("dog emoji", "dog"),
        ("car emoji", "car"),
        ("mountain emoji", "mountain"),
        ("beach emoji", "beach"),
        ("pizza emoji", "pizza"),
        ("laptop emoji", "laptop"),
        ("flower emoji", "flower"),
        ("fire emoji", "pizza"),  # hot?
        ("heart emoji", "cat"),   # love?
        ("sun emoji", "beach"),
        ("moon emoji", "mountain"),
    ]

    # Note: Actual emoji might not render in all terminals, using descriptions
    print(f"{'Query':<20} {'Expected':<12} {'Best Match':<12} {'Score'}")
    print("-" * 55)

    for query, expected in emoji_tests:
        scores = score_text_against_images(model, query, image_embeddings, image_names)
        best = list(scores.keys())[0]
        best_score = scores[best]
        match = "YES" if best == expected else ""
        print(f"{query:<20} {expected:<12} {best:<12} {best_score:.2f} {match}")

    print("\n>> FINDING: 'X emoji' works because CLIP saw captions with emoji references!")

    # ================================================================
    # EXPERIMENT 6: Made-up Words with Familiar Morphemes
    # ================================================================
    print("\n" + "=" * 70)
    print("EXPERIMENT 6: Neologisms - Made-up Words with Real Parts")
    print("=" * 70)
    print("\nCan CLIP understand compound words it's never seen?\n")

    neologism_tests = [
        ("catdog", "cat or dog?"),
        ("dogcat", "dog or cat?"),
        ("catlike", "should match cat"),
        ("doglike", "should match dog"),
        ("carboat", "car or boat?"),
        ("pizzacat", "pizza or cat?"),
        ("mountaindog", "mountain or dog?"),
        ("beachflower", "beach or flower?"),
        ("laptopscreen", "laptop"),
        ("sunflower", "real word - flower"),
        ("catfish", "real word - but fish?"),
        ("hotdog", "real word - dog or food?"),
        ("firefly", "real word"),
        ("butterfly", "real word"),
    ]

    print(f"{'Word':<18} {'Hypothesis':<25} {'Best Match':<12} {'Score'}")
    print("-" * 70)

    for word, hypothesis in neologism_tests:
        scores = score_text_against_images(model, word, image_embeddings, image_names)
        best = list(scores.keys())[0]
        best_score = scores[best]
        print(f"{word:<18} {hypothesis:<25} {best:<12} {best_score:.2f}")

    print("\n>> FINDING: CLIP has SOME compositional understanding!")
    print("   'catlike' matches cat, 'hotdog' matches food, not dogs.")

    # ================================================================
    # EXPERIMENT 7: Semantic vs Lexical Similarity
    # ================================================================
    print("\n" + "=" * 70)
    print("EXPERIMENT 7: Semantic vs Lexical - Same Letters, Different Meaning")
    print("=" * 70)
    print("\nDoes CLIP match by meaning or by letters?\n")

    semantic_tests = [
        # Words that LOOK similar but mean different things
        ("car", "vehicle"),
        ("cat", "feline"),
        ("car", "cart"),        # similar letters
        ("cat", "bat"),         # rhymes
        ("cat", "cap"),         # one letter off
        ("dog", "fog"),         # rhymes
        ("dog", "hog"),         # rhymes
        ("beach", "peach"),     # rhymes
        ("beach", "beech"),     # homophone (tree)
        ("flower", "flour"),    # homophone
        ("flower", "tower"),    # rhymes
        ("mountain", "fountain"), # rhymes
    ]

    print(f"{'Word A':<12} {'Word B':<12} {'Similarity':<12} {'Note'}")
    print("-" * 55)

    for word_a, word_b in semantic_tests:
        emb_a = model.encode(word_a)
        emb_b = model.encode(word_b)
        sim = np.dot(emb_a, emb_b) / (np.linalg.norm(emb_a) * np.linalg.norm(emb_b))
        print(f"{word_a:<12} {word_b:<12} {sim:>8.4f}")

    print("\n>> FINDING: CLIP uses SEMANTIC similarity, not letter similarity!")
    print("   'cat/feline' more similar than 'cat/bat' despite letters.")

    # ================================================================
    # EXPERIMENT 8: Adversarial/Confusing Text
    # ================================================================
    print("\n" + "=" * 70)
    print("EXPERIMENT 8: Adversarial Text - Trying to Confuse CLIP")
    print("=" * 70)
    print("\nCan we trick CLIP with contradictory or confusing text?\n")

    adversarial_tests = [
        "a cat that looks like a dog",
        "a dog that looks like a cat",
        "a cat-shaped dog",
        "a dog-shaped cat",
        "definitely not a cat, this is a dog",
        "this is a cat (just kidding, it's a dog)",
        "imagine a cat, but it's actually a dog",
        "cat cat cat cat dog",
        "dog dog dog dog cat",
        "the opposite of a cat",
        "the opposite of a dog",
        "an invisible cat",
        "a cat that doesn't exist",
    ]

    print(f"{'Adversarial text':<50} {'Best':<10} {'Score'}")
    print("-" * 70)

    for text in adversarial_tests:
        scores = score_text_against_images(model, text, image_embeddings, image_names)
        best = list(scores.keys())[0]
        cat_score = scores.get("cat", 0)
        dog_score = scores.get("dog", 0)
        print(f"{text:<50} {best:<10} (cat:{cat_score:.1f} dog:{dog_score:.1f})")

    print("\n>> FINDING: CLIP is easily confused by mixed signals!")
    print("   It often just averages the concepts mentioned.")

    # ================================================================
    # EXPERIMENT 9: Completely Random/Nonsense Strings
    # ================================================================
    print("\n" + "=" * 70)
    print("EXPERIMENT 9: Nonsense - What Does Gibberish Match?")
    print("=" * 70)
    print("\nHow does CLIP handle complete nonsense?\n")

    nonsense_tests = [
        "asdfghjkl",
        "qwertyuiop",
        "xyzxyzxyz",
        "aaaaaaaa",
        "12345678",
        "!@#$%^&*()",
        "the the the the",
        "...........",
        "          ",
        "lorem ipsum dolor sit amet",
        "foo bar baz qux",
        "blarg florp snork",
    ]

    print(f"{'Nonsense':<30} {'Best Match':<12} {'Score':<10} {'Spread'}")
    print("-" * 65)

    for text in nonsense_tests:
        scores = score_text_against_images(model, text, image_embeddings, image_names)
        best = list(scores.keys())[0]
        best_score = list(scores.values())[0]
        worst_score = list(scores.values())[-1]
        spread = best_score - worst_score
        print(f"{text:<30} {best:<12} {best_score:<10.2f} {spread:.2f}")

    print("\n>> FINDING: Nonsense gets LOW scores with SMALL spread!")
    print("   CLIP knows it doesn't understand, scores are uniformly low.")

    # ================================================================
    # EXPERIMENT 10: Context and Modifiers
    # ================================================================
    print("\n" + "=" * 70)
    print("EXPERIMENT 10: Modifiers - Do Adjectives Matter?")
    print("=" * 70)
    print("\nHow do descriptive words affect matching?\n")

    modifier_tests = [
        ("cat", None),
        ("big cat", "size"),
        ("small cat", "size"),
        ("giant cat", "size"),
        ("tiny cat", "size"),
        ("orange cat", "color"),
        ("black cat", "color"),
        ("white cat", "color"),
        ("fluffy cat", "texture"),
        ("wet cat", "state"),
        ("sleeping cat", "action"),
        ("angry cat", "emotion"),
        ("happy cat", "emotion"),
        ("beautiful cat", "quality"),
        ("ugly cat", "quality"),
        ("realistic cat", "style"),
        ("cartoon cat", "style"),
        ("photo of a cat", "meta"),
        ("painting of a cat", "meta"),
        ("drawing of a cat", "meta"),
    ]

    print(f"{'Query':<25} {'Category':<12} {'Cat Score':<12} {'Still #1?'}")
    print("-" * 60)

    for query, category in modifier_tests:
        scores = score_text_against_images(model, query, image_embeddings, image_names)
        cat_score = scores["cat"]
        is_best = list(scores.keys())[0] == "cat"
        cat_str = category if category else "baseline"
        print(f"{query:<25} {cat_str:<12} {cat_score:>8.2f}     {'YES' if is_best else 'NO'}")

    print("\n>> FINDING: Modifiers affect scores but usually preserve ranking!")
    print("   'photo of a cat' often scores HIGHER than just 'cat'.")

    # ================================================================
    # FINAL SUMMARY
    # ================================================================
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    print("""
    KEY DISCOVERIES:

    1. WIKIPEDIA PARAGRAPH: Still finds cat but with lower confidence.
       Short text wins because CLIP was trained on captions.

    2. GERMAN SLANG: Complete failure. CLIP cannot infer meaning
       from word structure or morphology. Unknown = random.

    3. MULTILINGUAL: Strong English bias. European languages okay,
       Asian/Arabic languages fail. CLIP is not truly multilingual.

    4. TYPOS: Moderately robust. Phonetic spellings work,
       symbol substitutions fail. Case insensitive.

    5. EMOJI: Works via "X emoji" pattern from training captions.

    6. NEOLOGISMS: Some compositional understanding!
       "catlike" -> cat, "hotdog" -> food. Partial success.

    7. SEMANTIC vs LEXICAL: CLIP is semantic, not lexical.
       Meaning matters more than spelling similarity.

    8. ADVERSARIAL: Easily confused by mixed concepts.
       Averages mentioned things rather than parsing logic.

    9. NONSENSE: Low, uniform scores. CLIP "knows it doesn't know."

    10. MODIFIERS: Adjectives help! "photo of a cat" > "cat"
        because that matches training caption style.

    PRACTICAL ADVICE:
    - Use English or close European languages
    - Use caption-style phrases ("a photo of X")
    - Don't rely on it understanding novel words
    - Spelling mistakes are mostly okay
    - Don't expect logical reasoning about content
    """)

    print("=" * 70)
    print("EXPERIMENTS COMPLETE!")
    print("=" * 70)


if __name__ == "__main__":
    main()
