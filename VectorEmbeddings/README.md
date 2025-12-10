# Vector Embeddings - Experimente und Demos

Ein umfassendes Demonstrations- und Experimentier-Projekt zu **Vector Embeddings** und **semantischer Suche** mit State-of-the-Art KI-Modellen.

## Übersicht

Dieses Projekt erklärt und demonstriert:
- Was Vector Embeddings sind und wie sie funktionieren
- Multimodale Suche (Bild + Text im gleichen Vektorraum)
- Stärken und Schwächen verschiedener Embedding-Modelle
- **Wichtig:** Datenschutz- und Sicherheitsimplikationen von Embeddings

## Voraussetzungen

- Python 3.10+
- GPU empfohlen (funktioniert auch auf CPU, aber langsamer)
- ~2-5 GB Speicher für Modelle

## Installation

### Automatisch (Windows)
```powershell
.\setup_and_run.ps1
```

### Manuell
```bash
cd VectorEmbeddings
python -m venv .venv
.venv\Scripts\activate  # Windows
# oder: source .venv/bin/activate  # Linux/Mac
pip install -r requirements.txt
```

## Demos und Experimente

### 1. CLIP Image Demo (`clip_image_demo.py`)

Grundlegende Demonstration von OpenAI CLIP - einem multimodalen Modell.

```bash
python clip_image_demo.py
```

**Was es zeigt:**
- Bilder und Text werden in den gleichen Vektorraum eingebettet
- Bild-zu-Bild Ähnlichkeit (visuell ähnliche Bilder finden)
- Text-zu-Bild Suche ("Ein Hund im Park" → passende Bilder)

### 2. CLIP Deep Experiments (`clip_deep_experiments.py`)

10 tiefgehende Experimente zur Robustheit von CLIP.

```bash
python clip_deep_experiments.py
```

**Experimente:**
1. Wikipedia-Absätze vs. einfache Captions
2. Deutsche Jugendsprache (unbekannte Wörter)
3. Mehrsprachigkeit (20+ Sprachen)
4. Tippfehler-Robustheit
5. Emoji-Verständnis
6. Neologismen (erfundene Wörter)
7. Semantische vs. lexikalische Ähnlichkeit
8. Adversarial/widersprüchlicher Text
9. Nonsense-Strings
10. Modifikatoren und Adjektive

### 3. CLIP Limitations Demo (`clip_limitations_demo.py`)

Demonstriert 9 kritische Limitationen von CLIP.

```bash
python clip_limitations_demo.py
```

**Limitationen:**
1. Kurze Captions > lange Texte (Training auf ~10-Wort-Beschreibungen)
2. **Kann Negation nicht verstehen** ("kein Hund" matcht trotzdem Hunde)
3. Kann nicht zählen
4. Versteht keine räumlichen Beziehungen
5. Probleme mit abstrakten Konzepten
6. Begrenzte OCR-Fähigkeit
7. Keine feingranulare Unterscheidung (Hunderassen)
8. Verschiedene Modellversionen = inkompatible Embeddings
9. "Factual Blindness" - misst Ähnlichkeit, nicht Wahrheit

### 4. Embedding Reversal Demo (`embedding_reversal_demo.py`)

**Sicherheits-Demo**: Zeigt, dass Embeddings sensible Informationen preisgeben.

```bash
python embedding_reversal_demo.py
```

**Angriffsvektoren:**
1. **Nearest Neighbor Attack**: Originaltext aus Embedding rekonstruieren
2. **Attribute Inference**: Sentiment, PII, Sprache erkennen
3. **Membership Inference**: War Text in Trainingsdaten?
4. **Similarity Graph Leakage**: Dokumentbeziehungen ableiten
5. **Differential/Probing Attack**: Binäre Suche nach Inhalten

### 5. Qwen/GTE Full Demo (`qwen3_embeddings_demo.py`)

Vollständiges semantisches Suchsystem mit Alibaba Qwen/GTE Modellen.

```bash
python qwen3_embeddings_demo.py
```

**Features:**
- Lokale Embedding-Generierung
- Cosine Similarity Matrix
- Interaktive Suche auf Wissensdatenbank

### 6. Qwen/GTE Lite Demo (`qwen3_lite_demo.py`)

Schnelle, leichtgewichtige Version für schnelles Testen.

```bash
python qwen3_lite_demo.py
```

- Nutzt kleineres Modell (~140MB)
- Optimiert für CPU
- Gleiche Funktionalität, schnellere Ausführung

## Verwendete Modelle

| Modell | Typ | Größe | Anwendung |
|--------|-----|-------|-----------|
| CLIP ViT-B/32 | Multimodal | ~400MB | Bild+Text |
| CLIP ViT-L/14 | Multimodal | ~900MB | Bessere Qualität |
| gte-base-en-v1.5 | Text | ~140MB | Schnelle Demos |
| gte-Qwen2-1.5B | Text | ~3GB | Beste Qualität |
| bge-m3 | Text | ~2GB | Mehrsprachig |

## Kernkonzepte

### Was sind Embeddings?
Dichte Vektorrepräsentationen, die semantische Bedeutung erfassen. Ähnliche Konzepte → nahe Punkte im Vektorraum.

### Cosine Similarity
Hauptmetrik zum Vergleich von Embeddings:
```
similarity = (A · B) / (||A|| * ||B||)
```
Wertebereich: -1 (gegensätzlich) bis +1 (identisch)

### Multimodal
CLIP kann Bilder UND Text in denselben Raum einbetten → modalitätsübergreifende Suche.

## Projektstruktur

```
VectorEmbeddings/
├── requirements.txt              # Dependencies
├── setup_and_run.ps1            # Auto-Setup (Windows)
├── clip_image_demo.py           # CLIP Grundlagen
├── clip_deep_experiments.py     # Robustheit-Tests
├── clip_limitations_demo.py     # Limitationen
├── embedding_reversal_demo.py   # Security/Privacy
├── qwen3_embeddings_demo.py     # Full Semantic Search
├── qwen3_lite_demo.py           # Lite Version
├── demo_images/                 # Gecachte Bilder
└── .venv/                       # Virtual Environment
```

## Wichtige Erkenntnisse

1. **Embeddings sind nicht sicher** - Sensible Daten können rekonstruiert werden
2. **Modellversionen sind inkompatibel** - Nicht mischen!
3. **Negation funktioniert nicht** - "nicht X" matcht trotzdem X
4. **Kurz ist besser** - Lange Texte werden abgeschnitten
5. **Semantik ≠ Fakten** - Embeddings messen Ähnlichkeit, nicht Wahrheit

## Lizenz

Teil des [YoutubeCode](https://github.com/TheMorpheus407/YoutubeCode) Repositories.
