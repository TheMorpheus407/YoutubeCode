# YouTube Code Repository

Willkommen im Code-Repository zu den deutschen YouTube-Kanälen **The Morpheus** und **The Morpheus Tutorials**.

Dieses Repository enthält Benchmarks, Tests, Tutorials und Beispielcode zu verschiedenen Themen aus meinen Videos. Die einzelnen Projekte sind **unabhängig voneinander** und behandeln jeweils unterschiedliche Technologien und Konzepte.

## Projekte

| Ordner | Beschreibung | Technologien |
|--------|--------------|--------------|
| [Mistral3](./Mistral3/) | Evaluation und Tests des Mistral AI Sprachmodells | Python, Ollama, Pygame |
| [VectorEmbeddings](./VectorEmbeddings/) | Experimente mit Vector Embeddings und semantischer Suche | Python, CLIP, Sentence-Transformers |

## Projektübersicht

### Mistral3
Ein umfassendes Evaluations-Framework zum Testen verschiedener Fähigkeiten des Mistral-3 Sprachmodells:
- **ARC-AGI Evaluation**: Abstraktes Reasoning und Pattern Recognition
- **Political Compass Test**: Analyse der sprachlichen Tendenzen des Modells
- **Story Generator**: Kreative Textgenerierung
- **Tetris**: Bonus-Spielimplementierung in Pygame

### VectorEmbeddings
Umfangreiche Demonstration und Experimente mit Vector Embeddings:
- **CLIP Demos**: Multimodale Bild-Text-Suche
- **Robustness Testing**: Tests zu Mehrsprachigkeit, Tippfehlern, Slang
- **Limitationen**: Demonstration der Grenzen von Embedding-Modellen
- **Privacy/Security**: Angriffsvektoren und Datenschutz-Implikationen
- **Qwen/GTE**: Semantische Suche mit Alibaba-Modellen

## Installation

Jedes Projekt hat seine eigene `requirements.txt` und ggf. Setup-Skripte. Navigiere in den jeweiligen Ordner und folge den Anweisungen in der projektspezifischen README.

```bash
# Beispiel für VectorEmbeddings
cd VectorEmbeddings
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

## Kanäle

- [The Morpheus](https://www.youtube.com/@TheMorpheus407)
- [The Morpheus Tutorials](https://www.youtube.com/@TheMorpheusTutorials)

## Lizenz

Siehe [LICENSE](./LICENSE) für Details.
