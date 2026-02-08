# High-Quality LLM Data Sources

Quality over quantity. The best-performing models use well-curated, well-licensed, and well-structured text—not raw scraped content.

**Note:** JARVIS-Core has no HuggingFace SDK, no auto-downloads. You obtain data manually and place it in `data/` or reference via `INPUT_FILES` in `config.py`.

---

## Top-Tier Sources

| Source | Description | License |
|--------|-------------|---------|
| **Wikipedia Dumps** | Encyclopedic, neutral, factual. Ideal for grounding. | CC BY-SA |
| [dumps.wikimedia.org](https://dumps.wikimedia.org) | | |
| **The Pile** | Curated mix: books, papers, code, web. Used by GPT-NeoX. | Mixed (check per sub-dataset) |
| [pile.eleuther.ai](https://pile.eleuther.ai) | | |
| **C4** | Colossal Clean Crawled Corpus. Large, cleaned web. | ODC-BY |
| **RedPajama** | Replication of LLaMA's pretraining data. | Mixed |
| **OpenWebText** | Reddit-linked quality signals; better than raw web. | CC BY 4.0 |
| [github.com/jcpeterson/openwebtext](https://github.com/jcpeterson/openwebtext) | | |

---

## Academic & Research

| Source | Use case |
|--------|----------|
| **arXiv** | Math, CS, physics. Technical reasoning. |
| **PubMed Central (Open Access)** | Biomedical. High linguistic precision. |
| **Semantic Scholar Open Research Corpus** | Cleaned paper text + metadata. |
| **Project Gutenberg** | Public-domain books. Narrative, long-form. |

---

## Code Datasets

| Source | Description |
|--------|-------------|
| **The Stack** | Massive licensed code corpus (StarCoder). |
| **CodeSearchNet** | Code + docstrings. Good for instruction-style. |

---

## Licensing Rules (Non-negotiable)

**Safest:** CC0, Public Domain, Apache 2.0, MIT  
**Avoid:** Non-commercial if monetizing, paywalled, private forums.

---

## Recommended Mix for JARVIS-Core

| Role | Sources |
|------|---------|
| **Base** | Wikipedia, C4 or RedPajama |
| **Reasoning** | arXiv, Semantic Scholar |
| **Narrative** | Project Gutenberg |
| **Instruction tuning** | Synthetic, hand-curated prompts (JSON format) |
| **Evaluation** | Small gold-standard test sets (held-out split) |

---

## Usage in JARVIS-Core

1. Download or extract text (plain `.txt`).
2. Place in `data/` (e.g. `data/wikipedia.txt`, `data/gutenberg.txt`).
3. In `config.py`:
   ```python
   INPUT_FILES = ["data/wikipedia.txt", "data/gutenberg.txt", "input.txt"]
   ```
4. Train: `python train.py` — uses train/val/test splits and gold-standard test evaluation.
