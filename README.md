# Lab 6A — NER Pipeline

This lab focuses on building a complete Named Entity Recognition (NER) pipeline using both spaCy and Hugging Face models on a climate-related dataset.

The goal was to extract entities, compare different NER systems, and evaluate their performance against a gold standard. I also applied a multilingual model to handle Arabic text and observe cross-language differences.

---

## What I Implemented

In `ner_pipeline.py`, I completed the following:

- Loaded and explored the dataset (languages, categories, text statistics)
- Preprocessed text using spaCy (Unicode normalization + lemmatization)
- Extracted entities using:
  - spaCy NER (English model)
  - Hugging Face NER (BERT-based model)
- Cleaned Hugging Face outputs:
  - Merged subword tokens (`##`)
  - Removed IOB prefixes (`B-`, `I-`)
- Compared both systems:
  - Total entities
  - Entity distribution
  - Overlap between predictions
- Evaluated both models using:
  - Precision
  - Recall
  - F1 score
- Applied multilingual spaCy model on Arabic text

---

## Results Summary

### Entity Counts (English)
- spaCy: **1202 entities**
- Hugging Face: **1125 entities**

### Evaluation (Gold Standard)

**spaCy**
- Precision: 0.629  
- Recall: 0.647  
- F1: 0.638  

**Hugging Face**
- Precision: 0.079  
- Recall: 0.103  
- F1: 0.089  

---

## Key Observations

- spaCy produced more accurate and structured results with higher precision and F1 score.
- Hugging Face extracted many entities but introduced a lot of noise, which reduced precision significantly.
- The difference highlights a tradeoff:
  - spaCy → more conservative and reliable
  - Hugging Face → more aggressive but less precise
- Model selection depends heavily on the use case.

---

## Arabic (Multilingual Model)

The multilingual model extracted **63 entities** using labels such as:

- PER: 33  
- MISC: 15  
- ORG: 9  
- LOC: 6  

The quality was noticeably lower compared to English models, which shows that:
- multilingual models can handle Arabic
- but performance is still weaker than language-specific models

---

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m spacy download xx_ent_wiki_sm