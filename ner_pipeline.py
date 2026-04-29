"""
Module 6 Week A — Lab: NER Pipeline

Build and compare Named Entity Recognition pipelines using spaCy
and Hugging Face on climate-related text data.

Run: python ner_pipeline.py
"""

import unicodedata
import pandas as pd
import numpy as np
import spacy
from transformers import pipeline as hf_pipeline


def load_data(filepath="data/climate_articles.csv"):
    return pd.read_csv(filepath)


def explore_data(df):
    word_counts = df["text"].apply(lambda x: len(str(x).split()))

    return {
        "shape": df.shape,
        "lang_counts": df["language"].value_counts().to_dict(),
        "category_counts": df["category"].value_counts().to_dict(),
        "text_length_stats": {
            "mean": float(word_counts.mean()),
            "min": int(word_counts.min()),
            "max": int(word_counts.max()),
        },
    }


def preprocess_text(text, nlp):
    normalized_text = unicodedata.normalize("NFC", str(text))
    doc = nlp(normalized_text)

    cleaned_tokens = []

    for token in doc:
        if token.is_punct or token.is_space:
            continue
        cleaned_tokens.append(token.lemma_.lower())

    return cleaned_tokens


def extract_spacy_entities(df, nlp):
    rows = []
    english_df = df[df["language"] == "en"]

    for _, row in english_df.iterrows():
        doc = nlp(row["text"])

        for ent in doc.ents:
            rows.append({
                "text_id": row["id"],
                "entity_text": ent.text,
                "entity_label": ent.label_,
                "start_char": ent.start_char,
                "end_char": ent.end_char,
            })

    return pd.DataFrame(rows, columns=[
        "text_id", "entity_text", "entity_label", "start_char", "end_char"
    ])


def _clean_hf_label(label):
    if "-" in label:
        return label.split("-", 1)[1]
    return label


def extract_hf_entities(df, ner_pipeline):
    rows = []
    english_df = df[df["language"] == "en"]

    for _, row in english_df.iterrows():
        text = row["text"]
        predictions = ner_pipeline(text)

        current_entity = None

        for pred in predictions:
            word = pred["word"]
            label = _clean_hf_label(pred["entity"])
            start = pred["start"]
            end = pred["end"]

            if word.startswith("##") and current_entity is not None:
                current_entity["entity_text"] += word[2:]
                current_entity["end_char"] = end

            else:
                if current_entity is not None:
                    rows.append(current_entity)

                current_entity = {
                    "text_id": row["id"],
                    "entity_text": word,
                    "entity_label": label,
                    "start_char": start,
                    "end_char": end,
                }

        if current_entity is not None:
            rows.append(current_entity)

    return pd.DataFrame(rows, columns=[
        "text_id", "entity_text", "entity_label", "start_char", "end_char"
    ])


def compare_ner_outputs(spacy_df, hf_df):
    spacy_counts = spacy_df["entity_label"].value_counts().to_dict()
    hf_counts = hf_df["entity_label"].value_counts().to_dict()

    spacy_set = set(zip(spacy_df["text_id"], spacy_df["entity_text"]))
    hf_set = set(zip(hf_df["text_id"], hf_df["entity_text"]))

    both = spacy_set & hf_set
    spacy_only = spacy_set - hf_set
    hf_only = hf_set - spacy_set

    return {
        "spacy_counts": spacy_counts,
        "hf_counts": hf_counts,
        "total_spacy": int(len(spacy_df)),
        "total_hf": int(len(hf_df)),
        "both": both,
        "spacy_only": spacy_only,
        "hf_only": hf_only,
    }


def evaluate_ner(predicted_df, gold_df):
    gold_text_ids = set(gold_df["text_id"].unique())

    filtered_pred = predicted_df[predicted_df["text_id"].isin(gold_text_ids)]

    pred_set = set(zip(
        filtered_pred["text_id"],
        filtered_pred["entity_text"],
        filtered_pred["entity_label"],
    ))

    gold_set = set(zip(
        gold_df["text_id"],
        gold_df["entity_text"],
        gold_df["entity_label"],
    ))

    true_positives = len(pred_set & gold_set)
    false_positives = len(pred_set - gold_set)
    false_negatives = len(gold_set - pred_set)

    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def extract_multilingual_entities(df, multilingual_nlp):
    rows = []
    arabic_df = df[df["language"] == "ar"]

    for _, row in arabic_df.iterrows():
        doc = multilingual_nlp(row["text"])

        for ent in doc.ents:
            rows.append({
                "text_id": row["id"],
                "entity_text": ent.text,
                "entity_label": ent.label_,
                "start_char": ent.start_char,
                "end_char": ent.end_char,
            })

    return pd.DataFrame(rows, columns=[
        "text_id", "entity_text", "entity_label", "start_char", "end_char"
    ])


if __name__ == "__main__":
    nlp = spacy.load("en_core_web_sm")
    hf_ner = hf_pipeline("ner", model="dslim/bert-base-NER")
    multilingual_nlp = spacy.load("xx_ent_wiki_sm")

    df = load_data()

    summary = explore_data(df)
    print(f"Shape: {summary['shape']}")
    print(f"Languages: {summary['lang_counts']}")
    print(f"Categories: {summary['category_counts']}")
    print(f"Text length (words): {summary['text_length_stats']}")

    sample_row = df[df["language"] == "en"].iloc[0]
    sample_tokens = preprocess_text(sample_row["text"], nlp)
    print(f"\nSample preprocessed tokens: {sample_tokens[:10]}")

    spacy_entities = extract_spacy_entities(df, nlp)
    print(f"\nspaCy entities: {len(spacy_entities)} total")

    hf_entities = extract_hf_entities(df, hf_ner)
    print(f"HF entities: {len(hf_entities)} total")

    comparison = compare_ner_outputs(spacy_entities, hf_entities)
    print(f"\nBoth systems agreed on {len(comparison['both'])} entities")
    print(f"spaCy-only: {len(comparison['spacy_only'])}")
    print(f"HF-only: {len(comparison['hf_only'])}")

    print("\nspaCy counts:", comparison["spacy_counts"])
    print("HF counts:", comparison["hf_counts"])

    gold = pd.read_csv("data/gold_entities.csv")

    spacy_metrics = evaluate_ner(spacy_entities, gold)
    hf_metrics = evaluate_ner(hf_entities, gold)

    print(f"\nspaCy evaluation: {spacy_metrics}")
    print(f"HF evaluation: {hf_metrics}")

    arabic_entities = extract_multilingual_entities(df, multilingual_nlp)
    print(f"\nArabic entities (multilingual model): {len(arabic_entities)} total")
    print(arabic_entities["entity_label"].value_counts().to_dict())