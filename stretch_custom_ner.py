import pandas as pd
import spacy


STANDARD_LABELS = {
    "ORG", "GPE", "DATE", "LAW", "MONEY",
    "PERSON", "QUANTITY", "LOC", "EVENT", "WORK_OF_ART"
}


def load_data():
    df = pd.read_csv("data/climate_articles.csv")
    gold = pd.read_csv("data/gold_entities.csv")
    return df, gold


def climate_patterns():
    return [
        {"label": "AGREEMENT", "pattern": "Paris Agreement"},
        {"label": "AGREEMENT", "pattern": "Kyoto Protocol"},
        {"label": "CLIMATE_EVENT", "pattern": "COP28"},
        {"label": "CLIMATE_EVENT", "pattern": "COP27"},
        {"label": "REPORT", "pattern": "IPCC AR6"},
        {"label": "REPORT", "pattern": "IPCC report"},
        {"label": "POLICY", "pattern": "carbon tax"},
        {"label": "POLICY", "pattern": "net zero policy"},
        {"label": "THRESHOLD", "pattern": "1.5°C"},
        {"label": "THRESHOLD", "pattern": "2°C"},
        {"label": "THRESHOLD", "pattern": [{"LIKE_NUM": True}, {"TEXT": "°"}, {"LOWER": "c"}]},
        {"label": "ORG", "pattern": "UNFCCC"},
        {"label": "ORG", "pattern": "UNEP"},
    ]


def build_nlp(position="before"):
    nlp = spacy.load("en_core_web_sm")

    if position == "before":
        ruler = nlp.add_pipe("entity_ruler", before="ner")
    elif position == "after":
        ruler = nlp.add_pipe("entity_ruler", after="ner")
    else:
        raise ValueError("position must be 'before' or 'after'")

    ruler.add_patterns(climate_patterns())
    return nlp


def extract_entities(df, nlp):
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

    return pd.DataFrame(
        rows,
        columns=["text_id", "entity_text", "entity_label", "start_char", "end_char"]
    )


def evaluate_standard_labels(predicted_df, gold_df):
    gold_text_ids = set(gold_df["text_id"].unique())

    filtered_pred = predicted_df[
        predicted_df["text_id"].isin(gold_text_ids)
        & predicted_df["entity_label"].isin(STANDARD_LABELS)
    ]

    filtered_gold = gold_df[gold_df["entity_label"].isin(STANDARD_LABELS)]

    pred_set = set(zip(
        filtered_pred["text_id"],
        filtered_pred["entity_text"],
        filtered_pred["entity_label"],
    ))

    gold_set = set(zip(
        filtered_gold["text_id"],
        filtered_gold["entity_text"],
        filtered_gold["entity_label"],
    ))

    tp = len(pred_set & gold_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def custom_rule_examples(entities_df, df, limit=8):
    custom_labels = {"AGREEMENT", "CLIMATE_EVENT", "REPORT", "POLICY", "THRESHOLD"}

    examples = entities_df[entities_df["entity_label"].isin(custom_labels)]

    if examples.empty:
        return []

    output = []

    for _, ent in examples.head(limit).iterrows():
        text = df.loc[df["id"] == ent["text_id"], "text"].iloc[0]
        output.append({
            "text_id": ent["text_id"],
            "entity_text": ent["entity_text"],
            "entity_label": ent["entity_label"],
            "text_preview": text[:180],
        })

    return output


def print_summary(name, entities_df):
    print(f"\n{name}")
    print("-" * len(name))
    print(f"Total entities: {len(entities_df)}")
    print("Entity counts:")
    print(entities_df["entity_label"].value_counts().to_dict())


def main():
    df, gold = load_data()

    base_nlp = spacy.load("en_core_web_sm")
    ruler_before_nlp = build_nlp(position="before")
    ruler_after_nlp = build_nlp(position="after")

    base_entities = extract_entities(df, base_nlp)
    before_entities = extract_entities(df, ruler_before_nlp)
    after_entities = extract_entities(df, ruler_after_nlp)

    print_summary("Base spaCy NER", base_entities)
    print_summary("EntityRuler BEFORE ner", before_entities)
    print_summary("EntityRuler AFTER ner", after_entities)

    base_metrics = evaluate_standard_labels(base_entities, gold)
    before_metrics = evaluate_standard_labels(before_entities, gold)
    after_metrics = evaluate_standard_labels(after_entities, gold)

    print("\nEvaluation on standard-label gold subset")
    print("----------------------------------------")
    print(f"Base:   {base_metrics}")
    print(f"Before: {before_metrics}")
    print(f"After:  {after_metrics}")

    print("\nMetric delta vs base")
    print("--------------------")
    print({
        "before_delta": {
            "precision": before_metrics["precision"] - base_metrics["precision"],
            "recall": before_metrics["recall"] - base_metrics["recall"],
            "f1": before_metrics["f1"] - base_metrics["f1"],
        },
        "after_delta": {
            "precision": after_metrics["precision"] - base_metrics["precision"],
            "recall": after_metrics["recall"] - base_metrics["recall"],
            "f1": after_metrics["f1"] - base_metrics["f1"],
        }
    })

    print("\nCustom rule examples from BEFORE pipeline")
    print("----------------------------------------")
    for example in custom_rule_examples(before_entities, df):
        print(
            f"Text {example['text_id']} | "
            f"{example['entity_text']} -> {example['entity_label']}"
        )
        print(f"Preview: {example['text_preview']}\n")


if __name__ == "__main__":
    main()