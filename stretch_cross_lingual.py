"""
Cross-Lingual Embedding Comparison: English vs Arabic Climate Texts
Module 6 Week B — Honors Stretch (6B-S2)
Model: bert-base-multilingual-cased
"""

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------- Config -----------------------------
MODEL_NAME  = "bert-base-multilingual-cased"
DATA_PATH   = "data/climate_articles.csv"
MAX_LEN     = 256
OUT_HEATMAP = "cross_lingual_heatmap.png"
OUT_STATS   = "cross_lingual_stats.txt"

SAMPLE_PLAN = [
    ("adaptation", 3),
    ("impact",     2),
    ("policy",     3),
    ("science",    2),
]

np.random.seed(42)
torch.manual_seed(42)

# ----------------------------- Load model -----------------------------
print(f"Loading {MODEL_NAME} ... (first run downloads ~680 MB)")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)
model.eval()
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
print(f"Device: {device}")

# ----------------------------- Load & sample data -----------------------------
df = pd.read_csv(DATA_PATH)

def sample_lang(lang_code):
    parts = []
    for cat, n in SAMPLE_PLAN:
        sub = df[(df["language"] == lang_code) & (df["category"] == cat)].head(n)
        parts.append(sub)
    return pd.concat(parts, ignore_index=True)

en_df = sample_lang("en")
ar_df = sample_lang("ar")

assert len(en_df) == 10 and len(ar_df) == 10, \
    f"Expected 10 each, got EN={len(en_df)} AR={len(ar_df)}"

print("\nEnglish sample (by category):")
print(en_df[["id", "category", "text"]]
      .assign(text=lambda d: d["text"].str[:60])
      .to_string(index=False))
print("\nArabic sample (by category):")
print(ar_df[["id", "category", "text"]]
      .assign(text=lambda d: d["text"].str[:60])
      .to_string(index=False))

# ----------------------------- Embedding pipeline -----------------------------
def mean_pool(last_hidden, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    summed = (last_hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts

def embed_texts(texts):
    embs = []
    for t in texts:
        inputs = tokenizer(
            t, return_tensors="pt", truncation=True,
            max_length=MAX_LEN, padding=True
        ).to(device)
        with torch.no_grad():
            out = model(**inputs)
        pooled = mean_pool(out.last_hidden_state, inputs["attention_mask"])
        embs.append(pooled.squeeze(0).cpu().numpy())
    return np.vstack(embs)

print("\nEmbedding English texts ...")
en_emb = embed_texts(en_df["text"].tolist())
print("Embedding Arabic texts ...")
ar_emb = embed_texts(ar_df["text"].tolist())

# ----------------------------- 20x20 cosine similarity -----------------------------
all_emb = np.vstack([en_emb, ar_emb])
sim = cosine_similarity(all_emb)

def make_label(prefix, idx, row):
    txt = str(row["text"])[:40].replace("\n", " ")
    return f"{prefix}{idx:02d} [{row['category'][:3]}] {txt}"

en_labels = [make_label("EN", i, en_df.iloc[i]) for i in range(10)]
ar_labels = [make_label("AR", i, ar_df.iloc[i]) for i in range(10)]
labels = en_labels + ar_labels

# ----------------------------- Heatmap -----------------------------
plt.figure(figsize=(17, 14))
sns.heatmap(
    sim,
    xticklabels=labels,
    yticklabels=labels,
    cmap="viridis",
    vmin=0.0, vmax=1.0,
    annot=True, fmt=".2f", annot_kws={"size": 6},
    cbar_kws={"label": "Cosine similarity"},
)
plt.title("Cross-Lingual Cosine Similarity (mBERT)\n"
          "Rows/Cols 0-9 = English, 10-19 = Arabic. "
          "Categories: adaptation, impact, policy, science",
          fontsize=12)
plt.xticks(rotation=75, ha="right", fontsize=8)
plt.yticks(rotation=0, fontsize=8)
plt.tight_layout()
plt.savefig(OUT_HEATMAP, dpi=160, bbox_inches="tight")
print(f"\nSaved heatmap -> {OUT_HEATMAP}")

# ----------------------------- Quantitative analysis -----------------------------
en_cats = en_df["category"].tolist()
ar_cats = ar_df["category"].tolist()

within_en = sim[:10, :10]
within_ar = sim[10:, 10:]
cross     = sim[:10, 10:]

same_cat_mask = np.array([[a == b for b in ar_cats] for a in en_cats])
diff_cat_mask = ~same_cat_mask

cross_same = cross[same_cat_mask]
cross_diff = cross[diff_cat_mask]

eye = np.eye(10, dtype=bool)
within_en_vals = within_en[~eye]
within_ar_vals = within_ar[~eye]

lines = []
lines.append("=" * 70)
lines.append("Cross-Lingual Embedding Comparison - mBERT")
lines.append("=" * 70)
lines.append("")
lines.append(f"Texts: 10 English + 10 Arabic = 20 total")
lines.append(f"Sampling plan (per language): {SAMPLE_PLAN}")
lines.append("")
lines.append("--- Mean cosine similarity ---")
lines.append(f"  Within-English (off-diag) : {within_en_vals.mean():.4f}  (std {within_en_vals.std():.4f})")
lines.append(f"  Within-Arabic  (off-diag) : {within_ar_vals.mean():.4f}  (std {within_ar_vals.std():.4f})")
lines.append(f"  Cross-lingual (all EN-AR) : {cross.mean():.4f}  (std {cross.std():.4f})")
lines.append("")
lines.append("--- Cross-lingual breakdown by category match ---")
lines.append(f"  Same-category EN-AR pairs ({same_cat_mask.sum()}): mean = {cross_same.mean():.4f}, std = {cross_same.std():.4f}")
lines.append(f"  Diff-category EN-AR pairs ({diff_cat_mask.sum()}): mean = {cross_diff.mean():.4f}, std = {cross_diff.std():.4f}")
lines.append(f"  Gap (same - diff)         : {cross_same.mean() - cross_diff.mean():+.4f}")
lines.append("")

pairs = [(cross[i, j], i, j) for i in range(10) for j in range(10)]
pairs.sort(reverse=True)

lines.append("--- Top 5 cross-lingual pairs (highest similarity) ---")
for s, i, j in pairs[:5]:
    tag = "SAME-CAT" if en_cats[i] == ar_cats[j] else "diff-cat"
    lines.append(f"  sim={s:.4f}  [{tag}]  EN{i:02d}({en_cats[i]}) <-> AR{j:02d}({ar_cats[j]})")
    lines.append(f"     EN: {en_df.iloc[i]['text'][:120]}")
    lines.append(f"     AR: {ar_df.iloc[j]['text'][:120]}")
    lines.append("")

lines.append("--- Bottom 3 cross-lingual pairs (lowest similarity) ---")
for s, i, j in pairs[-3:]:
    tag = "SAME-CAT" if en_cats[i] == ar_cats[j] else "diff-cat"
    lines.append(f"  sim={s:.4f}  [{tag}]  EN{i:02d}({en_cats[i]}) <-> AR{j:02d}({ar_cats[j]})")
    lines.append(f"     EN: {en_df.iloc[i]['text'][:120]}")
    lines.append(f"     AR: {ar_df.iloc[j]['text'][:120]}")
    lines.append("")

report = "\n".join(lines)
print("\n" + report)
with open(OUT_STATS, "w", encoding="utf-8") as f:
    f.write(report)
print(f"Saved stats -> {OUT_STATS}")
