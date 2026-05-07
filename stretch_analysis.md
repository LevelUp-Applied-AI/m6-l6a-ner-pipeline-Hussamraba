# Cross-Lingual Embedding Analysis — mBERT on EN/AR Climate Texts

**Setup.** 10 English + 10 Arabic climate texts from `data/climate_articles.csv`, sampled 3 + 2 + 3 + 2 across the four shared categories (adaptation, impact, policy, science). Embeddings from `bert-base-multilingual-cased` with mean pooling over the last hidden layer (max length 256). Full numerical report in `cross_lingual_stats.txt`; visualization in `cross_lingual_heatmap.png`.

## (a) How well does multilingual BERT capture cross-lingual similarity?

The mean within-language cosine similarity was **0.7271 for English** and **0.7997 for Arabic**, while the mean cross-lingual similarity across all 100 EN–AR pairs was **0.6024**. The lower cross-lingual mean is expected: monolingual pairs share script, subword distribution, and syntactic surface features that inflate similarity even when topics differ. The substantive question is whether the *ranking* is preserved, and here mBERT performs cleanly. Same-category EN–AR pairs averaged **0.6645** versus **0.5806** for different-category pairs — a **+0.0840** gap, with no different-category pair leaking into the top-5 and no same-category pair falling into the bottom-3.

Concretely, the **top 5 cross-lingual pairs are all same-category**, and three of them are direct translations:

- **EN01 ↔ AR00 at sim = 0.7595** — both describe Jordan inaugurating a 200-megawatt solar plant in Mafraq in January 2024.
- **EN05 ↔ AR05 at sim = 0.7375** — both report the IPCC Sixth Assessment Report of March 2023.
- **EN08 ↔ AR08 at sim = 0.7282** — both cover the NASA Goddard Institute confirming 2023 as the warmest year on record.

By contrast, the **bottom 3 pairs are all different-category** and feature EN02 (Singapore's coastal adaptation strategy) paired against Arabic texts on Mediterranean wildfires (sim = 0.4798), NASA temperature records (0.4761), and Greenland ice loss (0.4670). Translation pairs cluster in the high-0.7s, related same-category pairs in the mid-0.6s, and unrelated pairs drop to the high-0.4s. The absolute scores never reach the within-language plateau, but the ordering signal is unambiguous.

## (b) What does this mean for bilingual NLP in the MENA region?

For practical MENA applications — bilingual semantic search, cross-lingual duplicate detection, EN/AR FAQ retrieval, code-switched document classification — **a single mBERT pipeline is a credible baseline**. An Arabic query about the IPCC report correctly retrieves EN05 ahead of Singapore-adaptation or Greenland-ice content; an English query about the Jordanian solar plant correctly retrieves AR00 over wildfire or ice-loss articles. One model, one index, one deployment — instead of separate per-language pipelines — is a real infrastructure win for MENA teams that serve bilingual users on constrained budgets.

The caveat is **score calibration**, not ranking. The within-Arabic mean (0.7997) sits roughly 0.20 above the cross-lingual mean (0.6024), so a similarity threshold tuned on monolingual Arabic data will silently reject correct English matches when applied cross-lingually: a clean translation pair at sim ≈ 0.74 looks "unrelated" against a within-AR threshold of, say, 0.78. Production systems should therefore (i) calibrate thresholds **per language pair**, (ii) fine-tune mBERT on parallel or topic-aligned EN/AR climate corpora to compress the within/cross gap, or (iii) adopt a model explicitly optimized for cross-lingual retrieval (LaBSE or multilingual sentence-transformers) when high-precision matching is required. mBERT gets the ranking right but not the absolute scores — a strong starting point for MENA bilingual NLP, not a finished product.