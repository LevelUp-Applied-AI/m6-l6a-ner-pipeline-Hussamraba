# Stretch 6A — Custom NER Rules Analysis

## Overview

For this stretch assignment, I extended the base spaCy NER pipeline using a custom EntityRuler. The goal was to capture climate-specific terms that the general-purpose spaCy model may miss or misclassify, such as "Paris Agreement", "COP28", "IPCC AR6", "1.5°C", and "2°C".

## Custom Entity Types

I added custom labels for climate-domain concepts:

- AGREEMENT
- CLIMATE_EVENT
- REPORT
- POLICY
- THRESHOLD

I also added specific organization patterns such as UNFCCC and UNEP.

## Before vs After EntityRuler

I tested the EntityRuler in two positions:

1. Before the built-in NER
2. After the built-in NER

When the EntityRuler runs before the built-in NER, the custom rules get priority. This helped force domain-specific matches like "Paris Agreement" and "COP28" into the entity output. When the EntityRuler runs after the built-in NER, spaCy's statistical model keeps more control, which can reduce rule-based overrides but may miss some domain terms.

## Evaluation Notes

For evaluation, I only compared standard spaCy labels against the gold standard: ORG, GPE, DATE, LAW, MONEY, PERSON, QUANTITY, LOC, EVENT, and WORK_OF_ART. I did not include custom labels such as CLIMATE_EVENT or THRESHOLD in the numeric evaluation because the gold standard does not contain those labels. Including them would unfairly reduce precision.

## Analysis

The custom EntityRuler improved coverage for climate-specific terms. For example, "Paris Agreement" is better treated as a full climate agreement instead of being partially detected or missed. "COP28" and "IPCC AR6" are also important domain-specific references that the base model may not consistently classify correctly. The strongest improvement came from specific phrase patterns, while more general patterns like "climate report" could introduce noise if the text uses that phrase generically. Overall, the rule-based layer improved domain coverage, but the patterns need to stay specific to avoid false positives.

## Conclusion

This stretch showed that production NER systems often need both model-based extraction and rule-based domain knowledge. The base spaCy model is useful, but climate terminology requires custom rules for better coverage and more meaningful entity labels.