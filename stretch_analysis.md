## Custom NER Analysis

The custom EntityRuler improved the detection of domain-specific entities such as "Paris Agreement", "COP28", and "IPCC AR6", which were missed or misclassified by the base spaCy model.

Before adding the rules, the model mainly detected general entities like locations and organizations. After adding the rules, it successfully captured climate-specific concepts such as policies, reports, and thresholds.

However, some patterns like "climate report" introduced minor noise, as they occasionally matched generic phrases. Running the EntityRuler before the NER model gave stronger control over entity detection, while running it after allowed the model to override some rule-based matches.

Overall, combining rule-based and model-based approaches improved entity coverage, but required careful pattern design to avoid false positives.