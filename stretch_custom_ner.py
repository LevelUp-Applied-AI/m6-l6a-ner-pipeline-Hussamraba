import spacy
from spacy.pipeline import EntityRuler

nlp = spacy.load("en_core_web_sm")

ruler = nlp.add_pipe("entity_ruler", before="ner")

patterns = [
    {"label": "POLICY", "pattern": "Paris Agreement"},
    {"label": "CLIMATE_EVENT", "pattern": "COP28"},
    {"label": "REPORT", "pattern": "IPCC AR6"},
    {"label": "THRESHOLD", "pattern": "2°C"},
    {"label": "THRESHOLD", "pattern": "1.5°C"},
    {"label": "POLICY", "pattern": "Kyoto Protocol"},
    {"label": "ORG", "pattern": "UNFCCC"},
    {"label": "REPORT", "pattern": "climate report"},
    {"label": "CLIMATE_EVENT", "pattern": "climate summit"},
    {"label": "POLICY", "pattern": "carbon tax"},
]

ruler.add_patterns(patterns)

text = "The Paris Agreement was discussed at COP28 and referenced in the IPCC AR6 report."

doc = nlp(text)

for ent in doc.ents:
    print(ent.text, ent.label_)