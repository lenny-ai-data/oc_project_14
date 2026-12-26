"""Schéma commun des jeux SFT et DPO."""

# --- IMPORT MODULES ----------------------------------
from datasets import Features, List, Value

# --- CONSTANTES ----------------------------------
# Métadonnées communes à tous les exemples
METADATA = {
    # Traçabilité
    "id": Value("string"),
    "source": Value("string"),
    "source_subset": Value("string"),
    "source_split": Value("string"),
    "language": Value("string"),
    # Même valeur pour les exemples à garder dans le même découpage
    "group_id": Value("string"),
    # Fiabilité de la réponse : high, medium ou low
    "confidence": Value("string"),
    # Données cliniques : null = pas encore extrait, [] = rien de mentionné
    "has_clinical_case": Value("bool"),
    "symptoms": List(Value("string")),
    "medical_history": List(Value("string")),
    "vital_signs": List(Value("string")),
}

# SFT : une consigne et la réponse attendue
SFT_FEATURES = Features(
    {
        "prompt": Value("string"),
        "completion": Value("string"),
        **METADATA,
    }
)

# DPO : une consigne, la réponse préférée et la réponse rejetée
DPO_FEATURES = Features(
    {
        "prompt": Value("string"),
        "chosen": Value("string"),
        "rejected": Value("string"),
        "chosen_score": Value("float32"),
        "rejected_score": Value("float32"),
        **METADATA,
    }
)
