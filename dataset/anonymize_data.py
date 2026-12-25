"""Anonymise les jeux découpés avec Presidio et trace les remplacements."""

# --- IMPORT MODULES ----------------------------------
import logging
import random
from collections import Counter
from pathlib import Path

import pandas as pd
from datasets import Dataset
from presidio_analyzer import AnalyzerEngine, RecognizerResult
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine

from dataset.schema import DPO_FEATURES, SFT_FEATURES

# --- CONSTANTES ----------------------------------
# Dossiers et fichiers
SPLITS_DIR = Path("data/splits")
ANONYMIZED_DIR = Path("data/anonymized")
# Note de contrôle interne : contient des données personnelles, donc hors dépôt Git
EXAMPLES_NOTE = Path("data/anonymisation_controle.md")

# Modèles spaCy utilisés par Presidio, un par langue
SPACY_MODELS = {"fr": "fr_core_news_md", "en": "en_core_web_md"}

# Champs de texte à anonymiser
TEXT_FIELDS = ["prompt", "completion", "chosen", "rejected"]

# Coordonnées masquées partout
CONTACT_ENTITIES = ["EMAIL_ADDRESS", "PHONE_NUMBER"]

# Noms de personnes masqués seulement dans les conversations patient-médecin d'UltraMedical
PERSON_ENTITY = "PERSON"
CONVERSATION_SUBSETS = ["ChatDoctor", "Medical-Instruct-120k"]

# Un numéro de téléphone compte au moins 9 chiffres (écarte « 1/640 », « 164/90 »)
MIN_PHONE_DIGITS = 9

# Exemples tirés au hasard pour la note de contrôle
EXAMPLE_COUNT = 50
EXAMPLE_CONTEXT_CHARS = 70
SEED = 42

logger = logging.getLogger(__name__)


# --- FONCTIONS ----------------------------------
def build_analyzer() -> AnalyzerEngine:
    """Crée le moteur d'analyse Presidio avec un modèle spaCy par langue."""
    models = [{"lang_code": lang, "model_name": model} for lang, model in SPACY_MODELS.items()]
    configuration = {"nlp_engine_name": "spacy", "models": models}
    nlp_engine = NlpEngineProvider(nlp_configuration=configuration).create_engine()
    return AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=list(SPACY_MODELS))


def entities_for(subset: str | None) -> list[str]:
    """Liste les entités à masquer selon la source du texte."""
    if subset in CONVERSATION_SUBSETS:
        return [PERSON_ENTITY] + CONTACT_ENTITIES
    return CONTACT_ENTITIES


def is_real_phone(text: str) -> bool:
    """Écarte les faux numéros : rapports, tensions, nombres courts."""
    digit_count = sum(char.isdigit() for char in text)
    return digit_count >= MIN_PHONE_DIGITS and "/" not in text


def detect(analyzer: AnalyzerEngine, text: str, language: str, entities: list[str]) -> list[RecognizerResult]:
    """Détecte les entités sensibles et retire les faux numéros de téléphone."""
    results = analyzer.analyze(text=text, language=language, entities=entities)
    kept = []
    for result in results:
        value = text[result.start : result.end]
        if result.entity_type == "PHONE_NUMBER" and not is_real_phone(value):
            continue
        kept.append(result)
    return kept


def anonymize_text(text: str, results: list[RecognizerResult], anonymizer: AnonymizerEngine) -> tuple[str, list[dict]]:
    """Remplace chaque entité par son type et décrit chaque remplacement."""
    anonymized = anonymizer.anonymize(text=text, analyzer_results=results)
    new_text = anonymized.text
    items = sorted(anonymized.items, key=lambda item: item.start)
    originals = sorted(results, key=lambda result: result.start)

    # Les valeurs d'origine ne sont rattachées que si Presidio n'a fusionné aucune entité
    same_count = len(items) == len(originals)
    replacements = []
    for position, item in enumerate(items):
        original = text[originals[position].start : originals[position].end] if same_count else "?"
        start = max(0, item.start - EXAMPLE_CONTEXT_CHARS)
        end = item.end + EXAMPLE_CONTEXT_CHARS
        replacements.append({
            "entity": item.entity_type,
            "original": original,
            "before": new_text[start : item.start],
            "tag": new_text[item.start : item.end],
            "after": new_text[item.end : end],
        })
    return new_text, replacements


def escape_markdown(text: str) -> str:
    """Échappe le texte pour une cellule de tableau Markdown (balises <PERSON> comprises)."""
    replacements = {"<": "&lt;", ">": "&gt;", "|": "\\|", "*": "\\*", "_": "\\_", "`": "\\`", "\n": " "}
    for char, escaped in replacements.items():
        text = text.replace(char, escaped)
    return text


def anonymize_file(path: Path, analyzer: AnalyzerEngine, anonymizer: AnonymizerEngine) -> list[dict]:
    """Anonymise un fichier découpé et l'enregistre dans data/anonymized/."""
    data = pd.read_json(path, lines=True, dtype=False)
    fields = [field for field in TEXT_FIELDS if field in data.columns]
    features = DPO_FEATURES if "chosen" in data.columns else SFT_FEATURES

    replacements = []
    for index, row in data.iterrows():
        entities = entities_for(row["source_subset"])
        for field in fields:
            results = detect(analyzer, row[field], row["language"], entities)
            if not results:
                continue
            new_text, text_replacements = anonymize_text(row[field], results, anonymizer)
            data.at[index, field] = new_text
            for replacement in text_replacements:
                replacement.update({"file": path.stem, "id": row["id"], "field": field})
            replacements.extend(text_replacements)

    dataset = Dataset.from_pandas(data, features=features, preserve_index=False)
    dataset.to_json(ANONYMIZED_DIR / path.name, force_ascii=False)
    counts = Counter(replacement["entity"] for replacement in replacements)
    logger.info("%-20s %5d exemples, remplacements : %s", path.stem, len(data), dict(counts))
    return replacements


def write_examples_note(replacements: list[dict]) -> None:
    """Écrit la note de contrôle : bilan par fichier et exemples tirés au hasard."""
    counts = Counter((replacement["file"], replacement["entity"]) for replacement in replacements)
    files = sorted(path.stem for path in SPLITS_DIR.glob("*.jsonl"))
    entities = [PERSON_ENTITY] + CONTACT_ENTITIES

    lines = [
        "# Anonymisation : exemples de remplacements",
        "",
        (
            "Note de contrôle interne générée par `dataset/anonymize_data.py`, à accès restreint : elle contient"
            " des données personnelles et ne doit pas être publiée. L'extrait montre le texte après remplacement,"
            " la balise du remplacement en gras. `?` signale des entités voisines fusionnées par Presidio."
        ),
        "",
        "## Remplacements par fichier",
        "",
        "| Fichier | " + " | ".join(f"`{entity}`" for entity in entities) + " |",
        "|---|" + "---|" * len(entities),
    ]
    for file in files:
        lines.append(f"| `{file}` | " + " | ".join(str(counts[(file, entity)]) for entity in entities) + " |")

    lines += [
        "",
        f"## {EXAMPLE_COUNT} remplacements tirés au hasard",
        "",
        "| # | Fichier | Champ | Entité | Valeur d'origine | Extrait après remplacement |",
        "|---|---|---|---|---|---|",
    ]
    examples = random.Random(SEED).sample(replacements, min(EXAMPLE_COUNT, len(replacements)))
    for number, example in enumerate(examples, start=1):
        before = escape_markdown(example["before"])
        tag = escape_markdown(example["tag"])
        after = escape_markdown(example["after"])
        context = f"{before}**{tag}**{after}"
        lines.append(
            f"| {number} | `{example['file']}` | {example['field']} | `{example['entity']}` "
            f"| {escape_markdown(example['original'])} | …{context}… |"
        )

    EXAMPLES_NOTE.parent.mkdir(parents=True, exist_ok=True)
    EXAMPLES_NOTE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Note de contrôle : %s", EXAMPLES_NOTE)


# --- MAIN ----------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s - %(message)s")
    logger.setLevel(logging.INFO)
    ANONYMIZED_DIR.mkdir(parents=True, exist_ok=True)

    analyzer = build_analyzer()
    anonymizer = AnonymizerEngine()

    all_replacements = []
    for path in sorted(SPLITS_DIR.glob("*.jsonl")):
        all_replacements.extend(anonymize_file(path, analyzer, anonymizer))
    write_examples_note(all_replacements)
