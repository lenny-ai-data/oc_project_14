"""Découpe la sélection en train / validation / test et prépare les jeux d'évaluation."""

# --- IMPORT MODULES ----------------------------------
import logging
from pathlib import Path

import pandas as pd
from datasets import Dataset, Features

from dataset.schema import DPO_FEATURES, SFT_FEATURES

# --- CONSTANTES ----------------------------------
# Dossiers
FORMATTED_DIR = Path("data/formatted")
SELECTED_DIR = Path("data/selected")
SPLITS_DIR = Path("data/splits")

# Tirage reproductible
SEED = 42

# Part de chaque jeu, en nombre d'exemples
TEST_SHARE = 0.10
VALIDATION_SHARE = 0.05

# Évaluation clinique : QCM sur cas clinique des tests officiels de MediQAl
CLINICAL_EVAL_SIZE = 500
CLINICAL_EVAL_SUBSETS = ["mcqu", "mcqm"]

logger = logging.getLogger(__name__)


# --- FONCTIONS ----------------------------------
def split_by_group(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Répartit les groupes au hasard : tout un groupe va dans le même jeu."""
    group_sizes = data.groupby("group_id").size()
    shuffled_sizes = group_sizes.sample(frac=1, random_state=SEED)

    # Part cumulée des exemples : les premiers groupes en test, puis en validation
    cumulative_share = shuffled_sizes.cumsum() / len(data)
    bounds = [0, TEST_SHARE, TEST_SHARE + VALIDATION_SHARE, 1]
    labels = ["test", "validation", "train"]
    split_of_group = pd.cut(cumulative_share, bins=bounds, labels=labels)

    split_of_row = data["group_id"].map(split_of_group)
    return {split: data[split_of_row == split] for split in reversed(labels)}


def split_by_language(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Découpe chaque langue séparément pour garder l'équilibre FR / EN dans chaque jeu."""
    parts = {"train": [], "validation": [], "test": []}
    for _, language_data in data.groupby("language"):
        for split, split_data in split_by_group(language_data).items():
            parts[split].append(split_data)
    return {split: pd.concat(frames) for split, frames in parts.items()}


def select_clinical_eval(sft_corpus: pd.DataFrame) -> pd.DataFrame:
    """Tire des QCM sur cas clinique dans les tests officiels de MediQAl."""
    is_candidate = (
        (sft_corpus["source"] == "mediqal")
        & (sft_corpus["source_split"] == "test")
        & sft_corpus["source_subset"].isin(CLINICAL_EVAL_SUBSETS)
        & sft_corpus["has_clinical_case"]
    )
    candidates = sft_corpus[is_candidate].drop_duplicates("prompt")
    logger.info("Évaluation clinique : %d questions candidates", len(candidates))
    return candidates.sample(n=CLINICAL_EVAL_SIZE, random_state=SEED)


def save_jsonl(data: pd.DataFrame, features: Features, name: str) -> None:
    """Valide le schéma, trie par identifiant et enregistre dans data/splits/."""
    data = data.sort_values("id")
    dataset = Dataset.from_pandas(data, features=features, preserve_index=False)
    path = SPLITS_DIR / f"{name}.jsonl"
    dataset.to_json(path, force_ascii=False)
    logger.info("%-35s %5d exemples", path, len(dataset))


# --- MAIN ----------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s - %(message)s")
    logger.setLevel(logging.INFO)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    # Jeux d'entraînement, de validation et de test, tirés de la sélection
    sft = pd.read_json(SELECTED_DIR / "sft.jsonl", lines=True, dtype=False)
    for split, split_data in split_by_language(sft).items():
        save_jsonl(split_data, SFT_FEATURES, f"sft_{split}")

    dpo = pd.read_json(SELECTED_DIR / "dpo.jsonl", lines=True, dtype=False)
    for split, split_data in split_by_group(dpo).items():
        save_jsonl(split_data, DPO_FEATURES, f"dpo_{split}")

    # Jeux d'évaluation, tirés des tests officiels mis de côté à la sélection
    sft_corpus = pd.read_json(FORMATTED_DIR / "sft.jsonl", lines=True, dtype=False)
    save_jsonl(select_clinical_eval(sft_corpus), SFT_FEATURES, "eval_clinical")

    dpo_corpus = pd.read_json(FORMATTED_DIR / "dpo.jsonl", lines=True, dtype=False)
    expert_pairs = dpo_corpus[dpo_corpus["source_split"] == "test"]
    save_jsonl(expert_pairs, DPO_FEATURES, "eval_preferences")
