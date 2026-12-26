"""Sélectionne les 5 000 exemples SFT et les paires DPO, hors données réservées à l'évaluation."""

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

# Tirage reproductible
SEED = 42

# Effectifs
SFT_SIZE_PER_LANGUAGE = 2500
DPO_SIZE = 3000

# Découpages officiels réservés à l'évaluation
RESERVED_SPLITS = ["test"]

# MedQuAD : réponses concises, types de question utiles à la prise en charge
MAX_ANSWER_CHARS = 2000
EXCLUDED_QTYPES = ["research", "support groups", "frequency", "inheritance", "genetic changes"]
HPO_MARKER = "Human Phenotype Ontology"

# UltraMedical : préférence nette et paires assez courtes pour le GPU
MIN_CHOSEN_SCORE = 4
MIN_SCORE_MARGIN = 2
MAX_PAIR_CHARS = 4000
PRIORITY_SUBSET = "ChatDoctor"

logger = logging.getLogger(__name__)


# --- FONCTIONS ----------------------------------
def log_count(step: str, data: pd.DataFrame) -> None:
    """Trace le nombre d'exemples restants après une étape."""
    logger.info("%-55s %6d", step, len(data))


def reserved_groups(data: pd.DataFrame) -> set:
    """Groupes présents dans un découpage officiel de test, donc réservés à l'évaluation."""
    in_test = data["source_split"].isin(RESERVED_SPLITS)
    return set(data.loc[in_test, "group_id"])


def remove_reserved(data: pd.DataFrame, reserved: set) -> pd.DataFrame:
    """Retire tous les exemples dont le groupe est réservé à l'évaluation."""
    return data[~data["group_id"].isin(reserved)]


def select_sft_fr(sft: pd.DataFrame, reserved: set) -> pd.DataFrame:
    """Français : tous les cas cliniques, complétés par des questions tirées au hasard."""
    data = sft[sft["language"] == "fr"]
    log_count("SFT FR : corpus", data)
    data = remove_reserved(data, reserved)
    log_count("SFT FR : hors groupes des tests officiels", data)
    data = data.drop_duplicates("prompt")
    log_count("SFT FR : sans prompt en double", data)

    # Cas cliniques d'abord, les plus proches du triage
    with_case = data[data["has_clinical_case"]]
    log_count("SFT FR : questions sur cas clinique", with_case)
    missing = SFT_SIZE_PER_LANGUAGE - len(with_case)
    without_case = data[~data["has_clinical_case"]]
    completion = without_case.sample(n=missing, random_state=SEED)
    log_count("SFT FR : questions sans cas tirées au hasard", completion)
    return pd.concat([with_case, completion])


def select_sft_en(sft: pd.DataFrame, reserved: set) -> pd.DataFrame:
    """Anglais : réponses MedQuAD concises et utiles à la prise en charge."""
    data = sft[sft["language"] == "en"]
    log_count("SFT EN : corpus", data)
    data = remove_reserved(data, reserved)
    log_count("SFT EN : hors groupes des tests officiels", data)

    # Une réponse au hasard par question
    data = data.sample(frac=1, random_state=SEED).drop_duplicates("group_id")
    log_count("SFT EN : une réponse par question", data)
    data = data[data["completion"].str.len() <= MAX_ANSWER_CHARS]
    log_count(f"SFT EN : réponses de {MAX_ANSWER_CHARS} caractères au plus", data)
    data = data[~data["completion"].str.contains(HPO_MARKER)]
    log_count("SFT EN : sans liste de symptômes HPO", data)
    data = data[~data["source_subset"].isin(EXCLUDED_QTYPES)]
    log_count("SFT EN : types de question retenus", data)

    selection = data.sample(n=SFT_SIZE_PER_LANGUAGE, random_state=SEED)
    log_count("SFT EN : tirage", selection)
    return selection


def select_dpo(dpo: pd.DataFrame, reserved: set, sft_groups: set) -> pd.DataFrame:
    """DPO : paires à préférence nette, une par prompt, ChatDoctor en priorité."""
    log_count("DPO : corpus", dpo)
    data = remove_reserved(dpo, reserved)
    log_count("DPO : hors groupes des tests officiels", data)
    data = data[~data["group_id"].isin(sft_groups)]
    log_count("DPO : prompts absents du corpus SFT", data)

    # Préférence nette
    margin = data["chosen_score"] - data["rejected_score"]
    clear_preference = (data["chosen_score"] >= MIN_CHOSEN_SCORE) & (margin >= MIN_SCORE_MARGIN)
    data = data[clear_preference]
    log_count("DPO : préférence nette", data)

    # Prompt et réponse assez courts
    prompt_chars = data["prompt"].str.len()
    longest_answer = data[["chosen", "rejected"]].apply(lambda column: column.str.len()).max(axis=1)
    data = data[prompt_chars + longest_answer <= MAX_PAIR_CHARS]
    log_count(f"DPO : prompt + réponse de {MAX_PAIR_CHARS} caractères au plus", data)

    # Une paire au hasard par prompt
    data = data.sample(frac=1, random_state=SEED).drop_duplicates("group_id")
    log_count("DPO : une paire par prompt", data)

    # ChatDoctor d'abord : des patients qui décrivent leurs symptômes
    is_priority = data["source_subset"] == PRIORITY_SUBSET
    priority = data[is_priority]
    log_count(f"DPO : paires {PRIORITY_SUBSET}", priority)
    missing = DPO_SIZE - len(priority)
    completion = data[~is_priority].sample(n=missing, random_state=SEED)
    log_count("DPO : autres paires tirées au hasard", completion)
    return pd.concat([priority, completion])


def save_jsonl(data: pd.DataFrame, features: Features, name: str) -> None:
    """Valide le schéma, trie par identifiant et enregistre dans data/selected/."""
    data = data.sort_values("id")
    dataset = Dataset.from_pandas(data, features=features, preserve_index=False)
    path = SELECTED_DIR / f"{name}.jsonl"
    dataset.to_json(path, force_ascii=False)
    logger.info("%s : %d exemples", path, len(dataset))


# --- MAIN ----------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s - %(message)s")
    logger.setLevel(logging.INFO)
    SELECTED_DIR.mkdir(parents=True, exist_ok=True)

    sft = pd.read_json(FORMATTED_DIR / "sft.jsonl", lines=True, dtype=False)
    dpo = pd.read_json(FORMATTED_DIR / "dpo.jsonl", lines=True, dtype=False)

    # Réservés sur les deux corpus : le test d'UltraMedical reprend des questions de MedQuAD
    reserved = reserved_groups(sft) | reserved_groups(dpo)

    sft_selection = pd.concat([select_sft_fr(sft, reserved), select_sft_en(sft, reserved)])
    save_jsonl(sft_selection, SFT_FEATURES, "sft")

    sft_groups = set(sft["group_id"])
    dpo_selection = select_dpo(dpo, reserved, sft_groups)
    save_jsonl(dpo_selection, DPO_FEATURES, "dpo")
