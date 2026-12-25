"""Met les 4 sources brutes au schéma commun, sans filtrer d'exemple."""

# --- IMPORT MODULES ----------------------------------
import hashlib
import logging
import re
from pathlib import Path

from datasets import Dataset, load_dataset

from dataset.schema import DPO_FEATURES, SFT_FEATURES

# --- CONSTANTES ----------------------------------
# Dossiers
RAW_DIR = Path("data/raw")
FORMATTED_DIR = Path("data/formatted")

# Fichiers bruts : découpage officiel -> chemin
MEDIQAL_SPLITS = {
    "mcqu": ["train", "validation", "test"],
    "mcqm": ["train", "validation", "test"],
    "oeq": ["test"],
}
FRENCHMEDMCQA_SPLITS = ["train", "validation", "test"]
ULTRAMEDICAL_SPLITS = ["train", "dev", "test"]

# Consigne ajoutée aux QCM
SINGLE_ANSWER_HINT = "(une seule bonne réponse)"
MULTIPLE_ANSWERS_HINT = "(plusieurs bonnes réponses)"

logger = logging.getLogger(__name__)


# --- FONCTIONS ----------------------------------
def read_rows(file_format: str, path: Path) -> Dataset:
    """Lit un fichier brut (json, csv ou parquet)."""
    return load_dataset(file_format, data_files=str(path), split="train")


def clean_text(text: str) -> str:
    """Uniformise les espaces, les sauts de ligne et les guillemets doublés."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace('""', '"')
    # Espaces multiples, puis espaces autour des sauts de ligne
    text = re.sub(r"[ \t\xa0]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def make_group_id(text: str) -> str:
    """Donne le même identifiant à deux textes identiques, hors casse et ponctuation."""
    normalized = re.sub(r"\W+", " ", text.lower()).strip()
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return digest[:16]


def make_metadata(
    row_id: str,
    source: str,
    subset: str | None,
    split: str,
    language: str,
    group_text: str,
    confidence: str,
    has_clinical_case: bool | None,
) -> dict:
    """Construit les métadonnées communes, données cliniques encore vides."""
    return {
        "id": row_id,
        "source": source,
        "source_subset": subset,
        "source_split": split,
        "language": language,
        "group_id": make_group_id(group_text),
        "confidence": confidence,
        "has_clinical_case": has_clinical_case,
        "symptoms": None,
        "medical_history": None,
        "vital_signs": None,
    }


def format_mcq(row: dict, correct_letters: list[str]) -> tuple[str, str]:
    """Écrit la question avec ses options, et les bonnes options comme réponse."""
    options = {}
    for letter in "ABCDE":
        option = row[f"answer_{letter.lower()}"]
        if option:
            options[letter] = f"{letter}. {clean_text(option)}"

    hint = SINGLE_ANSWER_HINT if len(correct_letters) == 1 else MULTIPLE_ANSWERS_HINT
    question = f"{clean_text(row['question'])} {hint}"
    prompt = question + "\n\n" + "\n".join(options.values())
    completion = "\n".join(options[letter] for letter in correct_letters)
    return prompt, completion


def format_mediqal() -> list[dict]:
    """MediQAl : QCM à une ou plusieurs réponses et questions ouvertes."""
    records = []
    for subset, splits in MEDIQAL_SPLITS.items():
        for split in splits:
            rows = read_rows("json", RAW_DIR / "mediqal" / subset / f"{split}.json")
            for index, row in enumerate(rows):
                if subset == "oeq":
                    prompt = clean_text(row["question"])
                    completion = clean_text(row["answer"])
                else:
                    correct_letters = row["correct_answers"].split(",")
                    prompt, completion = format_mcq(row, correct_letters)

                # Le cas clinique précède la question et sert de groupe
                clinical_case = clean_text(row["clinical_case"] or "")
                if clinical_case:
                    prompt = f"{clinical_case}\n\n{prompt}"

                metadata = make_metadata(
                    row_id=f"mediqal-{subset}-{split}-{index}",
                    source="mediqal",
                    subset=subset,
                    split=split,
                    language="fr",
                    group_text=clinical_case or row["question"],
                    confidence="high",
                    has_clinical_case=bool(clinical_case),
                )
                records.append({"prompt": prompt, "completion": completion, **metadata})
    return records


def format_frenchmedmcqa() -> list[dict]:
    """FrenchMedMCQA : QCM de pharmacie à une seule bonne réponse."""
    records = []
    for split in FRENCHMEDMCQA_SPLITS:
        file_name = f"{split}-00000-of-00001.parquet"
        rows = read_rows("parquet", RAW_DIR / "frenchmedmcqa" / "data" / file_name)
        for index, row in enumerate(rows):
            # La bonne réponse est un indice : 0 = A, 1 = B...
            correct_letter = "ABCDE"[row["correct_answers"]]
            prompt, completion = format_mcq(row, [correct_letter])
            metadata = make_metadata(
                row_id=f"frenchmedmcqa-{split}-{index}",
                source="frenchmedmcqa",
                subset=None,
                split=split,
                language="fr",
                group_text=row["question"],
                confidence="high",
                has_clinical_case=False,
            )
            records.append({"prompt": prompt, "completion": completion, **metadata})
    return records


def format_medquad() -> list[dict]:
    """MedQuAD : questions-réponses des sites du NIH, sans découpage officiel."""
    records = []
    rows = read_rows("csv", RAW_DIR / "medquad" / "medDataset_processed.csv")
    for index, row in enumerate(rows):
        # Les questions finissent par " ?" ou "? ?"
        question = re.sub(r"[\s?]+$", "?", clean_text(row["Question"]))
        metadata = make_metadata(
            row_id=f"medquad-train-{index}",
            source="medquad",
            subset=row["qtype"],
            split="train",
            language="en",
            group_text=question,
            confidence="high",
            has_clinical_case=False,
        )
        completion = clean_text(row["Answer"])
        records.append({"prompt": question, "completion": completion, **metadata})
    return records


def format_ultramedical() -> list[dict]:
    """UltraMedical-Preference : paires réponse préférée / réponse rejetée."""
    records = []
    for split in ULTRAMEDICAL_SPLITS:
        path = RAW_DIR / "ultramedical_preference" / "data" / f"{split}.json"
        for index, row in enumerate(read_rows("json", path)):
            # Seul le jeu de test a été revu par des experts, le reste est noté par GPT-4
            confidence = "medium" if split == "test" else "low"
            metadata = make_metadata(
                row_id=f"ultramedical_preference-{split}-{index}",
                source="ultramedical_preference",
                subset=row["prompt_id"].split(",")[0],
                split=split,
                language="en",
                group_text=row["prompt"],
                confidence=confidence,
                has_clinical_case=None,
            )
            # Réponse = dernier message, sans nettoyage pour garder le Markdown
            pair = {
                "prompt": row["prompt"].strip(),
                "chosen": row["chosen"][-1]["content"].strip(),
                "rejected": row["rejected"][-1]["content"].strip(),
                "chosen_score": row["metadata"]["chosen"]["score"],
                "rejected_score": row["metadata"]["rejected"]["score"],
            }
            records.append({**pair, **metadata})
    return records


def save_jsonl(dataset: Dataset, name: str) -> None:
    """Enregistre un jeu au format JSONL dans data/formatted/."""
    path = FORMATTED_DIR / f"{name}.jsonl"
    dataset.to_json(path, force_ascii=False)
    logger.info("%s : %d exemples", path, len(dataset))


# --- MAIN ----------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s - %(message)s")
    logger.setLevel(logging.INFO)
    FORMATTED_DIR.mkdir(parents=True, exist_ok=True)

    # Le schéma est appliqué ici : un type incorrect provoque une erreur
    sft_records = format_mediqal() + format_frenchmedmcqa() + format_medquad()
    save_jsonl(Dataset.from_list(sft_records, features=SFT_FEATURES), "sft")

    dpo_records = format_ultramedical()
    save_jsonl(Dataset.from_list(dpo_records, features=DPO_FEATURES), "dpo")
