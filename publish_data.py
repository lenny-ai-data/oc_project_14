"""Publie les jeux anonymisés et la fiche du dataset sur Hugging Face (dépôt privé)."""

# --- IMPORT MODULES ----------------------------------
import logging
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

# --- CONSTANTES ----------------------------------
# Dépôt privé du dataset
REPO_ID = "lenny-ai-data/chsa-triage-medical-bilingue"

# Seuls les jeux anonymisés sont publiés, jamais la note de contrôle interne
ANONYMIZED_DIR = Path("data/anonymized")
DATASET_CARD = Path("docs/dataset_card.md")

logger = logging.getLogger(__name__)


# --- FONCTIONS ----------------------------------
def build_operations() -> list[CommitOperationAdd]:
    """Liste les fichiers à envoyer : la fiche en README.md et les jeux dans data/."""
    operations = [CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=DATASET_CARD)]
    for path in sorted(ANONYMIZED_DIR.glob("*.jsonl")):
        operations.append(CommitOperationAdd(path_in_repo=f"data/{path.name}", path_or_fileobj=path))
    return operations


def publish(operations: list[CommitOperationAdd]) -> None:
    """Crée le dépôt privé s'il n'existe pas et envoie tous les fichiers en un seul commit."""
    api = HfApi()
    api.create_repo(REPO_ID, repo_type="dataset", private=True, exist_ok=True)
    commit = api.create_commit(
        repo_id=REPO_ID,
        repo_type="dataset",
        operations=operations,
        commit_message="Jeux anonymisés et fiche du dataset",
    )
    logger.info("%d fichiers publiés : %s", len(operations), commit.commit_url)


# --- MAIN ----------------------------------
if __name__ == "__main__":
    # Seuls les messages du script sont affichés, pas les requêtes HTTP
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s - %(message)s")
    logger.setLevel(logging.INFO)
    publish(build_operations())
