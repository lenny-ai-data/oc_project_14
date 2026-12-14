"""Télécharge les 4 sources médicales brutes dans data/raw/."""

# --- IMPORT MODULES ----------------------------------
import logging
from pathlib import Path

from huggingface_hub import snapshot_download

# --- CONSTANTES ----------------------------------
# Dossier des données brutes, jamais modifiées ensuite
RAW_DIR = Path("data/raw")

# Sources Hugging Face : nom local -> (dépôt, révision figée)
SOURCES = {
    "mediqal": (
        "ANR-MALADES/MediQAl",
        "5af34948a74c7b8807c476204a21149ffb00ea2c",
    ),
    "frenchmedmcqa": (
        "nthngdy/frenchmedmcqa",
        "6195120803580d171cbf2172c0beac03f21d14fb",
    ),
    "medquad": (
        "keivalya/MedQuad-MedicalQnADataset",
        "5b0961fbaa6d7f9c344c5d59c29943fb900c2eca",
    ),
    "ultramedical_preference": (
        "TsinghuaC3I/UltraMedical-Preference",
        "761eb7935310ba662a96d93c5af342e5269d5759",
    ),
}

logger = logging.getLogger(__name__)


# --- FONCTIONS ----------------------------------
def download_source(name: str, repo_id: str, revision: str) -> None:
    """Télécharge une source à sa révision figée dans data/raw/<name>/."""
    local_dir = RAW_DIR / name
    logger.info("Téléchargement de %s (révision %s)", repo_id, revision[:7])
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        local_dir=local_dir,
    )
    logger.info("Source disponible dans %s", local_dir)


# --- MAIN ----------------------------------
if __name__ == "__main__":
    # Seuls les messages du script sont affichés, pas les requêtes HTTP
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s - %(message)s")
    logger.setLevel(logging.INFO)
    for name, (repo_id, revision) in SOURCES.items():
        download_source(name, repo_id, revision)
