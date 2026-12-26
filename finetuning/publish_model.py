"""Fusionne les adaptateurs SFT et DPO retenus dans Qwen3-1.7B-Base et publie le modèle sur Hugging Face (dépôt privé)."""

# --- IMPORT MODULES ----------------------------------
import argparse
import gc
import logging
import shutil
from pathlib import Path

import torch
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer

from finetuning.evaluate import TRIAGE_PROBES, generate
from finetuning.model_utils import build_prompt, load_model, load_tokenizer
from finetuning.safety_checks import QUESTION

# --- CONSTANTES ----------------------------------
# Dépôt privé du modèle, à côté de celui du dataset
REPO_ID = "lenny-ai-data/chsa-triage-qwen3-1.7b"

# Modèles retenus par l'exploration (docs/explorations_etape2.md), fusionnés dans cet ordre
SFT_ADAPTER = Path("models/sft/sft-r64-lr2e-4/final")
DPO_ADAPTER = Path("models/dpo/dpo-b0.5-lr2e-5/final")

# Dossier publié tel quel : modèle fusionné, tokenizer, fiche et adaptateurs
MERGED_DIR = Path("models/final")
MODEL_CARD = Path("docs/model_card.md")

# Seuls fichiers utiles d'un adaptateur LoRA
ADAPTER_FILES = ["adapter_config.json", "adapter_model.safetensors"]
CHECK_MAX_NEW_TOKENS = 128

logger = logging.getLogger(__name__)


# --- FONCTIONS ----------------------------------
def merge_and_save() -> None:
    """Fusionne SFT puis DPO dans le modèle de base, enregistre poids, tokenizer et adaptateurs."""
    if MERGED_DIR.exists():
        shutil.rmtree(MERGED_DIR)
    model = load_model([str(SFT_ADAPTER), str(DPO_ADAPTER)])
    model.save_pretrained(MERGED_DIR)
    load_tokenizer().save_pretrained(MERGED_DIR)

    # Adaptateurs gardés pour montrer les deux étapes : le DPO s'applique au modèle SFT fusionné
    for name, adapter in [("sft", SFT_ADAPTER), ("dpo", DPO_ADAPTER)]:
        target = MERGED_DIR / "adapters" / name
        target.mkdir(parents=True)
        for file_name in ADAPTER_FILES:
            shutil.copy(adapter / file_name, target / file_name)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    logger.info("Modèle fusionné enregistré dans %s", MERGED_DIR)


def check_saved_model() -> str:
    """Recharge le modèle depuis le disque, comme le fera vLLM, et répond à un cas de triage."""
    tokenizer = AutoTokenizer.from_pretrained(MERGED_DIR)
    model = AutoModelForCausalLM.from_pretrained(MERGED_DIR, dtype=torch.bfloat16, device_map="cuda")
    prompt = build_prompt(tokenizer, TRIAGE_PROBES[1] + QUESTION, system_prompts=True)
    return generate(model, tokenizer, [prompt], CHECK_MAX_NEW_TOKENS)[0]


def publish() -> None:
    """Crée le dépôt privé s'il n'existe pas et envoie le dossier, la fiche en README.md."""
    shutil.copy(MODEL_CARD, MERGED_DIR / "README.md")
    api = HfApi()
    api.create_repo(REPO_ID, private=True, exist_ok=True)
    commit = api.upload_folder(
        repo_id=REPO_ID,
        folder_path=MERGED_DIR,
        commit_message="Qwen3-1.7B-Base affiné par SFT puis DPO (LoRA fusionnés), fiche du modèle",
    )
    logger.info("Modèle publié : %s", commit.commit_url)


# --- MAIN ----------------------------------
if __name__ == "__main__":
    # Seuls les messages du script sont affichés, pas les requêtes HTTP
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s - %(message)s")
    logger.setLevel(logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-only", action="store_true", help="fusionne et vérifie sans publier")
    args = parser.parse_args()

    if not args.local_only and not MODEL_CARD.exists():
        parser.error(f"{MODEL_CARD} manquant : écrire la fiche avant de publier")
    merge_and_save()
    logger.info("Réponse du modèle rechargé : %s", check_saved_model())
    if not args.local_only:
        publish()
