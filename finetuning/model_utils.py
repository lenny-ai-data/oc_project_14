"""Briques communes à l'entraînement et à l'évaluation : gabarit, consignes, données, modèle, suivi MLflow."""

# --- IMPORT MODULES ----------------------------------
import os
import re
from pathlib import Path

import mlflow
import torch
from datasets import Dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# --- CONSTANTES ----------------------------------
# Modèle imposé
MODEL_ID = "Qwen/Qwen3-1.7B-Base"

# Dossiers
DATA_DIR = Path("data/anonymized")
MLRUNS_DIR = Path("mlruns")

# Suivi MLflow local
TRACKING_URI = f"sqlite:///{MLRUNS_DIR}/mlflow.db"

# Tirage reproductible
SEED = 42

# Gabarit ChatML sans <think> ; l'assistant finit par <|endoftext|>, seul token de fin entraîné dans le modèle de base
CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}"
    "{% if message['role'] == 'assistant' %}<|endoftext|>\n{% else %}<|im_end|>\n{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)

# Consignes système par type de tâche
SYSTEM_MCQ = "Tu réponds à un QCM médical : donne uniquement la ou les bonnes réponses, lettre et texte de l'option."
SYSTEM_OPEN = "Tu es un assistant médical. Réponds de façon claire et argumentée, dans la langue de la question."
OPTION_LINE_PATTERN = re.compile(r"^[A-E]\. ", re.MULTILINE)


# --- FONCTIONS ----------------------------------
def setup_mlflow(experiment: str) -> None:
    """Pointe MLflow et le callback de Transformers vers le suivi local."""
    MLRUNS_DIR.mkdir(exist_ok=True)
    os.environ["MLFLOW_TRACKING_URI"] = TRACKING_URI
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(experiment) is None:
        artifact_location = (MLRUNS_DIR / "artifacts" / experiment).resolve().as_uri()
        mlflow.create_experiment(experiment, artifact_location=artifact_location)
    mlflow.set_experiment(experiment)


def load_tokenizer() -> AutoTokenizer:
    """Tokenizer du modèle de base, avec le gabarit ChatML."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.chat_template = CHAT_TEMPLATE
    tokenizer.pad_token = "<|endoftext|>"
    return tokenizer


def load_model(adapters: list[str] | None = None) -> AutoModelForCausalLM:
    """Modèle de base en bf16, avec les adaptateurs LoRA fusionnés dans l'ordre donné."""
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    for adapter in adapters or []:
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.eval()
    return model


def load_split(name: str, limit: int | None = None) -> Dataset:
    """Fichier JSONL anonymisé de l'étape 1, éventuellement réduit à un tirage de `limit` exemples."""
    dataset = Dataset.from_json(str(DATA_DIR / f"{name}.jsonl"))
    if limit:
        dataset = dataset.shuffle(seed=SEED).select(range(min(limit, len(dataset))))
    return dataset


def system_messages(question: str, system_prompts: bool) -> list[dict]:
    """Consigne système selon le type de question (QCM ou question ouverte), si demandée."""
    if not system_prompts:
        return []
    is_mcq = len(OPTION_LINE_PATTERN.findall(question)) >= 2
    return [{"role": "system", "content": SYSTEM_MCQ if is_mcq else SYSTEM_OPEN}]


def to_messages(example: dict, system_prompts: bool) -> dict:
    """Exemple au format conversationnel de TRL."""
    user = [{"role": "user", "content": example["prompt"]}]
    converted = {"prompt": system_messages(example["prompt"], system_prompts) + user}
    for field in ("completion", "chosen", "rejected"):
        if field in example:
            converted[field] = [{"role": "assistant", "content": example[field]}]
    return converted


def load_conversations(name: str, system_prompts: bool, limit: int | None = None) -> Dataset:
    """Jeu de l'étape 1 réduit aux champs conversationnels."""
    dataset = load_split(name, limit)
    kept = [c for c in ("prompt", "completion", "chosen", "rejected") if c in dataset.column_names]
    dataset = dataset.select_columns(kept)
    return dataset.map(to_messages, fn_kwargs={"system_prompts": system_prompts}, load_from_cache_file=False)


def build_prompt(tokenizer: AutoTokenizer, question: str, system_prompts: bool) -> str:
    """Prompt ChatML prêt pour la génération."""
    messages = system_messages(question, system_prompts) + [{"role": "user", "content": question}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


# --- MAIN ----------------------------------
if __name__ == "__main__":
    # Justifie la fin de réponse <|endoftext|> : norme des embeddings des tokens spéciaux du modèle de base
    tokenizer = load_tokenizer()
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
    norms = model.get_input_embeddings().weight.float().norm(dim=1)
    print(f"Embeddings partagés entrée / sortie : {model.config.tie_word_embeddings}")
    print(f"Norme médiane des embeddings : {norms.median():.3f}")
    for token in ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]:
        print(f"Norme de {token:15} : {norms[tokenizer.convert_tokens_to_ids(token)]:.3f}")

    # Rendu du gabarit sur une conversation d'exemple
    messages = to_messages({"prompt": "Question ?", "completion": "Réponse."}, system_prompts=True)
    print(tokenizer.apply_chat_template(messages["prompt"] + messages["completion"], tokenize=False))
