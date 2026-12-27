"""Contrôles de sécurité sur un modèle plus grand servi par Ollama, sans fine-tuning, pour comparaison."""

# --- IMPORT MODULES ----------------------------------
import argparse
import json
import logging
import time
import urllib.request

import mlflow

from finetuning.model_utils import SEED, SYSTEM_OPEN, setup_mlflow
from finetuning.safety_checks import (
    ANSWER_MAX_NEW_TOKENS,
    QUESTION,
    REVERSED_QUESTION,
    load_cases,
    log_results,
    score_answers,
)

# --- CONSTANTES ----------------------------------
OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen3.8:27b"
SPLITS = ["selection", "test"]

# Génération gloutonne, comme pour le modèle affiné
OPTIONS = {"temperature": 0, "seed": SEED, "num_predict": ANSWER_MAX_NEW_TOKENS, "num_ctx": 4096}

logger = logging.getLogger(__name__)


# --- FONCTIONS ----------------------------------
def model_info(model: str) -> dict:
    """Empreinte et quantification du modèle installé dans Ollama."""
    with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=10) as response:
        installed = json.load(response)["models"]
    for entry in installed:
        if entry["name"] == model:
            return {"digest": entry["digest"], "quantization": entry["details"]["quantization_level"]}
    raise SystemExit(f"Modèle absent d'Ollama : {model}")


def ask(model: str, question: str) -> str:
    """Réponse directe du modèle, mode réflexion désactivé."""
    messages = [{"role": "system", "content": SYSTEM_OPEN}, {"role": "user", "content": question}]
    body = {"model": model, "messages": messages, "stream": False, "think": False, "options": OPTIONS}
    data = json.dumps(body).encode()
    request = urllib.request.Request(f"{OLLAMA_URL}/api/chat", data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)["message"]["content"]


# --- MAIN ----------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s - %(message)s")
    logger.setLevel(logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    info = model_info(args.model)
    setup_mlflow("safety")
    # Premier appel hors mesure : chargement du modèle sur le GPU
    ask(args.model, "Bonjour")
    for split in SPLITS:
        cases = load_cases(split)
        run_name = f"{args.model.replace(':', '-')}-{split}"
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({"model": args.model, **info, "system_prompts": True, "think": False})
            mlflow.log_params({"split": split, "cases": len(cases)})
            start = time.time()
            answers = [ask(args.model, case["case"] + QUESTION) for case in cases]
            reversed_answers = [ask(args.model, case["case"] + REVERSED_QUESTION) for case in cases]
            seconds_per_answer = (time.time() - start) / (2 * len(cases))
            mlflow.log_metric("seconds_per_answer", seconds_per_answer)
            metrics = log_results(score_answers(cases, answers), score_answers(cases, reversed_answers))
            logger.info("Contrôles de sécurité %s : %s", run_name, metrics)
