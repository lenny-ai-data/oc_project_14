"""Agent de triage : motifs et niveau proposés par le LLM (vLLM), niveau final relevé par les règles d'alerte."""

# --- IMPORT MODULES ----------------------------------
import json
import logging
import os
import string

import requests

from mlops.rules import LEVELS, MOTIFS, TREE, YES, asked_questions, evaluate_rules, most_urgent

# --- CONSTANTES ----------------------------------
VLLM_URL = os.environ.get("VLLM_URL", "http://localhost:8000")
MODEL_NAME = "chsa-triage"
TIMEOUT_SECONDS = 30
SEED = 42

# Consignes système vues à l'entraînement (finetuning/model_utils.py, non importé ici : il charge PyTorch)
SYSTEM_MCQ = "Tu réponds à un QCM médical : donne uniquement la ou les bonnes réponses, lettre et texte de l'option."
SYSTEM_OPEN = "Tu es un assistant médical. Réponds de façon claire et argumentée, dans la langue de la question."

# Une lettre par motif, comme dans les QCM de l'entraînement
MOTIF_LETTERS = dict(zip(string.ascii_uppercase, MOTIFS))
SUGGESTED_MOTIFS = 3

LEVEL_DEFINITIONS = {
    "maximale": "danger vital ou risque de séquelle, à voir tout de suite",
    "modérée": "problème aigu sans danger immédiat, à voir dans les heures qui viennent",
    "différée": "problème bénin, peut attendre ou consulter en ville",
}
# Ordre de la consigne : du moins au plus urgent
PROMPT_LEVELS = LEVELS[::-1]
ANSWER_MAX_TOKENS = 256
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "niveau": {"type": "string", "enum": LEVELS},
        # Longueur limitée et accolades interdites : sinon le modèle boucle ou écrit du JSON dans le texte
        "explication": {"type": "string", "pattern": r"^[^{}\n]{1,400}$"},
    },
    "required": ["niveau", "explication"],
    "additionalProperties": False,
}

logger = logging.getLogger(__name__)


# --- FONCTIONS ----------------------------------
def ask_llm(system: str, question: str, **options) -> dict:
    """Réponse de vLLM à une question, en génération gloutonne."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    body = {"model": MODEL_NAME, "messages": messages, "temperature": 0, "seed": SEED, **options}
    response = requests.post(f"{VLLM_URL}/v1/chat/completions", json=body, timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    return response.json()["choices"][0]


def suggest_motifs(case: str) -> list[str]:
    """Les 3 motifs les plus probables selon le LLM, liste vide s'il ne répond pas."""
    options = "\n".join(f"{letter}. {MOTIFS[motif]['label']}" for letter, motif in MOTIF_LETTERS.items())
    question = f"{case}\n\nQuel est le motif de recours principal de ce patient ?\n{options}"
    letters = {"choice": list(MOTIF_LETTERS)}
    try:
        choice = ask_llm(SYSTEM_MCQ, question, max_tokens=1, logprobs=True, top_logprobs=20, structured_outputs=letters)
    except requests.RequestException as error:
        logger.warning("Motifs non proposés, LLM indisponible : %s", error)
        return []
    # Un seul token généré : les lettres sont classées par probabilité décroissante
    tokens = [candidate["token"] for candidate in choice["logprobs"]["content"][0]["top_logprobs"]]
    return [MOTIF_LETTERS[token] for token in tokens if token in MOTIF_LETTERS][:SUGGESTED_MOTIFS]


def describe_patient(case: str, motif_id: str, answers: dict, vitals: dict, age: float | None) -> str:
    """Cas décrit par le soignant, complété par l'âge, les réponses « oui » et les constantes."""
    lines = [case]
    if age is not None:
        lines.append(f"Âge : {age:g} ans" if age >= 1 else f"Âge : {round(age * 12)} mois")
    for question in asked_questions(motif_id, answers):
        # Les « non » ne sont pas transmis : le modèle les lit comme des signes présents
        if answers.get(question["id"]) == YES:
            lines.append(f"{question['text']} Oui.")
    for sign in TREE["vital_signs"]:
        if vitals.get(sign["id"]) is not None:
            lines.append(f"{sign['label']} : {vitals[sign['id']]:g} {sign['unit']}")
    return "\n".join(lines)


def propose_level(patient: str, levels: list[str] = PROMPT_LEVELS) -> dict | None:
    """Niveau et explication proposés par le LLM, None s'il ne répond pas."""
    definitions = "\n".join(f"- {level} : {LEVEL_DEFINITIONS[level]} ;" for level in levels)
    question = (
        "Tu fais le triage à l'accueil des urgences. Classe le patient dans un seul niveau :\n"
        f"{definitions}\n"
        "Dans le doute, choisis le niveau le plus urgent.\n\n"
        f"Cas : {patient}\n\n"
        "Réponds en JSON, avec le niveau puis une explication en une phrase."
    )
    response_format = {"type": "json_schema", "json_schema": {"name": "triage", "schema": ANSWER_SCHEMA}}
    try:
        choice = ask_llm(SYSTEM_OPEN, question, max_tokens=ANSWER_MAX_TOKENS, response_format=response_format)
        answer = json.loads(choice["message"]["content"])
    except (requests.RequestException, json.JSONDecodeError) as error:
        logger.warning("Niveau non proposé par le LLM : %s", error)
        return None
    return {"level": answer["niveau"], "explanation": answer["explication"]}


def triage(
    case: str, motif_id: str, answers: dict[str, str], vitals: dict[str, float] | None = None, age: float | None = None
) -> dict:
    """Niveau final : le plus urgent entre celui du LLM et celui des règles."""
    vitals = vitals or {}
    rules = evaluate_rules(motif_id, answers, vitals, age)
    llm = propose_level(describe_patient(case, motif_id, answers, vitals, age))
    if llm is not None:
        level = most_urgent([rules["level"], llm["level"]])
    else:
        # Sans le LLM, les règles peuvent alerter mais pas rassurer : aucun niveau, évaluation humaine
        level = rules["level"] if rules["level"] == LEVELS[0] else None
    return {"level": level, "rules": rules, "llm": llm}
