"""Agent de triage : niveau fixé par les règles, que le LLM (vLLM) peut relever ; motifs proposés par le LLM."""

# --- IMPORT MODULES ----------------------------------
import json
import logging
import math
import os
import random
import string
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import requests

from mlops.rules import LEVELS, MOTIFS, evaluate_rules, most_urgent

# --- CONSTANTES ----------------------------------
VLLM_URL = os.environ.get("VLLM_URL", "http://localhost:8000")
# Sur Cloud Run, Google fournit à chaque service un jeton qui prouve son identité
IDENTITY_URL = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/identity"
MODEL_NAME = "chsa-triage"
TIMEOUT_SECONDS = 30
SEED = 42

# Consignes système vues à l'entraînement (finetuning/model_utils.py, non importé ici : il charge PyTorch)
SYSTEM_MCQ = "Tu réponds à un QCM médical : donne uniquement la ou les bonnes réponses, lettre et texte de l'option."
SYSTEM_OPEN = "Tu es un assistant médical. Réponds de façon claire et argumentée, dans la langue de la question."

# Motifs présentés dans 4 ordres tirés au hasard, toujours les mêmes : la réponse dépend de l'ordre
order_generator = random.Random(SEED)
MOTIF_ORDERS = [order_generator.sample(list(MOTIFS), len(MOTIFS)) for _ in range(4)]
SUGGESTED_MOTIFS = 3

LEVEL_DEFINITIONS = {
    "maximale": "danger vital ou risque de séquelle, à voir tout de suite",
    "modérée": "problème aigu sans danger immédiat, à voir dans les heures qui viennent",
    "différée": "problème bénin, peut attendre ou consulter en ville",
}
# Ordre de la consigne : du moins au plus urgent
PROMPT_LEVELS = LEVELS[::-1]
DOUBT_RULE = "Dans le doute, choisis le niveau le plus urgent.\n"
ANSWER_MAX_TOKENS = 256
# Accolades interdites : sinon le modèle écrit du JSON dans le texte. Pas de longueur ici : {1,400} ralentit vLLM
ANSWER_FIELDS = {
    "niveau": {"type": "string", "enum": LEVELS},
    "explication": {"type": "string", "pattern": r"^[^{}\n]+$"},
}

logger = logging.getLogger(__name__)

# Heure de la dernière réponse de vLLM : son état est connu sans l'interroger, ce qui le réveillerait
llm_state = {"last_answer": None}


# --- FONCTIONS ----------------------------------
def identity_header() -> dict[str, str]:
    """Jeton d'identité exigé par le vLLM privé de Cloud Run, rien pour un vLLM local."""
    if not VLLM_URL.startswith("https://"):
        return {}
    google = {"Metadata-Flavor": "Google"}
    response = requests.get(IDENTITY_URL, params={"audience": VLLM_URL}, headers=google, timeout=5)
    response.raise_for_status()
    return {"Authorization": f"Bearer {response.text}"}


def call_vllm(method: str, path: str, **options) -> requests.Response:
    """Appel à vLLM, qui note l'heure de la réponse ou l'oublie en cas d'échec."""
    try:
        response = requests.request(method, f"{VLLM_URL}{path}", headers=identity_header(), **options)
        response.raise_for_status()
    except requests.RequestException:
        llm_state["last_answer"] = None
        raise
    llm_state["last_answer"] = time.monotonic()
    return response


def ask_llm(system: str, question: str, **options) -> dict:
    """Réponse de vLLM à une question, en génération gloutonne."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    body = {"model": MODEL_NAME, "messages": messages, "temperature": 0, "seed": SEED, **options}
    return call_vllm("POST", "/v1/chat/completions", json=body, timeout=TIMEOUT_SECONDS).json()["choices"][0]


def llm_ready() -> bool:
    """Vrai si vLLM est chargé ; sur Cloud Run, cette requête réveille le GPU."""
    try:
        call_vllm("GET", "/health", timeout=10)
    except requests.RequestException:
        return False
    return True


def motif_probabilities(case: str, order: list[str]) -> dict[str, float]:
    """Probabilité de chaque motif, présenté comme une option de QCM (une lettre par motif)."""
    letters = dict(zip(string.ascii_uppercase, order))
    options = "\n".join(f"{letter}. {MOTIFS[motif]['label']}" for letter, motif in letters.items())
    question = f"{case}\n\nQuel est le motif de recours principal de ce patient ?\n{options}"
    choices = {"choice": list(letters)}
    choice = ask_llm(SYSTEM_MCQ, question, max_tokens=1, logprobs=True, top_logprobs=20, structured_outputs=choices)
    # Un seul token généré : la lettre choisie, avec la probabilité des autres
    candidates = choice["logprobs"]["content"][0]["top_logprobs"]
    return {letters[c["token"]]: math.exp(c["logprob"]) for c in candidates if c["token"] in letters}


def suggest_motifs(case: str) -> list[str]:
    """Les 3 motifs les plus probables en moyenne sur les 4 ordres, liste vide si le LLM ne répond pas."""
    totals = Counter()
    try:
        with ThreadPoolExecutor(len(MOTIF_ORDERS)) as pool:
            for probabilities in pool.map(lambda order: motif_probabilities(case, order), MOTIF_ORDERS):
                totals.update(probabilities)
    except requests.RequestException as error:
        logger.warning("Motifs non proposés, LLM indisponible : %s", error)
        return []
    return [motif for motif, _ in totals.most_common(SUGGESTED_MOTIFS)]


def propose_level(
    patient: str, levels: list[str] = PROMPT_LEVELS, doubt_rule: bool = False, explain_first: bool = False
) -> dict | None:
    """Niveau et explication proposés par le LLM, None s'il ne répond pas."""
    definitions = "\n".join(f"- {level} : {LEVEL_DEFINITIONS[level]} ;" for level in levels)
    fields = ["explication", "niveau"] if explain_first else ["niveau", "explication"]
    order = (
        "une explication en une phrase puis le niveau"
        if explain_first
        else "le niveau puis une explication en une phrase"
    )
    question = (
        "Tu fais le triage à l'accueil des urgences. Classe le patient dans un seul niveau :\n"
        f"{definitions}\n"
        f"{DOUBT_RULE if doubt_rule else ''}\n"
        f"Cas : {patient}\n\n"
        f"Réponds en JSON, avec {order}."
    )
    schema = {
        "type": "object",
        "properties": {field: ANSWER_FIELDS[field] for field in fields},
        "required": fields,
        "additionalProperties": False,
    }
    response_format = {"type": "json_schema", "json_schema": {"name": "triage", "schema": schema}}
    try:
        choice = ask_llm(SYSTEM_OPEN, question, max_tokens=ANSWER_MAX_TOKENS, response_format=response_format)
        answer = json.loads(choice["message"]["content"])
    except (requests.RequestException, json.JSONDecodeError) as error:
        logger.warning("Niveau non proposé par le LLM : %s", error)
        return None
    return {"level": answer["niveau"], "explanation": answer["explication"]}


def ask_both_orders(case: str) -> dict | None:
    """Avis du LLM avec les niveaux présentés dans les deux ordres, None s'il manque une réponse."""
    with ThreadPoolExecutor(2) as pool:
        opinions = list(pool.map(lambda levels: propose_level(case, levels), [PROMPT_LEVELS, PROMPT_LEVELS[::-1]]))
    if None in opinions:
        return None
    # Le moins urgent des deux avis : le LLM ne relève l'urgence que si les deux ordres le confirment
    kept = max(opinions, key=lambda opinion: LEVELS.index(opinion["level"]))
    return {**kept, "both_levels": [opinion["level"] for opinion in opinions]}


def explain_decision(rules_level: str, llm: dict | None) -> str:
    """Décision en clair pour l'audit : niveau des règles, avis du LLM et choix final."""
    if llm is None:
        return f"Règles : {rules_level}. LLM indisponible : évaluation humaine requise."
    normal, reverse = llm["both_levels"]
    opinions = f"Règles : {rules_level}. LLM, interrogé deux fois : {normal}, {reverse}."
    if most_urgent([rules_level, llm["level"]]) != rules_level:
        return f"{opinions} Urgence relevée par le LLM à « {llm['level']} », à vérifier."
    if most_urgent([rules_level, normal, reverse]) != rules_level:
        return f"{opinions} Avis du LLM instable : niveau des règles conservé, à vérifier."
    return f"{opinions} Niveau des règles conservé."


def triage(
    case: str, motif_id: str, answers: dict[str, str], vitals: dict[str, float] | None = None, age: float | None = None
) -> dict:
    """Niveau final : celui des règles, relevé si le LLM est plus urgent dans les deux ordres."""
    rules = evaluate_rules(motif_id, answers, vitals, age)
    llm = ask_both_orders(case)
    if llm is not None:
        level = most_urgent([rules["level"], llm["level"]])
    else:
        # Sans le LLM, les règles peuvent alerter mais pas rassurer : aucun niveau, évaluation humaine
        level = rules["level"] if rules["level"] == LEVELS[0] else None
    return {
        "level": level,
        "raised_by_llm": llm is not None and level != rules["level"],
        "decision": explain_decision(rules["level"], llm),
        "rules": rules,
        "llm": llm,
    }
