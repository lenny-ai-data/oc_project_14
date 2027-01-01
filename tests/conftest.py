"""vLLM simulé : les tests tournent sans GPU, sans réseau et sans secret."""

# --- IMPORT MODULES ----------------------------------
import json
import os
import re
from types import SimpleNamespace

import pytest
import requests

# --- CONSTANTES ----------------------------------
# Lus au chargement de l'API et de l'interface
os.environ["API_KEY"] = "cle-de-test"
os.environ["DEMO_PASSWORD"] = "mot-de-passe-de-test"

from mlops import agent


# --- FONCTIONS ----------------------------------
class FakeVllm:
    """Réponses réglables de vLLM ; retient les questions reçues."""

    def __init__(self):
        self.down = False
        self.levels = ["modérée", "modérée"]  # niveaux dans l'ordre normal, puis inversé
        self.explanation = "Explication."
        self.motifs = {"souffle": 0.3, "poitrine": 0.2, "fievre": 0.1}
        self.first_option_bonus = 0.0
        self.questions = []
        self.headers = {}

    def request(self, method: str, url: str, json: dict | None = None, headers: dict | None = None, **options):
        self.headers = headers
        if self.down:
            raise requests.ConnectionError("vLLM arrêté")
        choice = self.answer(json) if json else None
        return SimpleNamespace(json=lambda: {"choices": [choice]}, raise_for_status=lambda: None)

    def answer(self, body: dict) -> dict:
        question = body["messages"][1]["content"]
        self.questions.append(question)
        if "structured_outputs" in body:
            return {"logprobs": {"content": [{"top_logprobs": self.motif_letters(question)}]}}
        reverse = question.index("- maximale") < question.index("- différée")
        content = {"niveau": self.levels[reverse], "explication": self.explanation}
        return {"message": {"content": json.dumps(content)}}

    def motif_letters(self, question: str) -> list[dict]:
        ids = {motif["label"]: motif_id for motif_id, motif in agent.MOTIFS.items()}
        letters = []
        for letter, label in re.findall(r"^([A-N])\. (.+)$", question, re.MULTILINE):
            probability = self.motifs.get(ids[label], 0.001) + (self.first_option_bonus if letter == "A" else 0)
            letters.append({"token": letter, "logprob": agent.math.log(probability)})
        return letters


@pytest.fixture
def vllm(monkeypatch) -> FakeVllm:
    """vLLM simulé à la place du vrai, jamais contacté au départ."""
    fake = FakeVllm()
    monkeypatch.setattr(agent.requests, "request", fake.request)
    monkeypatch.setitem(agent.llm_state, "last_answer", None)
    return fake
