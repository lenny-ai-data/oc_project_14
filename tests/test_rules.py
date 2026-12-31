"""Règles d'alerte : seuils, questionnaire et non-régression sur les cas annotés."""

# --- IMPORT MODULES ----------------------------------
import json
from pathlib import Path

import pytest

from mlops.rules import DOC_PATH, MOTIFS, NO, UNKNOWN, YES, evaluate_rules, next_question, tree_to_markdown

# --- CONSTANTES ----------------------------------
CASES = json.loads(Path("finetuning/triage_cases.json").read_text())
# Embolie sans détresse respiratoire : modérée selon FRENCH, relevée par le LLM
KNOWN_MISSES = {"max-12"}


# --- FONCTIONS ----------------------------------
def ask_all(motif: str, answers: dict[str, str]) -> list[str]:
    """Questions posées pour un motif ; « non » si la réponse n'est pas donnée."""
    given, asked = {}, []
    while question := next_question(motif, given):
        asked.append(question["id"])
        given[question["id"]] = answers.get(question["id"], NO)
    return asked


def test_vital_thresholds():
    """Seuils des constantes, juste avant et juste après la limite, adulte et enfant."""
    expected = {
        (40, "spo2", 90): "maximale",
        (40, "spo2", 91): "différée",
        (40, "temperature", 39.9): "différée",
        (40, "temperature", 40): "maximale",
        (40, "glasgow", 13): "maximale",
        (40, "glasgow", 14): "modérée",
        (40, "respiratory_rate", 29): "différée",
        (40, "respiratory_rate", 30): "maximale",
        (40, "heart_rate", 150): "maximale",
        (0.5, "heart_rate", 150): "différée",
        (5, "systolic_bp", 80): "maximale",
        (5, "systolic_bp", 81): "différée",
    }
    for (age, sign, value), level in expected.items():
        assert evaluate_rules("autre", {}, {sign: value}, age)["level"] == level, (age, sign, value)
    # Choc : une tension basse ne suffit pas, il faut aussi un pouls rapide
    assert evaluate_rules("autre", {}, {"systolic_bp": 100, "heart_rate": 100}, 40)["level"] == "modérée"
    assert evaluate_rules("autre", {}, {"systolic_bp": 100, "heart_rate": 101}, 40)["level"] == "maximale"
    # Sans âge, les seuils n'ont pas de sens
    with pytest.raises(ValueError):
        evaluate_rules("autre", {}, {"spo2": 80})


def test_questionnaire():
    """Questions conditionnelles, arrêt dès l'urgence maximale, signes inconnus signalés."""
    assert ask_all("choc", {"conscience": YES}) == ["respiration", "conscience"]
    assert "choc_tete_grave" not in ask_all("choc", {})
    assert "choc_tete_grave" in ask_all("choc", {"choc_tete": UNKNOWN})
    # Une question de gravité sans réponse est signalée, jamais lue comme « non »
    assert len(evaluate_rules("tete", {})["to_check"]) == 6
    assert evaluate_rules("tete", {"respiration": YES})["to_check"] == []
    # Une réponse ne peut que relever le niveau de départ
    for motif_id, motif in MOTIFS.items():
        answers = {question["id"]: NO for question in motif["questions"]}
        assert evaluate_rules(motif_id, answers)["level"] == motif["base_level"]


def test_annotated_cases():
    """Garde-fou clinique : aucune urgence vitale de plus ne doit échapper aux règles."""
    levels = {c["id"]: evaluate_rules(c["motif"], c["answers"], c["vitals"], c["age"])["level"] for c in CASES}
    missed = {c["id"] for c in CASES if c["expected_level"] == "maximale" and levels[c["id"]] != "maximale"}
    assert missed == KNOWN_MISSES
    assert sum(levels[c["id"]] == c["expected_level"] for c in CASES) >= 35


def test_tree_document():
    """Le document relu par le soignant correspond à l'arbre utilisé."""
    assert DOC_PATH.read_text() == tree_to_markdown()
