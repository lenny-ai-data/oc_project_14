"""Interface : accès, saisie, affichage du résultat et réveil du modèle."""

# --- IMPORT MODULES ----------------------------------
import gradio as gr
import pytest
from fastapi.testclient import TestClient

from mlops import interface

# --- CONSTANTES ----------------------------------
EMPTY_VITALS = [""] * len(interface.VITAL_SIGNS)


# --- FONCTIONS ----------------------------------
def test_password():
    """L'interface exige le mot de passe, sans masquer les routes de l'API."""
    client = TestClient(interface.app)
    assert client.get("/config").status_code == 401
    assert client.post("/login", data={"username": "chsa", "password": "faux"}).status_code == 400
    assert client.get("/health").json() == {"status": "ok"}


def test_motif_and_questions(vllm):
    """Motifs proposés sans choix par défaut, puis questions une par une."""
    _, suggested, others, message, motif, *_ = interface.propose_motifs("Essoufflé depuis hier")
    assert [motif_id for _, motif_id in suggested.choices] == ["souffle", "poitrine", "fievre"]
    assert len(others.choices) == len(interface.MOTIFS) - 3
    assert (suggested.value, others.value, message, motif) == (None, None, "", None)

    _, _, answers, question_id, *_ = interface.choose_motif("souffle")
    assert (answers, question_id) == ({}, "respiration")
    answers, question_id, text, *_ = interface.record_answer("oui", "souffle", answers, question_id)
    assert (answers, question_id) == ({"respiration": "oui"}, None)
    assert "terminé" in text

    vllm.down = True
    _, suggested, others, message, *_ = interface.propose_motifs("Essoufflé depuis hier")
    assert (suggested.visible, len(others.choices)) == (False, len(interface.MOTIFS))
    assert "ne répond pas" in message


def test_result(vllm):
    """Champ vide jamais lu comme zéro, erreurs en français, texte du LLM échappé."""
    vllm.explanation = "<script>alerte</script>"
    html, result = interface.evaluate("Essoufflé", "souffle", {}, "", *EMPTY_VITALS)
    assert result["level"] == "modérée"
    assert "Urgence modérée" in html and "<script>" not in html
    # Signes de gravité sans réponse visibles sans ouvrir les détails
    assert html.index("Signes de gravité") < html.index("<details>")

    vitals = dict.fromkeys(interface.VITAL_SIGNS, "")
    result = interface.evaluate("Essoufflé", "souffle", {}, "0,5", *{**vitals, "temperature": "40,1"}.values())[1]
    assert result["level"] == "maximale"

    errors = {
        ("", "95"): "Âge nécessaire",
        ("40", "950"): "SpO2 : maximum 100",
        ("40", "abc"): "SpO2 : nombre attendu",
    }
    for (age, spo2), message in errors.items():
        with pytest.raises(gr.Error, match=message):
            interface.evaluate("Essoufflé", "souffle", {}, age, *{**vitals, "spo2": spo2}.values())

    vllm.down = True
    assert "Évaluation humaine requise" in interface.evaluate("Essoufflé", "souffle", {}, "", *EMPTY_VITALS)[0]


def test_model_status(vllm, monkeypatch):
    """État déduit sans interroger vLLM ; bouton de réveil seulement hors ligne."""
    vllm.down = True
    text, button = interface.show_status()
    assert "hors ligne" in text and button.visible

    monkeypatch.setattr(interface.time, "sleep", lambda _: setattr(vllm, "down", False))
    steps = list(interface.wake_model())
    assert "Réveil en cours" in steps[0][0] and not steps[0][1].visible
    assert "connecté" in steps[-1][0] and not steps[-1][1].visible

    # Réveil sans réponse : le bouton revient
    vllm.down = True
    monkeypatch.setattr(interface, "WAKE_SECONDS", 0)
    text, button = list(interface.wake_model())[-1]
    assert "hors ligne" in text and button.visible
