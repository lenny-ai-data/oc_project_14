"""Agent : le LLM ne peut que relever le niveau des règles, et seulement s'il est constant."""

# --- IMPORT MODULES ----------------------------------
from types import SimpleNamespace

from mlops import agent
from mlops.agent import suggest_motifs, triage


# --- FONCTIONS ----------------------------------
def test_level_combination(vllm):
    """Niveau final selon les deux avis du LLM ; règles : modérée pour « souffle »."""
    # (ordre normal, ordre inversé) → (niveau final, relevé par le LLM, mot de la décision)
    expected = {
        ("maximale", "maximale"): ("maximale", True, "relevée"),
        ("modérée", "maximale"): ("modérée", False, "instable"),
        ("différée", "différée"): ("modérée", False, "conservé"),
    }
    for levels, outcome in expected.items():
        vllm.levels = levels
        result = triage("Essoufflé depuis hier", "souffle", {})
        assert (result["level"], result["raised_by_llm"]) == outcome[:2], levels
        assert outcome[2] in result["decision"]
    # Les règles l'emportent sur un LLM rassurant
    assert triage("Essoufflé depuis hier", "souffle", {"respiration": "oui"})["level"] == "maximale"


def test_llm_down(vllm):
    """Sans LLM, l'agent peut alerter mais jamais rassurer."""
    vllm.down = True
    assert suggest_motifs("Toux") == []
    assert triage("Toux", "autre", {})["level"] is None
    assert triage("Toux", "autre", {"respiration": "oui"})["level"] == "maximale"


def test_private_vllm(vllm, monkeypatch):
    """Jeton d'identité envoyé au vLLM privé de Cloud Run seulement."""
    assert agent.llm_ready() and vllm.headers == {}
    token = SimpleNamespace(text="jeton", raise_for_status=lambda: None)
    monkeypatch.setattr(agent.requests, "get", lambda *args, **options: token)
    monkeypatch.setattr(agent, "VLLM_URL", "https://vllm.exemple")
    assert agent.llm_ready() and vllm.headers == {"Authorization": "Bearer jeton"}


def test_motif_order_bias(vllm):
    """Une préférence du LLM pour la première option ne change pas le motif en tête."""
    # Assez pour fausser une question posée dans un seul ordre
    vllm.first_option_bonus = 0.3
    assert suggest_motifs("Essoufflé depuis hier")[0] == "souffle"
    first_options = {question.split("\nA. ")[1].split("\n")[0] for question in vllm.questions}
    assert len(first_options) == 4
