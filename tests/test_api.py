"""API : accès, contrôle des entrées et trace d'audit."""

# --- IMPORT MODULES ----------------------------------
import json

from fastapi.testclient import TestClient

from mlops.api import MOTIFS, api

# --- CONSTANTES ----------------------------------
client = TestClient(api)
KEY = {"X-API-Key": "cle-de-test"}
PATIENT = {"case": "Essoufflé depuis hier", "motif": "souffle", "age": 55, "vitals": {"spo2": 95}}


# --- FONCTIONS ----------------------------------
def test_access(vllm):
    """Clé exigée partout, sauf pour l'état de l'API."""
    assert client.get("/health").json() == {"status": "ok"}
    for route in ("/motifs", "/questions", "/triage"):
        assert client.post(route, json=PATIENT).status_code == 401
        assert client.post(route, json=PATIENT, headers={"X-API-Key": "fausse"}).status_code == 401
    assert vllm.questions == []


def test_patient_flow_and_audit(vllm, capsys):
    """Motifs, questions puis triage ; chaque appel laisse une ligne JSON."""
    suggestions = client.post("/motifs", json={"case": PATIENT["case"]}, headers=KEY).json()
    assert [motif["id"] for motif in suggestions["suggested"]] == ["souffle", "poitrine", "fievre"]
    assert len(suggestions["motifs"]) == len(MOTIFS)
    question = client.post("/questions", json={"motif": "souffle"}, headers=KEY).json()["question"]
    assert question["id"] == "respiration"

    vllm.levels = ["maximale", "maximale"]
    result = client.post("/triage", json={**PATIENT, "answers": {"respiration": "non"}}, headers=KEY).json()
    assert (result["level"], result["rules"]["level"], result["raised_by_llm"]) == ("maximale", "modérée", True)

    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [record["route"] for record in records] == ["/motifs", "/questions", "/triage"]
    assert records[-1]["response"] == result
    assert records[-1]["request"] == {**PATIENT, "answers": {"respiration": "non"}}
    assert records[-1]["latency_seconds"] >= 0


def test_invalid_input(vllm):
    """Une saisie incohérente est refusée, jamais ignorée."""
    invalid = {
        "constantes sans âge": {"age": None},
        "constante hors bornes": {"vitals": {"spo2": 950}},
        "constante mal nommée": {"vitals": {"sp02": 80}},
        "motif inconnu": {"motif": "inconnu"},
        "question inconnue": {"answers": {"faute": "oui"}},
        "réponse inconnue": {"answers": {"respiration": "peut-être"}},
        "texte vide": {"case": ""},
        "champ en trop": {"nom": "X"},
    }
    for name, change in invalid.items():
        assert client.post("/triage", json={**PATIENT, **change}, headers=KEY).status_code == 422, name
