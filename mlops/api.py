"""API de triage : motifs proposés, questionnaire adaptatif, niveau d'urgence et trace d'audit."""

# --- IMPORT MODULES ----------------------------------
import json
import os
import secrets
import time
import uuid
from datetime import UTC, datetime
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field, model_validator

from mlops.agent import suggest_motifs, triage
from mlops.rules import LEVELS, MOTIFS, NO, TREE, UNKNOWN, YES, next_question

# --- CONSTANTES ----------------------------------
# Obligatoire : sans clé configurée, l'API ne démarre pas
API_KEY = os.environ["API_KEY"]
# Version du modèle servi par vLLM, notée dans chaque trace
MODEL_REVISION = os.environ.get("MODEL_REVISION", "local")

Motif = Literal[tuple(MOTIFS)]
Level = Literal[tuple(LEVELS)]
Answer = Literal[YES, NO, UNKNOWN]
CaseText = Annotated[str, Field(min_length=3, max_length=2000, description="Cas décrit par le soignant")]


# --- SCHEMAS ----------------------------------
class StrictModel(BaseModel):
    """Champ inconnu refusé : une faute de frappe ne doit pas faire ignorer une information."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class CaseRequest(StrictModel):
    case: CaseText


class QuestionRequest(StrictModel):
    motif: Motif
    answers: dict[str, Answer] = {}

    @model_validator(mode="after")
    def check_answers(self):
        """Refuse une réponse à une question qui n'existe pas pour ce motif."""
        known = {question["id"] for question in TREE["common_questions"] + MOTIFS[self.motif]["questions"]}
        unknown = sorted(set(self.answers) - known)
        if unknown:
            raise ValueError(f"Questions inconnues pour ce motif : {', '.join(unknown)}")
        return self


class Vitals(StrictModel):
    """Constantes mesurées, dans des bornes physiologiques larges pour repérer les erreurs de saisie."""

    systolic_bp: float | None = Field(None, ge=30, le=300, description="mmHg")
    heart_rate: float | None = Field(None, ge=10, le=300, description="/min")
    respiratory_rate: float | None = Field(None, ge=0, le=120, description="/min")
    spo2: float | None = Field(None, ge=30, le=100, description="%")
    temperature: float | None = Field(None, ge=20, le=45, description="°C")
    glasgow: int | None = Field(None, ge=3, le=15)


class TriageRequest(QuestionRequest):
    case: CaseText
    age: float | None = Field(None, ge=0, le=120, description="Années, 0.5 pour 6 mois")
    vitals: Vitals = Vitals()

    @model_validator(mode="after")
    def check_age(self):
        """Refuse des constantes sans âge : leurs seuils en dépendent."""
        if self.age is None and self.vitals.model_dump(exclude_none=True):
            raise ValueError("Âge nécessaire pour interpréter les constantes")
        return self


class TriageResponse(BaseModel):
    interaction_id: str
    model_revision: str
    level: Level | None = Field(description="null : LLM indisponible, évaluation humaine requise")
    raised_by_llm: bool
    decision: str = Field(description="Décision en clair, pour l'audit")
    rules: dict
    llm: dict | None


# --- FONCTIONS ----------------------------------
def check_key(key: Annotated[str | None, Depends(APIKeyHeader(name="X-API-Key", auto_error=False))]) -> None:
    """Refuse une requête sans la bonne clé."""
    if key is None or not secrets.compare_digest(key.encode(), API_KEY.encode()):
        raise HTTPException(status_code=401, detail="Clé d'API absente ou invalide")


def trace(route: str, request: BaseModel, response: dict, start: float) -> dict:
    """Écrit la trace d'audit, une ligne JSON sur la sortie standard, et renvoie la réponse avec son identifiant."""
    response = {"interaction_id": str(uuid.uuid4()), "model_revision": MODEL_REVISION, **response}
    record = {
        "type": "audit",
        "date": datetime.now(UTC).isoformat(),
        "route": route,
        "latency_seconds": round(time.perf_counter() - start, 3),
        "request": request.model_dump(exclude_none=True),
        "response": response,
    }
    print(json.dumps(record, ensure_ascii=False), flush=True)
    return response


# --- ROUTES ----------------------------------
api = FastAPI(title="Aide au triage - CHSA", description="POC : aide au soignant, pas un diagnostic.")


@api.get("/health")
def health() -> dict:
    """État de l'API seule : interroger vLLM réveillerait le GPU."""
    return {"status": "ok"}


@api.post("/motifs", dependencies=[Depends(check_key)])
def motifs(request: CaseRequest) -> dict:
    """Les 3 motifs les plus probables, puis la liste complète : le soignant choisit."""
    start = time.perf_counter()
    labels = [{"id": motif_id, "label": motif["label"]} for motif_id, motif in MOTIFS.items()]
    suggested = [{"id": motif_id, "label": MOTIFS[motif_id]["label"]} for motif_id in suggest_motifs(request.case)]
    return trace("/motifs", request, {"suggested": suggested, "motifs": labels}, start)


@api.post("/questions", dependencies=[Depends(check_key)])
def questions(request: QuestionRequest) -> dict:
    """Prochaine question à poser, null si le questionnaire est fini."""
    start = time.perf_counter()
    question = next_question(request.motif, request.answers)
    if question is not None:
        question = {"id": question["id"], "text": question["text"]}
    return trace("/questions", request, {"question": question}, start)


@api.post("/triage", dependencies=[Depends(check_key)])
def triage_patient(request: TriageRequest) -> TriageResponse:
    """Niveau d'urgence, règles déclenchées et avis du LLM."""
    start = time.perf_counter()
    vitals = request.vitals.model_dump(exclude_none=True)
    result = triage(request.case, request.motif, request.answers, vitals, request.age)
    return trace("/triage", request, result, start)
