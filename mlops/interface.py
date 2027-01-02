"""Interface de démonstration Gradio, montée dans l'API : du texte libre au niveau d'urgence."""

# --- IMPORT MODULES ----------------------------------
import os
import time
from collections.abc import Callable, Iterable, Iterator
from functools import partial
from html import escape

import gradio as gr
from pydantic import BaseModel, ValidationError

from mlops.agent import llm_ready, llm_state
from mlops.api import CaseRequest, QuestionRequest, TriageRequest, api, motifs, questions, triage_patient
from mlops.rules import MOTIFS, NO, TREE, UNKNOWN, YES

# --- CONSTANTES ----------------------------------
# Obligatoire : sans mot de passe configuré, l'interface ne démarre pas
DEMO_USER = "chsa"
DEMO_PASSWORD = os.environ["DEMO_PASSWORD"]

WARNING = """**Démonstration : aide au soignant, pas un diagnostic. La décision reste humaine.**
Ne saisissez aucune donnée réelle de patient : le texte est enregistré dans la trace d'audit.
Règles simplifiées à partir de la grille FRENCH, non relues par un soignant."""
EXAMPLES = [
    "Homme de 62 ans, douleur dans la poitrine qui serre depuis une heure, il est en sueur.",
    "Femme de 34 ans, brûlures en urinant depuis deux jours, pas de fièvre.",
    "Garçon de 8 ans, tombé de vélo, poignet gonflé et douloureux.",
]

WAKE_SECONDS = 480
WAKE_PAUSE_SECONDS = 5
# Cloud Run éteint vLLM 10 minutes après son dernier appel
SLEEP_SECONDS = 600
STATUS_REFRESH_SECONDS = 10
wake_state = {"start": None}

COLORS = {"maximale": "#b3261e", "modérée": "#a34f00", "différée": "#1b6e3c", None: "#4a4a4a"}
# Boutons de réponse : vert pastel pour « oui », rouge pastel pour « non », gris par défaut pour « inconnu »
CSS = """
.answer-oui {background: #cdebd3 !important; color: #14532d !important}
.answer-oui:hover {background: #b4dfbd !important}
.answer-non {background: #f8d3d3 !important; color: #7f1d1d !important}
.answer-non:hover {background: #f2bcbc !important}
"""
VITAL_SIGNS = {sign["id"]: sign for sign in TREE["vital_signs"]}
ALL_QUESTIONS = TREE["common_questions"] + [q for motif in MOTIFS.values() for q in motif["questions"]]
QUESTION_TEXTS = {question["id"]: question["text"] for question in ALL_QUESTIONS}

# Erreurs de saisie en français : nom du champ, puis limite dépassée
ERROR_TITLE = "Saisie refusée"
FIELD_LABELS = {"case": "Description du cas", "age": "Âge", "motif": "Motif"}
FIELD_LABELS.update({sign_id: sign["label"] for sign_id, sign in VITAL_SIGNS.items()})
LIMITS = {
    "greater_than_equal": "minimum {ge:g}",
    "less_than_equal": "maximum {le:g}",
    "string_too_short": "{min_length} caractères au minimum",
    "string_too_long": "{max_length} caractères au maximum",
    "literal_error": "à choisir dans la liste",
    "int_from_float": "nombre entier attendu",
}


# --- FONCTIONS ----------------------------------
def describe_error(error: dict) -> str:
    """Erreur de validation en français."""
    message = error["msg"].removeprefix("Value error, ")
    if error["type"] in LIMITS:
        message = LIMITS[error["type"]].format(**error.get("ctx", {}))
    if not error["loc"]:
        return message
    field = error["loc"][-1]
    return f"{FIELD_LABELS.get(field, field)} : {message}"


def call_api(route: Callable, request_type: type[BaseModel], **values) -> dict:
    """Appelle une route de l'API, avec les mêmes contrôles et la même trace d'audit."""
    try:
        request = request_type(**values)
    except ValidationError as error:
        details = " ; ".join(describe_error(e) for e in error.errors())
        raise gr.Error(details, title=ERROR_TITLE, print_exception=False) from error
    return route(request)


def read_number(field: str, text: str) -> float | None:
    """Nombre saisi avec un point ou une virgule, None si le champ est vide."""
    if not text.strip():
        return None
    try:
        return float(text.replace(",", "."))
    except ValueError as error:
        raise gr.Error(f"{FIELD_LABELS[field]} : nombre attendu", title=ERROR_TITLE, print_exception=False) from error


def show_status() -> tuple:
    """État du modèle, déduit de sa dernière réponse sans l'interroger ; bouton de réveil s'il est hors ligne."""
    if wake_state["start"] is not None:
        waited = round(time.monotonic() - wake_state["start"])
        return f"🟠 **Réveil en cours** depuis {waited} s", gr.Button(visible=False)
    last_answer = llm_state["last_answer"]
    if last_answer is not None and time.monotonic() - last_answer < SLEEP_SECONDS:
        return "🟢 **Modèle connecté**", gr.Button(visible=False)
    return "🟠 **Modèle hors ligne**", gr.Button(visible=True)


def wake_model() -> Iterator[tuple]:
    """Réveille vLLM et affiche l'attente, jusqu'à 8 minutes."""
    wake_state["start"] = start = time.monotonic()
    try:
        yield show_status()
        while not llm_ready() and time.monotonic() - start < WAKE_SECONDS:
            yield show_status()
            time.sleep(WAKE_PAUSE_SECONDS)
    finally:
        wake_state["start"] = None
    yield show_status()


def motif_choices(motif_ids: Iterable[str]) -> list[tuple[str, str]]:
    """Libellé affiché et identifiant de chaque motif."""
    return [(MOTIFS[motif_id]["label"], motif_id) for motif_id in motif_ids]


def propose_motifs(case: str) -> tuple:
    """Les 3 motifs du LLM, les autres dans la liste déroulante ; aucun choisi d'avance."""
    result = call_api(motifs, CaseRequest, case=case)
    suggested = [motif["id"] for motif in result["suggested"]]
    others = [motif_id for motif_id in MOTIFS if motif_id not in suggested]
    message = (
        "" if suggested else "⚠️ Le modèle ne répond pas : choisissez le motif dans la liste, ou réveillez le modèle."
    )
    return (
        gr.Column(visible=True),
        gr.Radio(choices=motif_choices(suggested), value=None, visible=bool(suggested)),
        gr.Dropdown(choices=motif_choices(others), value=None),
        message,
        None,
        *show_question(None, {}),
    )


def choose_motif(motif: str | None) -> tuple:
    """Motif choisi dans une des deux listes : l'autre est vidée et le questionnaire recommence."""
    return motif, None, *show_question(motif, {})


def show_question(motif: str | None, answers: dict) -> tuple:
    """Prochaine question, boutons de réponse, rappel des réponses ; l'ancien résultat est effacé."""
    if motif is None:
        return {}, None, "Choisissez d'abord un motif.", gr.Row(visible=False), "", "", None
    question = call_api(questions, QuestionRequest, motif=motif, answers=answers)["question"]
    text = f"### {question['text']}" if question else "✅ Questionnaire terminé."
    recap = "\n".join(f"- {QUESTION_TEXTS[question_id]} **{answer}**" for question_id, answer in answers.items())
    question_id = question["id"] if question else None
    return answers, question_id, text, gr.Row(visible=question is not None), recap, "", None


def record_answer(answer: str, motif: str, answers: dict, question_id: str) -> tuple:
    """Ajoute une réponse et passe à la question suivante."""
    return show_question(motif, {**answers, question_id: answer})


def format_opinion(llm: dict | None) -> str:
    """Avis du LLM en quelques mots."""
    if llm is None:
        return "indisponible"
    normal, reverse = llm["both_levels"]
    return normal if normal == reverse else f"hésite entre {normal} et {reverse}"


def format_result(result: dict) -> str:
    """Niveau et avis du LLM, puis détails à ouvrir au clic ; les textes variables sont échappés."""
    level, rules, llm = result["level"], result["rules"], result["llm"]
    title = f"Urgence {level}" if level else "Évaluation humaine requise"
    style = f"background:{COLORS[level]};color:white;padding:16px;border-radius:8px;font-size:1.6em;font-weight:bold"
    opinion = f"(à vérifier) : {escape(llm['explanation'])}" if llm else ": indisponible"
    parts = [f'<div style="{style};margin-bottom:20px">{title}</div>', f"<p><b>Avis LLM</b> {opinion}</p>"]
    # Toujours visibles : un signe de gravité sans réponse ne doit pas être caché
    if rules["to_check"]:
        checks = "".join(f"<li>{escape(text)}</li>" for text in rules["to_check"])
        parts.append(f"<p><b>⚠️ Signes de gravité sans réponse, à vérifier</b></p><ul>{checks}</ul>")
    alerts = [f"<li>{escape(a['text'])} → <b>{a['level']}</b> ({escape(a['source'])})</li>" for a in rules["alerts"]]
    parts.append(
        '<details><summary style="cursor:pointer"><b>Détails</b></summary>'
        f"<ul><li><b>Règles</b> : {rules['level']}</li><li><b>LLM</b> : {format_opinion(llm)}</li></ul>"
        f"<p><b>Règles déclenchées</b></p><ul>{''.join(alerts)}</ul></details>"
    )
    return "\n".join(parts)


def evaluate(case: str, motif: str | None, answers: dict, age: str, *values: str) -> tuple:
    """Niveau d'urgence, affiché en clair et en JSON."""
    vitals = {sign_id: read_number(sign_id, value) for sign_id, value in zip(VITAL_SIGNS, values)}
    patient = {"case": case, "motif": motif, "answers": answers, "age": read_number("age", age), "vitals": vitals}
    result = call_api(triage_patient, TriageRequest, **patient)
    return format_result(result), result


def build_interface() -> gr.Blocks:
    """Une seule page : cas, motif, questions, constantes, résultat."""
    with gr.Blocks(title="Aide au triage - CHSA", analytics_enabled=False) as interface:
        gr.Markdown("# Aide au triage aux urgences")
        gr.Markdown(WARNING)
        with gr.Row():
            status = gr.Markdown()
            wake_button = gr.Button("Réveiller (5 min)", size="sm", visible=False)
            new_patient = gr.Button("Nouveau patient", size="sm")

        gr.Markdown("## 1. Situation")
        case = gr.Textbox(label="Description du cas", lines=3, max_length=2000)
        case_button = gr.Button("Valider", variant="primary")
        gr.Examples(EXAMPLES, inputs=case, label="Exemples fictifs")

        motif = gr.State(None)
        # Affiché une fois la situation validée
        with gr.Column(visible=False) as motif_section:
            gr.Markdown("## 2. Motif")
            motif_message = gr.Markdown()
            with gr.Row():
                suggested = gr.Radio([], label="Motifs proposés par le modèle", visible=False, scale=2)
                others = gr.Dropdown(motif_choices(MOTIFS), value=None, label="Autre motif", scale=1)

        gr.Markdown("## 3. Questions")
        answers, question_id = gr.State({}), gr.State(None)
        question = gr.Markdown("Choisissez d'abord un motif.")
        with gr.Row(visible=False) as answer_row:
            answer_buttons = {
                answer: gr.Button(answer.capitalize(), elem_classes=f"answer-{answer}") for answer in (YES, NO, UNKNOWN)
            }
        recap = gr.Markdown()
        restart = gr.Button("Recommencer les questions", size="sm")

        gr.Markdown("## 4. Âge et constantes (facultatif)")
        # Champs texte : gr.Number envoie 0 pour un champ vide, ce qui fausserait les règles
        age = gr.Textbox(label="Âge (années, 0,5 pour 6 mois), nécessaire si une constante est saisie")
        with gr.Row():
            vitals = [gr.Textbox(label=f"{s['label']} ({s['unit']})", min_width=130) for s in VITAL_SIGNS.values()]

        gr.Markdown("## 5. Niveau d'urgence")
        triage_button = gr.Button("Évaluer le niveau d'urgence", variant="primary")
        result = gr.HTML()
        with gr.Accordion("Réponse JSON pour le système d'information", open=False):
            result_json = gr.JSON()

        question_outputs = [answers, question_id, question, answer_row, recap, result, result_json]
        status_outputs = [status, wake_button]
        refresh = [interface.load, gr.Timer(STATUS_REFRESH_SECONDS).tick]
        # Sans animation de chargement : elle fait clignoter l'état à chaque actualisation
        gr.on(refresh, show_status, outputs=status_outputs, show_progress="hidden")
        wake_button.click(wake_model, outputs=status_outputs, show_progress="hidden")
        # Rechargement complet : rien du patient précédent ne doit rester
        new_patient.click(None, js="() => window.location.reload()")
        motif_outputs = [motif_section, suggested, others, motif_message, motif]
        case_button.click(propose_motifs, case, [*motif_outputs, *question_outputs])
        suggested.input(choose_motif, suggested, [motif, others, *question_outputs])
        others.input(choose_motif, others, [motif, suggested, *question_outputs])
        restart.click(partial(show_question, answers={}), motif, question_outputs)
        for answer, button in answer_buttons.items():
            button.click(partial(record_answer, answer), [motif, answers, question_id], question_outputs)
        triage_button.click(evaluate, [case, motif, answers, age, *vitals], [result, result_json])
        # Un résultat affiché correspond toujours à la saisie en cours
        gr.on([field.change for field in (case, age, *vitals)], lambda: ("", None), outputs=[result, result_json])
    return interface


# --- APPLICATION ----------------------------------
app = gr.mount_gradio_app(
    api,
    build_interface(),
    path="/",
    auth=(DEMO_USER, DEMO_PASSWORD),
    auth_message="Démonstration du CHSA, accès réservé.",
    footer_links=[],
    css=CSS,
    # Pas d'historique : les saisies ne doivent exister que dans la trace d'audit
    run_history=False,
)
