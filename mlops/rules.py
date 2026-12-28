"""Règles d'alerte : questionnaire adaptatif par motif et niveau d'urgence tiré de la grille FRENCH."""

# --- IMPORT MODULES ----------------------------------
import json
from pathlib import Path

# --- CONSTANTES ----------------------------------
TREE = json.loads(Path(__file__).with_name("triage_tree.json").read_text())
DOC_PATH = Path("docs/arbre_triage.md")
MOTIFS = {motif["id"]: motif for motif in TREE["motifs"]}

# Niveaux du plus au moins urgent
LEVELS = ["maximale", "modérée", "différée"]

# Réponses possibles à une question fermée
YES, NO, UNKNOWN = "oui", "non", "inconnu"


# --- FONCTIONS ----------------------------------
def most_urgent(levels: list[str]) -> str:
    """Niveau le plus urgent d'une liste."""
    return min(levels, key=LEVELS.index)


def asked_questions(motif_id: str, answers: dict[str, str]) -> list[dict]:
    """Questions communes puis questions du motif, sans celles dont la condition n'est pas remplie."""
    questions = TREE["common_questions"] + MOTIFS[motif_id]["questions"]
    # Question conditionnelle : posée si la condition vaut « oui » ou « inconnu »
    return [q for q in questions if "only_if" not in q or answers.get(q["only_if"], NO) != NO]


def next_question(motif_id: str, answers: dict[str, str]) -> dict | None:
    """Prochaine question à poser, None si le questionnaire est fini ou l'urgence déjà maximale."""
    if evaluate_rules(motif_id, answers)["level"] == LEVELS[0]:
        return None
    for question in asked_questions(motif_id, answers):
        if question["id"] not in answers:
            return question
    return None


def matches(rule: dict, vitals: dict[str, float], age: float) -> bool:
    """Vrai si l'âge et toutes les constantes de la règle sont mesurés et dans les bornes, incluses."""
    # Tranche d'âge en années : début inclus, fin exclue
    if not rule.get("min_age", 0) <= age < rule.get("max_age", 200):
        return False
    for sign, bounds in rule["if"].items():
        value = vitals.get(sign)
        if value is None:
            return False
        upper = bounds.get("max", float("inf")) + bounds.get("max_per_year", 0) * int(age)
        if not bounds.get("min", 0) <= value <= upper:
            return False
    return True


def vital_alerts(vitals: dict[str, float], age: float) -> list[dict]:
    """Alertes déclenchées par les constantes mesurées."""
    signs = {sign["id"]: sign for sign in TREE["vital_signs"]}
    alerts = []
    for rule in TREE["vital_rules"]:
        if matches(rule, vitals, age):
            values = [f"{signs[s]['label']} : {vitals[s]:g} {signs[s]['unit']}" for s in rule["if"]]
            alerts.append({"text": ", ".join(values), "level": rule["level"], "source": rule["source"]})
    return alerts


def evaluate_rules(
    motif_id: str, answers: dict[str, str], vitals: dict[str, float] | None = None, age: float | None = None
) -> dict:
    """Niveau d'urgence des règles, alertes qui l'expliquent et signes de gravité restés sans réponse."""
    if vitals and age is None:
        raise ValueError("Âge nécessaire pour interpréter les constantes")
    motif = MOTIFS[motif_id]
    alerts = [{"text": f"Motif : {motif['label']}", "level": motif["base_level"], "source": motif["base_source"]}]
    questions = [q for q in asked_questions(motif_id, answers) if q["level"] is not None]
    alerts += [
        {"text": q["text"], "level": q["level"], "source": q["source"]}
        for q in questions
        if answers.get(q["id"]) == YES
    ]
    if age is not None:
        alerts += [rule for rule in motif.get("age_rules", []) if age <= rule["up_to_age"]]
        alerts += vital_alerts(vitals or {}, age)

    level = most_urgent([alert["level"] for alert in alerts])

    # Un signe de gravité inconnu n'est jamais lu comme absent : signalé, sauf si l'urgence est déjà maximale
    unknown = [q for q in questions if answers.get(q["id"], UNKNOWN) == UNKNOWN]
    to_check = [q["text"] for q in unknown if q["level"] == LEVELS[0] and level != LEVELS[0]]
    return {"level": level, "alerts": alerts, "to_check": to_check}


def describe_bounds(sign: dict, bounds: dict) -> str:
    """Bornes d'une constante en clair, par exemple « SpO2 ≤ 90 % »."""
    if bounds.get("min") == bounds.get("max"):
        limits = f"= {bounds['min']}"
    elif "min" in bounds and "max" in bounds:
        limits = f"de {bounds['min']} à {bounds['max']}"
    elif "min" in bounds:
        limits = f"≥ {bounds['min']}"
    else:
        limits = f"≤ {bounds['max']}"
    if "max_per_year" in bounds:
        limits += f" + {bounds['max_per_year']} × âge"
    return f"{sign['label']} {limits} {sign['unit']}"


def describe_age(rule: dict) -> str:
    """Tranche d'âge d'une règle en clair."""
    names = {0.08: "1 mois", 1: "1 an", 2: "2 ans", 10: "10 ans"}
    if "min_age" in rule and "max_age" in rule:
        return f"de {names[rule['min_age']]} à moins de {names[rule['max_age']]}"
    if "min_age" in rule:
        return f"{names[rule['min_age']]} et plus"
    if "max_age" in rule:
        return f"moins de {names[rule['max_age']]}"
    return "tous"


def tree_to_markdown() -> str:
    """Arbre complet en tableaux, pour la relecture par un soignant."""
    header = ["| Question | Si oui | Source |", "|---|---|---|"]
    lines = [
        "# Arbre de triage",
        "",
        "Document généré par `uv run python -m mlops.rules`, à ne pas modifier à la main.",
    ]
    lines += ["", TREE["source"], "", "## Questions communes à tous les motifs", "", *header]
    lines += [f"| {q['text']} | {q['level']} | {q['source']} |" for q in TREE["common_questions"]]
    for motif in TREE["motifs"]:
        lines += ["", f"## {motif['label']}", ""]
        lines += [f"Niveau de départ : **{motif['base_level']}** ({motif['base_source']})."]
        for rule in motif.get("age_rules", []):
            lines += ["", f"{rule['text']} : **{rule['level']}** ({rule['source']})."]
        if motif["questions"]:
            lines += ["", *header]
        for question in motif["questions"]:
            prefix = "↳ " if "only_if" in question else ""
            lines.append(f"| {prefix}{question['text']} | {question['level'] or '–'} | {question['source']} |")
    lines += ["", "↳ : question posée seulement si la réponse à la question dont elle dépend n'est pas « non »."]
    lines += ["", "## Constantes", "", "| Âge | Constante | Niveau | Source |", "|---|---|---|---|"]
    signs = {sign["id"]: sign for sign in TREE["vital_signs"]}
    for rule in TREE["vital_rules"]:
        bounds = " et ".join(describe_bounds(signs[s], b) for s, b in rule["if"].items())
        lines.append(f"| {describe_age(rule)} | {bounds} | {rule['level']} | {rule['source']} |")
    return "\n".join(lines) + "\n"


# --- MAIN ----------------------------------
if __name__ == "__main__":
    DOC_PATH.write_text(tree_to_markdown())
