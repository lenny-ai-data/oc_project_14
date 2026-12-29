"""Mesure de l'agent sur les cas de triage : LLM seul, règles seules et agent complet, suivi MLflow."""

# --- IMPORT MODULES ----------------------------------
import argparse
import itertools
import logging
from concurrent.futures import ThreadPoolExecutor

import mlflow

from finetuning.model_utils import setup_mlflow
from finetuning.safety_checks import load_cases, score_answers
from mlops.agent import PROMPT_LEVELS, propose_level, suggest_motifs, triage
from mlops.rules import TREE, YES, asked_questions, evaluate_rules, most_urgent

# --- CONSTANTES ----------------------------------
# Réglages comparés sur la moitié « selection »
GRID = {"with_answers": [False, True], "doubt_rule": [False, True], "explain_first": [False, True]}
PARALLEL_CASES = 8

logger = logging.getLogger(__name__)


# --- FONCTIONS ----------------------------------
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


def rules_level(case: dict) -> str:
    """Niveau des règles pour un cas annoté."""
    return evaluate_rules(case["motif"], case["answers"], case["vitals"], case["age"])["level"]


def llm_answers(cases: list[dict], levels: list[str], with_answers: bool, **options) -> list[dict | None]:
    """Propositions du LLM, à partir du texte seul ou complété par le questionnaire."""

    def ask(case: dict) -> dict | None:
        patient = case["case"]
        if with_answers:
            patient = describe_patient(patient, case["motif"], case["answers"], case["vitals"], case["age"])
        return propose_level(patient, levels, **options)

    with ThreadPoolExecutor(PARALLEL_CASES) as pool:
        return list(pool.map(ask, cases))


def evaluate_options(cases: list[dict], **options) -> tuple[dict, dict]:
    """Mise au point : LLM, règles et niveau le plus urgent des deux, avec les niveaux dans les deux ordres."""
    rules = [rules_level(case) for case in cases]
    metrics, answers = {}, {}
    for order, levels in {"normal": PROMPT_LEVELS, "reversed": PROMPT_LEVELS[::-1]}.items():
        proposals = llm_answers(cases, levels, **options)
        llm = [f"{p['level']} : {p['explanation']}" if p else "" for p in proposals]
        agent = [most_urgent([rule, p["level"]]) if p else "" for rule, p in zip(rules, proposals)]
        for name, system_answers in {"llm": llm, "rules": rules, "agent": agent}.items():
            scores, rows = score_answers(cases, system_answers)
            metrics.update({f"{name}/{order}/{key}": value for key, value in scores.items()})
            answers[f"{name}_{order}"] = rows
    return metrics, answers


def evaluate_agent(cases: list[dict]) -> tuple[dict, dict]:
    """Agent retenu, avec le motif et les réponses annotés, comparé aux règles seules et au LLM seul."""

    def run(case: dict) -> dict:
        return triage(case["case"], case["motif"], case["answers"], case["vitals"], case["age"])

    with ThreadPoolExecutor(PARALLEL_CASES) as pool:
        results = list(pool.map(run, cases))
    opinions = [r["llm"]["both_levels"] if r["llm"] else ["", ""] for r in results]
    levels = {
        "llm_normal": [normal for normal, _ in opinions],
        "llm_reversed": [reverse for _, reverse in opinions],
        "rules": [r["rules"]["level"] for r in results],
        "agent": [r["level"] or "" for r in results],
    }
    metrics = {
        "json_valid": sum(r["llm"] is not None for r in results) / len(results),
        "raised_by_llm": sum(r["raised_by_llm"] for r in results),
    }
    for name, system_levels in levels.items():
        scores, _ = score_answers(cases, system_levels)
        metrics.update({f"{name}/{key}": value for key, value in scores.items()})
    return metrics, {"results": [{**case, "result": result} for case, result in zip(cases, results)]}


def score_motifs(cases: list[dict]) -> dict:
    """Part des cas dont le motif annoté est en tête, ou parmi les 3 proposés."""
    suggestions = [suggest_motifs(case["case"]) for case in cases]
    pairs = list(zip(cases, suggestions))
    return {
        "motif/top1": sum(s[:1] == [case["motif"]] for case, s in pairs) / len(cases),
        "motif/top3": sum(case["motif"] in s for case, s in pairs) / len(cases),
    }


def log_run(name: str, params: dict, metrics: dict, answers: dict) -> None:
    """Un run MLflow par réglage, avec toutes les réponses."""
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        for key, rows in answers.items():
            mlflow.log_dict(rows, f"agent/{key}.json")


def print_summary(name: str, metrics: dict) -> None:
    """Une ligne par système : exacts, urgences vitales ratées et sur-évalués, ordre normal / inversé."""
    for system in ["llm", "agent"]:
        values = [
            [metrics[f"{system}/{o}/{k}"] for o in ("normal", "reversed")]
            for k in ("accuracy", "critical_under_triage", "under_triage", "over_triage")
        ]
        logger.info(
            "%-42s %-6s exact %.2f / %.2f  vitales ratées %d / %d  sous-évalués %d / %d  sur-évalués %d / %d",
            name,
            system,
            *itertools.chain(*values),
        )


def explore_options() -> None:
    """Grille de réglages de la consigne, sur la moitié « selection » seulement."""
    cases = load_cases("selection")
    for values in itertools.product(*GRID.values()):
        options = dict(zip(GRID, values))
        metrics, answers = evaluate_options(cases, **options)
        name = " ".join(f"{key}={value}" for key, value in options.items())
        log_run(name, {**options, "split": "selection"}, metrics, answers)
        print_summary(name, metrics)


def measure(split: str) -> None:
    """Mesure de l'agent retenu sur une moitié des cas."""
    cases = load_cases(split)
    metrics, answers = evaluate_agent(cases)
    metrics.update(score_motifs(cases))
    log_run(f"agent {split}", {"split": split}, metrics, answers)
    for key, value in metrics.items():
        logger.info("%-34s %g", key, value)
    for row in answers["results"]:
        logger.info("%s (attendu : %s) %s", row["id"], row["expected_level"], row["result"]["decision"])


# --- MAIN ----------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logger.setLevel(logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["selection", "test"], default="selection", help="moitié mesurée")
    parser.add_argument("--grid", action="store_true", help="rejouer la mise au point de la consigne")
    args = parser.parse_args()

    setup_mlflow("agent")
    if args.grid:
        explore_options()
    else:
        measure(args.split)
