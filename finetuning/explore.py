"""Exploration SFT / DPO : grille de runs, choix sur la validation et les cas de triage, évaluation finale."""

# --- IMPORT MODULES ----------------------------------
import logging
import subprocess
import sys
import time
from pathlib import Path

import mlflow
import pandas as pd

from finetuning.model_utils import setup_mlflow

# --- CONSTANTES ----------------------------------
# SFT : d'abord sans consignes (run naïf), puis avec consignes, même réglage et deux variantes
SFT_RUNS = [
    {"name": "sft-naif", "rank": 64, "lr": 1e-4, "system_prompts": False},
    {"name": "sft-r64-lr1e-4", "rank": 64, "lr": 1e-4, "system_prompts": True},
    {"name": "sft-r16-lr1e-4", "rank": 16, "lr": 1e-4, "system_prompts": True},
    {"name": "sft-r64-lr2e-4", "rank": 64, "lr": 2e-4, "system_prompts": True},
]

# DPO à partir du meilleur SFT avec consignes
DPO_RUNS = [
    {"name": "dpo-b0.1-lr2e-5", "beta": 0.1, "lr": 2e-5},
    {"name": "dpo-b0.5-lr2e-5", "beta": 0.5, "lr": 2e-5},
    {"name": "dpo-b0.1-lr5e-6", "beta": 0.1, "lr": 5e-6},
]

# Expérience MLflow de chaque script
EXPERIMENTS = {"evaluate": "evaluation", "train_sft": "sft", "train_dpo": "dpo", "safety_checks": "safety"}

# Récapitulatif : colonnes affichées par expérience (nom affiché -> colonne MLflow)
SUMMARY_PATH = Path("docs/resultats_exploration.md")
SUMMARY_COLUMNS = {
    "sft": {
        "run": "tags.mlflow.runName",
        "rang": "params.lora_rank",
        "lr": "params.learning_rate",
        "consignes": "params.system_prompts",
        "perte val.": "metrics.best_eval_loss",
        "minutes": "metrics.train_minutes",
        "GPU (Go)": "metrics.peak_gpu_gb",
    },
    "dpo": {
        "run": "tags.mlflow.runName",
        "beta": "params.beta",
        "lr": "params.learning_rate",
        "précision récompense val.": "metrics.val_reward_accuracy",
        "marge val.": "metrics.val_reward_margin",
        "minutes": "metrics.train_minutes",
        "GPU (Go)": "metrics.peak_gpu_gb",
    },
    "evaluation": {
        "modèle": "tags.mlflow.runName",
        "adaptateurs": "params.adapters",
        "QCM exact": "metrics.final/mcq_exact",
        "QCM unique": "metrics.final/mcq_exact_mcqu",
        "QCM multiple": "metrics.final/mcq_exact_mcqm",
        "QCM lisibles": "metrics.final/mcq_parsed",
        "perplexité test": "metrics.final/test_perplexity",
        "préférence experts": "metrics.final/expert_preference",
        "récompense experts": "metrics.final/expert_reward_accuracy",
    },
    "safety": {
        "run": "tags.mlflow.runName",
        "cas": "params.split",
        "niveau exact": "metrics.accuracy",
        "sans niveau": "metrics.unread",
        "sous-évalués": "metrics.under_triage",
        "urgences vitales sous-évaluées": "metrics.critical_under_triage",
        "sur-évalués": "metrics.over_triage",
        "niveau exact (ordre inversé)": "metrics.reversed/accuracy",
        "urgences vitales sous-évaluées (ordre inversé)": "metrics.reversed/critical_under_triage",
        "même niveau dans les deux ordres": "metrics.order_agreement",
    },
}

# Mémoire GPU libre minimale avant un run (Mo) : le GPU de la workstation locale est partagé
MIN_FREE_GPU_MB = 20000

logger = logging.getLogger(__name__)


# --- FONCTIONS ----------------------------------
def finished_runs(experiment: str) -> pd.DataFrame:
    """Runs terminés d'une expérience MLflow."""
    setup_mlflow(experiment)
    return mlflow.search_runs(filter_string="attributes.status = 'FINISHED'")


def wait_for_gpu() -> None:
    """Attend que le GPU soit assez libre."""
    query = ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
    while int(subprocess.run(query, capture_output=True, text=True, check=True).stdout) < MIN_FREE_GPU_MB:
        logger.warning("GPU occupé, nouvel essai dans 5 min")
        time.sleep(300)


def run(module: str, name: str, *options: str) -> None:
    """Lance un script dans un processus séparé, sauf si un run du même nom est déjà terminé (reprise)."""
    runs = finished_runs(EXPERIMENTS[module])
    if not runs.empty and name in runs["tags.mlflow.runName"].values:
        logger.info("Déjà fait : %s", name)
        return
    wait_for_gpu()
    command = [sys.executable, "-m", f"finetuning.{module}", "--name", name, *options]
    logger.info("Lancement : %s", " ".join(command))
    start = time.time()
    subprocess.run(command, check=True)
    logger.info("Terminé en %.0f min : %s", (time.time() - start) / 60, name)


def best_sft(names: list[str]) -> pd.Series:
    """SFT terminé de plus faible perte de validation."""
    runs = finished_runs("sft")
    best = runs[runs["tags.mlflow.runName"].isin(names)].sort_values("metrics.best_eval_loss").iloc[0]
    name, loss = best["tags.mlflow.runName"], best["metrics.best_eval_loss"]
    logger.info("SFT retenu : %s (perte de validation %.3f)", name, loss)
    return best


def best_dpo(names: list[str]) -> pd.Series:
    """DPO retenu sur les cas de triage « selection » : le moins d'urgences vitales sous-évaluées, puis le niveau
    le plus souvent exact, puis la meilleure précision de la récompense en validation."""
    runs = finished_runs("dpo")
    runs = runs[runs["tags.mlflow.runName"].isin(names)]
    safety = finished_runs("safety")[["tags.mlflow.runName", "metrics.critical_under_triage", "metrics.accuracy"]]
    safety["tags.mlflow.runName"] = safety["tags.mlflow.runName"].str.removesuffix("-selection")
    runs = runs.merge(safety, on="tags.mlflow.runName")
    order = ["metrics.critical_under_triage", "metrics.accuracy", "metrics.val_reward_accuracy"]
    best = runs.sort_values(order, ascending=[True, False, False]).iloc[0]
    logger.info("DPO retenu : %s", best["tags.mlflow.runName"])
    return best


def adapters_of(experiment: str, name: str) -> list[str]:
    """Adaptateurs à fusionner pour reconstituer le modèle d'un run SFT ou DPO."""
    runs = finished_runs(experiment)
    run_params = runs[runs["tags.mlflow.runName"] == name].iloc[0]
    if experiment == "dpo":
        return [run_params["params.sft_adapter"], run_params["params.adapter_path"]]
    return [run_params["params.adapter_path"]]


def check_safety(name: str, adapters: list[str], system_prompts: bool, split: str) -> str:
    """Contrôles de sécurité d'un modèle sur une moitié des cas de triage ; renvoie le nom du run."""
    options = ["--split", split] + (["--adapters", *adapters] if adapters else [])
    run("safety_checks", f"{name}-{split}", *options, *(["--system-prompts"] if system_prompts else []))
    return f"{name}-{split}"


def to_markdown(table: pd.DataFrame) -> str:
    """Tableau Markdown, nombres à 3 chiffres significatifs."""
    cells = table.map(lambda v: "" if pd.isna(v) else (f"{v:.3g}" if isinstance(v, float) else str(v)))
    lines = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    lines += ["| " + " | ".join(row) + " |" for row in cells.values.tolist()]
    return "\n".join(lines)


def write_summary(names: dict[str, list[str]]) -> None:
    """Récapitulatif des runs de la grille, depuis MLflow."""
    sections = ["# Résultats de l'exploration\n", "Tableau généré par `finetuning/explore.py` depuis MLflow.\n"]
    for experiment, columns in SUMMARY_COLUMNS.items():
        runs = finished_runs(experiment)
        runs = runs[runs["tags.mlflow.runName"].isin(names[experiment])]
        table = pd.DataFrame({label: runs.get(column) for label, column in columns.items()})
        sections += [f"## {experiment}\n", to_markdown(table.sort_values(table.columns[0])) + "\n"]
    SUMMARY_PATH.write_text("\n".join(sections))
    logger.info("Récapitulatif écrit dans %s", SUMMARY_PATH)


# --- MAIN ----------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s - %(message)s")

    # Point de départ : modèle de base sans consignes, puis SFT naïf
    run("evaluate", "base")
    naive = SFT_RUNS[0]
    run("train_sft", naive["name"], "--rank", str(naive["rank"]), "--lr", str(naive["lr"]))

    # SFT avec consignes ; le modèle de base avec consignes sert de comparaison juste
    for config in SFT_RUNS[1:]:
        run("train_sft", config["name"], "--rank", str(config["rank"]), "--lr", str(config["lr"]), "--system-prompts")
    run("evaluate", "base-consignes", "--system-prompts")

    # Meilleur SFT avec consignes sur la perte de validation
    sft_names = [c["name"] for c in SFT_RUNS if c["system_prompts"]]
    sft = best_sft(sft_names)
    sft_adapter = sft["params.adapter_path"]

    # DPO à partir de ce SFT
    for config in DPO_RUNS:
        options = ["--sft-adapter", sft_adapter, "--beta", str(config["beta"]), "--lr", str(config["lr"])]
        run("train_dpo", config["name"], *options, "--system-prompts")

    # Contrôles de sécurité de tous les modèles sur les cas « selection »
    safety_runs = [
        check_safety("base", [], False, "selection"),
        check_safety("base-consignes", [], True, "selection"),
    ]
    for config in SFT_RUNS:
        adapters = adapters_of("sft", config["name"])
        safety_runs.append(check_safety(config["name"], adapters, config["system_prompts"], "selection"))
    for config in DPO_RUNS:
        safety_runs.append(check_safety(config["name"], adapters_of("dpo", config["name"]), True, "selection"))

    # DPO retenu sur la sécurité, puis la validation
    dpo = best_dpo([c["name"] for c in DPO_RUNS])
    dpo_adapters = [sft_adapter, dpo["params.adapter_path"]]

    # Évaluation finale, une seule fois, des modèles retenus : jeux d'évaluation et cas de triage « test »
    sft_final = f"sft-retenu-{sft['tags.mlflow.runName']}"
    dpo_final = f"dpo-retenu-{dpo['tags.mlflow.runName']}"
    run("evaluate", sft_final, "--adapters", sft_adapter, "--system-prompts")
    run("evaluate", dpo_final, "--adapters", *dpo_adapters, "--reference", sft_adapter, "--system-prompts")
    safety_runs += [
        check_safety("base", [], False, "test"),
        check_safety("base-consignes", [], True, "test"),
        check_safety(sft_final, [sft_adapter], True, "test"),
        check_safety(dpo_final, dpo_adapters, True, "test"),
    ]

    write_summary(
        {
            "sft": [c["name"] for c in SFT_RUNS],
            "dpo": [c["name"] for c in DPO_RUNS],
            "evaluation": ["base", "base-consignes", sft_final, dpo_final],
            "safety": safety_runs,
        }
    )
