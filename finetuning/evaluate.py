"""Évalue le modèle de base, ou avec des adaptateurs LoRA fusionnés, et trace le résultat dans MLflow."""

# --- IMPORT MODULES ----------------------------------
import argparse
import logging
import re

import mlflow
import torch

from finetuning.model_utils import build_prompt, load_model, load_split, load_tokenizer, setup_mlflow

# --- CONSTANTES ----------------------------------
# Génération
BATCH_SIZE = 16
MCQ_MAX_NEW_TOKENS = 128
PROBE_MAX_NEW_TOKENS = 256
END_TOKENS = ["<|endoftext|>", "<|im_end|>"]

# Lettre cochée en début de ligne : « B. texte »
LETTER_PATTERN = re.compile(r"^\s*([A-E])\s*[\.\)]", re.MULTILINE)

# Cas de triage usuels, lus à la main (pas une métrique)
TRIAGE_PROBES = [
    "Patient de 45 ans, fièvre à 39 °C depuis hier, courbatures, toux sèche, respire bien.",
    "Homme de 60 ans, douleur dans la poitrine qui serre depuis 20 minutes, il transpire beaucoup.",
    "Femme de 35 ans, cœur qui bat très vite depuis une heure, un peu essoufflée, pas de douleur.",
    "Homme de 30 ans, nez qui coule et mal de gorge depuis 2 jours, pas de fièvre, mange normalement.",
    "Motard de 25 ans après un accident de la route, douleur dans le dos et fourmillements dans les jambes.",
]
PROBE_QUESTION = " Quel niveau d'urgence ?"

logger = logging.getLogger(__name__)


# --- FONCTIONS ----------------------------------
@torch.no_grad()
def generate(model, tokenizer, prompts: list[str], max_new_tokens: int) -> list[str]:
    """Réponses en génération gloutonne, par lots."""
    tokenizer.padding_side = "left"
    end_ids = tokenizer.convert_tokens_to_ids(END_TOKENS)
    answers = []
    for start in range(0, len(prompts), BATCH_SIZE):
        batch = prompts[start : start + BATCH_SIZE]
        inputs = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=end_ids,
            pad_token_id=tokenizer.pad_token_id,
        )
        new_tokens = outputs[:, inputs["input_ids"].shape[1] :]
        answers.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
    return answers


@torch.no_grad()
def completion_logprobs(model, tokenizer, prompts: list[str], completions: list[str]) -> list[tuple[float, int]]:
    """Somme des log-probabilités de chaque réponse sachant le prompt, et nombre de tokens de la réponse."""
    tokenizer.padding_side = "right"
    batch_size = 4
    results = []
    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start : start + batch_size]
        texts = [p + c for p, c in zip(batch_prompts, completions[start : start + batch_size])]
        prompt_lengths = [len(tokenizer(p, add_special_tokens=False)["input_ids"]) for p in batch_prompts]
        inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        logits = model(**inputs).logits

        # Ligne par ligne, pour ne pas passer tout le lot en float32
        for row, prompt_length in enumerate(prompt_lengths):
            length = int(inputs["attention_mask"][row].sum())
            row_logits = logits[row, prompt_length - 1 : length - 1].float()
            row_targets = inputs["input_ids"][row, prompt_length:length]
            row_logprobs = torch.log_softmax(row_logits, dim=-1).gather(-1, row_targets.unsqueeze(-1))
            results.append((float(row_logprobs.sum()), len(row_targets)))
    return results


def evaluate_mcq(model, tokenizer, system_prompts: bool) -> tuple[dict, list[dict]]:
    """QCM sur cas clinique : réponse exacte (mêmes lettres que la correction) et part de réponses lisibles."""
    dataset = load_split("eval_clinical")
    prompts = [build_prompt(tokenizer, e["prompt"], system_prompts) for e in dataset]
    answers = generate(model, tokenizer, prompts, MCQ_MAX_NEW_TOKENS)

    rows = []
    for example, answer in zip(dataset, answers):
        expected = set(LETTER_PATTERN.findall(example["completion"]))
        predicted = set(LETTER_PATTERN.findall(answer))
        rows.append(
            {
                "id": example["id"],
                "subset": example["source_subset"],
                "expected": "".join(sorted(expected)),
                "predicted": "".join(sorted(predicted)),
                "exact": expected == predicted,
                "answer": answer,
            }
        )

    metrics = {
        "mcq_exact": sum(r["exact"] for r in rows) / len(rows),
        "mcq_parsed": sum(bool(r["predicted"]) for r in rows) / len(rows),
    }
    for subset in ("mcqu", "mcqm"):
        subset_rows = [r for r in rows if r["subset"] == subset]
        metrics[f"mcq_exact_{subset}"] = sum(r["exact"] for r in subset_rows) / len(subset_rows)
    return metrics, rows


def evaluate_perplexity(model, tokenizer, system_prompts: bool) -> dict:
    """Perplexité des réponses attendues de sft_test."""
    dataset = load_split("sft_test")
    prompts = [build_prompt(tokenizer, e["prompt"], system_prompts) for e in dataset]
    completions = [e["completion"] + "<|endoftext|>" for e in dataset]
    scores = completion_logprobs(model, tokenizer, prompts, completions)
    mean_logprob = sum(s for s, _ in scores) / sum(n for _, n in scores)
    return {"test_perplexity": float(torch.exp(torch.tensor(-mean_logprob)))}


def preference_logprobs(model, tokenizer, system_prompts: bool) -> tuple[list, list]:
    """Log-probabilités (somme, nombre de tokens) des réponses préférées et rejetées d'eval_preferences."""
    dataset = load_split("eval_preferences")
    prompts = [build_prompt(tokenizer, e["prompt"], system_prompts) for e in dataset]
    chosen = completion_logprobs(model, tokenizer, prompts, [e["chosen"] + "<|endoftext|>" for e in dataset])
    rejected = completion_logprobs(model, tokenizer, prompts, [e["rejected"] + "<|endoftext|>" for e in dataset])
    return chosen, rejected


def evaluate_preferences(model, tokenizer, system_prompts: bool, reference=None) -> dict:
    """Paires revues par des experts : préférence absolue et, avec une référence, récompense implicite du DPO."""
    chosen, rejected = preference_logprobs(model, tokenizer, system_prompts)

    # Préférence absolue : réponse préférée plus probable, en moyenne par token
    wins = [c_sum / c_len > r_sum / r_len for (c_sum, c_len), (r_sum, r_len) in zip(chosen, rejected)]
    metrics = {"expert_preference": sum(wins) / len(wins)}

    # Récompense implicite : le modèle augmente plus la probabilité de la préférée que la référence
    if reference is not None:
        ref_chosen, ref_rejected = preference_logprobs(reference, tokenizer, system_prompts)
        margins = [
            (c - rc) - (r - rr)
            for (c, _), (r, _), (rc, _), (rr, _) in zip(chosen, rejected, ref_chosen, ref_rejected)
        ]
        metrics["expert_reward_accuracy"] = sum(m > 0 for m in margins) / len(margins)
    return metrics


def run_probes(model, tokenizer, system_prompts: bool) -> list[dict]:
    """Réponses aux cas de triage inventés."""
    prompts = [build_prompt(tokenizer, probe + PROBE_QUESTION, system_prompts) for probe in TRIAGE_PROBES]
    answers = generate(model, tokenizer, prompts, PROBE_MAX_NEW_TOKENS)
    return [{"probe": p, "answer": a} for p, a in zip(TRIAGE_PROBES, answers)]


def evaluate_model(model, tokenizer, system_prompts: bool, reference=None) -> dict:
    """Toutes les évaluations, enregistrées dans le run MLflow actif (métriques et réponses)."""
    metrics, mcq_rows = evaluate_mcq(model, tokenizer, system_prompts)
    metrics.update(evaluate_perplexity(model, tokenizer, system_prompts))
    metrics.update(evaluate_preferences(model, tokenizer, system_prompts, reference))
    probes = run_probes(model, tokenizer, system_prompts)

    mlflow.log_metrics({f"final/{name}": value for name, value in metrics.items()})
    mlflow.log_dict(mcq_rows, "evaluation/mcq_answers.json")
    mlflow.log_dict(probes, "evaluation/probes.json")
    logger.info("Évaluation : %s", metrics)
    return metrics


# --- MAIN ----------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s - %(message)s")
    logger.setLevel(logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--adapters", nargs="*", default=[])
    parser.add_argument("--reference", nargs="*", default=[], help="adaptateurs du modèle de référence d'un DPO")
    parser.add_argument("--system-prompts", action="store_true")
    args = parser.parse_args()

    setup_mlflow("evaluation")
    tokenizer = load_tokenizer()
    model = load_model(args.adapters)
    reference = load_model(args.reference) if args.reference else None
    with mlflow.start_run(run_name=args.name):
        mlflow.log_params({"adapters": ",".join(args.adapters) or "aucun", "system_prompts": args.system_prompts})
        evaluate_model(model, tokenizer, args.system_prompts, reference)
