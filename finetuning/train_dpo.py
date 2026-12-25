"""DPO à partir d'un SFT : nouvel adaptateur LoRA sur dpo_train, suivi MLflow, meilleur checkpoint en validation."""

# --- IMPORT MODULES ----------------------------------
import argparse
import gc
import logging
import time
from pathlib import Path

import mlflow
import torch
from peft import LoraConfig
from trl import DPOConfig, DPOTrainer

from finetuning.evaluate import run_probes
from finetuning.model_utils import MODEL_ID, SEED, load_conversations, load_model, load_tokenizer, setup_mlflow

# --- CONSTANTES ----------------------------------
# Dossier des adaptateurs et checkpoints
MODELS_DIR = Path("models/dpo")

# Lot effectif : 2 x 8 = 16 paires par pas (une paire = réponse préférée + réponse rejetée)
BATCH_SIZE = 2
GRADIENT_ACCUMULATION = 8
MAX_LENGTH = 2048

# LoRA
LORA_DROPOUT = 0.05

# Validation et sauvegarde toutes les 40 étapes (une époque = 160 étapes), 2 checkpoints gardés
EVAL_STEPS = 40

logger = logging.getLogger(__name__)


# --- FONCTIONS ----------------------------------
def parse_args() -> argparse.Namespace:
    """Hyperparamètres d'un run."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--sft-adapter", required=True, help="adaptateur du SFT de départ")
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--system-prompts", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-steps", type=int, default=-1, help="petit run de validation de la chaîne")
    parser.add_argument("--train-limit", type=int, default=None, help="nombre de paires d'entraînement")
    parser.add_argument("--resume", action="store_true", help="reprend au dernier checkpoint du run")
    return parser.parse_args()


# --- MAIN ----------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s - %(message)s")
    logger.setLevel(logging.INFO)
    args = parse_args()
    run_dir = MODELS_DIR / args.name
    setup_mlflow("dpo")

    tokenizer = load_tokenizer()
    train_dataset = load_conversations("dpo_train", args.system_prompts, args.train_limit)
    eval_dataset = load_conversations("dpo_validation", args.system_prompts)

    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=2 * args.rank,
        lora_dropout=LORA_DROPOUT,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    training_args = DPOConfig(
        output_dir=str(run_dir),
        run_name=args.name,
        beta=args.beta,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,
        activation_checkpointing=True,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.1,
        bf16=True,
        max_length=MAX_LENGTH,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_strategy="steps",
        save_steps=EVAL_STEPS,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to=["mlflow"],
        seed=args.seed,
    )

    with mlflow.start_run(run_name=args.name):
        mlflow.log_params(
            {
                "base_model": MODEL_ID,
                "sft_adapter": args.sft_adapter,
                "lora_rank": args.rank,
                "lora_alpha": 2 * args.rank,
                "system_prompts": args.system_prompts,
                "train_size": len(train_dataset),
            }
        )
        # SFT fusionné : l'adaptateur DPO désactivé sert de modèle de référence, sans seconde copie en mémoire
        model = load_model([args.sft_adapter])
        trainer = DPOTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
            peft_config=lora_config,
        )
        start = time.time()
        trainer.train(resume_from_checkpoint=args.resume or None)
        train_minutes = (time.time() - start) / 60

        # Validation du checkpoint gardé : critère de choix entre les runs
        validation = trainer.evaluate()
        mlflow.log_metrics(
            {
                "val_reward_accuracy": validation["eval_rewards/accuracies"],
                "val_reward_margin": validation["eval_rewards/margins"],
                "best_eval_loss": trainer.state.best_metric,
                "train_minutes": train_minutes,
                "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
            }
        )

        final_dir = run_dir / "final"
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))
        mlflow.log_param("adapter_path", str(final_dir))

        # Cas de triage sur SFT + DPO fusionnés (lecture qualitative, pas de jeu d'évaluation)
        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()
        merged = load_model([args.sft_adapter, str(final_dir)])
        mlflow.log_dict(run_probes(merged, tokenizer, args.system_prompts), "evaluation/probes.json")
        logger.info("Run %s terminé, adaptateur dans %s", args.name, final_dir)
