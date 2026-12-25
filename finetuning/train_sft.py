"""SFT de Qwen3-1.7B-Base avec LoRA sur sft_train, suivi MLflow, meilleur checkpoint selon la perte de validation."""

# --- IMPORT MODULES ----------------------------------
import argparse
import gc
import logging
import time
from pathlib import Path

import mlflow
import torch
from peft import LoraConfig
from transformers import AutoModelForCausalLM
from trl import SFTConfig, SFTTrainer

from finetuning.evaluate import run_probes
from finetuning.model_utils import MODEL_ID, SEED, load_conversations, load_model, load_tokenizer, setup_mlflow

# --- CONSTANTES ----------------------------------
# Dossier des adaptateurs et checkpoints
MODELS_DIR = Path("models/sft")

# Lot effectif : 8 x 2 = 16 exemples par pas
BATCH_SIZE = 8
GRADIENT_ACCUMULATION = 2
MAX_LENGTH = 1024

# LoRA
LORA_DROPOUT = 0.05

# Validation et sauvegarde toutes les 50 étapes, 2 checkpoints gardés
EVAL_STEPS = 50

logger = logging.getLogger(__name__)


# --- FONCTIONS ----------------------------------
def parse_args() -> argparse.Namespace:
    """Hyperparamètres d'un run."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--system-prompts", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-steps", type=int, default=-1, help="petit run de validation de la chaîne")
    parser.add_argument("--train-limit", type=int, default=None, help="nombre d'exemples d'entraînement")
    parser.add_argument("--resume", action="store_true", help="reprend au dernier checkpoint du run")
    return parser.parse_args()


# --- MAIN ----------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s - %(message)s")
    logger.setLevel(logging.INFO)
    args = parse_args()
    run_dir = MODELS_DIR / args.name
    setup_mlflow("sft")

    tokenizer = load_tokenizer()
    train_dataset = load_conversations("sft_train", args.system_prompts, args.train_limit)
    eval_dataset = load_conversations("sft_validation", args.system_prompts)

    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=2 * args.rank,
        lora_dropout=LORA_DROPOUT,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    training_args = SFTConfig(
        output_dir=str(run_dir),
        run_name=args.name,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,
        bf16=True,
        max_length=MAX_LENGTH,
        logging_steps=10,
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
                "lora_rank": args.rank,
                "lora_alpha": 2 * args.rank,
                "system_prompts": args.system_prompts,
                "train_size": len(train_dataset),
            }
        )
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
            peft_config=lora_config,
        )
        start = time.time()
        trainer.train(resume_from_checkpoint=args.resume or None)
        mlflow.log_metrics(
            {
                "best_eval_loss": trainer.state.best_metric,
                "train_minutes": (time.time() - start) / 60,
                "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
            }
        )

        # Meilleur checkpoint, enregistré avec le tokenizer et son gabarit
        final_dir = run_dir / "final"
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))
        mlflow.log_param("adapter_path", str(final_dir))

        # Cas de triage sur le modèle fusionné (lecture qualitative, pas de jeu d'évaluation)
        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()
        merged = load_model([str(final_dir)])
        mlflow.log_dict(run_probes(merged, tokenizer, args.system_prompts), "evaluation/probes.json")
        logger.info("Run %s terminé, adaptateur dans %s", args.name, final_dir)
