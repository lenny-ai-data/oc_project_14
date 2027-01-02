#!/usr/bin/env bash
# Déploie le modèle affiné sur Cloud Run (GPU L4), en accès privé
set -euo pipefail

# --- CONSTANTES ----------------------------------
PROJECT=chsa-triage-p14
REGION=europe-west1
IMAGE=docker.io/vllm/vllm-openai:v0.36.0
MODEL=lenny-ai-data/chsa-triage-qwen3-1.7b
# Version du modèle en service : commit du dépôt Hugging Face
MODEL_REVISION=6c683a53a87d052c2ae83a1045fb28f76fa1bb94

# --- MAIN ----------------------------------
VLLM_ARGS="$MODEL,--revision=$MODEL_REVISION,--tokenizer-revision=$MODEL_REVISION"
VLLM_ARGS="$VLLM_ARGS,--served-model-name=chsa-triage,--max-model-len=4096,--gpu-memory-utilization=0.8"

options=(
    --project "$PROJECT" --region "$REGION" --quiet
    --image "$IMAGE" --args="$VLLM_ARGS" --port 8000
    # Accès réservé aux comptes autorisés : une requête refusée ne réveille pas le GPU
    --no-allow-unauthenticated
    --service-account "vllm-run@$PROJECT.iam.gserviceaccount.com"
    --set-secrets=HF_TOKEN=hf-token:1
    # GPU facturé tant que l'instance tourne : aucune au repos, une au maximum
    --min-instances 0 --max-instances 1 --concurrency 16 --timeout 300
    --gpu 1 --gpu-type nvidia-l4 --no-gpu-zonal-redundancy
    --cpu 4 --memory 16Gi --no-cpu-throttling
    # Jusqu'à 10 minutes pour télécharger et charger le modèle
    --startup-probe="httpGet.path=/health,httpGet.port=8000,periodSeconds=10,timeoutSeconds=5,failureThreshold=60"
)
gcloud run deploy chsa-vllm "${options[@]}"
