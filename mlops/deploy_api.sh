#!/usr/bin/env bash
# Construit l'image de l'API et la déploie sur Cloud Run, sans GPU
set -euo pipefail

# --- CONSTANTES ----------------------------------
PROJECT=chsa-triage-p14
REGION=europe-west1
IMAGE=$REGION-docker.pkg.dev/$PROJECT/triage/api:$(git describe --always --dirty)
VLLM_URL=https://chsa-vllm-51335863076.$REGION.run.app
URL=https://chsa-triage-51335863076.$REGION.run.app
# Version du modèle en service, notée dans la trace d'audit
MODEL_REVISION=$(grep -oP '^MODEL_REVISION=\K\w+' mlops/deploy_vllm.sh)

# --- MAIN ----------------------------------
docker build --tag "$IMAGE" .
docker push "$IMAGE"

options=(
    --project "$PROJECT" --region "$REGION" --quiet
    --image "$IMAGE" --port 8080
    --service-account "api-run@$PROJECT.iam.gserviceaccount.com"
    # Derrière Cloud Run, le protocole HTTPS est indiqué par un en-tête : on lui fait confiance
    --set-env-vars "VLLM_URL=$VLLM_URL,MODEL_REVISION=$MODEL_REVISION,FORWARDED_ALLOW_IPS=*"
    --set-secrets "API_KEY=api-key:1,DEMO_PASSWORD=demo-password:1"
    # Une seule instance : l'état du modèle et les sessions de l'interface sont en mémoire
    --min-instances 0 --max-instances 1 --concurrency 40
    # Le réveil du modèle garde une connexion ouverte jusqu'à 8 minutes
    --timeout 900 --cpu 1 --memory 1Gi
)
gcloud run deploy chsa-triage "${options[@]}"

# --- VERIFICATION ----------------------------------
# L'API répond, et refuse un appel sans clé ; le GPU n'est pas réveillé
curl --fail --silent --show-error --retry 5 "$URL/health"
status=$(curl --silent --output /dev/null --write-out '%{http_code}' --json '{"motif": "souffle"}' "$URL/questions")
if [ "$status" != 401 ]; then
    echo "Appel sans clé : code $status au lieu de 401" >&2
    exit 1
fi
echo " Déploiement vérifié : $URL"
