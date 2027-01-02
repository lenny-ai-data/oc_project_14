#!/usr/bin/env bash
# Prépare le projet Google Cloud pour la mise en ligne de l'API, à lancer une seule fois avant deploy_api.sh
set -euo pipefail

# --- CONSTANTES ----------------------------------
PROJECT=chsa-triage-p14
PROJECT_NUMBER=51335863076
REGION=europe-west1
# Identifiant numérique du dépôt GitHub : il ne change pas et ne peut pas être repris par un autre
GITHUB_REPO_ID=1504781667
API_ACCOUNT=api-run@$PROJECT.iam.gserviceaccount.com
VLLM_ACCOUNT=vllm-run@$PROJECT.iam.gserviceaccount.com
DEPLOY_ACCOUNT=github-deploy@$PROJECT.iam.gserviceaccount.com

# Projet visé par toutes les commandes gcloud de ce script
export CLOUDSDK_CORE_PROJECT=$PROJECT CLOUDSDK_CORE_DISABLE_PROMPTS=1

# --- API GOOGLE ----------------------------------
# Désactivées sur un projet neuf : services, secrets, images, comptes de service, accès de GitHub
gcloud services enable run.googleapis.com secretmanager.googleapis.com artifactregistry.googleapis.com \
    iam.googleapis.com iamcredentials.googleapis.com sts.googleapis.com

# --- SECRETS ----------------------------------
# Valeurs tirées au hasard, jamais affichées
for secret in api-key demo-password; do
    openssl rand -hex 12 | tr -d '\n' | gcloud secrets create "$secret" --data-file=-
done
# Jeton Hugging Face en lecture seule, saisi sans être affiché : vLLM télécharge le modèle avec
read -rsp "Jeton Hugging Face : " HF_TOKEN
printf '%s' "$HF_TOKEN" | gcloud secrets create hf-token --data-file=- \
    --replication-policy user-managed --locations "$REGION"

# --- IMAGES ----------------------------------
gcloud artifacts repositories create triage --repository-format docker --location "$REGION"
# Docker, sur cette machine, pousse les images avec le compte connecté à gcloud
gcloud auth configure-docker "$REGION-docker.pkg.dev"

# --- COMPTES DE SERVICE ----------------------------------
gcloud iam service-accounts create api-run --display-name "API de triage"
gcloud iam service-accounts create vllm-run --display-name "Service vLLM"
gcloud iam service-accounts create github-deploy --display-name "Déploiement par GitHub Actions"
# Un compte neuf met quelques secondes à être connu des autres services
sleep 15
# L'API : lire ses deux secrets, et appeler vLLM (dernière section), rien d'autre
for secret in api-key demo-password; do
    gcloud secrets add-iam-policy-binding "$secret" \
        --member "serviceAccount:$API_ACCOUNT" --role roles/secretmanager.secretAccessor
done
# vLLM : lire le jeton Hugging Face, rien d'autre
gcloud secrets add-iam-policy-binding hf-token \
    --member "serviceAccount:$VLLM_ACCOUNT" --role roles/secretmanager.secretAccessor

# GitHub : publier l'image et déployer, sans accès aux secrets
gcloud artifacts repositories add-iam-policy-binding triage --location "$REGION" \
    --member "serviceAccount:$DEPLOY_ACCOUNT" --role roles/artifactregistry.writer
gcloud projects add-iam-policy-binding "$PROJECT" \
    --member "serviceAccount:$DEPLOY_ACCOUNT" --role roles/run.developer --condition None
for account in "$API_ACCOUNT" "$VLLM_ACCOUNT"; do
    gcloud iam service-accounts add-iam-policy-binding "$account" \
        --member "serviceAccount:$DEPLOY_ACCOUNT" --role roles/iam.serviceAccountUser
done

# --- ACCES GITHUB SANS CLE ----------------------------------
gcloud iam workload-identity-pools create github --location global
# Seule la branche main de ce dépôt est acceptée
gcloud iam workload-identity-pools providers create-oidc github --location global \
    --workload-identity-pool github --issuer-uri https://token.actions.githubusercontent.com \
    --attribute-mapping "google.subject=assertion.sub,attribute.repository_id=assertion.repository_id" \
    --attribute-condition "assertion.repository_id == '$GITHUB_REPO_ID' && assertion.ref == 'refs/heads/main'"
POOL=projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/github
gcloud iam service-accounts add-iam-policy-binding "$DEPLOY_ACCOUNT" \
    --member "principalSet://iam.googleapis.com/$POOL/attribute.repository_id/$GITHUB_REPO_ID" \
    --role roles/iam.workloadIdentityUser

# --- VLLM ----------------------------------
# Le service doit exister avant d'autoriser l'API à l'appeler ; ce déploiement allume le GPU
mlops/deploy_vllm.sh
gcloud run services add-iam-policy-binding chsa-vllm --region "$REGION" \
    --member "serviceAccount:$API_ACCOUNT" --role roles/run.invoker
