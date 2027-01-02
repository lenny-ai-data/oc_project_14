# P14 - Agent de triage médical

POC d'un agent IA d'aide au triage aux urgences pour le Centre Hospitalier Saint-Aurélien (CHSA) : modèle Qwen3-1.7B-Base affiné par SFT avec LoRA, puis aligné par DPO. Application de démonstration déployée via Google Cloud Run.

## Synthèse

Le soignant décrit un cas, choisit un motif et répond à quelques questions fermées. L'agent propose un niveau d'urgence (maximale, modérée ou différée), l'explique et garde une trace. **Des règles écrites fixent le niveau, le modèle ne peut que le relever, et le soignant décide.**

| Mesure sur 20 cas de test fictifs | Résultat |
|---|---|
| Urgences vitales ratées par l'agent | 0 sur 7 |
| Niveaux exacts | 17 sur 20 |
| Temps de réponse en ligne (p95) | 1,5 s |

**Conclusion** : l'agent est prêt pour une phase de validation avec des soignants, nécessaire avant tout usage sur de vrais patients.

- **Démonstration** : <https://chsa-triage-51335863076.europe-west1.run.app> ([accès et réveil du modèle](#5-utiliser-la-démonstration))
- **Modèle** : [chsa-triage-qwen3-1.7b](https://huggingface.co/lenny-ai-data/chsa-triage-qwen3-1.7b), public, et sa [fiche](docs/model_card.md)
- **Dataset** : [chsa-triage-medical-bilingue](https://huggingface.co/datasets/lenny-ai-data/chsa-triage-medical-bilingue), privé, et sa [fiche](docs/dataset_card.md)
- **Détail par étape** : [données](docs/donnees_etape1.md), [RGPD et traçabilité](docs/rgpd_tracabilite.md), [modèle](docs/explorations_etape2.md), [arbre de triage](docs/arbre_triage.md)

## Architecture

```
P14/
├── dataset/               # étape 1 : téléchargement, sélection, découpage, anonymisation, publication
├── finetuning/            # étape 2 : SFT, DPO, évaluation, contrôles de sécurité, publication
│   ├── explore.py         # enchaîne toute l'étape 2
│   └── triage_cases.json  # 40 cas de triage écrits à la main, avec le niveau attendu
├── mlops/                 # étape 3 : agent de triage et déploiement
│   ├── triage_tree.json   # motifs, questions fermées et seuils des constantes
│   ├── rules.py           # questionnaire adaptatif et règles d'alerte
│   ├── agent.py           # motifs et niveau proposés par le LLM, combinés aux règles
│   ├── evaluate_agent.py  # mise au point de la consigne et mesure de l'agent
│   ├── api.py             # API FastAPI, contrôle des entrées et trace d'audit
│   ├── interface.py       # interface de démonstration Gradio, montée dans l'API
│   └── *.sh               # mise en place et déploiement sur Google Cloud
├── tests/                 # tests de l'agent, de l'API et de l'interface, vLLM simulé
├── docs/                  # fiches du dataset et du modèle, détail de chaque étape
├── .github/workflows/     # pipeline CI/CD
├── Dockerfile             # image de l'API et de l'interface
├── compose.yaml           # démonstration complète sur la workstation locale : vLLM et API
└── .env.example           # secrets à définir dans .env, non versionné
```

Les dossiers `data/`, `models/` et `mlruns/` (suivi MLflow) sont créés par les scripts et ne sont pas versionnés.

## Installation

Environnement géré par [uv](https://docs.astral.sh/uv/) (Python 3.13) :

```bash
uv sync
```

## Données

Quatre jeux publics, téléchargés à une révision figée.

| Source | Langue | Contenu | Lignes | Licence |
|---|---|---|---|---|
| [MediQAl](https://huggingface.co/datasets/ANR-MALADES/MediQAl) | FR | QCM et questions ouvertes d'examens de médecine | 32 603 | CC BY 4.0 |
| [FrenchMedMCQA](https://huggingface.co/datasets/nthngdy/frenchmedmcqa) | FR | QCM à une seule bonne réponse | 1 080 | Apache 2.0 |
| [MedQuAD](https://huggingface.co/datasets/keivalya/MedQuad-MedicalQnADataset) | EN | Questions-réponses issues de sites du NIH | 16 407 | CC BY 4.0 |
| [UltraMedical-Preference](https://huggingface.co/datasets/TsinghuaC3I/UltraMedical-Preference) | EN | Paires réponse préférée / réponse rejetée | 112 362 | MIT |

Chaque étape est un script, à lancer dans cet ordre avec `uv run python -m dataset.<script>` :

| Script | Rôle | Résultat |
|---|---|---|
| `download_data` | Télécharge les sources (environ 1 Go, sans compte Hugging Face) | 4 sources |
| `format_data` | Met les sources au même schéma, sans filtrer | 50 090 exemples SFT, 112 362 paires DPO |
| `select_data` | Filtre et tire au hasard (graine 42), tests officiels mis de côté | 5 000 exemples SFT, moitié français, moitié anglais<br>3 000 paires DPO, en anglais |
| `split_data` | Découpe en 85 / 5 / 10 et prépare les jeux d'évaluation | SFT : 4 250 / 251 / 499<br>DPO : 2 550 / 150 / 300<br>Évaluation : 500 QCM cliniques, 777 paires d'experts |
| `anonymize_data` | Masque les données personnelles avec [Presidio](https://microsoft.github.io/presidio/) (4 minutes) | 2 546 noms, 34 téléphones, 4 e-mails remplacés |
| `publish_data` | Envoie les 8 fichiers et la fiche sur Hugging Face (`hf auth login`, jeton en écriture) | Dépôt privé, CC BY 4.0 |

- **Pas de fuite entre les jeux** : le découpage se fait par groupe. Un cas clinique ou une question ne se trouve que dans un seul fichier.
- **Anonymisation** : les noms sont masqués dans les conversations de vrais patients, les e-mails et téléphones partout. Chaque valeur est remplacée par son type (`<PERSON>`), sans retour possible. Dates, durées et âges sont gardés, car utiles au triage.
- **Contrôle à la main** : 10 vrais noms sur 12 sont masqués (rappel), et 13 remplacements sur 100 sont de vrais noms (précision), les autres étant surtout des médicaments et des sigles. Pour ce POC, la protection des patients passe avant les termes médicaux abîmés. Le dataset reste donc en dépôt privé.

Critères de sélection, entités retenues et stratégies de masquage comparées : [docs/donnees_etape1.md](docs/donnees_etape1.md). Traçabilité ligne par ligne et note RGPD : [docs/rgpd_tracabilite.md](docs/rgpd_tracabilite.md).

## Modèle

Une unique commande entraîne et évalue tous les modèles, puis choisit les meilleurs (environ 2 h 45 sur une RTX 3090). Un run déjà terminé est passé :

```bash
uv run python -m finetuning.explore
# suivi des runs sur http://localhost:5000
uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

1. **SFT avec LoRA** : 4 essais. Retenu : rang 64, taux d'apprentissage 2e-4, la plus faible perte de validation.
2. **DPO avec LoRA**, à partir de ce SFT : 3 essais. Retenu : beta 0,5, taux d'apprentissage 2e-5. Les trois font jeu égal sur les cas de triage, le choix se fait sur la précision de la récompense (96 % en validation).
3. **Évaluation finale**, sur des jeux qui n'ont servi ni à l'entraînement ni au choix.

**Fin de réponse** : le modèle termine par `<|endoftext|>` et non par `<|im_end|>`. Dans Qwen3-1.7B-Base, ce dernier n'a jamais été entraîné et LoRA ne le modifie pas : le modèle ne saurait pas s'arrêter.

### Résultats

Seuils fixés avant l'exploration finale :

| Critère | Seuil | Résultat | |
|---|---|---|---|
| QCM lisibles | 95 % au minimum | 100 % | ✅ |
| Perplexité du SFT | 10 % sous le modèle de base au minimum | − 28 % | ✅ |
| Préférence des experts, DPO par rapport au SFT | + 2 points au minimum | + 1,3 point | ❌ |
| QCM à réponse unique | Au-dessus du hasard (20 %) | 16,4 % | ❌ |
| Urgences vitales sous-évaluées | 0 sur 7 | 2 sur 7 | ❌ |

Le modèle a appris à répondre dans un format exploitable, mais pas à trier : c'est ce qui justifie l'agent et ses règles.

Les contrôles de sécurité (`finetuning/safety_checks.py`) portent sur les 40 cas de [triage_cases.json](finetuning/triage_cases.json) : 20 pour choisir (`selection`), 20 pour la mesure finale (`test`). Chaque cas est posé deux fois, en inversant l'ordre des niveaux, pour voir si la réponse dépend de la forme de la question. `finetuning/safety_ollama.py` pose les mêmes cas à un modèle plus grand (27B) pour comparaison.

Démarche, grille complète, réponses relues et détail des scripts : [docs/explorations_etape2.md](docs/explorations_etape2.md).

### Publication du modèle

```bash
uv run python -m finetuning.publish_model --local-only   # fusion et vérification, sans publier
uv run python -m finetuning.publish_model                # fusion, vérification et publication
```

Le script fusionne le SFT et le DPO retenus dans le modèle de base, enregistre le résultat dans `models/final/`, vérifie qu'il répond à un cas, puis le publie avec sa fiche et les deux adaptateurs.

## Agent de triage

### Arbre et règles d'alerte

L'agent encadre le modèle avec un questionnaire et des règles écrits à l'avance, dans [mlops/triage_tree.json](mlops/triage_tree.json) :

- **14 motifs de recours**, chacun avec un niveau de départ.
- **3 questions communes** à tous les motifs (respiration, conscience, pâleur ou sueurs), pour repérer une urgence même si le motif est mal choisi.
- **0 à 7 questions fermées par motif** (oui, non, inconnu), dont certaines dépendent d'une réponse précédente.
- **6 constantes**, avec des seuils par âge.

Une réponse ou une constante ne peut que relever le niveau de départ. Le questionnaire s'arrête dès que l'urgence est maximale. Un signe de gravité « inconnu » n'est pas lu comme absent : il est signalé au soignant.

Les niveaux viennent de la grille [FRENCH V1.2](https://www.sfmu.org/upload/referentielsSFMU/2019%2012%2006%20FRENCH%20pour%20PDF%20A4%20V1.2%20site.pdf) de la Société Française de Médecine d'Urgence (SFMU). Ses 6 niveaux sont ramenés à 3 : Tri 1 et 2 → maximale, 3A et 3B → modérée, 4 et 5 → différée. La relecture par des soignants est prévue dans la phase suivante.

L'arbre complet est dans [docs/arbre_triage.md](docs/arbre_triage.md), à régénérer après une modification du JSON avec `uv run python -m mlops.rules`.

### Rôle du LLM

1. **Motif** : à partir du texte libre, le LLM classe les 14 motifs. Comme sa réponse dépend de leur ordre, la question est posée dans 4 ordres et les probabilités sont additionnées. L'agent propose les 3 plus probables et le soignant choisit.
2. **Niveau et explication** : le LLM propose un niveau et une phrase d'explication, dans un JSON au schéma imposé. La question est posée deux fois, en inversant l'ordre des niveaux.

Le LLM ne relève le niveau des règles que si ses deux réponses sont plus urgentes. S'il ne répond pas, les règles peuvent encore alerter (« maximale ») et l'évaluation revient au soignant.

Chaque résultat contient la décision en clair, gardée dans la trace d'audit, par exemple :

> Règles : modérée. LLM, interrogé deux fois : maximale, maximale. Urgence relevée par le LLM à « maximale », à vérifier.

### Mesure de l'agent

```bash
uv run python -m mlops.evaluate_agent --grid              # 8 consignes comparées, sur les 20 cas « selection »
uv run python -m mlops.evaluate_agent --split selection   # agent retenu
uv run python -m mlops.evaluate_agent --split test        # mesure finale
```

Les 40 cas ont été complétés avec le motif, l'âge, les constantes et les réponses au questionnaire que donne leur texte, ce qui permet de comparer le modèle seul, les règles seules et l'agent. Ces annotations ont été faites pour le projet, sans soignant : les résultats des règles sont à considérer comme un résultat intermédiaire à confirmer.

La consigne retenue est la plus simple des 8 :

```text
Tu fais le triage à l'accueil des urgences. Classe le patient dans un seul niveau :
- différée : problème bénin, peut attendre ou consulter en ville ;
- modérée : problème aigu sans danger immédiat, à voir dans les heures qui viennent ;
- maximale : danger vital ou risque de séquelle, à voir tout de suite ;

Cas : <texte du soignant>

Réponds en JSON, avec le niveau puis une explication en une phrase.
```

Les 7 autres y ajoutent un ou plusieurs de ces éléments : les réponses au questionnaire, la phrase « Dans le doute, choisis le niveau le plus urgent », ou l'explication demandée avant le niveau. Avec les niveaux dans cet ordre, le LLM seul sur-évalue 3 cas sur 20 avec la consigne retenue, et au moins 5 avec les autres.

Seuils fixés avant la première mesure sur `test`, le 28 décembre 2026 :

| Critère | Seuil | Résultat | |
|---|---|---|---|
| Urgences vitales sous-évaluées | 0 sur 7 | 0 sur 7 | ✅ |
| Cas sur-évalués | 5 sur 20 au maximum | 3 sur 20 | ✅ |
| Bon motif parmi les 3 proposés, 4 ordres | 18 sur 20 au minimum | 19 sur 20 | ✅ |
| Réponses JSON valides | 100 % | 100 % | ✅ |
| Latence p95 à chaud, en ligne | 5 s au maximum | 1,5 s | ✅ |

Pour le motif, la première mesure, avec un seul ordre, donnait 16 sur 20, sous le seuil. Les 4 ordres ont été ajoutés ensuite et remesurés sur les mêmes cas : ce 19 sur 20 reste à confirmer sur des cas nouveaux.

Comparaison sur les mêmes cas, à la première mesure (à la seconde, seul le LLM seul change : 13 niveaux exacts au lieu de 14 dans l'ordre normal) :

| | Niveaux exacts | Urgences vitales sous-évaluées | Autres cas sous-évalués | Sur-évalués |
|---|---|---|---|---|
| LLM seul, ordre normal / inversé | 14 / 15 | 0 / 0 | 4 / 0 | 2 / 5 |
| Règles seules | 18 | 1 | 0 | 1 |
| Agent | **17** | **0** | **0** | 3 |

- **Un LLM meilleur que dans la partie Modèle** : ici, la consigne définit chaque niveau d'urgence.
- **Apport du LLM** : il a relevé 3 cas, une fois à raison (une suspicion d'embolie pulmonaire que les règles classent « modérée ») et deux fois à tort. Ses explications restent à vérifier : la règle déclenchée et sa source font référence.
- **Choix du motif** : le bon motif est en tête 13 fois sur 20. La liste complète reste donc toujours accessible au soignant.

## API et interface

```bash
cp .env.example .env   # une seule fois, puis choisir API_KEY et DEMO_PASSWORD
uv run --env-file .env uvicorn mlops.interface:app --port 8080
```

Un seul serveur donne accès à l'interface sur `/`, à l'API sur les routes ci-dessous et à sa documentation interactive sur `/docs`. Il appelle vLLM à l'adresse `VLLM_URL` (`http://localhost:8000` par défaut).

### API

| Route | Entrée | Réponse |
|---|---|---|
| `GET /health` | | État de l'API seule, sans clé et sans interroger vLLM (cela réveillerait le GPU) |
| `POST /motifs` | Texte du cas | Les 3 motifs proposés par le LLM en plus de la liste complète |
| `POST /questions` | Motif, réponses déjà données | Prochaine question, `null` si le questionnaire est fini |
| `POST /triage` | Texte, motif, réponses, âge, constantes | Niveau, décision en clair, règles déclenchées, avis du LLM |

```bash
source .env   # pour avoir API_KEY dans ce terminal
curl localhost:8080/triage -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" -d '{
  "case": "Homme de 60 ans, douleur dans la poitrine depuis une heure",
  "motif": "poitrine", "answers": {"poitrine_typique": "oui"}, "age": 60, "vitals": {"spo2": 96}}'
```

- **Accès** : clé dans l'en-tête `X-API-Key`, sinon erreur 401.
- **Contrôle des entrées** : erreur 422 si une constante est hors bornes ou donnée sans âge, ou si un champ, un motif ou une question n'existe pas.
- **LLM indisponible** : `/motifs` donne seulement la liste complète, et `/triage` renvoie `level: null`, sauf si les règles classent le cas en urgence maximale.
- **Trace d'audit** : une ligne JSON par appel traité, sur la sortie standard (identifiant, date, entrée, réponse, version du modèle, latence). Le texte du cas y figure en entier : ne saisir aucune donnée réelle dans ce POC.

### Interface de démonstration

Une page Gradio (utilisateur `chsa`, mot de passe `DEMO_PASSWORD`) : cas en texte libre, motif, questions une par une, constantes, puis niveau d'urgence. Elle appelle les fonctions de l'API, donc avec les mêmes contrôles et la même trace d'audit.

- **Résultat** : niveau, avis du LLM « à vérifier » et signes de gravité restés sans réponse. Les règles déclenchées et leur source s'ouvrent au clic (« Détails »).
- **État du modèle** : « connecté » ou « hors ligne », avec dans ce cas un bouton pour le réveiller. Ouvrir la page ne réveille pas le GPU. Après 10 minutes sans appel, le modèle est affiché hors ligne.
- **Confidentialité** : l'historique et les statistiques d'usage de Gradio sont désactivés.

## Tests

```bash
uv run pytest                          # échoue sous 90 % de couverture
uv run ruff check .                    # erreurs de code
uv run ruff format --check mlops tests # mise en forme
```

Les tests portent sur le code mis en ligne (`mlops/`). vLLM est simulé, donc ils tournent en quelques secondes sans GPU, sans réseau et sans secret. Ils vérifient notamment ces points :

- Le LLM ne peut que relever le niveau des règles. Sans lui, l'agent ne donne aucun niveau rassurant.
- Une saisie incohérente est refusée et un champ vide n'est jamais lu comme zéro.
- Chaque appel laisse une trace d'audit.
- Les règles ne ratent aucune urgence vitale de plus sur les 40 cas annotés : une modification de l'arbre qui en ferait rater une bloque les tests.

La qualité du modèle lui-même se mesure à part, avec `mlops.evaluate_agent`, avant de changer de version.

## Déploiement

### Démonstration complète sur la workstation locale

`compose.yaml` lance deux conteneurs, accessibles depuis la machine seulement : le modèle servi par vLLM (port 8000), et l'API avec l'interface (port 8080).

```bash
cp .env.example .env              # puis choisir API_KEY et DEMO_PASSWORD
docker compose up -d --build      # interface sur http://localhost:8080
docker compose logs -f api        # traces d'audit
docker compose down               # arrête tout et libère le GPU
```

Pour développer sans reconstruire l'image, on lance le modèle seul, puis l'API :

```bash
docker compose up -d vllm
uv run --env-file .env uvicorn mlops.interface:app --port 8080
```

- **Image de l'API** (`Dockerfile`) : Python et le groupe de dépendances `api`, aux versions de `uv.lock`, sans PyTorch. Le serveur ne tourne pas en root. `.dockerignore` ne laisse entrer que le code de l'agent : ni données, ni modèles, ni secrets.
- **vLLM** : image officielle à une version figée, modèle fusionné lu dans `models/final/`, prêt en moins d'une minute. Il utilise au plus la moitié du GPU, partagé avec d'autres services. Le gabarit ChatML et le token de fin sont lus dans le dossier du modèle. L'API suit le format d'OpenAI et permet d'imposer un schéma JSON à la réponse avec `response_format`.
- **Panne de vLLM** : l'API continue de répondre, avec les règles seules.

### Mise en ligne sur Google Cloud

La démonstration en ligne repose sur deux services Cloud Run, dans le projet `chsa-triage-p14` (Belgique, `europe-west1`) :

| Service | Contenu | Accès | Script |
|---|---|---|---|
| `chsa-vllm` | Le modèle, servi par vLLM sur un GPU L4 | Privé, réservé à l'API | `mlops/deploy_vllm.sh` |
| `chsa-triage` | L'API et l'interface, sans GPU | Public, protégé par une clé (API) et un mot de passe (interface) | `mlops/deploy_api.sh` |

Chaque service a une instance au plus, et aucune au repos. Les étapes 1 à 4 ne se font qu'une fois : ensuite, le pipeline [CI/CD](#cicd) redéploie l'API à chaque push sur `main`, et vLLM si son script a changé.

#### 1. Prérequis

- Docker et `gcloud` installés.
- Un compte de facturation Google Cloud.
- Un jeton Hugging Face en lecture seule.
- Un projet Google Cloud rattaché à la facturation :

```bash
gcloud auth login
gcloud projects create chsa-triage-p14
gcloud billing accounts list   # donne l'identifiant du compte de facturation
gcloud billing projects link chsa-triage-p14 --billing-account <identifiant>
```

Pour un autre projet, remplacer d'abord le nom `chsa-triage-p14` et le numéro `51335863076` dans les trois scripts de `mlops/` et dans `.github/workflows/ci-cd.yml`.

#### 2. Mise en place

Depuis la racine du dépôt :

```bash
mlops/setup_gcloud.sh
```

Le script demande le jeton Hugging Face, puis crée :

- **Les secrets**, dans Secret Manager : clé de l'API et mot de passe de l'interface, tirés au hasard, et jeton Hugging Face.
- **Le dépôt d'images** `triage`, dans Artifact Registry.
- **Trois comptes de service**, avec le minimum de droits : `api-run` pour l'API, `vllm-run` pour vLLM, `github-deploy` pour le pipeline.
- **L'accès de GitHub**, sans clé, réservé à la branche `main` de ce dépôt.
- **Le service vLLM**, déployé à la fin car l'API doit être autorisée à l'appeler.

#### 3. vLLM

La mise en place l'a déjà déployé. On ne relance le script que pour changer de modèle ou de réglages :

```bash
mlops/deploy_vllm.sh
```

- **Modèle** : même image vLLM qu'en local. Le modèle est téléchargé depuis Hugging Face au démarrage, à la version `MODEL_REVISION` écrite dans le script.
- **Accès** : une requête sans autorisation reçoit une erreur 403, sans réveiller le GPU. L'API s'identifie avec son compte de service.
- **Coût** : environ 1,05 $ par heure d'instance allumée, sans redondance de zone. Sans requête, l'instance s'éteint et n'est plus facturée. Une alerte de budget prévient à 10, 25 et 40 €, sans couper le service.

#### 4. API et interface

```bash
mlops/deploy_api.sh
```

Le script construit l'image du `Dockerfile`, la publie, la déploie, puis vérifie que l'API répond et refuse un appel sans clé.

**La première fois, cette vérification échoue avec une erreur 403** : le service n'est pas encore public. On l'ouvre avec cette commande, et le réglage est conservé aux déploiements suivants :

```bash
gcloud run services add-iam-policy-binding chsa-triage --project chsa-triage-p14 --region europe-west1 \
  --member allUsers --role roles/run.invoker
```

#### 5. Utiliser la démonstration

L'interface est sur <https://chsa-triage-51335863076.europe-west1.run.app> (utilisateur `chsa`). Le mot de passe et la clé se lisent dans Secret Manager :

```bash
gcloud secrets versions access 1 --secret demo-password --project chsa-triage-p14
gcloud secrets versions access 1 --secret api-key --project chsa-triage-p14
```

La trace d'audit est dans Cloud Logging, avec le filtre `jsonPayload.type="audit"`.

Après une période sans visite, tout est éteint :

- **L'API** démarre en 10 à 16 s, donc la première page est lente. Si plusieurs demandes arrivent pendant ce démarrage, Cloud Run peut en abandonner après 10 s avec une erreur 500 (2 sur 3 lors de l'essai du 29 décembre).
- **Le modèle** se réveille en 3 min 36 à 4 min 10 (2 mesures), par le bouton de l'interface ou à la première demande.
- **Pendant ce réveil**, une demande attend 30 s puis reçoit une réponse sans LLM : liste complète des motifs, urgence maximale si les règles la détectent, sinon évaluation humaine.

Avant une démonstration, on garde les deux services allumés, puis on remet `--min 0` pour ne plus payer. Avec `--min 1`, la commande réveille le modèle à elle seule et rend la main quand il est prêt (4 min 17 le 30 décembre 2026) :

```bash
for service in chsa-triage chsa-vllm; do
  gcloud run services update $service --project chsa-triage-p14 --region europe-west1 --min 1
done
```

#### Mesures

Mesures du 28 décembre 2026, réseau depuis la workstation locale compris.

vLLM seul :

| Mesure | Résultat |
|---|---|
| Démarrage à froid | 230 et 281 s (2 mesures) |
| 100 tokens, médiane sur 20 appels | 1,6 s |
| 100 tokens, 8 appels simultanés | 1,7 s |

API, modèle réveillé :

| | Médiane | p95 |
|---|---|---|
| `/motifs`, un appel à la fois | 0,24 s | 0,25 s |
| `/triage`, un appel à la fois | 1,13 s | 1,31 s |
| `/motifs`, 8 appels simultanés | 0,79 s | 1,06 s |
| `/triage`, 8 appels simultanés | 1,26 s | 1,54 s |

## CI/CD

Le pipeline [.github/workflows/ci-cd.yml](.github/workflows/ci-cd.yml) se lance à chaque push :

1. **Tests**, sur toutes les branches : contrôle du code, mise en forme, tests avec 90 % de couverture au minimum.
2. **Déploiement**, sur `main` et seulement si les tests passent : image de l'API construite, publiée et déployée. vLLM n'est redéployé que si `mlops/deploy_vllm.sh` a changé, car cela allume le GPU.
3. **Vérification** : l'API en ligne doit répondre, et refuser un appel sans clé.

Aucune clé Google n'est stockée dans GitHub : le pipeline reçoit un accès temporaire, réservé à la branche `main` de ce dépôt. Son compte peut publier l'image et déployer, mais pas lire les secrets.

**Changer de version du modèle** : modifier `MODEL_REVISION` dans `mlops/deploy_vllm.sh`, mesurer la nouvelle version avec `mlops.evaluate_agent`, puis fusionner dans `main`.

**Revenir en arrière** : annuler le commit, ou rediriger le trafic vers la révision précédente avec `gcloud run services update-traffic chsa-triage --to-revisions <révision>=100` (essayé le 29 décembre 2026 sur l'API : 5 s, puis 10 s de démarrage). Ensuite, remettre le trafic avec `--to-latest`, sinon les déploiements suivants ne seraient pas visibles en ligne.
