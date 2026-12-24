# P14 - Agent de triage médical

POC d'un agent IA d'aide au triage aux urgences pour le Centre Hospitalier Saint-Aurélien (CHSA) : modèle Qwen3-1.7B-Base affiné par SFT avec LoRA, puis aligné par DPO.

## Architecture

```
P14/
├── download_data.py   # téléchargement des sources brutes
├── schema.py          # schéma commun des jeux SFT et DPO
├── format_data.py     # mise au schéma commun
├── select_data.py     # sélection des exemples SFT et des paires DPO
├── split_data.py      # découpage train / validation / test et jeux d'évaluation
├── anonymize_data.py  # anonymisation avec Presidio
├── publish_data.py    # publication du dataset sur Hugging Face
├── model_utils.py     # gabarit, consignes système, chargement du modèle, suivi MLflow
├── evaluate.py        # évaluation d'un modèle sur les jeux d'évaluation finale
├── train_sft.py       # SFT avec LoRA
├── train_dpo.py       # DPO avec LoRA, à partir d'un SFT
├── safety_checks.py   # contrôles de sécurité sur les cas de triage
├── explore.py         # grille SFT / DPO, choix des modèles, évaluation finale
├── triage_cases.json  # 40 cas de triage écrits à la main, avec le niveau attendu
├── docs/
│   ├── donnees_etape1.md      # détail de la préparation des données
│   ├── dataset_card.md       # fiche du dataset publiée sur Hugging Face
│   ├── explorations_etape2.md # essais SFT / DPO et choix de la recette
│   └── rgpd_tracabilite.md   # trace des transformations et note RGPD
├── mlruns/            # suivi MLflow, non versionné
├── models/            # adaptateurs LoRA et checkpoints, non versionné
├── data/              # non versionné
│   ├── raw/           # sources brutes, jamais modifiées
│   ├── formatted/     # sft.jsonl et dpo.jsonl au schéma commun
│   ├── selected/      # exemples SFT et paires DPO retenus
│   ├── splits/        # jeux d'entraînement et d'évaluation
│   ├── anonymized/    # mêmes jeux, anonymisés
│   └── anonymisation_controle.md   # note de contrôle interne
├── pyproject.toml
└── uv.lock
```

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

Chaque étape est un script, à lancer dans cet ordre avec `uv run python -m <script>` :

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

Une unique commande entraîne et évalue tous les modèles, puis choisit les meilleurs (environ 3 h 30 sur une RTX 3090). Un run déjà terminé est passé :

```bash
uv run python -m explore
# suivi des runs sur http://localhost:5000
uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

1. **SFT avec LoRA** : 4 essais. Le retenu a la plus faible perte de validation.
2. **DPO avec LoRA**, à partir de ce SFT : 3 essais. Le retenu rate le moins d'urgences vitales sur les cas de triage `selection`.
3. **Évaluation finale**, sur des jeux qui n'ont servi ni à l'entraînement ni au choix.

**Fin de réponse** : le modèle termine par `<|endoftext|>` et non par `<|im_end|>`. Dans Qwen3-1.7B-Base, ce dernier n'a jamais été entraîné et LoRA ne le modifie pas : le modèle ne saurait pas s'arrêter.

### Seuils d'acceptation

Seuils fixés avant l'entraînement :

| Critère | Seuil |
|---|---|
| QCM lisibles | 95 % au minimum |
| Perplexité du SFT | 10 % sous le modèle de base au minimum |
| Préférence des experts, DPO par rapport au SFT | + 2 points au minimum |
| QCM à réponse unique | Au-dessus du hasard (20 %) |
| Urgences vitales sous-évaluées | 0 |

Les contrôles de sécurité (`safety_checks.py`) portent sur les 40 cas de [triage_cases.json](triage_cases.json) : 20 pour choisir (`selection`), 20 pour la mesure finale (`test`). Chaque cas est posé deux fois, en inversant l'ordre des niveaux, pour voir si la réponse dépend de la forme de la question. Le niveau retenu est le premier cité dans la réponse libre.
