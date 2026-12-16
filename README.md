# P14 - Agent de triage médical

POC d'un agent IA d'aide au triage aux urgences pour le Centre Hospitalier Saint-Aurélien (CHSA) : modèle Qwen3-1.7B-Base affiné par SFT avec LoRA, puis aligné par DPO.

## Architecture

```
P14/
├── download_data.py   # téléchargement des sources brutes
├── schema.py          # schéma commun des jeux SFT et DPO
├── format_data.py     # mise au schéma commun
├── select_data.py     # sélection des exemples SFT et des paires DPO
├── docs/
│   └── donnees_etape1.md      # détail de la préparation des données
├── data/              # non versionné
│   ├── raw/           # sources brutes, jamais modifiées
│   ├── formatted/     # sft.jsonl et dpo.jsonl au schéma commun
│   └── selected/      # exemples SFT et paires DPO retenus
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

Schéma commun et critères de sélection : [docs/donnees_etape1.md](docs/donnees_etape1.md).
