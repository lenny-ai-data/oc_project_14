---
license: cc-by-4.0
language:
- fr
- en
pretty_name: CHSA - triage médical bilingue
task_categories:
- text-generation
- question-answering
tags:
- medical
- sft
- dpo
size_categories:
- 1K<n<10K
configs:
- config_name: sft
  default: true
  data_files:
  - split: train
    path: data/sft_train.jsonl
  - split: validation
    path: data/sft_validation.jsonl
  - split: test
    path: data/sft_test.jsonl
- config_name: dpo
  data_files:
  - split: train
    path: data/dpo_train.jsonl
  - split: validation
    path: data/dpo_validation.jsonl
  - split: test
    path: data/dpo_test.jsonl
- config_name: eval_clinical
  data_files:
  - split: test
    path: data/eval_clinical.jsonl
- config_name: eval_preferences
  data_files:
  - split: test
    path: data/eval_preferences.jsonl
---

# CHSA - triage médical bilingue

Jeu de données du POC d'agent d'aide au triage aux urgences du Centre Hospitalier Saint-Aurélien (CHSA, établissement fictif d'un projet de formation OpenClassrooms). Il sert à affiner Qwen3-1.7B-Base par SFT avec LoRA, puis à l'aligner par DPO.

Il ne contient aucune donnée du CHSA. Ce sont des extraits de 4 jeux médicaux publics, sélectionnés, découpés et anonymisés.

## Utilisation

```python
from datasets import load_dataset

sft = load_dataset("lenny-ai-data/chsa-triage-medical-bilingue", "sft")
dpo = load_dataset("lenny-ai-data/chsa-triage-medical-bilingue", "dpo")
```

Les formats suivent les conventions de TRL : `prompt` / `completion` pour le SFT, `prompt` / `chosen` / `rejected` pour le DPO.

## Contenu

| Configuration | Découpage | Exemples | Contenu |
|---|---|---|---|
| `sft` | train / validation / test | 4 250 / 251 / 499 | Moitié français (QCM d'examens de médecine et de pharmacie), moitié anglais (questions-réponses du NIH) |
| `dpo` | train / validation / test | 2 550 / 150 / 300 | Paires réponse préférée / rejetée, en anglais |
| `eval_clinical` | test | 500 | QCM sur cas clinique, notés automatiquement (bonnes lettres) |
| `eval_preferences` | test | 777 | Paires revues par des experts (Medical RewardBench) |

Le découpage 85 / 5 / 10 se fait par groupe (`group_id`) : un cas clinique ou une question ne se trouve que dans un seul jeu. Aucun groupe ni aucun prompt n'est commun à deux fichiers. Les jeux d'évaluation viennent des tests officiels des sources, jamais utilisés pour l'entraînement.

## Schéma

| Champ | Rôle |
|---|---|
| `prompt` | Question ou consigne |
| `completion` | Réponse attendue (SFT, `eval_clinical`) |
| `chosen`, `rejected` | Réponse préférée et réponse rejetée (DPO, `eval_preferences`) |
| `chosen_score`, `rejected_score` | Notes des deux réponses |
| `id` | Source, sous-ensemble et numéro de ligne dans le fichier source |
| `source`, `source_subset`, `source_split` | Origine de l'exemple et découpage officiel |
| `language` | `fr` ou `en` |
| `group_id` | Identique pour un même cas clinique ou une même question |
| `confidence` | `high` : correction d'examen ou site du NIH<br>`medium` : paire revue par des experts<br>`low` : paire notée par GPT-4 |
| `has_clinical_case` | La question s'appuie sur un cas clinique (`null` : inconnu) |
| `symptoms`, `medical_history`, `vital_signs` | Symptômes, antécédents, constantes (`null` : pas encore extraits) |

## Licence et attributions

Ce jeu est publié sous licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Il est dérivé des sources suivantes, dont les licences sont toutes permissives :

| Source | Auteurs | Licence d'origine | Révision |
|---|---|---|---|
| [MediQAl](https://huggingface.co/datasets/ANR-MALADES/MediQAl) | Bazoge (2026), ANR-MALADES | CC BY 4.0 | `5af3494` |
| [FrenchMedMCQA](https://huggingface.co/datasets/nthngdy/frenchmedmcqa) | Labrak et al. (2023) | Apache 2.0 (1) | `6195120` |
| [MedQuAD](https://huggingface.co/datasets/keivalya/MedQuad-MedicalQnADataset) | Ben Abacha et Demner-Fushman (2019) | CC BY 4.0 (2) | `5b0961f` |
| [UltraMedical-Preference](https://huggingface.co/datasets/TsinghuaC3I/UltraMedical-Preference) | Zhang et al. (2024), TsinghuaC3I | MIT | `761eb79` |

Deux copies utilisées ne déclarent pas de licence. Celle indiquée est celle du jeu d'origine :

1. [qanastek/frenchmedmcqa](https://huggingface.co/datasets/qanastek/frenchmedmcqa)
2. [abachaa/MedQuAD](https://github.com/abachaa/MedQuAD)

**Modifications apportées aux sources :**
- Mise au format d'un schéma commun.
- Sélection de 5 000 exemples SFT et de 3 000 paires DPO.
- Découpage par groupe.
- Anonymisation avec Presidio.

## Anonymisation

Les noms de personnes (`PERSON`) sont masqués dans les conversations de patients (ChatDoctor, Medical-Instruct-120k). Les e-mails et les téléphones sont masqués partout. Chaque valeur est remplacée par une balise du type `<PERSON>`. Les dates, les durées et les âges sont conservés : ce sont des informations médicales utiles au triage.

Il y a eu 2 546 remplacements `PERSON`, 34 `PHONE_NUMBER` et 4 `EMAIL_ADDRESS`.

## Limites

- **Anonymisation imparfaite.** Sur un échantillon relu, 13 % seulement des remplacements `PERSON` sont de vrais noms : les autres sont des médicaments ou des sigles abîmés. Le rappel est de 10 / 12 occurrences de vrais noms. La protection des patients a été préférée à la qualité des termes médicaux. Le jeu est donc traité comme pouvant contenir des données personnelles résiduelles, d'où sa publication en dépôt privé.
- **Pas de données de triage.** Aucune source ne donne de niveau de priorité, donc ce jeu n'apprend pas à trier.
- **QCM sans explication.** Les réponses françaises sont des lettres et des options, sans justification.
- **Préférences notées par GPT-4.** Les paires DPO d'entraînement reflètent le jugement de GPT-4, pas celui de médecins. Les réponses d'UltraMedical ont été générées par des modèles tiers, dont les conditions d'utilisation sont à vérifier avant tout usage commercial.
- **DPO en anglais seulement**, alors que le CHSA est francophone.
- **Usage.** Recherche et formation uniquement : ce jeu ne doit pas servir à poser un diagnostic.
