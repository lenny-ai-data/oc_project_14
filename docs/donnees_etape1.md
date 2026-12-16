# Étape 1 : préparation des données

Détail de la préparation du dataset : schéma commun et sélection. Les sources et les commandes sont résumées dans le [README](../README.md).

## Schéma commun

```bash
uv run python -m format_data
```

Les sources sont mises au même schéma, sans filtrer d'exemple. Le jeu SFT (`prompt`, `completion`) réunit MediQAl, FrenchMedMCQA et MedQuAD : 50 090 exemples. Le jeu DPO (`prompt`, `chosen`, `rejected`, `chosen_score`, `rejected_score`) vient d'UltraMedical-Preference : 112 362 paires.

Le `group_id` est identique pour un même cas clinique ou une même question : ces exemples doivent rester dans le même découpage. Pour `symptoms`, `medical_history` et `vital_signs`, `null` veut dire « pas encore extraits » et `[]` « rien de mentionné ».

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

## Sélection

Retenir 5 000 exemples SFT et 3 000 paires DPO (tirage reproductible, graine 42) :

```bash
uv run python -m select_data
```

Les jeux de test officiels de MediQAl, FrenchMedMCQA et UltraMedical-Preference sont réservés à l'évaluation. Aucun exemple n'est retenu si son groupe (`group_id`) y apparaît. Le script affiche le nombre d'exemples restants après chaque filtre.

| Jeu | Critères | Retenus |
|---|---|---|
| SFT français | MediQAl et FrenchMedMCQA<br>Un seul exemple par prompt<br>Toutes les questions sur cas clinique (1 779, 380 cas), complétées au hasard par des questions sans cas | 2 500 |
| SFT anglais | MedQuAD<br>Une réponse par question<br>Réponses de 2 000 caractères au plus<br>Sans les listes de symptômes HPO<br>Sans les questions de recherche, de fréquence et de génétique<br>Tirage au hasard | 2 500 |
| DPO | UltraMedical-Preference<br>Prompts absents du corpus SFT<br>Réponse préférée notée 4 ou plus, avec 2 points d'écart au moins<br>Prompt et réponse de 4 000 caractères au plus<br>Une paire par prompt<br>Toutes les paires ChatDoctor (1 211), complétées au hasard | 3 000 |
