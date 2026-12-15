# Étape 1 : préparation des données

Détail de la préparation du dataset : schéma commun. Les sources et les commandes sont résumées dans le [README](../README.md).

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
