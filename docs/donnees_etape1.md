# Étape 1 : préparation des données

Détail de la préparation du dataset : sélection, découpage, anonymisation et publication. Les sources et les commandes sont résumées dans le [README](../README.md), la trace des transformations et la note RGPD dans [rgpd_tracabilite.md](rgpd_tracabilite.md).

## Schéma commun

```bash
uv run python -m dataset.format_data
```

Les sources sont mises au même schéma, sans filtrer d'exemple. Le jeu SFT (`prompt`, `completion`) réunit MediQAl, FrenchMedMCQA et MedQuAD : 50 090 exemples. Le jeu DPO (`prompt`, `chosen`, `rejected`, `chosen_score`, `rejected_score`) vient d'UltraMedical-Preference : 112 362 paires.

Les champs sont décrits dans la [fiche du dataset](dataset_card.md#schéma). Le `group_id` est identique pour un même cas clinique ou une même question : ces exemples doivent rester dans le même découpage. Pour `symptoms`, `medical_history` et `vital_signs`, `null` veut dire « pas encore extraits » et `[]` « rien de mentionné ».

## Sélection

Retenir 5 000 exemples SFT et 3 000 paires DPO (tirage reproductible, graine 42) :

```bash
uv run python -m dataset.select_data
```

Les jeux de test officiels de MediQAl, FrenchMedMCQA et UltraMedical-Preference sont réservés à l'évaluation. Aucun exemple n'est retenu si son groupe (`group_id`) y apparaît. Le script affiche le nombre d'exemples restants après chaque filtre.

| Jeu | Critères | Retenus |
|---|---|---|
| SFT français | MediQAl et FrenchMedMCQA<br>Un seul exemple par prompt<br>Toutes les questions sur cas clinique (1 779, 380 cas), complétées au hasard par des questions sans cas | 2 500 |
| SFT anglais | MedQuAD<br>Une réponse par question<br>Réponses de 2 000 caractères au plus<br>Sans les listes de symptômes HPO<br>Sans les questions de recherche, de fréquence et de génétique<br>Tirage au hasard | 2 500 |
| DPO | UltraMedical-Preference<br>Prompts absents du corpus SFT<br>Réponse préférée notée 4 ou plus, avec 2 points d'écart au moins<br>Prompt et réponse de 4 000 caractères au plus<br>Une paire par prompt<br>Toutes les paires ChatDoctor (1 211), complétées au hasard | 3 000 |

## Découpage et évaluation

```bash
uv run python -m dataset.split_data
```

La sélection est découpée en 85 / 5 / 10, par groupe : un cas clinique ou une question ne se trouve que dans un seul jeu. Le SFT est découpé langue par langue pour garder autant de français que d'anglais dans chaque jeu. Les jeux d'évaluation viennent des tests officiels mis de côté à la sélection.

| Fichier | Contenu | Exemples |
|---|---|---|
| `sft_train`, `sft_validation`, `sft_test` | Sélection SFT, moitié français, moitié anglais | 4 250 / 251 / 499 |
| `dpo_train`, `dpo_validation`, `dpo_test` | Sélection DPO | 2 550 / 150 / 300 |
| `eval_clinical` | QCM sur cas clinique des tests de MediQAl, notés automatiquement (bonnes lettres) | 500 |
| `eval_preferences` | Paires du test d'UltraMedical-Preference revues par des experts | 777 |

Aucun groupe ni aucun prompt n'est commun à deux fichiers. Le test garde 10 % plutôt que 5 % : sur 500 exemples, un taux de bonnes réponses est connu à ± 4,4 points (± 6 sur 250), au prix de 250 exemples d'entraînement.

## Anonymisation

```bash
uv run python -m dataset.anonymize_data
```

Le script passe tous les fichiers de `data/splits/` dans [Presidio](https://microsoft.github.io/presidio/), avec un modèle spaCy par langue (`fr_core_news_md`, `en_core_web_md`). Il écrit les jeux anonymisés dans `data/anonymized/` et une note de contrôle interne, `data/anonymisation_controle.md`. Durée : environ 4 minutes.

### Périmètre

Le masquage vise les informations qui identifient directement une personne réelle.

| Source | Contenu | Entités masquées |
|---|---|---|
| UltraMedical, conversations (ChatDoctor, Medical-Instruct-120k) | Messages de vrais patients : prénoms, noms, signatures, e-mails, téléphones | `PERSON`, `EMAIL_ADDRESS`, `PHONE_NUMBER` |
| MediQAl, FrenchMedMCQA | Sujets d'examen, patients fictifs souvent déjà pseudonymisés (« Madame X ») | `EMAIL_ADDRESS`, `PHONE_NUMBER` |
| MedQuAD | Pages institutionnelles du NIH, sans patient | `EMAIL_ADDRESS`, `PHONE_NUMBER` |
| UltraMedical, autres sous-ensembles | QCM, manuels, résumés d'articles | `EMAIL_ADDRESS`, `PHONE_NUMBER` |

Les noms ne sont masqués que dans les conversations. Ailleurs, les détections `PERSON` sont des éponymes et des termes médicaux, et les masquer détruit les données : une option de QCM « E. Alginates » devient `<PERSON>`, lettre comprise, ce qui casse la notation de `eval_clinical`. Une question de MedQuAD « What are the treatments for Lemierre syndrome? » perd son sujet.

### Entités retenues et écartées

Une première passe avec tous les détecteurs de Presidio a produit 70 763 détections sur les fichiers découpés :

| Entité | Détections | Décision | Raison |
|---|---|---|---|
| `PERSON` | 18 020 | Masquée dans les conversations | Le nom est l'identifiant le plus direct d'un patient |
| `EMAIL_ADDRESS` | 4 | Masquée | Identifiant direct |
| `PHONE_NUMBER` | 55 | Masquée à partir de 9 chiffres, sans « / » | Identifiant direct. Le filtre écarte les faux numéros comme « 1/640 » ou une tension « 164/90 » |
| `DATE_TIME` | 12 417 | Conservée | Durées et âges (« depuis 3 jours », « 54 ans ») : une information médicale utile au triage |
| `ORGANIZATION` | 27 808 | Conservée | Non pertinente ici : sigles, médicaments, institutions publiques |
| `LOCATION` | 6 491 | Conservée | Pas critique : surtout des sigles (TA, ECG). Une ville seule n'identifie personne une fois le nom retiré |
| Autres (`NRP`, `URL`, identifiants américains…) | 5 968 | Conservées | Bruit : phrases collées prises pour des URL (« pendant.So »), faux permis de conduire américains |

### Stratégies de masquage comparées

Presidio propose plusieurs opérateurs. Sur une phrase inventée, avec les entités `PERSON`, `PHONE_NUMBER` et `EMAIL_ADDRESS` :

| Stratégie | Résultat |
|---|---|
| Texte d'origine | Hi doctor, my name is John Smith, I have taken Lasix for 3 days. Call me at +1 202 555 0143 or john.smith@mail.com. |
| `replace` (retenue) | Hi doctor, my name is `<PERSON>`, I have taken `<PERSON>` for 3 days. Call me at `<PHONE_NUMBER>` or `<EMAIL_ADDRESS>`. |
| `mask` | Hi doctor, my name is \*\*\*\*\*\*\*\*\*\*, I have taken \*\*\*\*\* for 3 days. Call me at \*\*\*… or \*\*\*… |
| `redact` | Hi doctor, my name is , I have taken  for 3 days. Call me at  or . |
| `hash` | Hi doctor, my name is b64591da…, I have taken c6c75a9f… for 3 days. Call me at e2e36cda… or ad3eca28… |

`replace` est retenue car la phrase reste lisible et le type d'entité visible, ce qui sert à l'entraînement. `mask` laisse deviner la longueur des valeurs, `redact` casse les phrases. `hash` et `encrypt` sont des pseudonymisations, pas des anonymisations : une empreinte de prénom se retrouve par dictionnaire, un chiffrement s'inverse avec la clé, et le RGPD considère toujours ces données comme personnelles. La phrase montre aussi la limite de Presidio : « Lasix », un médicament, est pris pour une personne.

### Résultat

| Entité | Remplacements |
|---|---|
| `PERSON` | 2 546, tous dans les conversations (805 conversations sur 1 461) |
| `PHONE_NUMBER` | 34, surtout des lignes d'aide et des hôpitaux cités par les réponses |
| `EMAIL_ADDRESS` | 4 |

### Contrôle de qualité

- **Précision** : sur 100 remplacements `PERSON` tirés au hasard et relus, 13 sont de vrais noms et 87 des termes médicaux (médicaments comme Clomid ou Leptaden, examens comme SGPT, sigles, fautes de frappe).
- **Rappel** : sur 50 conversations relues (question et début de la réponse préférée), 10 des 12 occurrences de vrais noms sont masquées. Les 2 oubliées : un prénom en minuscules en signature, et un prénom masqué dans la question mais repris par la réponse générée.
- **Exemples** : la note de contrôle `data/anonymisation_controle.md` présente le bilan par fichier et 50 remplacements tirés au hasard, valeur d'origine en clair et extrait après remplacement. Ce document interne contient des noms de patients. Il n'est donc ni versionné ni publié avec le dataset, et se régénère avec le script.

### Arbitrage et limite

Pour ce POC, la protection des patients passe avant les termes médicaux abîmés. Environ 2 200 termes médicaux sont remplacés à tort, mais uniquement dans les paires DPO issues des conversations, et sur la réponse préférée comme sur la réponse rejetée. Les sources sont déjà publiques, ce passage ajoute une protection. Avant une mise en production, il faudrait un détecteur d'entités entraîné sur des textes médicaux, une liste de médicaments à protéger et une relecture humaine sur un échantillon plus large.

## Publication

```bash
uv run python -m dataset.publish_data
```

Le script envoie les 8 fichiers de `data/anonymized/` et la fiche [dataset_card.md](dataset_card.md) dans un dépôt Hugging Face privé, en un seul commit : [lenny-ai-data/chsa-triage-medical-bilingue](https://huggingface.co/datasets/lenny-ai-data/chsa-triage-medical-bilingue). La note de contrôle interne n'est jamais envoyée. Il faut être connecté à Hugging Face avec un jeton en écriture (`hf auth login`).

Le dataset est publié sous licence CC BY 4.0, la plus exigeante des licences des sources (CC BY 4.0, Apache 2.0, MIT, aucune en partage à l'identique). La fiche cite chaque source et liste les modifications apportées. Il se charge en 4 configurations :

```python
from datasets import load_dataset

sft = load_dataset("lenny-ai-data/chsa-triage-medical-bilingue", "sft")  # ou dpo, eval_clinical, eval_preferences
```
