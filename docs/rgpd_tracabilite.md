# Traçabilité des données et note RGPD

Projet P14, POC d'agent de triage médical pour le CHSA. Ce document trace chaque transformation du dataset (livrable 1) et justifie le traitement au regard du RGPD. Version du 2027-01-01.

## 1. Trace des transformations

### Chaîne de traitement

Chaque étape est un script lancé avec `uv run python -m dataset.<script>`. Elle lit le dossier de l'étape précédente et n'écrit que dans le sien : les sources brutes ne sont jamais modifiées.

| # | Script | Entrée | Sortie | Transformation | Effectifs |
|---|---|---|---|---|---|
| 1 | `download_data` | Hugging Face | `data/raw/` | Téléchargement des 4 sources à une révision figée | 32 603 + 1 080 + 16 407 lignes SFT<br>112 362 paires DPO |
| 2 | `format_data` | `data/raw/` | `data/formatted/` | Mise au schéma commun, sans filtrer d'exemple : nettoyage des espaces, sauts de ligne et guillemets doublés<br>QCM réécrits avec leurs options<br>Calcul du `group_id` | 50 090 exemples SFT<br>112 362 paires DPO |
| 3 | `select_data` | `data/formatted/` | `data/selected/` | Mise de côté des tests officiels et de leurs groupes<br>Filtres de qualité<br>Tirage (graine 42) | 5 000 exemples SFT (2 500 FR, 2 500 EN)<br>3 000 paires DPO |
| 4 | `split_data` | `data/selected/`, `data/formatted/` | `data/splits/` | Découpage 85 / 5 / 10 par groupe (graine 42)<br>Jeux d'évaluation tirés des tests officiels | 8 fichiers, 9 277 lignes |
| 5 | `anonymize_data` | `data/splits/` | `data/anonymized/` | Anonymisation avec Presidio, stratégie `replace` | 2 546 noms, 34 téléphones, 4 e-mails remplacés |

Le détail de chaque étape (critères, filtres, effectifs après chaque filtre, choix d'anonymisation) est dans [donnees_etape1.md](donnees_etape1.md). Les scripts affichent les effectifs restants après chaque filtre.

### Reproductibilité

- **Sources figées** : chaque source est téléchargée à une révision précise, inscrite dans `dataset/download_data.py`.

  | Source | Révision |
  |---|---|
  | `ANR-MALADES/MediQAl` | `5af34948a74c7b8807c476204a21149ffb00ea2c` |
  | `nthngdy/frenchmedmcqa` | `6195120803580d171cbf2172c0beac03f21d14fb` |
  | `keivalya/MedQuad-MedicalQnADataset` | `5b0961fbaa6d7f9c344c5d59c29943fb900c2eca` |
  | `TsinghuaC3I/UltraMedical-Preference` | `761eb7935310ba662a96d93c5af342e5269d5759` |

- **Tirages figés** : tous les tirages utilisent la graine 42.
- **Environnement figé** : les versions des bibliothèques et des modèles spaCy sont verrouillées dans `uv.lock`.
- **Vérifié** : deux exécutions de la chaîne donnent des fichiers identiques, octet pour octet.

### Traçabilité ligne par ligne

Chaque exemple garde un `id` de la forme `<source>-<sous-ensemble>-<découpage>-<numéro de ligne>`, par exemple `mediqal-mcqu-train-123` ou `ultramedical_preference-train-108027`. Il renvoie à la ligne exacte du fichier brut. Les champs `source`, `source_subset`, `source_split` et `confidence` disent d'où vient l'exemple et quel crédit lui accorder. Toute ligne du dataset publié peut être retrouvée dans sa source et comparée à son état d'origine.

### Empreintes des fichiers publiés

Les empreintes sha256 identifient la version exacte du dataset qui sert à l'entraînement. Relancer la chaîne doit redonner les mêmes.

| Fichier (`data/anonymized/`) | Lignes | sha256 |
|---|---|---|
| `sft_train.jsonl` | 4 250 | `ce1f6e407dc71b3c288697879321e824719b77f0ffc46d669145a2aa20f6b929` |
| `sft_validation.jsonl` | 251 | `c98eaa17a524dc06e7009a810adf2aa7f3d246ec0dc042885f6ad1cd669d315a` |
| `sft_test.jsonl` | 499 | `e3ac18a5bd61a413ef2dbaeb89aa80bf051e71f4815d5fa098284bb35b100108` |
| `dpo_train.jsonl` | 2 550 | `1affe3cf36a582d7d74b587ac1ee1bf4e059b7e37d337b752b9a685ba05952ff` |
| `dpo_validation.jsonl` | 150 | `cff69d1f972cca0b650d38b8f5d68247cf1acadaa85a51ef98d5f86b5d72bb8e` |
| `dpo_test.jsonl` | 300 | `d99b7a9b2ba6829e684a7aa4ec53cb56af61a9619b6b56aa9e9019517a7c8791` |
| `eval_clinical.jsonl` | 500 | `8a7b1a8c6de4666688bd7bb1395cb993bf3c03522b3362d67f10bfa85b553457` |
| `eval_preferences.jsonl` | 777 | `5af0aab803328008f24350126be8b6410b0b2d9e0ca3d26f3dcbd9ff13e99388` |

## 2. Note RGPD

### Nature des données

- **Données de santé.** Questions médicales, cas cliniques, traitements : ce sont des données de santé, une catégorie particulière au sens de l'article 9 du RGPD dès qu'elles se rapportent à une personne identifiable.
- **Aucune donnée du CHSA.** Le dataset ne contient aucune donnée de patient de l'hôpital. Il est construit uniquement à partir de 4 jeux publics, sous licence ouverte (CC BY 4.0, Apache 2.0, MIT).
- **Des personnes réelles dans une seule partie des sources :**

  | Source | Personnes concernées |
  |---|---|
  | MediQAl, FrenchMedMCQA | Sujets d'examen : patients fictifs, souvent déjà pseudonymisés (« Madame X ») |
  | MedQuAD | Pages d'information du NIH : aucune personne |
  | UltraMedical, QCM, manuels, articles | Aucun patient, quelques auteurs d'articles, déjà publics |
  | UltraMedical, conversations (ChatDoctor, Medical-Instruct-120k) | Questions de vrais patients publiées sur des sites de consultation en ligne : prénoms, noms, âges, villes, signatures, quelques e-mails et téléphones |

Les conversations sont la seule source de risque. Elles représentent 1 461 lignes sur 9 277, toutes dans les jeux DPO et `eval_preferences`.

### Finalité et minimisation

- **Finalité.** Entraîner et évaluer un prototype d'aide au triage. Les données ne servent à aucune décision sur une personne.
- **Minimisation.** On ne garde que les champs utiles à l'entraînement : le texte de la question et des réponses, et des métadonnées sur l'origine de l'exemple. Aucun identifiant d'utilisateur, aucune date de consultation, aucune métadonnée de plateforme n'est conservé.
- **Volume limité.** 9 277 lignes, sur 162 452 disponibles après mise au format.

### Anonymisation

L'anonymisation est faite avec Presidio : un moteur d'analyse, avec un modèle spaCy par langue (`fr_core_news_md`, `en_core_web_md`), et un moteur d'anonymisation. Le détail des choix est dans [donnees_etape1.md](donnees_etape1.md#anonymisation).

- **Ce qui est masqué.** Les noms de personnes dans les conversations, ainsi que les e-mails et les téléphones partout. Ce sont les identifiants directs.
- **Ce qui est conservé.** Les dates, durées et âges, qui sont des informations cliniques utiles au triage. Les organisations, et les lieux : une ville seule n'identifie personne une fois le nom retiré.
- **Stratégie retenue : `replace`.** La valeur est remplacée par son type (`<PERSON>`), sans possibilité de retour en arrière. Les stratégies `hash` et `encrypt` ont été écartées : ce sont des pseudonymisations, et le RGPD considère toujours des données pseudonymisées comme personnelles.

### Risque résiduel

Le contrôle qualité a mesuré :

- **Rappel.** Sur 50 conversations relues, 10 occurrences de vrais noms sur 12 sont masquées. Il reste donc des prénoms isolés : un prénom en minuscules en signature, ou un prénom repris dans la réponse générée.
- **Précision.** Sur 100 remplacements relus, 13 sont de vrais noms. Les autres effacent des termes médicaux (médicaments, examens).

L'anonymisation n'est donc pas parfaite. Le RGPD ne considère des données comme anonymes que si la réidentification est raisonnablement impossible (considérant 26). Par prudence, le dataset est traité comme contenant encore des données personnelles résiduelles, d'où les mesures suivantes :

- **Pour le POC, la protection des patients l'emporte** sur la qualité des termes médicaux. Le risque restant est faible : des prénoms isolés, issus de questions que leurs auteurs ont eux-mêmes publiées en ligne et déjà présentes dans les jeux sources publics.
- **Publication en dépôt privé.** Le dataset est publié dans un dépôt privé sur Hugging Face, pas en accès libre.
- **Note de contrôle interne non publiée.** La note `data/anonymisation_controle.md` montre les valeurs d'origine. Elle n'est pas versionnée et reste sur la workstation locale.

### Durée de conservation

Les données sont conservées le temps du POC et de son évaluation. Les sources brutes et les fichiers intermédiaires (`data/`) restent sur la workstation locale, hors dépôt Git, et sont supprimés à la fin du projet. Ils peuvent être régénérés à tout moment depuis les sources publiques.

### Avant un passage en production

Un déploiement au CHSA traiterait cette fois de vraies données de patients de l'hôpital. Il faudrait alors :

- **Une analyse d'impact (AIPD).** Elle est obligatoire pour un traitement de données de santé à grande échelle, et se mène avec le délégué à la protection des données de l'hôpital.
- **Un hébergement certifié HDS.** En France, les données de santé doivent être hébergées par un Hébergeur de Données de Santé certifié. La démonstration sur Google Cloud Run n'utilise aucune donnée réelle. En production, il faudrait une offre certifiée HDS.
- **Une base légale et l'information des patients.** Pour une aide au triage, c'est la mission de soin de l'établissement, avec l'information des patients et le droit d'opposition prévus.
- **Une meilleure anonymisation des données d'entraînement.** Un détecteur d'entités entraîné sur des textes médicaux, une liste de médicaments à protéger et une relecture humaine sur un échantillon plus large.
- **La traçabilité des accès et des interactions.** Qui consulte quoi, et quand. L'agent garde déjà une trace de chaque interaction.
