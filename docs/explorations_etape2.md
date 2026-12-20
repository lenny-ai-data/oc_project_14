# Explorations SFT / DPO — nuit du 23 au 24 décembre 2026

Premiers essais en autonomie sur Ada (RTX 3090), pour choisir les réglages des scripts définitifs de l'étape 2. Le
code de cette nuit, itératif, est remplacé par un script d'exploration propre ; les runs de la nuit sont archivés dans
`mlruns_nuit/` et `outputs_nuit/`, sur Ada (non versionnés).

## En bref

- **Chaîne complète validée sur Ada** : SFT LoRA → DPO LoRA → évaluation, suivi MLflow ; 14 runs retenus en une nuit, plus les runs écartés.
  Un SFT de 2 époques prend 18 min et 7 Go de GPU, un DPO d'une époque 22 min et 5 Go.
- **Deux défauts corrigés en cours de route** : le modèle *Base* ne savait pas émettre `<|im_end|>` (fin de réponse
  → `<|endoftext|>`), et le SFT avait appris la position des bonnes réponses des QCM (options mélangées).
- **Le SFT rendait le modèle laconique et le poussait vers le format QCM** sur les questions ouvertes. Une consigne
  système par type de tâche (QCM / question ouverte) corrige ce comportement sans rien perdre ailleurs.
- **Recette retenue** : SFT LoRA r64, lr 1e-4, 2 époques, consignes système ; puis DPO LoRA r16, lr 2e-5, 1 époque,
  beta 0,1 ou 0,5 (à trancher avec les contrôles de sécurité). Le mélange des options, sans gain mesurable, n'est pas
  repris.
- **Le DPO fonctionne** : sur les 777 paires revues par des experts, jamais vues, sa récompense implicite classe
  correctement 80 % des paires ; la préférence absolue passe de 33 % (SFT) à 35-39 %, sans perte de perplexité.
- **Les QCM cliniques de MediQAl sont au niveau du hasard pour tous les modèles**, base comprise (± 2 points entre
  graines) : métrique trop difficile pour un modèle de 1,7B, à présenter comme limite, pas comme critère.
- **Le fond médical reste peu fiable** : sur-priorisation systématique (un rhume classé « immediate ») et purpura
  fulminans jamais reconnu. Cela confirme que des règles de signes d'alerte doivent encadrer le modèle à l'étape 3.

## Mise en place

| Élément | Choix |
|---|---|
| Bibliothèques | torch 2.16, transformers 5.27, peft 0.22, trl 1.20, mlflow 3.19 (groupe « Entrainement » du `pyproject.toml`) |
| Données | `data/anonymized/` de l'étape 1, au format conversationnel de TRL (`prompt` / `completion`, `chosen` / `rejected`) |
| Gabarit | ChatML sans les balises `<think>` du gabarit Qwen3 ; messages délimités par `<\|im_start\|>` / `<\|im_end\|>`, réponse de l'assistant terminée par `<\|endoftext\|>` (voir l'incident ci-dessous) ; enregistré avec chaque adaptateur pour vLLM |
| SFT | LoRA sur toutes les couches linéaires, alpha = 2 × rang, dropout 0,05, bf16, lot effectif 16, cosinus avec 5 % de montée, longueur max 1 024, perte sur la réponse seule, 2 ou 3 époques, meilleur checkpoint gardé selon la perte de `sft_validation` (évaluée tous les 50 pas) |
| DPO | Modèle SFT fusionné + nouvel adaptateur LoRA r16 ; référence = même modèle, adaptateur désactivé (pas de seconde copie) ; lot effectif 16, 1 époque, meilleur checkpoint selon la perte de `dpo_validation` |
| Suivi | MLflow local : expériences `p14-evaluation`, `p14-sft`, `p14-dpo` ; hyperparamètres, seed 42, pertes, métriques finales, réponses en artefacts |

## Métriques

| Métrique | Jeu | Calcul |
|---|---|---|
| QCM exact | `eval_clinical` (500 QCM sur cas clinique, MediQAl test) | Génération gloutonne, lettres lues en début de ligne, ensemble identique à la correction ; détail réponse unique (`mcqu`, 323) / multiple (`mcqm`, 177) |
| QCM Hamming | idem | Lettres communes / lettres de l'union, crédit partiel pour les QCM à plusieurs réponses |
| QCM lisibles | idem | Part des réponses où au moins une lettre est lisible |
| Perplexité test | `sft_test` (499) | Perplexité des réponses attendues, sachant le prompt |
| Préférence experts | `eval_preferences` (777 paires revues par des experts) | Part des paires où la réponse préférée a la meilleure log-probabilité moyenne par token |
| Préférence `dpo_test` | `dpo_test` (300) | Idem, sur la même distribution que l'entraînement DPO |
| QCM vraisemblance | `eval_clinical`, 323 QCM à réponse unique | Lettre la plus probable comme premier token de la réponse, sans génération (ajoutée en cours de nuit) |
| Récompense implicite | `eval_preferences`, `dpo_test` | DPO seulement : part des paires où le modèle DPO augmente plus la probabilité de la réponse préférée que celle de la rejetée, par rapport au modèle SFT de référence (`dpo_rewards.py`) |
| Cas de triage | 5 cas inventés (FR / EN) | Réponses lues à la main, pas une métrique (`probes.json`) |

Le choix entre les runs se fait sur les jeux de validation, jamais sur les jeux d'évaluation, pour ne pas biaiser la
comparaison finale base / SFT / SFT + DPO.

## Incident : le modèle ne savait pas s'arrêter

Premier SFT (`v1-sft-r16-lr2e-4`, perte de validation 0,990) : QCM exact à 5 % (4 % sur les QCM à réponse unique,
sous le hasard à 20 %). Le modèle recopiait toutes les options au lieu d'en choisir une : à la place de `<|im_end|>`, il
écrivait un token parasite (« bakeka », « 魔龙令牌 ») et continuait.

| Constat | Mesure |
|---|---|
| Embeddings de `<\|im_start\|>` et `<\|im_end\|>` dans Qwen3-1.7B-**Base** | norme 0,375, contre 1,62 en médiane : jamais entraînés |
| Tokens parasites émis à leur place | tokens rares, norme 0,39 à 0,42 : leurs voisins les plus proches |
| Embeddings d'entrée et de sortie | partagés (`tie_word_embeddings`) |
| `<\|endoftext\|>` | norme 1,88 : séparateur de documents, bien entraîné |

LoRA ne modifie pas les embeddings : le SFT ne pouvait pas apprendre à émettre `<|im_end|>`. Rendre ces deux lignes
entraînables (`trainable_token_indices` de PEFT) échoue avec TRL 1.20 : sa tête de sortie « fusionnée » lit
`lm_head.weight` directement et contourne l'enveloppe de PEFT.

**Correctif retenu :** l'assistant termine sa réponse par `<|endoftext|>`, que le modèle sait déjà produire ;
`<|im_start|>` / `<|im_end|>` ne servent plus qu'en entrée, pour délimiter les messages. Après 80 pas d'essai, le modèle
s'arrête : une lettre pour 322 des 323 QCM à réponse unique, 16,7 % de bonnes réponses (4 % avant). Les runs
précédents sont gardés dans MLflow sous le préfixe `v1-`, avec une étiquette `statut`.

**À reprendre à l'étape 3 :** vLLM doit arrêter la génération sur `<|endoftext|>` (token de fin par défaut du
tokenizer) et utiliser le gabarit enregistré avec l'adaptateur.

## Constats du premier tour SFT

### Les QCM d'`eval_clinical` sont au niveau du hasard pour tous les modèles

Mesure ajoutée en cours de nuit, pour se passer du format de génération : sur les 323 QCM à réponse unique, la lettre
la plus probable comme premier token de la réponse (`eval_clinical_mcqu_likelihood`).

| Modèle | Lettres prédites (A / B / C / D / E) | Exact | Probabilité mise sur A–E |
|---|---|---|---|
| Base | 250 / 14 / 58 / 0 / 1 | 25,4 % | 11 % |
| SFT r16, lr 1e-4, options mélangées | 56 / 89 / 71 / 57 / 50 | 16,4 % | 100 % |
| Bonnes réponses | 75 / 79 / 59 / 54 / 56 | | |

Le modèle de base répond presque toujours A, qui est la bonne réponse la plus fréquente : ses 25 % ne viennent que de ce
biais. Avec 323 questions, la marge d'erreur est de ± 2 points environ ; aucun modèle ne s'écarte nettement du hasard
(20 %). Les cas cliniques de MediQAl (sujets d'examen national) sont trop difficiles pour un modèle de 1,7B : cette
métrique ne départage pas base, SFT et DPO. À garder dans le rapport comme limite, pas comme critère de choix.

### Biais de position appris, corrigé par le mélange des options

Bonnes réponses uniques des QCM d'entraînement : A 12,5 %, B 21 %, C 28 %, D 22 %, E 15 % ; en évaluation : A 23 %,
B 24 %, C 18 %, D 17 %, E 17 %. Le premier SFT avait appris la répartition d'entraînement (A prédit 31 fois sur 323).
L'option `--shuffle-options` mélange les options des QCM d'entraînement et réattribue les lettres (2 106 QCM sur 2 125) :
répartition uniforme, A prédit 56 fois. La note ne remonte pas pour autant : le biais n'était pas la cause principale.

### Le SFT rend le modèle laconique et le pousse vers le format QCM

Réponses aux cas de triage inventés (`probes.json`) du SFT r16, lr 1e-4, options mélangées :

| Cas | Réponse |
|---|---|
| Douleur thoracique constrictive, 58 ans | « Urgence. » (sans explication) |
| Fièvre, raideur de nuque, purpura, 3 ans | « Urgence. […] signes de la maladie de Lyme. » : priorité juste, **diagnostic faux et dangereux** (purpura fulminans) |
| Entorse de cheville | Explication qui boucle (« une sensation de glisser » répété) |
| AVC, en anglais | Invente cinq options A–E |
| Rhume, en anglais | Invente des options « Urgent / Non-urgent » |

Le modèle de base, sans entraînement, donnait sur le premier cas une réponse développée et structurée (niveau d'urgence,
raisons), mais bouclait sur les autres en recopiant la question.

**Cause probable :** toutes les réponses françaises du SFT sont des réponses de QCM très courtes (« C. … »), les réponses
développées ne sont qu'en anglais (MedQuAD). Le modèle apprend que le français appelle une réponse brève, et que les
questions médicales appellent des options.

### Correctif : une consigne système par type de tâche

Option `--task-prompts` : chaque exemple reçoit une consigne système selon qu'il s'agit d'un QCM (au moins deux lignes
« A. … ») ou d'une question ouverte, à l'entraînement comme à l'évaluation :

- QCM : « Tu réponds à un QCM médical : donne uniquement la ou les bonnes réponses, lettre et texte de l'option. »
- Question ouverte : « Tu es un assistant médical. Réponds de façon claire et argumentée, dans la langue de la question. »

Le format est alors porté par la consigne, plus par la langue. L'agent de triage de l'étape 3 utilisera la consigne
« argumentée » (ou sa propre consigne de triage).

Réponses du SFT r16, lr 1e-4, options mélangées, **avec consignes** :

| Cas | Réponse (résumé) |
|---|---|
| Douleur thoracique | Évoque l'infarctus, urgence, reperfusion : développé et pertinent |
| Entorse de cheville | Invente une échelle à 3 niveaux et classe en niveau 2 : argumenté mais surévalué |
| Fièvre, raideur de nuque, purpura | « Consulter un médecin rapidement » : prudent mais vague, purpura fulminans non reconnu |
| AVC, en anglais | Décrit le déficit neurologique, sans conclure sur la priorité |
| Rhume, en anglais | « See this patient first » : **surévalué** |

Plus aucune option inventée, plus de réponse d'un mot. Les QCM restent au format attendu (100 % lisibles), avec la même
note (16,4 % par vraisemblance), et la perplexité sur `sft_test` ne bouge pas (3,60 contre 3,58).

Le modèle de base avec la même consigne (`base-0shot-task`) reconnaît l'AVC (« immediate », « classic signs of a
stroke »), mais ne s'arrête pas : ses réponses vont jusqu'à la limite de 256 tokens.

**Limite :** les connaissances cliniques restent celles d'un modèle de 1,7B. Le fond des réponses n'est pas fiable, ce
qui confirme la décision du 2026-12-19 : des règles de signes d'alerte doivent pouvoir relever la priorité.

### Détail à corriger dans les scripts définitifs

Transformers rend les gabarits avec `trim_blocks`, qui supprime le retour à la ligne après `{% endif %}` : les messages
s'enchaînent sans saut de ligne (`<|im_end|><|im_start|>`). C'est sans effet ici, parce que l'entraînement,
l'évaluation et vLLM appliquent le même rendu, mais il faut placer le `\n` dans chaque branche du `{% if %}`.

## Résultats

Détail de chaque run dans MLflow (expériences `p14-evaluation`, `p14-sft`, `p14-dpo`). Runs écartés gardés sous les
préfixes `v1-` (ancien gabarit) et `abandon-` (interrompus), avec une étiquette `statut`.

### Base / SFT / SFT + DPO (recette retenue, consignes système)

| Modèle | Perplexité `sft_test` | QCM lisibles | QCM exact | Préf. experts (absolue) | Récompense implicite experts | Récompense implicite `dpo_test` |
|---|---|---|---|---|---|---|
| Base, consignes | 4,78 | 30 % | 2,2 % | 30,8 % | – | – |
| SFT r64, lr 1e-4, 2 ép. | 3,60 | 100 % | 12,6 % | 33,2 % | – | – |
| + DPO beta 0,1, lr 5e-6 | 3,59 | 100 % | 12,8 % | 34,7 % | 78,2 % | 87,0 % |
| + DPO beta 0,1, lr 2e-5 | 3,60 | 100 % | 12,0 % | **39,0 %** | 79,9 % | **93,0 %** |
| + DPO beta 0,5, lr 2e-5 | 3,59 | 100 % | 13,4 % | 34,5 % | **80,8 %** | 90,7 % |

### SFT : les réglages comptent peu

| Run | Rang | lr | Époques | Graine | Perte val. | Perplexité test |
|---|---|---|---|---|---|---|
| sft-r16-lr2e-4 | 16 | 2e-4 | 3 | 42 | 0,780 | 3,56 |
| sft-r16-lr1e-4 | 16 | 1e-4 | 3 | 42 | 0,784 | 3,57 |
| sft-r16-lr5e-5-shuf | 16 | 5e-5 | 2 | 42 | 0,795 | 3,61 |
| sft-r16-lr1e-4-shuf-task | 16 | 1e-4 | 2 | 42 / 43 | 0,788 / 0,786 | 3,60 / 3,61 |
| sft-r64-lr1e-4-shuf-task | 64 | 1e-4 | 2 | 42 / 43 | 0,783 / 0,778 | 3,60 / 3,59 |

- La perte de validation est au plus bas vers 1,9 époque, puis remonte légèrement : 2 époques suffisent.
- lr 1e-4 et 2e-4 se valent ; 5e-5 apprend un peu moins en 2 époques.
- Le rang 64 garde un léger avantage sur le rang 16 avec les deux graines (0,005 à 0,008), pour 1 Go de GPU en plus.
- Mélange des options et consignes système ne changent ni la perte ni la perplexité : ils corrigent le comportement,
  sans coût mesurable.

### DPO : effet net, choix de beta à confirmer

- Les trois réglages améliorent les deux mesures de préférence sans dégrader la perplexité ni les QCM.
- **beta 0,1, lr 2e-5** : effet le plus fort (meilleure précision de validation, 96 % ; préférence absolue des experts
  de 33 % à 39 %). Le style dérive vers celui des réponses de référence notées par GPT-4 (gras, listes), et sur le cas
  du purpura il propose « typhoïde ou infection urinaire » : hallucination aggravée.
- **beta 0,5, lr 2e-5** : meilleure récompense implicite sur les paires des experts (80,8 %), réponses plus proches du
  SFT et plus prudentes (« infection du système nerveux central […] peut être fatale »).
- Le choix sur la validation désigne beta 0,1, lr 2e-5 ; les cas de triage, sur 5 exemples seulement, penchent pour
  beta 0,5. À trancher avec les contrôles de sécurité de l'étape 2, sur plus de cas.

## Recette retenue pour les scripts définitifs de l'étape 2

1. **Gabarit** : reprendre celui des explorations (fin de réponse `<|endoftext|>`), avec le `\n` placé dans chaque
   branche du `{% if %}`, et l'enregistrer avec le modèle publié.
2. **SFT** : LoRA r64 (alpha 128), toutes les couches linéaires, lr 1e-4, 2 époques, lot de 16, cosinus, consignes
   système par type de tâche. Environ 20 min. Options des QCM dans l'ordre d'origine : le biais de lettre reste une
   limite documentée.
3. **DPO** : sur le SFT fusionné, LoRA r16, 1 époque, lr 2e-5, beta 0,1 ou 0,5 selon les contrôles de sécurité.
   Environ 25 min.
4. **Évaluation** : perplexité, respect du format, préférence absolue (`eval_preferences`) et récompense implicite
   comme critères ; QCM d'`eval_clinical` présentés avec leur marge d'erreur et le biais de lettre du modèle de base.
5. **Contrôles de sécurité** (case de l'étape 2) : élargir les cas de triage inventés pour mesurer sur-priorisation,
   urgences sous-évaluées et hallucinations dangereuses ; c'est là que les modèles se distinguent vraiment.
6. **Données inchangées** : le SFT n'a aucune réponse développée en français (que des réponses de QCM). Les consignes
   système compensent ; ajouter des réponses ouvertes en français va dans les limites et la roadmap du rapport, sans
   rouvrir l'étape 1.

## Fichiers conservés sur Ada

| Fichier | Rôle |
|---|---|
| `mlruns_nuit/mlflow.db` | Runs MLflow de la nuit : hyperparamètres, courbes, métriques |
| `outputs_nuit/sft/<run>/final`, `outputs_nuit/dpo/<run>/final` | Adaptateurs retenus (meilleur checkpoint) et tokenizer |
| `outputs_nuit/*/<run>/evaluation/` | `metrics.json`, `mcq_answers.json`, `probes.json` |
| `outputs_nuit/night*.log` | Journaux de la nuit |

Consulter MLflow : `uv run mlflow ui --backend-store-uri sqlite:///mlruns_nuit/mlflow.db`, puis un tunnel SSH sur le port
5000.
