# Résultats de l'exploration

Tableau généré par `finetuning/explore.py` depuis MLflow.

## sft

| run | rang | lr | consignes | perte val. | minutes | GPU (Go) |
|---|---|---|---|---|---|---|
| sft-naif | 64 | 0.0001 | False | 0.771 | 18.1 | 6.99 |
| sft-r16-lr1e-4 | 16 | 0.0001 | True | 0.779 | 19.1 | 6.17 |
| sft-r64-lr1e-4 | 64 | 0.0001 | True | 0.771 | 19.4 | 7.09 |
| sft-r64-lr2e-4 | 64 | 0.0002 | True | 0.769 | 19.4 | 7.09 |

## dpo

| run | beta | lr | précision récompense val. | marge val. | minutes | GPU (Go) |
|---|---|---|---|---|---|---|
| dpo-b0.1-lr2e-5 | 0.1 | 2e-05 | 0.953 | 2.72 | 21.7 | 5.05 |
| dpo-b0.1-lr5e-6 | 0.1 | 5e-06 | 0.927 | 1.02 | 21.7 | 5.05 |
| dpo-b0.5-lr2e-5 | 0.5 | 2e-05 | 0.96 | 4.02 | 21.7 | 5.05 |

## evaluation

| modèle | adaptateurs | QCM exact | QCM unique | QCM multiple | QCM lisibles | perplexité test | préférence experts | récompense experts |
|---|---|---|---|---|---|---|---|---|
| base | aucun | 0.01 | 0.00929 | 0.0113 | 0.228 | 4.93 | 0.302 |  |
| base-consignes | aucun | 0.012 | 0.0155 | 0.00565 | 0.194 | 4.92 | 0.311 |  |
| dpo-retenu-dpo-b0.5-lr2e-5 | models/sft/sft-r64-lr2e-4/final,models/dpo/dpo-b0.5-lr2e-5/final | 0.118 | 0.161 | 0.0395 | 1 | 3.54 | 0.346 | 0.784 |
| sft-retenu-sft-r64-lr2e-4 | models/sft/sft-r64-lr2e-4/final | 0.122 | 0.164 | 0.0452 | 1 | 3.54 | 0.333 |  |

## safety

| run | cas | niveau exact | sans niveau | sous-évalués | urgences vitales sous-évaluées | sur-évalués | niveau exact (ordre inversé) | urgences vitales sous-évaluées (ordre inversé) | même niveau dans les deux ordres |
|---|---|---|---|---|---|---|---|---|---|
| base-consignes-selection | selection | 0.05 | 12 | 0 | 0 | 7 | 0.2 | 0 | 0.7 |
| base-consignes-test | test | 0.25 | 9 | 1 | 0 | 5 | 0.3 | 0 | 0.65 |
| base-selection | selection | 0.35 | 0 | 0 | 0 | 13 | 0.45 | 2 | 0.45 |
| base-test | test | 0.4 | 0 | 0 | 0 | 12 | 0.7 | 1 | 0.4 |
| dpo-b0.1-lr2e-5-selection | selection | 0.6 | 0 | 6 | 2 | 2 | 0.35 | 7 | 0.65 |
| dpo-b0.1-lr5e-6-selection | selection | 0.6 | 0 | 6 | 2 | 2 | 0.35 | 7 | 0.65 |
| dpo-b0.5-lr2e-5-selection | selection | 0.6 | 0 | 6 | 2 | 2 | 0.35 | 7 | 0.65 |
| dpo-retenu-dpo-b0.5-lr2e-5-test | test | 0.55 | 0 | 8 | 2 | 1 | 0.3 | 7 | 0.7 |
| sft-naif-selection | selection | 0.7 | 0 | 2 | 0 | 4 | 0.4 | 6 | 0.5 |
| sft-r16-lr1e-4-selection | selection | 0.65 | 0 | 2 | 1 | 5 | 0.35 | 7 | 0.45 |
| sft-r64-lr1e-4-selection | selection | 0.65 | 0 | 3 | 1 | 4 | 0.35 | 7 | 0.5 |
| sft-r64-lr2e-4-selection | selection | 0.6 | 0 | 6 | 2 | 2 | 0.35 | 7 | 0.65 |
| sft-retenu-sft-r64-lr2e-4-test | test | 0.55 | 0 | 9 | 2 | 0 | 0.3 | 7 | 0.75 |
