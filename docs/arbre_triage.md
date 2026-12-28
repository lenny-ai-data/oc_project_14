# Arbre de triage

Document généré par `uv run python -m mlops.rules`, à ne pas modifier à la main.

Grille FRENCH de la SFMU : motifs et niveaux de la V1.2 (décembre 2019), constantes et définitions de la V1.1 (juin 2018). Tri 1-2 : maximale, Tri 3A-3B : modérée, Tri 4-5 : différée.

## Questions communes à tous les motifs

| Question | Si oui | Source |
|---|---|---|
| Respire-t-il difficilement : gêne pour parler, creux entre les côtes, lèvres bleues ? | maximale | Dyspnée, Tri 1-2 |
| Est-il confus, somnolent ou difficile à réveiller ? | maximale | Altération de la conscience, Tri 2 |
| Est-il pâle, en sueur ou sur le point de s'évanouir ? | maximale | Projet : traduit la « mauvaise tolérance », Tri 2 pour plusieurs motifs |

## Douleur dans la poitrine ou palpitations

Niveau de départ : **modérée** (Douleur thoracique, Tri 3B).

| Question | Si oui | Source |
|---|---|---|
| La douleur serre, pèse, ou s'étend au bras, au dos ou à la mâchoire ? | maximale | Douleur thoracique typique, Tri 2 |
| La douleur est-elle brutale et très forte ? | maximale | Douleur thoracique intense, Tri 2 |

## Essoufflement ou gêne respiratoire

Niveau de départ : **modérée** (Dyspnée, Tri 3B).

| Question | Si oui | Source |
|---|---|---|
| Doit-il rester assis pour respirer ? | maximale | Dyspnée avec orthopnée, Tri 2 |
| Crache-t-il du sang, de façon répétée ou abondante ? | maximale | Hémoptysie, Tri 2 |

## Paralysie, trouble de la parole, confusion ou somnolence

Niveau de départ : **maximale** (Déficit moteur ou du langage, altération de la conscience, Tri 2).

## Mal de tête

Niveau de départ : **modérée** (Céphalée, Tri 3B).

| Question | Si oui | Source |
|---|---|---|
| Le mal de tête est-il brutal, ou plus fort que tous les précédents ? | maximale | Céphalée inhabituelle, Tri 2 |
| A-t-il de la fièvre ou la nuque raide ? | maximale | Céphalée avec fièvre, Tri 2 |
| A-t-il un trouble de la vue ou de la parole, ou une faiblesse d'un côté ? | maximale | Déficit neurologique, Tri 2 |

## Douleur au ventre, vomissements ou diarrhée

Niveau de départ : **différée** (Vomissements, diarrhée, Tri 5).

Enfant de 2 ans ou moins : **modérée** (Vomissements ou diarrhée de l'enfant, Tri 3A).

| Question | Si oui | Source |
|---|---|---|
| Vomit-il du sang, ou a-t-il des selles noires ou très sanglantes ? | maximale | Hématémèse, maelena, Tri 2 |
| A-t-il mal au ventre ? | modérée | Douleur abdominale, Tri 3B |
| ↳ La douleur est-elle très forte, ou le ventre dur ? | maximale | Douleur abdominale sévère, Tri 2 |
| Vomit-il sans avoir ni selles ni gaz ? | maximale | Symptômes d'occlusion, Tri 2 |
| Les vomissements ou la diarrhée sont-ils abondants, ou l'empêchent-ils de boire ? | modérée | Vomissements ou diarrhée abondants, Tri 3B |

## Grossesse ou saignement gynécologique

Niveau de départ : **modérée** (Problème de grossesse, Tri 3A ; méno-métrorragie, Tri 3B).

| Question | Si oui | Source |
|---|---|---|
| Est-elle enceinte, ou peut-elle l'être ? | – | Oriente les questions suivantes |
| ↳ Saigne-t-elle, a-t-elle mal au ventre ou perd-elle les eaux ? | maximale | Problème de grossesse avec douleur ou saignement, Tri 2 |
| Le saignement est-il abondant ? | maximale | Méno-métrorragie abondante, Tri 2 |

## Chute, choc ou accident

Niveau de départ : **différée** (Traumatisme distal de membre, Tri 4 ; traumatisme crânien, Tri 5).

| Question | Si oui | Source |
|---|---|---|
| Le choc était-il violent : accident de la route, chute d'une grande hauteur ? | maximale | Traumatisme à haute vélocité, Tri 2 |
| A-t-il des fourmillements, une perte de force ou de sensibilité ? | maximale | Déficit sensitif ou moteur, Tri 2 |
| A-t-il reçu un coup à la tête ? | – | Oriente les questions suivantes |
| ↳ A-t-il vomi plusieurs fois, convulsé, ou prend-il un anticoagulant ? | maximale | Traumatisme crânien, Tri 2 |
| ↳ A-t-il perdu connaissance, même brièvement ? | modérée | Traumatisme crânien avec perte de connaissance, Tri 3B |
| Un membre est-il froid, blanc ou très déformé ? | maximale | Grande déformation ou ischémie, Tri 2 |
| Un membre est-il déformé, ou ne peut-il plus marcher ou s'en servir ? | modérée | Impotence totale, déformation, Tri 3B |

## Plaie, coupure ou brûlure

Niveau de départ : **différée** (Plaie, Tri 4).

| Question | Si oui | Source |
|---|---|---|
| La plaie est-elle profonde au ventre, au thorax ou au cou (couteau, balle) ? | maximale | Traumatisme pénétrant, Tri 1 |
| Le saignement continue-t-il malgré l'appui, ou une partie du corps est-elle coupée ? | maximale | Saignement actif, Tri 2 ; amputation, Tri 1 |
| Est-ce une brûlure ? | modérée | Brûlure, Tri 3B |
| ↳ La brûlure est-elle étendue, ou touche-t-elle le visage ou la main ? | maximale | Brûlure étendue, main ou visage, Tri 2 |
| La plaie est-elle large, complexe ou située à la main ? | modérée | Plaie large, complexe ou de la main, Tri 3B |

## Allergie, piqûre ou éruption de la peau

Niveau de départ : **différée** (Allergie, Tri 4 ; piqûre, Tri 5).

| Question | Si oui | Source |
|---|---|---|
| Le visage, les lèvres ou la langue gonflent-ils, ou a-t-il du mal à avaler ? | maximale | Allergie avec risque d'obstruction, Tri 2 |
| Y a-t-il des taches violacées qui ne s'effacent pas quand on appuie ? | maximale | Purpura, Tri 2 |
| Est-ce une morsure de serpent ou une piqûre de scorpion ? | maximale | Morsure, piqûre, Tri 2 |
| A-t-il de la fièvre, ou des signes locaux importants ? | modérée | Éruption ou piqûre avec fièvre, Tri 3B |

## Intoxication ou prise de médicaments

Niveau de départ : **modérée** (Intoxication, Tri 3B (enfant : Tri 3A)).

| Question | Si oui | Source |
|---|---|---|
| La prise est-elle volontaire, ou a-t-il des idées suicidaires ? | maximale | Intention suicidaire, Tri 2 |
| Est-ce un médicament du cœur, un produit corrosif ou un gaz ? | maximale | Toxiques cardiotropes ou lésionnels, Tri 2 |

## Fièvre ou infection

Niveau de départ : **différée** (Fièvre, Tri 5).

Nourrisson de 3 mois ou moins : **maximale** (Fièvre à 3 mois ou moins, Tri 2).

| Question | Si oui | Source |
|---|---|---|
| Y a-t-il des taches violacées qui ne s'effacent pas quand on appuie ? | maximale | Fièvre avec purpura, Tri 2 |
| A-t-il très mal à la tête ou la nuque raide ? | maximale | Fièvre avec céphalée, Tri 2 |
| Tousse-t-il en ayant de la fièvre ? | modérée | Toux avec fièvre, Tri 3B |
| Est-il très abattu, ou ne boit-il plus ? | modérée | Fièvre mal tolérée, Tri 3B |

## Problème urinaire ou douleur du flanc

Niveau de départ : **différée** (Brûlure mictionnelle, Tri 5).

| Question | Si oui | Source |
|---|---|---|
| A-t-il mal au flanc ou au bas du dos ? | modérée | Douleur du flanc, Tri 3B |
| ↳ Cette douleur est-elle très forte ? | maximale | Douleur du flanc intense, Tri 2 |
| A-t-il une douleur brutale d'un testicule ? | maximale | Suspicion de torsion, Tri 2 |
| A-t-il de la fièvre ou des frissons ? | modérée | Infection urinaire avec fièvre, Tri 3B |
| Est-il incapable d'uriner ? | modérée | Rétention d'urine, Tri 3B |

## Douleur du dos ou d'un membre sans choc

Niveau de départ : **différée** (Douleur rachidienne ou de membre, Tri 5).

| Question | Si oui | Source |
|---|---|---|
| A-t-il perdu de la force ou de la sensibilité, ou du mal à se retenir d'uriner ? | maximale | Douleur rachidienne avec déficit, Tri 2 |
| Le membre est-il froid, blanc ou bleu ? | maximale | Membre douloureux froid ou pâle, Tri 2 |
| A-t-il de la fièvre, ou le membre est-il rouge, chaud ou gonflé ? | modérée | Fièvre associée ou phlébite, Tri 3B |
| La douleur l'empêche-t-elle de marcher ou de se servir du membre ? | modérée | Impotence du membre, Tri 3B |

## Autre demande

Niveau de départ : **différée** (Renouvellement d'ordonnance, soins, Tri 5).

| Question | Si oui | Source |
|---|---|---|
| A-t-il des idées suicidaires, ou est-il très agité ou violent ? | maximale | Comportement suicidaire, agitation, Tri 2 |
| A-t-il perdu brusquement la vue ou l'audition, ou reçu un produit chimique dans l'œil ? | maximale | Trouble visuel ou surdité brutale, brûlure oculaire chimique, Tri 2 |
| Saigne-t-il abondamment, par exemple du nez, sans que cela s'arrête ? | maximale | Épistaxis abondante active, Tri 2 |
| A-t-il un œil douloureux ou un corps étranger dans l'œil ? | modérée | Corps étranger oculaire, Tri 3B |
| A-t-il de la fièvre, ou un gonflement important du visage ou du cou ? | modérée | Problème dentaire ou tuméfaction avec signes locaux, Tri 3B |

↳ : question posée seulement si la réponse à la question dont elle dépend n'est pas « non ».

## Constantes

| Âge | Constante | Niveau | Source |
|---|---|---|---|
| tous | SpO2 ≤ 90 % | maximale | Tri 1-2 |
| tous | Température ≥ 40 °C | maximale | Tri 2 |
| tous | Température ≤ 35.2 °C | maximale | Tri 1-2 |
| tous | Score de Glasgow ≤ 13 /15 | maximale | Tri 1-2 |
| tous | Score de Glasgow = 14 /15 | modérée | Tri 3 |
| 10 ans et plus | Tension systolique ≤ 90 mmHg | maximale | Tri 1-2 |
| 10 ans et plus | Tension systolique ≤ 100 mmHg et Fréquence cardiaque ≥ 101 /min | maximale | Tri 2 |
| 10 ans et plus | Tension systolique de 91 à 100 mmHg | modérée | Tri 3B |
| 10 ans et plus | Tension systolique ≥ 220 mmHg | maximale | Tri 2 |
| 10 ans et plus | Tension systolique ≥ 180 mmHg | modérée | Tri 3B |
| 10 ans et plus | Fréquence cardiaque ≥ 130 /min | maximale | Tri 1-2 |
| 10 ans et plus | Fréquence cardiaque ≥ 111 /min | modérée | Tri 3B |
| 10 ans et plus | Fréquence cardiaque ≤ 40 /min | maximale | Tri 1 |
| 10 ans et plus | Fréquence cardiaque ≤ 50 /min | modérée | Tri 3B |
| 10 ans et plus | Fréquence respiratoire ≥ 30 /min | maximale | Tri 1-2 |
| moins de 1 mois | Tension systolique ≤ 49 mmHg | maximale | Hypotension avant 1 mois, Tri 2 |
| de 1 mois à moins de 1 an | Tension systolique ≤ 64 mmHg | maximale | Hypotension avant 1 an, Tri 2 |
| de 1 an à moins de 10 ans | Tension systolique ≤ 70 + 2 × âge mmHg | maximale | Hypotension de 1 à 10 ans, Tri 2 |
| moins de 1 an | Fréquence cardiaque ≥ 180 /min | maximale | Tachycardie avant 1 an, Tri 2 |
| moins de 1 an | Fréquence cardiaque ≤ 80 /min | maximale | Bradycardie avant 1 an, Tri 2 |
| de 1 an à moins de 10 ans | Fréquence cardiaque ≥ 160 /min | maximale | Tachycardie après 1 an, Tri 2 |
| de 1 an à moins de 10 ans | Fréquence cardiaque ≤ 60 /min | maximale | Bradycardie après 1 an, Tri 2 |
| moins de 1 mois | Fréquence respiratoire ≥ 61 /min | maximale | Projet : polypnée de l'enfant, par prudence (niveau non précisé par FRENCH) |
| de 1 mois à moins de 2 ans | Fréquence respiratoire ≥ 41 /min | maximale | Projet : polypnée de l'enfant, par prudence (niveau non précisé par FRENCH) |
| de 2 ans à moins de 10 ans | Fréquence respiratoire ≥ 31 /min | maximale | Projet : polypnée de l'enfant, par prudence (niveau non précisé par FRENCH) |
