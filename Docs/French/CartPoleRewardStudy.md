# Étude des récompenses du cart-pole — 2026-10-06

*Copie française de [CartPoleRewardStudy.md](../DeepRL/CartPoleRewardStudy.md). Le texte anglais est la
référence. Les nombres gardent le point décimal.*

État : terminé — 60 essais et 1320000 pas d'entraînement natifs. Les quatre adaptateurs Blueprint
ont passé la validation fonctionnelle ; SAC et PPO ont tenu un équilibre stable sur leurs 36
évaluations finales chacun, avec de nouvelles graines.

## Tâche et critères physiques

La tâche consiste à garder le pendule debout et le chariot au centre. L'action est une force
normalisée continue dans `[-1,1]`, multipliée par 10 N. L'environnement existant avance par pas de
20 ms, échoue au-delà d'un rail de 2.4 m ou d'un angle de 90 degrés, et s'arrête à 500 pas. Ces
réglages, les départs et la normalisation des observations sont communs à toutes les récompenses et
à tous les algorithmes. Le seuil de chute, plus large, reste indépendant des préférences de
performance : une inclinaison rattrapable peut quand même recevoir une récompense plus faible.

L'évaluation mesure à la fois la survie et l'équilibre stable. L'équilibre stable demande un épisode
de 500 pas sans faute physique, un RMS d'angle d'au plus 10 degrés et un RMS de position du chariot
d'au plus 0.5 m. La vitesse, la vitesse angulaire, le RMS de l'action, le déplacement maximal, le
cosinus moyen de l'angle et le nombre de sorties de rail et de chutes restent des mesures séparées.

## Recherche et récompenses candidates

La récompense dense du cart-pole de DeepMind multiplie des facteurs d'orientation, de centrage,
d'effort et de vitesse angulaire. Cette étude adapte ce calcul à la tâche Unreal existante ; elle ne
reprend ni la dynamique, ni les départs, ni les règles de fin de DeepMind. Sources :
[cartpole.py](https://github.com/google-deepmind/dm_control/blob/main/dm_control/suite/cartpole.py)
et
[rewards.py](https://github.com/google-deepmind/dm_control/blob/main/dm_control/utils/rewards.py).

Des coûts quadratiques sur l'état et l'effort sont un point de départ classique pour réguler autour
de la verticale. La candidate exponentielle bornée ci-dessous est une hypothèse pour
l'apprentissage ; elle ne prétend pas équivaloir à un LQR. Référence :
[MIT Underactuated Robotics, Linear Quadratic Regulators](https://underactuated.mit.edu/lqr.html).

On note `x` la position en mètres, `v` la vitesse en m/s, `theta` l'angle par rapport à la verticale
en radians, `omega` la vitesse angulaire en rad/s et `u` l'action normalisée. On définit
`T(z;m) = exp(-ln(10)*(z/m)^2)`.

| Profil | Récompense après un pas non terminal |
| --- | --- |
| 0 — Legacy | `1 - (theta/(pi/2))^2 - 0.1*(x/2.4)^2 - 0.001*u^2` |
| 1 — DeepMindBalance | `((1+cos(theta))/2) * ((1+T(x;2))/2) * (1-0.2*u^2) * ((1+T(omega;5))/2)` |
| 2 — DeepMindCartDamping | Profil 1 multiplié par `(1+T(v;2))/2` |
| 3 — ExponentialRegulation | `exp(-[(theta/(pi/9))^2 + (x/0.6)^2 + 0.1*v^2 + 0.1*(omega/2)^2 + 0.01*u^2])` |

Pour les actions bornées valides, le facteur d'effort du profil 1 est égal à `(4+max(0,1-u^2))/5`.
Tous les profils remplacent la récompense par `-1` en cas de faute physique. Les entrées invalides
sont rejetées et reçoivent zéro. Les limites de temps gardent la récompense normale et font le
bootstrap depuis la vraie observation finale. Les mesures enregistrent la récompense de
l'environnement avant l'ajustement de bootstrap, qui ne sert qu'à l'apprentissage de PPO.

`ComputeContinuousReward` porte la récompense sélectionnable dans `BP_CartPoleEnvironment`. La
dynamique manuelle garde sa récompense native existante.

## Intégration

Le `BP_ContinuousRLRunner`, inchangé, et ses deux interfaces Blueprint existantes pilotent les
quatre agents. La carte contient des acteurs passifs `Actor_Agent_DDPG`, `Actor_Agent_TD3`,
`Actor_Agent_SAC` et `Actor_Agent_PPO` ; on choisit l'acteur voulu avec la référence `AgentActor` du
runner. Tous les acteurs de gameplay restent en Blueprint. Les réseaux, les gradients, les
optimiseurs, la mémoire de rejeu et l'apprentissage par rollouts restent natifs, sur CPU.

Tous les agents utilisent deux couches cachées de 64 unités avec Leaky ReLU et Adam. DDPG et TD3
utilisent un taux d'apprentissage de `1e-4` pour l'acteur et de `1e-3` pour le critique, un gamma de
`0.99`, un tau de `0.005`, une mémoire de rejeu de 100000, des lots de 64, 1000 pas d'échauffement
et un bruit d'exploration de `0.1`. TD3 utilise un bruit de cible de `0.2`, un écrêtage de `0.5` et
un délai de politique de 2. SAC utilise des taux de `3e-4` pour l'acteur, le critique et alpha, un
alpha initial de `0.2`, le réglage automatique de l'entropie, les mêmes mémoire, échauffement, lot,
gamma et tau, et un logarithme d'écart-type borné à `[-5,1]`. PPO utilise des taux de `3e-4` pour
l'acteur et la valeur, un gamma de `0.99`, un lambda GAE de `0.95`, un écrêtage de `0.2`, un
coefficient d'entropie nul, des rollouts de 512, des lots de 64, dix époques et les mêmes bornes du
logarithme d'écart-type. Ces réglages sont figés pour tous les profils de récompense ; ce n'est pas
une recherche d'hyperparamètres.

PPO conserve l'ancienne log-probabilité et l'ancienne valeur de l'action tirée. Aux limites de
temps, son adaptateur enregistre `r + gamma*V(final_state)` avec une limite de segment, ce qui
empêche le GAE de passer dans les observations du départ suivant. Les terminaisons physiques
enregistrent `r` avec une limite ; les coupures ordinaires de rollout font le bootstrap depuis le
vrai dernier état. La nouvelle requête native `EvaluateStateValue` ne consomme pas d'aléa de la
politique et ne crée aucune action en attente.

`SetContinuousSimulationSnapshot` est une fonction Blueprint explicite de restauration d'état,
utilisée par le banc d'évaluation. L'évaluation impose des états initiaux reproductibles, puis
restaure l'état d'entraînement et les compteurs du runner avant de continuer. Elle ne sauvegarde
jamais les instances en cours et ne modifie pas l'asset générique du runner.

## Protocole borné

Présélection : quatre profils × quatre algorithmes × graines 1111, 2222, 3333, avec 15000 pas
d'entraînement par politique neuve. Évaluation à 0, 5000, 10000 et 15000 pas. Les récompenses
communes sont classées, dans cet ordre, par taux d'épisodes complets, survie, angle, centrage et
qualité de la vitesse. Les retours numériques de profils différents ne servent jamais au classement.

Confirmation : le profil retenu × quatre algorithmes × nouvelles graines 4444, 5555, 6666, avec
50000 pas par politique neuve. Évaluation à 0, 10000, 25000 et 50000. Total : 60 essais complets et
1320000 pas d'entraînement. Le nombre de mises à jour natives et le temps réel sont donnés à part,
car les rythmes du rejeu et de l'apprentissage sur politique diffèrent.

Chaque évaluation utilise les six inclinaisons symétriques d'origine et six départs fixes mis de
côté, avec des décalages de position, de vitesse, d'angle et de vitesse angulaire générés avec la
graine 17061. Les douze épisodes sont des mesures répétées d'une politique, pas douze entraînements
indépendants. La présélection et la confirmation ont chacune trois graines d'entraînement par couple
algorithme/récompense. Les résultats de la sélection sont exploratoires ; la confirmation est un
test séparé sur d'autres graines, pas une preuve d'optimum global.

## Validation et preuves

- La compilation native a réussi, et les tests natifs ciblés aussi : DDPG 7, TD3 5, SAC 10, PPO 11.
- Les quatre Blueprints modifiés ou créés ont compilé avec les avertissements traités comme des
  erreurs.
- Les quatre adaptateurs ont réussi un vrai entraînement en PIE, les contrôles d'actions bornées et
  de dimensions, une sauvegarde et un chargement déterministes, des chargements ratés sans dégât et
  des budgets exacts de sept pas.
- L'évaluation n'a pas changé les empreintes natives des réseaux, des optimiseurs, du rejeu et des
  rollouts. Le bootstrap de PPO à la limite de temps et la limite de départ ont été vérifiés dans
  son rollout natif sérialisé, sans exposer d'état protégé.
- Trente-six échantillons de récompense ont passé les contrôles de reconstruction numérique, de
  symétrie, de maximum, d'entrée invalide et de remplacement en cas de faute. Les récompenses des
  vraies évaluations sont aussi reconstruites à partir de chaque état et de chaque action
  enregistrés après le pas.
- Les essais DDPG précédents sur trois graines ont été reproduits exactement : mêmes durées
  d'épisode, mêmes fichiers d'acteur et de critique.

Le [tableau des résultats](../DeepRL/research/continuous_runs_summary.csv) a une ligne par point de
contrôle.

## Résultats de la présélection à 15000 pas

Les 48 nouveaux essais de présélection sont terminés (720000 pas d'entraînement). Le classement
physique figé a retenu le profil 3, ExponentialRegulation. Son petit avantage sur le profil 2 en
taux d'épisodes complets est descriptif ; trois graines d'entraînement n'établissent pas une
récompense statistiquement meilleure ni un optimum global.

| Profil commun | Taux d'épisodes complets | Taux d'épisodes stables | Survie moyenne (pas) |
| --- | ---: | ---: | ---: |
| ExponentialRegulation | 58.3% | 41.7% | 375.4 |
| DeepMindCartDamping | 54.9% | 35.4% | 361.7 |
| DeepMindBalance | 35.4% | 30.6% | 321.1 |
| Legacy | 15.3% | 1.4% | 207.8 |

La récompense retenue n'est pas la meilleure pour chaque algorithme : DDPG et PPO avaient un
meilleur taux final d'épisodes complets avec le profil 2 ; TD3 et SAC préféraient le profil 3. Avec
le profil 3, SAC a obtenu 36/36 évaluations complètes, stables et centrées, sur trois politiques
entraînées indépendamment. C'est un résultat de présélection, pas une confirmation sur de nouvelles
graines.

Dans les douze couples algorithme/graine, les traces physiques et les actions initiales étaient
identiques pour les quatre profils, sauf la colonne de récompense, différente par construction.

## Confirmation à 50000 pas sur de nouvelles graines

Les douze essais de confirmation sont terminés avec le profil 3 et les nouvelles graines
d'entraînement 4444, 5555 et 6666. Chaque politique finale a été évaluée depuis les mêmes douze
départs fixes. Les totaux ci-dessous réunissent ces mesures répétées pour trois politiques ; le
nombre d'entraînements indépendants est trois, pas 36.

| Algorithme | Complets / 36 | Stables / 36 | Survie moyenne | RMS d'angle (deg) | RMS de position (m) | RMS de vitesse (m/s) | RMS de vitesse angulaire (rad/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DDPG | 24 | 12 | 371.9 | 3.54 | 0.754 | 0.629 | 0.092 |
| TD3 | 30 | 27 | 473.9 | 1.10 | 0.349 | 0.153 | 0.069 |
| SAC | 36 | 36 | 500.0 | 0.42 | 0.058 | 0.059 | 0.048 |
| PPO | 36 | 36 | 500.0 | 0.53 | 0.046 | 0.066 | 0.045 |

Confirmation finale par graine :

| Algorithme | Graine | Complets / 12 | Stables / 12 | Survie moyenne | Mises à jour natives | Secondes réelles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DDPG | 4444 | 12 | 0 | 500.0 | 49001 | 1264.1 |
| DDPG | 5555 | 12 | 12 | 500.0 | 49001 | 1151.8 |
| DDPG | 6666 | 0 | 0 | 115.7 | 49001 | 996.2 |
| PPO | 4444 | 12 | 12 | 500.0 | 97 | 366.0 |
| PPO | 5555 | 12 | 12 | 500.0 | 97 | 163.8 |
| PPO | 6666 | 12 | 12 | 500.0 | 97 | 166.4 |
| SAC | 4444 | 12 | 12 | 500.0 | 49001 | 2438.6 |
| SAC | 5555 | 12 | 12 | 500.0 | 49001 | 2009.8 |
| SAC | 6666 | 12 | 12 | 500.0 | 49001 | 2014.4 |
| TD3 | 4444 | 10 | 9 | 475.2 | 49001 | 1426.9 |
| TD3 | 5555 | 8 | 6 | 446.4 | 49001 | 1343.1 |
| TD3 | 6666 | 12 | 12 | 500.0 | 49001 | 1341.1 |

Les temps réels comprennent l'orchestration, l'évaluation, la charge de la machine partagée et les
délais de reprise du client. Ce ne sont pas des mesures de vitesse isolées des algorithmes. Une mise
à jour de PPO est un rollout avec dix époques de lots ; une mise à jour par rejeu n'a pas le même
coût.

SAC et PPO ont chacun atteint la durée maximale, avec un équilibre stable et centré, sur leurs 36
évaluations finales. TD3 a régressé sur certaines graines après un point de contrôle intermédiaire
réussi. Pour DDPG, il faut lire les résultats dans le tableau, et ne pas les déduire de ses
réussites à 25000 pas. Plus d'entraînement ne garantit pas une amélioration régulière ; la
récompense retenue ne supprime pas à elle seule l'instabilité des algorithmes.

Le réglage commun testé et enregistré par défaut, dans le Blueprint d'environnement et dans la
carte, est `RewardProfile = 3` (ExponentialRegulation). La carte démarre toujours à la main et garde
sa référence de runner vers DDPG. Le seuil de chute de 90 degrés et la dynamique physique ne
changent pas. C'est la meilleure récompense commune parmi celles testées avec les réglages figés ;
en présélection, DDPG et PPO préféraient le profil 2.

Ces politiques ont été testées pendant dix secondes simulées près de la verticale. Cela ne démontre
pas un équilibre sans fin, un rattrapage après une grande inclinaison, un swing-up ou une
généralisation au-delà des douze départs choisis. Aucune recherche de coefficients de récompense ou
d'hyperparamètres n'a été faite au-delà de ces quatre profils.

## Politiques sauvegardées et lecture

Les modèles ci-dessous ne sont pas publiés ; les préfixes identifient les essais. Pour jouer un de
vos modèles, choisissez l'acteur correspondant avec `AgentActor` sur le runner, entrez son préfixe
`ModelPath`, relatif à `Saved/Models` et sans extension, lancez PIE, puis appuyez sur F9 et E. Ces
points de contrôle finaux ont été choisis après la mesure, pour la démonstration ; ils ne remplacent
pas les résultats de fiabilité sur trois graines.

| Algorithme | Graine de démonstration | Préfixe du modèle final |
| --- | ---: | --- |
| DDPG | 5555 | `CartPoleStudy/confirmation_DDPG_R3_S5555_34d96e648e80456fa821ba5f0390694e/Agent_50000` |
| TD3 | 6666 | `CartPoleStudy/confirmation_TD3_R3_S6666_a191987d0936428996bbebd25caa804b/Agent_50000` |
| SAC | 4444 | `CartPoleStudy/confirmation_SAC_R3_S4444_2a4ff3337db8483290b11bf2f29017cd/Agent_50000` |
| PPO | 6666 | `CartPoleStudy/confirmation_PPO_R3_S6666_cf88a2c1ccc549c29fccd268b899b3ac/Agent_50000` |

Les quatre modèles retenus ont été rechargés et ont reproduit exactement leurs douze trajectoires
déterministes enregistrées. Les réseaux, le rejeu, les rollouts et les optimiseurs restent natifs,
sur CPU. Le runner générique et les interfaces n'ont pas été modifiés.

## Figures et détail des graines de présélection

![Épisodes complets pour chaque récompense et chaque algorithme après 15 000 pas](../DeepRL/research/figures/cartpole_balance_reward_screening.png)

![Courbes d'apprentissage des quatre algorithmes avec la récompense retenue](../DeepRL/research/figures/cartpole_balance_confirmation.png)

Les deux figures viennent du
[tableau des résultats](../DeepRL/research/continuous_runs_summary.csv). Les bandes montrent la plus
faible et la plus forte de trois politiques entraînées indépendamment ; ce ne sont pas des
intervalles de confiance.

| Algorithme | Profil | Graine | Complets / 12 | Stables / 12 | Survie moyenne |
| --- | ---: | ---: | ---: | ---: | ---: |
| DDPG | 0 | 1111 | 0 | 0 | 126.5 |
| DDPG | 0 | 2222 | 0 | 0 | 132.9 |
| DDPG | 0 | 3333 | 0 | 0 | 94.7 |
| DDPG | 1 | 1111 | 0 | 0 | 264.5 |
| DDPG | 1 | 2222 | 0 | 0 | 289.3 |
| DDPG | 1 | 3333 | 0 | 0 | 65.6 |
| DDPG | 2 | 1111 | 0 | 0 | 225.9 |
| DDPG | 2 | 2222 | 11 | 11 | 479.8 |
| DDPG | 2 | 3333 | 0 | 0 | 119.1 |
| DDPG | 3 | 1111 | 0 | 0 | 114.8 |
| DDPG | 3 | 2222 | 0 | 0 | 205.8 |
| DDPG | 3 | 3333 | 0 | 0 | 198.6 |
| PPO | 0 | 1111 | 12 | 2 | 500.0 |
| PPO | 0 | 2222 | 0 | 0 | 223.5 |
| PPO | 0 | 3333 | 10 | 0 | 487.4 |
| PPO | 1 | 1111 | 0 | 0 | 404.8 |
| PPO | 1 | 2222 | 12 | 12 | 500.0 |
| PPO | 1 | 3333 | 10 | 10 | 447.8 |
| PPO | 2 | 1111 | 8 | 7 | 405.2 |
| PPO | 2 | 2222 | 12 | 0 | 500.0 |
| PPO | 2 | 3333 | 12 | 12 | 500.0 |
| PPO | 3 | 1111 | 4 | 1 | 341.8 |
| PPO | 3 | 2222 | 9 | 0 | 460.8 |
| PPO | 3 | 3333 | 12 | 12 | 500.0 |
| SAC | 0 | 1111 | 0 | 0 | 160.3 |
| SAC | 0 | 2222 | 0 | 0 | 158.5 |
| SAC | 0 | 3333 | 0 | 0 | 280.6 |
| SAC | 1 | 1111 | 12 | 12 | 500.0 |
| SAC | 1 | 2222 | 12 | 10 | 500.0 |
| SAC | 1 | 3333 | 0 | 0 | 301.4 |
| SAC | 2 | 1111 | 12 | 2 | 500.0 |
| SAC | 2 | 2222 | 11 | 9 | 487.1 |
| SAC | 2 | 3333 | 11 | 9 | 498.9 |
| SAC | 3 | 1111 | 12 | 12 | 500.0 |
| SAC | 3 | 2222 | 12 | 12 | 500.0 |
| SAC | 3 | 3333 | 12 | 12 | 500.0 |
| TD3 | 0 | 1111 | 0 | 0 | 94.5 |
| TD3 | 0 | 2222 | 0 | 0 | 133.9 |
| TD3 | 0 | 3333 | 0 | 0 | 100.7 |
| TD3 | 1 | 1111 | 5 | 0 | 289.5 |
| TD3 | 1 | 2222 | 0 | 0 | 139.7 |
| TD3 | 1 | 3333 | 0 | 0 | 150.8 |
| TD3 | 2 | 1111 | 2 | 1 | 343.6 |
| TD3 | 2 | 2222 | 0 | 0 | 109.7 |
| TD3 | 2 | 3333 | 0 | 0 | 170.6 |
| TD3 | 3 | 1111 | 12 | 11 | 500.0 |
| TD3 | 3 | 2222 | 11 | 0 | 473.6 |
| TD3 | 3 | 3333 | 0 | 0 | 209.0 |

Un dernier contrôle a couvert les 60 essais, leurs 1320000 pas d'entraînement et les 240 points de
contrôle : actions finies et bornées, récompenses et mesures physiques reconstruites.
