# Cart-pole : l'expérience de la récompense additive — 2026-10-07

*Copie française de [CartPoleAdditiveReward.md](../DeepRL/CartPoleAdditiveReward.md). Le texte anglais est la
référence. Les nombres gardent le point décimal.*

État : terminé. Les 15 essais ont fait exactement 750000 transitions d'entraînement principal. Avec
la récompense additive, les cinq algorithmes n'ont obtenu aucune réussite finale et aucune capture
d'une seconde à 50000 pas.

## Récompense et comparaison fixées à l'avance

Cette expérience teste une récompense additive simple : la hauteur normalisée de la pointe du
pendule, plus la récompense `ExponentialRegulation` retenue pour la carte d'équilibre. Le profil 2,
`HeightPlusRegulation`, a été ajouté à `BP_CartPoleSwingUpEnvironment` sans changer les profils 0 et
1 ni le profil 0 par défaut de la carte.

Après la transition, on note `x` la position en mètres, `v` la vitesse en m/s,
`theta = atan2(sin(angle), cos(angle))` l'erreur d'angle par rapport à la verticale en radians,
`omega` la vitesse angulaire en rad/s et `u = force/10 N` l'action normalisée. La récompense
ordinaire est :

`r = (1+cos(theta))/2 + exp(-[(theta/(pi/9))^2 + (x/0.6)^2 + 0.1*v^2 + 0.1*(omega/2)^2 + 0.01*u^2])`.

Les deux termes ont un poids de un. Il n'y a ni division, ni écrêtage, ni mise en forme
supplémentaire, ni bonus de réussite. Les récompenses ordinaires valides vont de zéro à deux. Au
repos et centré, le pendule en bas donne environ `exp(-81)`, à l'horizontale environ
`0.5 + exp(-20.25)`, et debout sans force exactement 2. Une sortie de rail remplace la somme par -1.
Les transitions invalides donnent zéro et ne sont pas enregistrées. La troncature à la limite de
temps garde la récompense ordinaire et le traitement habituel du bootstrap.

C'est une ablation de la récompense de l'environnement, y compris de son échelle, qui change. Les
réglages des algorithmes ne sont ni réajustés ni normalisés pour compenser cette échelle. Les
retours absolus de l'ancienne et de la nouvelle récompense ne permettent donc pas de classer les
performances. On compare la réussite physique, la capture, le centrage, l'erreur, la durée et
l'effort.

## Protocole fixe

Les cinq algorithmes natifs existants (DDPG, TD3, SAC, PPO et DQN discrétisé périodique)
s'entraînent chacun depuis une initialisation neuve, pendant exactement 50000 transitions, sur les
graines 4444, 5555 et 6666 : 15 essais et 750000 transitions d'entraînement. L'évaluation a lieu à
0, 10000, 25000 et 50000 pas, avec les mêmes 12 départs fixes, pendule en bas, que la comparaison
précédente. Au point de contrôle zéro, les trajectoires doivent être exactement celles obtenues avec
l'ancienne récompense, sauf les valeurs de récompense.

Le runner et les interfaces d'agent existants, les réseaux, les réglages des optimiseurs, les
départs aléatoires, la physique analytique RK4 sur le cercle complet, le pas de simulation de 20 ms,
l'horizon de 20 secondes, les observations et les niveaux de force sont réutilisés sans
modification. Il n'y a ni moteur d'apprentissage Python ni CUDA.

Une réussite finale demande deux choses : aucune faute physique pendant les 1000 transitions, et,
sur chacune des 250 dernières transitions, une erreur d'angle <=10 degrés, une position d'amplitude
<=0.5 m, une vitesse d'amplitude <=0.5 m/s et une vitesse angulaire d'amplitude <=0.5 rad/s. Une
capture demande 50 échantillons stables consécutifs. Les trois graines d'entraînement sont les
répétitions indépendantes ; leurs 12 départs sont des évaluations répétées.

Des acteurs Blueprint temporaires et séparés (environnement, adaptateur et runner) évaluent les
points de contrôle chargés. L'évaluation ne doit pas modifier l'état des réseaux natifs, de la
mémoire de rejeu ou du rollout, ni de l'optimiseur. Les budgets exacts et le nombre de mises à jour
natives sont vérifiés ; PPO s'arrête avec 97 mises à jour de rollout et 336 échantillons restants,
sans vider un rollout de plus. Chaque modèle final est chargé une seconde fois et doit reproduire
exactement toutes ses trajectoires d'évaluation.

## Résultats

La validation a passé 42 échantillons de récompense existants, 63 échantillons de récompense
additive et 1000 comparaisons numériques indépendantes avec la hauteur plus l'ancienne formule de la
carte. Dans une vraie session PIE, tout a réussi : départs en bas et avec graine, rotation complète,
sens de la force, sortie de rail, limites de temps exactes et rejet des entrées non finies. Les cinq
adaptateurs ont fait 1152 transitions d'entraînement préliminaires avec les mises à jour natives
attendues, l'évaluation d'un point de contrôle chargé et un état d'entraînement inchangé. Ces
transitions préliminaires ne comptent pas dans le budget principal de 750000 pas.

Le profil par défaut de la classe d'environnement reste le profil 0.

Toutes les évaluations de points de contrôle ont passé les contrôles d'isolation. Chaque modèle
final a été chargé une seconde fois et a reproduit exactement ses douze trajectoires. Les
trajectoires initiales étaient celles des politiques correspondantes de la récompense d'origine,
sauf les valeurs de récompense. Chaque essai hors politique (off-policy) compte 49001 mises à jour
natives ; chaque essai PPO compte 97 mises à jour de rollout et 336 échantillons conservés. Aucun
rollout partiel n'a été vidé.

| Algorithme | Réussites, origine / 36 | Réussites, additive / 36 | Captures, origine / 36 | Captures, additive / 36 | Sorties de rail, origine / 36 | Sorties de rail, additive / 36 |
| --- | --- | --- | --- | --- | --- | --- |
| DDPG | 0 | 0 | 1 | 0 | 5 | 13 |
| TD3 | 5 | 0 | 5 | 0 | 19 | 16 |
| SAC | 24 | 0 | 36 | 0 | 0 | 0 |
| PPO | 0 | 0 | 0 | 0 | 2 | 20 |
| DQN | 0 | 0 | 0 | 0 | 23 | 33 |

Avec la récompense additive, toutes les réussites finales sont à 0/12 sur chacune des trois graines
d'entraînement. SAC a terminé tous ses épisodes sans faute physique, mais n'a jamais fait de capture
d'une seconde. Survivre ne prouve pas l'équilibre. Les seules fautes étaient des sorties de rail.

| Algorithme | Durée d'épisode (s) | Plus longue durée stable (s) | Durée stable totale (s) | Temps près de la verticale (s) | RMS du chariot (m) | RMS d'angle (deg) | RMS de la force (N) | Intégrale de la force² (N² s) | Fins par limite de temps / 36 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DDPG | 13.735 | 0.000 | 0.000 | 0.686 | 0.907 | 110.238 | 8.829 | 1038.096 | 23 |
| TD3 | 12.526 | 0.000 | 0.000 | 0.571 | 0.842 | 115.012 | 7.646 | 558.289 | 20 |
| SAC | 20.000 | 0.056 | 0.057 | 1.404 | 0.491 | 101.299 | 5.104 | 522.968 | 36 |
| PPO | 13.072 | 0.000 | 0.000 | 0.773 | 1.333 | 107.580 | 5.858 | 450.117 | 16 |
| DQN | 10.353 | 0.000 | 0.000 | 0.582 | 1.173 | 111.461 | 7.774 | 602.667 | 3 |

Ce sont les moyennes des trois moyennes par graine. Le temps avant équilibre n'apparaît pas, car
aucune évaluation finale ne contient de capture d'une seconde. Les mesures sur l'épisode entier
s'arrêtent à la faute physique : un épisode raté plus court peut donc avoir une intégrale d'effort
ou une erreur de position plus faible. Le temps passé près de la verticale ignore la vitesse et le
centrage : il comprend donc des passages rapides qui ne respectent pas le critère de stabilité.

| Algorithme | RMS d'angle, cinq dernières secondes (deg) | RMS de vitesse angulaire, cinq dernières secondes (rad/s) |
| --- | --- | --- |
| DDPG | 103.432 | 51.492 |
| TD3 | 103.137 | 28.533 |
| SAC | 102.293 | 20.228 |
| PPO | 102.464 | 47.622 |
| DQN | 103.411 | 40.480 |

Les mesures de la fenêtre finale n'utilisent que les épisodes qui atteignent les 1000 transitions,
puis font la moyenne des graines disponibles. Elles décrivent les épisodes qui survivent, y compris
les politiques qui continuent à tourner au lieu de tenir l'équilibre.

### Progression par point de contrôle

| Algorithme | Pas | Réussites / 36 | Captures / 36 | Sorties de rail / 36 |
| --- | --- | --- | --- | --- |
| DDPG | 10000 | 0 | 0 | 36 |
| DDPG | 25000 | 0 | 1 | 28 |
| DDPG | 50000 | 0 | 0 | 13 |
| TD3 | 10000 | 0 | 0 | 36 |
| TD3 | 25000 | 0 | 0 | 24 |
| TD3 | 50000 | 0 | 0 | 16 |
| SAC | 10000 | 0 | 0 | 24 |
| SAC | 25000 | 0 | 0 | 36 |
| SAC | 50000 | 0 | 0 | 0 |
| PPO | 10000 | 0 | 0 | 35 |
| PPO | 25000 | 0 | 0 | 24 |
| PPO | 50000 | 0 | 0 | 20 |
| DQN | 10000 | 0 | 0 | 36 |
| DQN | 25000 | 0 | 0 | 31 |
| DQN | 50000 | 0 | 0 | 33 |

Au point de contrôle zéro, chaque évaluation compte zéro capture, zéro réussite et douze sorties de
rail par graine. DDPG a fait une capture avec la graine 6666 à 25000 pas, mais sa politique finale
n'a pas gardé ce comportement.

### Diagnostic de la récompense et du comportement

Les politiques SAC finales ont fait en moyenne de 33 à 45 tours nets absolus pendant les épisodes de
vingt secondes. Voici la moyenne des composantes de leur récompense :

| Graine | Récompense de hauteur | Récompense de régulation | Part de la hauteur dans le total | Tours nets absolus |
| --- | --- | --- | --- | --- |
| 4444 | 0.5074 | 0.0071 | 98.63% | 43.85 |
| 5555 | 0.5460 | 0.0361 | 93.80% | 44.64 |
| 6666 | 0.5163 | 0.0122 | 97.70% | 33.01 |

Le terme de hauteur récompense chaque passage en haut et ne pénalise directement ni la vitesse
angulaire ni l'effort. Le terme de régulation apporte ces préférences, mais son exponentielle
devient minuscule aux grandes vitesses que ces politiques atteignent. Le comportement observé est
cohérent avec une stratégie apprise de rotation, qui gagne la récompense de hauteur sans s'arrêter
debout. Cela ne prouve pas un mécanisme d'optimisation unique et ne rend pas l'équilibre
mathématiquement impossible : debout, centré et immobile reste le maximum global de la récompense
ordinaire.

Avec les configurations fixes et des budgets de 50000 pas, cette formule additive plus simple n'a
pas amélioré PPO et a supprimé les réussites finales que SAC et TD3 avaient avec la récompense
d'origine. La comparaison change à la fois la formule et l'échelle de la récompense ; elle ne dit
pas quelle composante, quelle interaction de réglages ou quel comportement d'exploration explique
tout l'effet. Trois graines n'établissent pas un classement universel. Le profil 2 reste disponible
pour l'examiner. La carte enregistrée et l'environnement restent par défaut sur le profil 0
d'origine.

### Fichiers et configuration

Le [registre complet de 60 lignes](../DeepRL/research/cartpole_additive_reward_runs_summary.csv)
contient toutes les mesures physiques, les compteurs natifs des points de contrôle, les préfixes
exacts des modèles et les preuves d'isolation et de chargement. La comparaison précédente est
décrite dans [CartPoleSwingUp.md](CartPoleSwingUp.md).

![Récompense d'origine et récompense additive](../DeepRL/research/figures/cartpole_additive_reward_comparison.png)

Les barres sont des moyennes sur trois graines ; les points montrent chaque graine d'entraînement.
Les douze départs d'une politique sont des mesures répétées, et les points ne sont pas des
intervalles de confiance.

Pour essayer la nouvelle récompense en PIE, mettez `RewardProfile` à 2 sur l'instance
d'environnement. Choisissez un adaptateur existant avec `AgentActor` sur le runner, et réglez
`Seed`, `MaxRunSteps` et `ModelPath` comme d'habitude. Utilisez un nouveau préfixe de modèle avant
de sauvegarder. Charger une politique native ne sélectionne pas automatiquement sa récompense
d'environnement.
