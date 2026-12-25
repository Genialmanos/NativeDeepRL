# Cart-pole : la récompense avec freinage selon la hauteur

*Copie française de [CartPoleCaptureReward.md](../DeepRL/CartPoleCaptureReward.md). Le texte anglais est la
référence. Les nombres gardent le point décimal.*

Date de l'expérience : 2026-10-08. Cette ablation limitée part de la récompense de swing-up
d'origine. Elle change la préférence sur la vitesse angulaire près de la verticale et garde les
facteurs d'origine de position et de commande.

## Hypothèse et formule figées

Avec la récompense d'origine, SAC obtenait 24/36 réussites finales et TD3 5/36. L'expérience
additive (hauteur plus régulation) n'a donné aucune réussite finale pour les cinq algorithmes. Ses
politiques SAC tournaient sans arrêt : la hauteur apportait de 93.80% à 98.63% de la récompense
moyenne, avec 33 à 45 tours nets absolus en moyenne par épisode de vingt secondes. Ces mesures
invitent à tester une préférence plus forte pour une arrivée lente à la verticale ; elles ne
prouvent pas une cause unique de l'échec d'apprentissage.

On note theta l'angle par rapport à la verticale, x la position du chariot en mètres, omega la
vitesse angulaire en rad/s et u l'action normalisée dans [-1, 1] :

```text
H = (1 + cos(theta)) / 2
G = (1 + exp(-ln(10) * (x / 2)^2)) / 2
T = exp(-ln(10) * (omega / 5)^2)
Q = 1 - 0.2 * u^2
Récompense ordinaire d'origine = H * G * Q * (1 + T) / 2
Récompense ordinaire du profil 3 = H * G * Q * ((1 - H) + H * T)
```

Le facteur de vitesse est faible près du bas, ce qui laisse prendre de l'élan pour le swing-up, et
se rapproche de T près de la verticale. Debout, centré et immobile, la récompense vaut toujours 1.
Debout et centré à 5 rad/s, avec une action instantanée nulle, elle vaut 0.1 au lieu de 0.55 à
l'origine. La récompense ordinaire reste dans [0, 1]. Une sortie de rail donne -1 ; les transitions
invalides donnent zéro et ne sont pas enregistrées. À la limite de temps, la transition reçoit la
récompense ordinaire avec une troncature, et non une terminaison physique. Il n'y a ni bonus de
réussite ni arrêt anticipé.

C'est une hypothèse propre à ce projet. La structure en produit d'origine s'appuie sur
l'[implémentation du cart-pole de DeepMind](https://github.com/google-deepmind/dm_control/blob/main/dm_control/suite/cartpole.py).
La modulation par la hauteur proposée ici n'est présentée ni comme leur récompense publiée, ni comme
une mise en forme par potentiel.

## Protocole

- SAC, TD3, PPO et DDPG : 50 000 transitions d'entraînement natives par graine, avec les graines
  4444, 5555 et 6666 ; 12 essais et 600 000 pas d'entraînement au total.
- Modèles neufs, et mêmes configurations de réseau, d'optimiseur et d'exploration que l'expérience
  d'origine ; aucun réglage d'hyperparamètre pendant cette ablation.
- Même dynamique analytique sur le cercle complet, mêmes observations, pas de 20 ms, horizon de
  1 000 pas, même distribution des départs et 12 départs d'évaluation fixes par point de contrôle.
- Évaluation à 0, 10 000, 25 000 et 50 000 pas. Les trajectoires initiales doivent être exactement
  celles de l'expérience d'origine, sauf les valeurs de récompense.
- Réussite finale : aucune terminaison physique pendant l'épisode, et chaque échantillon des cinq
  dernières secondes à moins de 10 degrés de la verticale, à moins de 0.5 m du centre, sous 0.5 m/s
  de vitesse du chariot et sous 0.5 rad/s de vitesse angulaire.
- Une capture demande une seconde consécutive sous ces mêmes seuils de stabilité. Faire une capture
  puis perdre l'équilibre ne compte pas comme une réussite finale.
- L'évaluation utilise des acteurs Blueprint temporaires chargés séparément. L'état natif du modèle,
  de l'optimiseur, de la mémoire de rejeu et du rollout ne doit pas changer pendant l'évaluation.
- Les points de contrôle finaux rechargés doivent reproduire toutes les trajectoires d'évaluation
  finales.

Les algorithmes natifs sur CPU font toutes les actions et toutes les mises à jour. DQN passe la
validation d'intégration de la nouvelle récompense, mais ne fait pas partie de cette campagne
d'entraînement de 600 000 pas.

## Validation

La récompense est calculée par `ComputeContinuousReward` dans `BP_CartPoleSwingUpEnvironment`. La
valeur par défaut de `RewardProfile` reste 0, et les profils 0, 1 et 2 ne changent pas.

Le contrôle préliminaire en PIE a réussi pour le départ en bas, la variation reproductible, la
dynamique sur tous les angles, le sens de la force, les entrées finies, la sortie de rail et la
limite de temps. Il a vérifié 63 cas de la nouvelle récompense et sa symétrie en miroir, 252 cas des
profils conservés, et 1 152 transitions préliminaires séparées pour chacun des cinq adaptateurs,
avec l'isolation de l'évaluation et le chargement natif des points de contrôle. Ces 5 760
transitions préliminaires ne font pas partie de l'expérience de 600 000 pas.

## Résultats

La campagne a terminé les 12 essais : exactement 600 000 pas d'entraînement natifs, 48 évaluations
de points de contrôle de douze départs (576 épisodes), et 144 épisodes finaux rejoués en plus pour
vérifier le rechargement. Aucun réglage de récompense ou d'algorithme n'a changé après le gel. Les
transitions préliminaires sont comptées à part.

| Algorithme | Réussites, origine / 36 | Réussites, additive / 36 | Réussites, profil 3 / 36 | Captures, profil 3 / 36 | Sorties de rail, profil 3 / 36 |
| --- | --- | --- | --- | --- | --- |
| DDPG | 0 | 0 | 0 | 0 | 9 |
| TD3 | 5 | 0 | 0 | 0 | 35 |
| SAC | 24 | 0 | 36 | 36 | 0 |
| PPO | 0 | 0 | 0 | 0 | 24 |

| Algorithme | Réussites, graine 4444 / 12 | Réussites, graine 5555 / 12 | Réussites, graine 6666 / 12 |
| --- | --- | --- | --- |
| DDPG | 0 | 0 | 0 |
| TD3 | 0 | 0 | 0 |
| SAC | 12 | 12 | 12 |
| PPO | 0 | 0 | 0 |

| Algorithme | Temps avant capture (s) | Durée stable totale (s) | Plus longue durée stable (s) | RMS du chariot (m) | RMS d'angle (deg) | RMS de la force (N) | Intégrale d'effort (N2 s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DDPG | N/A | 0.122 | 0.117 | 0.928 | 98.655 | 7.868 | 893.194 |
| TD3 | N/A | 0.000 | 0.000 | 1.179 | 86.122 | 5.432 | 152.626 |
| SAC | 5.013 | 15.119 | 14.516 | 0.326 | 40.848 | 2.329 | 108.970 |
| PPO | N/A | 0.000 | 0.000 | 1.174 | 119.292 | 4.639 | 127.605 |

Les mesures sont des moyennes par épisode. Le temps de capture ne concerne que les épisodes avec
capture. Les RMS d'angle et de chariot couvrent tout l'épisode, swing-up compris. La force est en
newtons ; l'intégrale d'effort est la somme des carrés de la force, multipliée par le pas de
simulation de 20 ms. Les épisodes qui finissent par une sortie de rail peuvent durer moins de 20 s.
Les 36 départs sont des mesures répétées de trois politiques, pas 36 entraînements indépendants. Il
faut garder les résultats par graine pour interpréter une amélioration.

| Algorithme | Pas | Réussites / 36 | Captures / 36 | Sorties de rail / 36 |
| --- | --- | --- | --- | --- |
| DDPG | 0 | 0 | 0 | 36 |
| DDPG | 10000 | 0 | 0 | 36 |
| DDPG | 25000 | 0 | 0 | 24 |
| DDPG | 50000 | 0 | 0 | 9 |
| TD3 | 0 | 0 | 0 | 36 |
| TD3 | 10000 | 0 | 0 | 36 |
| TD3 | 25000 | 0 | 0 | 24 |
| TD3 | 50000 | 0 | 0 | 35 |
| SAC | 0 | 0 | 0 | 36 |
| SAC | 10000 | 0 | 0 | 12 |
| SAC | 25000 | 24 | 24 | 1 |
| SAC | 50000 | 36 | 36 | 0 |
| PPO | 0 | 0 | 0 | 36 |
| PPO | 10000 | 0 | 0 | 32 |
| PPO | 25000 | 0 | 0 | 32 |
| PPO | 50000 | 0 | 0 | 24 |

Chaque essai hors politique a enregistré exactement 50 000 transitions de rejeu et 49 001 appels
réussis de mise à jour native. PPO a fait 97 mises à jour de rollout et conservé 336 échantillons.
Ces unités de mise à jour sont différentes et ne représentent pas la même charge de calcul. Chaque
évaluation de point de contrôle était isolée, et les douze politiques finales chargées ont reproduit
exactement leurs trajectoires déjà mesurées.

[Registre complet des points de contrôle](../DeepRL/research/cartpole_capture_reward_runs_summary.csv).

![Récompense d'origine et freinage selon la hauteur](../DeepRL/research/figures/cartpole_capture_reward_comparison.png)

Les barres sont des moyennes sur trois graines et les points montrent chaque graine d'entraînement.

### Interprétation et contrôles supplémentaires

La récompense candidate fait passer les réussites finales de SAC de 24/36 à 36/36 : chaque graine
d'entraînement réussit les douze départs. Deux graines réussissaient déjà 12/12 à 25 000 pas, alors
qu'il n'y avait encore aucune réussite avec la récompense d'origine. Pour SAC, le plus long
intervalle stable moyen passe de 11.466 à 14.516 s, le RMS du chariot baisse de 0.378 à 0.326 m et
le RMS moyen de la force baisse de 2.406 à 2.329 N. Le temps moyen avant capture reste proche :
5.107 contre 5.013 s.

L'amélioration espérée sur plusieurs algorithmes n'est pas atteinte. TD3 perd ses cinq réussites
d'origine et compte 35 sorties de rail au lieu de 19. PPO n'a toujours ni capture ni réussite, et
ses sorties de rail passent de 2 à 24. DDPG n'a ni capture ni réussite, et neuf sorties de rail au
lieu de cinq. Ses brefs moments stables n'atteignent pas la seconde exigée pour une capture. Dans
cette expérience, la candidate est donc une variante utile pour SAC, mais pas une meilleure
récompense commune aux cinq algorithmes. Le profil d'origine reste celui enregistré par défaut. Avec
ces configurations et ces budgets fixes, la récompense seule n'a pas débloqué PPO ni DDPG. Cela ne
prouve pas qu'une autre récompense ne pourrait jamais les aider, et ne désigne pas une cause unique
d'implémentation ou d'exploration. D'autres réglages demandent leur propre expérience, avec un
protocole fixé à l'avance.

Après l'entraînement, un examen des 450 000 transitions hors politique enregistrées a vérifié que
les entrées sont finies, les actions bornées, la récompense alignée sur l'état d'après la
transition, et que les masques de rail, la continuité des états et les limites de 1 000 pas sont
corrects. L'erreur maximale sur la récompense est inférieure à 5.7e-8. Les 1 008 échantillons de
rollout PPO conservés sont tous finis, et leurs actions normalisées correspondent aux actions
enregistrées avant tanh. Les 997 transitions ordinaires dont l'état suivant est disponible suivent
la formule de récompense ; les récompenses de limite et le dernier échantillon de chaque rollout ne
font pas partie de cette comparaison, car leur état suivant n'est pas stocké dans le fichier annexe.
Les contrats d'origine de l'adaptateur PPO pour la terminaison et la troncature ne changent pas.

Après l'entraînement, le Blueprint compilé a aussi passé un nouveau contrôle des distances en PIE :
72 angles à trois positions du chariot, 4 752 contrôles entre maillages et obstacles, et un écart
minimal de 41 cm avec le sol, pendule en bas. Les propriétés de la caméra correspondent à la vue
orthographique d'origine de 1050 cm. Ce contrôle porte sur les limites actuelles des composants ;
les captures d'écran de la validation d'origine restent valables pour la géométrie, qui n'a pas
changé.

## Configuration et comparaisons

Mettez RewardProfile = 3 sur une instance temporaire de l'environnement pour choisir cette
récompense. La carte et les Blueprints enregistrés gardent par défaut le profil 0 d'origine. Charger
un point de contrôle natif ne sélectionne pas automatiquement le profil de récompense. Le registre
donne le nom du modèle de chaque point de contrôle ; ces modèles ne sont pas publiés.

Expériences précédentes : [swing-up d'origine](CartPoleSwingUp.md) et
[récompense additive](CartPoleAdditiveReward.md).
