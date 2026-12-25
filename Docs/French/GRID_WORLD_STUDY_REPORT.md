# Étude Grid World : composants, réglages et comparaison de Rainbow DQN

*Copie française de [GRID_WORLD_STUDY_REPORT.md](../DeepRL/research/GRID_WORLD_STUDY_REPORT.md). Le texte anglais est la
référence. Les nombres gardent le point décimal.*

État : 9 novembre 2026. Périmètre : les agents discrets du plugin (DQN simple, NoisyNet et les
composants de Rainbow) sur le Grid World 10×10, époque 2 du moteur. Les agents continus (DDPG, TD3,
SAC, PPO) sont couverts par les études cart-pole, dans
[`CartPoleRewardStudy.md`](CartPoleRewardStudy.md), et ne font pas partie de ce rapport.

Ce rapport résume l'étude et se lit seul. Chaque essai terminé a une ligne dans
[`runs_summary_epoch2.csv`](../DeepRL/research/runs_summary_epoch2.csv) (1 134 essais) ou dans
[`runs_summary.csv`](../DeepRL/research/runs_summary.csv) (1 417 essais de l'époque précédente du
moteur).

## Résumé

1. **Avec le même effort de réglage pour chaque agent, les composants de Rainbow apportent environ 2
   à 3 points de réussite à 50 000 pas d'entraînement et au plus 1 point (non établi) à 150 000
   pas.** Sur cinq graines jamais utilisées pour le réglage, les agents réglés atteignent 97.78 %
   (R52, NoisyNet + C51 + PER), 97.34 % (R55, Rainbow sans n-step), 96.24 % (NoisyNet) et 94.64 %
   (DQN simple) à 50 000 pas, puis 98.36 %, 98.10 %, 97.30 % et 97.62 % à 150 000 pas.
2. **L'essentiel de l'écart observé au début venait des réglages du DQN simple, pas de
   l'algorithme.** Avec les réglages par défaut, les mêmes graines donnaient 95.48 % pour R55 et
   86.70 % pour le DQN simple (8.8 points). Une mémoire de rejeu plus petite, une couche cachée plus
   large et un plancher d'epsilon plus bas amènent le DQN simple à 94.64 %.
3. **NoisyNet, C51 et le rejeu priorisé (PER) forment le noyau utile de Rainbow.** Double DQN
   apporte peu, et Dueling rien de mesurable. Ce sont les retours à plusieurs pas (n-step) qui
   freinent l'agent Rainbow complet : R55, qui ne les utilise pas, bat Rainbow complet de 6 points.
4. **Le budget d'entraînement compte plus que l'algorithme.** Tripler les pas ajoute 3.0 points au
   DQN simple et 0.6 point à R52 ; plus un agent est faible à 50 000 pas, plus il y gagne.
5. **La conception de la récompense a décidé si certains agents pouvaient apprendre.** Un coût de
   visite dense, que l'on croyait inactif, et un coût de pas de −0.2 faisaient s'effondrer les
   agents à plusieurs pas et C51. Ils ont été trouvés et retirés avant la comparaison ci-dessous.
6. **Limites :** cinq graines (le test exact apparié ne peut pas descendre sous p = 0.0625), une
   seule famille de cartes 10×10, des réglages choisis à 50 000 pas. Rien ne dit que le classement
   tient sur d'autres tâches.

![Réussite des quatre agents sur cinq nouvelles graines](../DeepRL/research/figures/fig1_final_comparison.png)

*Figure 1. Réussite sur 1 000 grilles aléatoires, moyenne et écart-type sur cinq graines jamais
utilisées pour le réglage (6666, 7777, 8888, 9999, 101010). Avec les réglages par défaut, les agents
s'étalent sur 8.8 points ; réglés, à 150 000 pas, les quatre agents tiennent dans 1.06 point.*

## 1. But

Le plugin propose un agent DQN avec six composants combinables : Double DQN, réseaux Dueling,
NoisyNet, retours à plusieurs pas, rejeu priorisé et valeurs distributionnelles C51. Avec les six
composants actifs, l'agent est Rainbow. L'étude répond à trois questions que les utilisateurs se
poseront :

- Quels composants valent leur coût de calcul ?
- Quels réglages comptent, et quelles sont de bonnes valeurs par défaut ?
- La comparaison entre agents est-elle juste, c'est-à-dire chaque agent reçoit-il le même effort de
  réglage ?

Tout l'apprentissage est en C++ natif ; il n'y a ni Python ni moteur externe d'apprentissage
profond.

## 2. Protocole expérimental

### Environnement et mesures

- **Tâche.** Un Grid World 10×10 régénéré au hasard à chaque épisode (17 cases de lave, 8 murs, un
  bonus à atteindre), rayon de vue 3, réseau 198-128-64-4 sauf si une largeur est indiquée, 50 000
  pas d'entraînement sauf indication contraire.
- **Récompense (version actuelle).** Coût de visite dense désactivé, lave −10, fin pour répétition
  −10, petit coût de pas borné.
- **Réussite sur grille.** Part des 1 000 derniers épisodes d'évaluation, sur des cartes aléatoires,
  où l'agent atteint le but.
- **Suite difficile.** 20 cartes fixes dessinées à la main, un épisode par carte et par point de
  contrôle. Elle est bruitée (écart-type entre graines de 3.5 à 15.6 points) ; les écarts de moins
  de 10 points environ ne s'interprètent pas, et elle ne sert pas à classer les agents.
- **Boucles.** Part des épisodes qui se terminent à la limite de répétition ; c'est l'échec restant
  le plus fréquent.

### Agents

| Code | Agent | Composants |
|---|---|---|
| R00 | DQN simple | aucun, exploration epsilon-greedy |
| R04 | NoisyNet | NoisyNet (epsilon forcé à 0) |
| R52 | NoisyNet + C51 + PER | NoisyNet, C51, rejeu priorisé |
| R55 | Rainbow sans n-step | Double, Dueling, NoisyNet, PER, C51, cibles à 1 pas |
| R63 | Rainbow complet | R55 plus des retours à plusieurs pas (n = 2 ou 3) |

Les autres codes (R01 Double, R08 n-step, R16 PER, R36, R37, R38, R53, R54) sont des combinaisons
intermédiaires, utilisées dans les tests d'ajout et de retrait de composants ; le code représente
les composants actifs sous forme de masque de bits.

### Statistiques

Les configurations sont comparées sur les mêmes graines (comparaison appariée). Avec cinq graines,
le test exact apparié par changement de signe a un p minimal de 0.0625 (0.25 avec trois graines) :
aucune comparaison seule ne peut donc atteindre p < 0.05. Ce qui compte est la constance du signe
d'une graine à l'autre et la taille de l'effet. Les graines 1111 à 5555 servent à régler, les
graines 6666 à 101010 seulement à confirmer. Les valeurs p regroupées sur plusieurs cases
réutilisent les mêmes graines et sont optimistes.

### Infrastructure

Les campagnes ont tourné sans fenêtre sur une machine Linux (version Development, quatre processus
en parallèle). Le stockage d'expérience a été réécrit le 24 octobre 2026 (époque 2 du moteur) ; tous
les agents ont été mesurés de nouveau sur ce moteur, et les anciens résultats sont gardés dans un
registre séparé. Chaque préréglage de campagne a une empreinte SHA-256 enregistrée, et l'exécutable
a été vérifié avant chaque lancement.

## 3. Méthode

Chaque étape a posé une question précise, changé un seul facteur à la fois, confirmé sur de
nouvelles graines, et corrigé les conclusions précédentes quand une mesure les contredisait.

| Étape | Période (2026) | Essais | Question | Résultat principal |
|---|---|---:|---|---|
| Plan factoriel complet 2⁶ en 5×5 et 10×10 | Sept. | 512 | Lesquels des six composants aident ? | 5×5 saturé (DQN simple 98.3 %) ; 10×10 : DQN simple 82.8 %, Rainbow complet 18.5 % |
| Essai pilote des hyperparamètres, puis plan factoriel 10×10 v2 | 9–11 sept. | 410 | gamma, taux d'apprentissage, taille du réseau, rayon de vue | gamma 0.99 et lr 1e-3 : +7.2 points ; tous les agents à plusieurs pas à 0 % |
| Interventions sur la récompense | 13–26 sept. | 450 | Pourquoi les agents à plusieurs pas et C51 s'effondrent-ils ? | Coût de pas de −0.2 et coût de visite dense ; Rainbow 0 → 65.6 % une fois retirés |
| Retrait d'un composant, n = 2, 150k (époque 1) | 28 sept.–2 oct. | 45 | Quel composant limite Rainbow ? | Plusieurs pas (n = 3) : R55 86.8 % contre 65.6 % |
| Nouvelle mesure sur l'époque 2 du moteur | 24–25 oct. | 125 | Les résultats survivent-ils au changement de moteur ? | Oui : 0.7 à 2.2 points d'écart, aucune régression |
| Grille gamma × lr : DQN simple, puis chaque agent | 25–31 oct. | 509 | Comparer chaque agent à son meilleur (gamma, lr) | lr 1e-4 pour tous ; R55 95.48 % sur de nouvelles graines, devant tous les autres |
| Retrait d'un composant de R55 ; ajout progressif depuis NoisyNet | 31 oct.–3 nov. | 60 | Quels composants forment le noyau ? | NoisyNet + C51 + PER ; Double petit ; Dueling nul |
| Présélection des hyperparamètres (passes 1a, 1b) | 3–7 nov. | 276 | Quels réglages changent le résultat ? | Rejeu, largeur, plancher d'epsilon ; budget ; trois champs sans effet |
| Transfert en 5×5 | 7 nov. | 12 | Les réglages 10×10 se transfèrent-ils ? | Tous les agents saturent à 99.1–99.6 % |
| Passe 2 : réglage conjoint, cinq graines | 7 nov. | 107 | Même effort de réglage pour chaque agent | Écart du DQN simple à R55 : 9.8 → 2.6 points |
| Passe 3 : comparaison finale sur de nouvelles graines | 7–9 nov. | 45 | Classement final à 50k et 150k pas | Section 4.6 |

## 4. Résultats

### 4.1 La conception de la récompense a décidé si les agents à plusieurs pas pouvaient apprendre

Les premiers plans factoriels (septembre) laissaient tous les agents à plusieurs pas à 0 % avec un
gamma de 0.99, et C51 s'effondrait. Des interventions sur la récompense ont montré pourquoi :

- **Coût de pas de −0.2 :** mourir dans la lave valait mieux qu'errer. Le baisser à −0.01 a fait
  remonter Double + C51 de 40.7 % à 84.3 %.
- **Coût de visite dense** (documenté comme inactif, en fait actif, y compris à la première
  visite) : un échec lent coûtait plus cher qu'une mort immédiate. Le retirer a fait passer Rainbow
  complet de 0 % à 65.6 % et l'agent à plusieurs pas R08 de 2.1 % à 36.0 %, tandis que NoisyNet seul
  tombait de 94.6 % à 83.5 %. Aucune récompense testée n'est la meilleure pour tous les agents.
- **Coûts de visite bornés** (0.01 par visite, ou 0.02 par nouvelle visite) : ils se comportent
  comme l'absence de coût.
- **Échecs restants :** surtout des boucles, quand il faut un détour et que le but est hors de vue ;
  une meilleure route était visible dans 94 à 98 % des états de boucle. C'est donc un échec de la
  politique, pas une limite d'observation.

Avec la récompense actuelle, le DQN simple aux anciennes valeurs par défaut (gamma 0.99, lr 1e-3)
n'atteint que 68 à 71 % sur la carte 10×10, contre 86.9 % avec lr 1e-4. Les conclusions sur les
retours à plusieurs pas ont été tirées face à cette référence faible : les écarts entre agents
mesurés à cette époque sont donc exagérés, et certaines affirmations (par exemple « C51 est neutre
ou nuisible ») sont remplacées par ce qui suit.

### 4.2 Gamma et taux d'apprentissage par agent

Une grille de gamma (0.90, 0.95, 0.99) et de taux d'apprentissage (3e-4, 1e-4, 3e-5) a été lancée
pour chaque agent, resserrée autour du meilleur point avec cinq graines, puis confirmée sur de
nouvelles graines. Le taux d'apprentissage 1e-4 est le meilleur pour tous les agents, et l'ancienne
valeur par défaut 1e-3 est mauvaise pour les agents simples. Sur les nouvelles graines, R55
(95.48 %) devançait tous les autres agents sur les cinq graines (Rainbow complet avec n = 2 93.00,
NoisyNet 89.40, DQN simple 86.70). Pour R52, la réponse est plate pour un gamma de 0.90 à 0.99 avec
lr 1e-4 (93.9 à 94.1 %).

### 4.3 Quels composants comptent

Deux mesures indépendantes concordent (trois graines, gamma 0.99).

![Structure des composants](../DeepRL/research/figures/fig2_components.png)

*Figure 2. À gauche : points perdus quand on retire un composant de R55. À droite : réussite à
mesure que l'on ajoute des composants à NoisyNet.*

- NoisyNet, C51 et PER forment le noyau. Les retirer de R55 coûte 7.7, 4.5 et 2.5 points ; avec un
  gamma de 0.95, les pertes sont de 1.3, 2.3 et 0.3.
- C51 et PER se complètent : +2.5 et +0.5 séparément, +5.4 ensemble.
- Double apporte de 1.0 à 1.8 point. Dueling apporte au plus 0.6, et devient négatif avec un gamma
  de 0.95.
- Avec des retours à plusieurs pas (n = 2), NoisyNet devient indispensable (−9.67 points sans lui)
  et chacun des autres composants coûte de 1.2 à 1.7 point. Ce sont les retours à plusieurs pas, et
  non un composant précis, qui limitent Rainbow complet : 90.43 % contre 96.40 % pour R55.

### 4.4 Réglages du réseau et du rejeu

Une présélection facteur par facteur (28 variantes pour R55 et R52, 22 pour le DQN simple, trois
graines) a montré que la plupart des valeurs par défaut sont proches de l'optimum, avec des
exceptions nettes :

- **Aident :** une mémoire de rejeu plus petite (10 000 à 25 000 au lieu de 100 000, qu'un essai de
  50 000 pas ne remplit jamais), une couche cachée plus large (198-256-4) et, pour le DQN simple, un
  plancher d'epsilon de 0.01.
- **Nuisent :** ne mettre à jour le réseau cible que tous les 4 000 pas (−4.6 à −7.3 points), une
  quatrième couche cachée, sigma0 = 1.0 pour NoisyNet, une expérience minimale de 5 000.
- **Sans effet mesurable :** la taille des lots (un lot de 128 coûte 3.9 fois plus cher pour rien),
  les atomes et le support de C51, les paramètres alpha et beta0 de PER.

**Trois champs de configuration n'ont aucun effet dans le chemin des campagnes :**
`Train_every_n_steps` et `Network_updates_per_step` (24 essais identiques au bit près), et
`Gradient_clipping_val` pour les agents C51 (il agit bien sur le DQN simple). Les brancher ou les
retirer de la configuration reste à décider ; rien n'a été changé.

### 4.5 Le même effort de réglage pour chaque agent (passe 2)

Un plan factoriel sur cinq graines, mémoire de rejeu {10 000, 25 000, 100 000} × couche cachée
{128-64, 256} (× plancher d'epsilon {0.05, 0.01} pour le DQN simple), a été lancé pour chaque agent,
sur les graines 1111 à 5555 (réussite en %, moyenne de cinq graines) :

| Réglage | DQN simple | NoisyNet | R52 | R55 |
|---|---:|---:|---:|---:|
| Défaut (rejeu 100 000, couche 128-64, plancher d'epsilon 0.05) | 86.40 | 90.70 | 94.26 | 96.18 |
| Rejeu 25 000 | 89.90 | 94.16 | 96.96 | **97.68** |
| Rejeu 10 000 | 90.06 | 94.90 | 96.86 | non lancé |
| Couche 256 | 91.20 | 91.16 | 96.36 | 97.22 |
| Rejeu 25 000 + couche 256 | 94.34 | 95.48 | **97.52** | 97.26 |
| Rejeu 10 000 + couche 256 | 92.56 | **96.32** | 96.94 | non lancé |
| Rejeu 10 000 + couche 256 + plancher d'epsilon 0.01 | **95.12** | s.o. | s.o. | s.o. |

![Réglage du DQN simple](../DeepRL/research/figures/fig3_plain_dqn_tuning.png)

*Figure 3. Le DQN simple gagne 8.7 points grâce à trois réglages presque additifs. En pointillés :
R52 et R55 réglés, sur les mêmes graines.*

La meilleure configuration de chaque agent a été choisie avec une règle fixée avant les données : la
meilleure moyenne sur cinq graines, sauf si une combinaison à moins de 0.5 point coûte au moins 25 %
de moins. Le choix se fait sur les graines qui donnent les moyennes : l'avantage de chaque gagnant
est donc optimiste, et la passe 3 le mesure de nouveau. La couche large rend R52 deux fois plus
coûteux (85 contre 41 minutes par essai) pour 0.56 point de plus que le changement de mémoire seul,
et n'aide pas R55.

### 4.6 Comparaison finale sur de nouvelles graines (passe 3)

Chaque agent utilise sa configuration de la passe 2 (DQN simple : rejeu 10 000, couche 256, plancher
d'epsilon 0.01 ; NoisyNet : rejeu 10 000, couche 256 ; R52 : rejeu 25 000, couche 256 ; R55 : rejeu
25 000) sur cinq graines jamais utilisées pour le réglage, à 50 000 et 150 000 pas. Réussite sur
grille (%), écart-type entre graines entre parenthèses, minutes par essai :

| Agent | Défaut, 50k | Réglé, 50k | Réglé, 150k | Boucles (150k) | Suite difficile (150k) |
|---|---|---|---|---:|---:|
| R52 NoisyNet + C51 + PER | 95.44 (0.37), 40 min | **97.78** (0.43), 87 min | **98.36** (0.54), 265 min | 1.0 % | 87 % |
| R55 Rainbow sans n-step | 95.48 (0.66), 54 min | 97.34 (0.26), 58 min | 98.10 (0.53), 179 min | 1.4 % | 80 % |
| DQN simple | 86.70 (1.80), 18 min | 94.64 (0.78), 21 min | 97.62 (0.62), 70 min | 2.3 % | 86 % |
| NoisyNet | 89.40 (1.51), 28 min | 96.24 (0.42), 39 min | 97.30 (0.75), 113 min | 2.4 % | 82 % |

Les essais aux réglages par défaut de R00, R04 et R55 viennent d'une campagne de confirmation
précédente, sur les mêmes graines ; ceux de R52 font partie de la passe 3.

- **Les gains du réglage se reproduisent** : réglé contre défaut à 50k, DQN simple +7.94, NoisyNet
  +6.84, R52 +2.34, R55 +1.86, chacun sur 5 graines sur 5 (p = 0.0625). La passe 2 avait estimé
  +8.72, +5.62, +3.26 et +1.50.
- **À 50 000 pas**, le classement est R52 ≥ R55 > NoisyNet > DQN simple. R52 et R55 ne sont pas
  départagés (écart 0.44, quatre graines pour R52, une égalité, p = 0.125) ; chacun des autres
  écarts vaut 1.1 à 1.6 point, dans le même sens sur les cinq graines. À réglage égal, l'écart avec
  le DQN simple est de 2.70 points pour R55 et de 3.14 pour R52, contre 8.8 avec les réglages par
  défaut.
- **À 150 000 pas**, les quatre agents tiennent dans 1.06 point et rien n'est établi avec cinq
  graines : R52 devant le DQN simple +0.74 (4 graines sur 5, p = 0.19), R55 devant le DQN simple
  +0.48 (4 sur 5, p = 0.19), DQN simple devant NoisyNet +0.32.
- **Le budget aide surtout les agents les plus faibles** : tripler les pas ajoute 2.98 (DQN simple),
  1.06 (NoisyNet), 0.76 (R55) et 0.58 (R52).
- **Échecs à 150 000 pas** : boucles 1.0 % (R52), 1.4 % (R55), 2.3 % (DQN simple), 2.4 %
  (NoisyNet) ; morts dans la lave 0.0 à 0.6 %. La suite difficile (65 à 87 % selon les
  configurations) ne classe pas les agents.

![Courbes d'apprentissage](../DeepRL/research/figures/fig4_learning_curves.png)

*Figure 4. Courbes d'apprentissage moyennes des agents réglés (cinq nouvelles graines). NoisyNet
atteint 80 % de réussite en premier (12 000 pas) ; les autres vers 20 000. L'avance de R52 sur le
DQN simple en nombre de pas, mesurée avant le réglage (20 000 contre 32 000 pas), disparaît une fois
le DQN simple réglé.*

### 4.7 Coût de calcul

![Réussite selon le temps de calcul](../DeepRL/research/figures/fig5_success_vs_time.png)

*Figure 5. Réussite selon les minutes par essai (à titre indicatif : le temps dépend de la charge de
la machine). Cercles vides : réglages par défaut ; cercles pleins : réglés, 50k pas ; losanges :
réglés, 150k pas.*

La façon la moins chère d'atteindre 97 % est R55 réglé à 50 000 pas (58 minutes), puis le DQN simple
à 150 000 pas (70 minutes), puis R52 à 50 000 pas (87 minutes). À 150 000 pas, R52 et R55 coûtent
265 et 179 minutes pour 98.4 et 98.1 %.

### 4.8 La carte 5×5

Avec les réglages de la carte 10×10 repris tels quels, les quatre agents atteignent 99.07 à
99.63 % : la carte 5×5 ne les départage plus. L'ancien écart en 5×5 (DQN simple 87.2 %, R55 98.9 %)
venait du taux d'apprentissage 1e-3 : avec lr 1e-4, le DQN simple gagne 12.6 points, NoisyNet 10.5
et R55 0.7.

## 5. Limites

- **Cinq graines.** Le p exact apparié minimal est 0.0625 : aucune comparaison seule n'est
  significative au sens habituel, et la plupart des écarts à 150 000 pas ne sont pas établis.
- **Sélection sur les graines de réglage.** Les gagnants de la passe 2 ont été choisis sur les
  graines qui donnent leurs moyennes ; de nouvelles graines confirment les gains (même sens, même
  ordre de grandeur), mais ne retirent pas ce biais des autres comparaisons.
- **Une seule famille de cartes.** Cartes aléatoires 10×10, rayon de vue 3, récompense actuelle.
  Rien ici ne montre que le classement tient sur des cartes plus difficiles, en 20×20, sur d'autres
  tâches ou avec une autre récompense ; aucune récompense n'était la meilleure pour tous les agents.
- **Réglé à 50 000 pas.** Les réglages n'ont pas été refaits pour 150 000 pas (taux d'apprentissage
  plus bas, mémoire plus grande), et aucun budget au-delà de 150 000 pas n'a été testé.
- **Réglage partiel.** Les paramètres ont été examinés un par un (trois graines) ; seuls la taille
  de la mémoire, la largeur et le plancher d'epsilon ont été croisés. La plus petite mémoire testée
  (10 000) est le meilleur niveau pour le DQN simple et NoisyNet : l'optimum est peut-être plus bas
  encore ; R55 n'a pas été lancé à 10 000 ; le plancher d'epsilon n'a varié que pour le DQN simple.
- **Suite difficile bruitée.** 20 cartes, un épisode chacune ; elle ne classe aucun agent de façon
  fiable.
- **Les temps de calcul sont indicatifs.**

## 6. Conseils pratiques

Ce sont des points de départ tirés d'un seul environnement, à vérifier sur votre propre tâche ; ils
ne sont pas appliqués comme valeurs par défaut du plugin.

- Réglez la taille de la mémoire de rejeu, la largeur des couches et le taux d'apprentissage avant
  de choisir un algorithme. Pour un budget d'environ 50 000 pas, l'étude favorise lr 1e-4, une
  mémoire de 10 000 à 25 000 (d'un cinquième à la moitié du budget), une couche cachée de 256
  unités, une mise à jour de la cible tous les 1 000 pas ou moins et, pour les agents
  epsilon-greedy, un plancher d'epsilon de 0.01.
- Un DQN simple bien réglé est une référence solide et peu coûteuse. NoisyNet + C51 + PER (R52) a
  donné le meilleur niveau final ; R55 a donné le meilleur niveau par unité de calcul à 50 000 pas.
- Dueling n'a montré ici aucun bénéfice mesurable, et Double un petit. Les retours à plusieurs pas
  nuisent à Rainbow complet et demandent leur propre réglage (gamma plus bas, mise à jour de la
  cible) quand on les utilise.
- Vérifiez la récompense avant d'accuser l'algorithme : un coût de pas ou de visite qui rend la mort
  moins chère que l'exploration a fait échouer des familles entières d'agents.
- Comparez les agents avec le même effort de réglage, et confirmez sur des graines qui n'ont pas
  servi au réglage.

## 7. Données

- Chaque essai terminé a une ligne dans
  [`runs_summary_epoch2.csv`](../DeepRL/research/runs_summary_epoch2.csv) (époque 2 du moteur) ou
  dans [`runs_summary.csv`](../DeepRL/research/runs_summary.csv) (époque 1) : ses composants, sa
  graine, ses réglages, sa carte et ses résultats.
- Les tableaux de campagne, les scripts qui les ont générés et ceux qui ont dessiné les figures ne
  sont pas publiés.
