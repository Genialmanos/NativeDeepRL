# Swing-up du cart-pole

*Copie française de [CartPoleSwingUp.md](../DeepRL/CartPoleSwingUp.md). Le texte anglais est la
référence. Les nombres gardent le point décimal.*

La carte séparée `/Deep_Learning_and_Reinforcement_Learning/Demo_Plugin/Maps/Map_CartPoleSwingUp`
commence avec le pendule en bas. Le chariot applique une force horizontale pour redresser le
pendule, puis pour le garder en équilibre.

## Lancer et configurer

Pour lancer la démo depuis l'écran d'accueil, choisissez `CartPole_swing_up` sur la carte
`Maps/Menu` du plugin, avec DDPG, TD3, SAC, PPO ou Deep Q-Learning ; un essai lancé depuis le menu
remplace, pour cet essai seulement, la graine, le budget, le préfixe de modèle et les paramètres
physiques réglés à la main sur cette carte. Voir le
[menu d'expériences](../DeepRL/EXPERIMENT_MENU.md#continuous-maps-cart-pole).

Les réglages de la carte acceptent une longueur totale de rail de **2–10 m**, une longueur totale de
pendule de **0.5–1.2 m** et une force maximale de **5–20 N**, avec des valeurs par défaut de **4.8
m**, **1 m** et **10 N**. Les valeurs sont stockées dans les préréglages ; les anciens préréglages
utilisent les valeurs par défaut. Les fichiers de modèle ne contiennent pas ces réglages : avec une
physique personnalisée, rechargez le préréglage correspondant.

Ouvrez `Map_CartPoleSwingUp`, lancez PIE et cliquez dans sa fenêtre. Le démarrage est manuel. `A` /
`D` poussent à gauche / à droite, `R` remet le pendule en bas et Espace met en pause. `T` démarre ou
redémarre l'entraînement, `E` évalue et `M` revient au contrôle manuel. `F5` sauvegarde et `F9`
charge le modèle configuré et arrête le runner. En mode interactif, `E` répète les six inclinaisons
centrées, pendule en bas. La campagne de recherche utilise le protocole d'évaluation séparé à 12
départs décrit plus bas, avec des décalages de chariot et de vitesse, et enregistre toutes ses
mesures de son côté.

Sur le `ContinuousRLRunner` du niveau, réglez `AgentActor` sur `SwingUpAgent_DDPG`,
`SwingUpAgent_TD3`, `SwingUpAgent_SAC`, `SwingUpAgent_PPO` ou `SwingUpAgent_DQN`. Réglez `Seed`,
`MaxRunSteps` et `ModelPath` sur ce même acteur. Par défaut, la carte utilise la graine 4444, un
budget de 50000 pas et un préfixe unique sous `Saved/Models/CartPoleSwingUp/Manual_<guid>/Agent`. Un
budget de zéro signifie un entraînement sans limite ; l'expérience utilise toujours un budget
explicite. `AcceleratedTraining` et `StepsPerTick` règlent des séries bornées de pas ; le temps
simulé reste de 20 ms par transition. `AutoStart` peut démarrer l'entraînement à l'entrée en PIE.

`ModelPath` est relatif à `Saved/Models` et ne contient pas les extensions de fichiers natives.
Choisissez l'agent correspondant, réglez le préfixe, puis appuyez sur F9 et ensuite sur E. Utilisez
un nouveau préfixe avant F5 pour conserver les points de contrôle des expériences. Les modèles
absents ou incompatibles sont rejetés sans remplacer l'agent actuel. Les anciens modèles d'équilibre
ont d'autres dimensions d'observation et ne peuvent pas servir de politiques de swing-up. Les
modèles sauvegardés permettent une évaluation déterministe ; le format natif n'enregistre pas tous
les flux aléatoires d'entraînement ni tout l'état des réseaux cibles, qu'il faudrait pour reprendre
un entraînement aléatoire à l'identique.

## Architecture

Les `BP_ContinuousRLRunner`, `BPI_ContinuousEnvironment` et `BPI_ContinuousAgent` existants sont
réutilisés sans changement. Les quatre adaptateurs continus déduisent leurs dimensions de
l'environnement : leurs Blueprints existants sont donc réutilisés. `Actor_Agent_DQN_SwingUp` est un
adaptateur séparé, à angle périodique. Les acteurs, les composants de scène, la caméra, les entrées,
les départs, les observations, les récompenses et l'avancement de l'expérience restent en Blueprint.
Les réseaux, les optimiseurs, le rejeu, les rollouts et l'apprentissage tournent dans les
implémentations natives existantes, sur CPU. Il n'y a ni moteur Python d'apprentissage ou
d'inférence, ni chemin CUDA.

`UCartPoleSwingUpDynamics::StepCartPoleSwingUpConfigured` est une fonction pure, qui ne manipule que
des données : en entrée, l'état, l'action, le nombre de pas faits et `FCartPoleParameters` ; en
sortie, l'état suivant, les indicateurs et la validité. Elle ne cherche aucun acteur et ne modifie
aucun état appartenant aux Blueprints. Le point d'entrée d'origine, `StepCartPoleSwingUp`, utilise
les paramètres physiques par défaut.

La carte est `Maps/Map_CartPoleSwingUp`, l'environnement `Blueprints/BP_CartPoleSwingUpEnvironment`
et l'adaptateur DQN `Blueprints/Actor_Agent_DQN_SwingUp`. La partie native est dans
`Public/CartPoleSwingUpDynamics.h` et `Private/CartPoleSwingUpDynamics.cpp`, testée par
`Private/Tests/CartPoleSwingUpDynamicsTests.cpp` dans le module de tests.

## Physique, observations et limites

Le modèle plan analytique garde un chariot de 1 kg, un pendule de 0.1 kg et une gravité de 9.8 m/s².
Il utilise la longueur totale de pendule choisie et une action normalisée `u` dans `[-1,1]`, qui
donne `F = maximum force * u`. Les valeurs par défaut restent 1 m et 10 N. L'angle zéro est la
verticale haute ; ±pi est le bas. RK4 fait quatre sous-pas de 5 ms par pas externe de 20 ms et
ramène l'angle dans `[-pi,pi)`. Aucune position angulaire ne termine un épisode, pas même le passage
par 90 degrés.

La faute physique est `abs(x) > track length / 2` (2.4 m par défaut). Au bout de 1000 transitions,
l'épisode est tronqué par la limite de temps de 20 secondes. Une sortie de rail au même instant
l'emporte sur la troncature. Une entrée invalide ou non finie est rejetée sans enregistrer de
transition. Le runner enregistre la vraie observation suivante avant tout nouveau départ. Les
algorithmes hors politique ne coupent le bootstrap qu'en cas de terminaison. PPO utilise son
bootstrap existant à la limite de temps et sa limite de rollout pour ne pas traverser un nouveau
départ.

Les observations continues sont `[x/(track length/2), v/3, sin(theta), cos(theta), omega/6]`. La
position et la vitesse sont en mètres et en secondes, et la vitesse angulaire en radians par
seconde. Les diviseurs sont des échelles, pas des bornes d'écrêtage. Le sinus et le cosinus
suppriment la discontinuité de l'angle en bas ; les vitesses ne sont pas écrêtées.

Le départ manuel est exactement en bas, au repos. Le départ d'entraînement utilise le
`RandomStream(seed + episodeIndex*7919)` de Blueprint et quatre tirages uniformes, mis en cache
séparément, dans `[-0.05,0.05]` : position, vitesse, écart d'angle autour de pi et vitesse
angulaire. La même graine et le même numéro d'épisode reproduisent le même état.

DQN garde des catégories de 0.5 degré sur tout le cercle. Il décode `atan2(sin(theta),cos(theta))`,
arrondit à la catégorie la plus proche et applique un modulo positif de 720. Les catégories 0 et 360
de l'encodage one-hot représentent le haut et le bas ; ±pi partagent la même catégorie. Trois
valeurs mises à l'échelle, `x/(track length/2)`, `v/3` et `omega/6`, sont ajoutées, ce qui donne 723
entrées natives. Aucun angle du bas n'est ramené de force dans une catégorie du haut. Pour une force
maximale `F`, les cinq actions sont `[-F,-F/2,0,F/2,F]`, soit `[-10,-5,0,5,10]` N avec les réglages
par défaut.

## Espace libre dans la scène

Les dimensions suivantes et les premiers contrôles de distance décrivent la carte par défaut. La
longueur de rail choisie déplace les repères de limite à ±la demi-longueur, allonge le rail et le
sol, replace les supports et élargit le champ de la caméra. La géométrie du pendule utilise la
longueur choisie entre l'axe et la pointe. Le 16 octobre 2026, les neuf combinaisons
minimum/défaut/maximum de rail et de pendule ont passé 1944 contrôles de pose (72 angles × trois
positions du chariot × neuf combinaisons), aux deux bouts du rail compris. La distance au sol est
restée d'au moins 21 cm avec le pendule de 1.2 m ; le pendule en mouvement est resté devant le
chariot, le rail et les supports, et dans le champ de la caméra.

L'axe est à 135 cm au-dessus du zéro du monde ; le dessus du sol est à -10 cm. Le pendule tourne
dans le plan X/Z à Y=-45 cm, devant le chariot et le rail. Un axe, un palier et une équerre visibles
relient ce plan au chariot. Les supports arrière sont hors de la zone balayée par le pendule, à
X=±365 cm et Y=40 cm. Les collisions des primitives sont désactivées, car le modèle analytique gère
la dynamique. La caméra orthographique oblique couvre 1050 cm en largeur, soit les deux limites du
rail plus le rayon complet du pendule. Elle regarde depuis `(300,-1000,360)` cm vers la zone de
l'axe, ce qui montre la profondeur entre le rail et le plan de rotation. Son Blueprint désactive
explicitement la mise à jour automatique des plans de coupe orthographiques, pour que la vue
enregistrée soit gardée en PIE. Le X positif de la simulation correspond au X négatif du monde, pour
qu'une force à droite déplace le chariot vers la droite de l'image ; l'inclinaison du pendule suit
la convention d'affichage correspondante.

Les limites réelles des maillages ont été contrôlées à 72 angles et trois positions du chariot, par
rapport au sol, au rail, au chariot, aux roues, aux repères de limite, à l'équerre et aux supports :
4752 contrôles réussis. Le contact voulu entre l'axe et le palier est exclu. La distance minimale
entre la pointe du pendule et le sol était de 41 cm. Les images PIE couvrent le bas, l'horizontale,
le haut et des orientations intermédiaires.

## Recherche de récompenses et candidates

Les études historiques ci-dessous utilisent les valeurs par défaut : rail de 4.8 m, pendule de 1 m
et force de 10 N. Elles n'établissent pas les performances d'apprentissage sur les plages que l'on
peut maintenant régler.

Le 16 octobre 2026, la compilation native et les tests `DeepRL.CartPole.SwingUp.Dynamics` /
`DeepRL.CartPole.SwingUp.Parameters` ont réussi, avec les 27 combinaisons de paramètres physiques,
les valeurs invalides, les limites du rail et une dérive d'énergie sans force inférieure à 0.1% sur
1000 transitions. Des essais courts depuis le menu, avec DDPG/PPO aux réglages minimum/maximum, DQN
aux réglages maximum et PPO aux réglages par défaut, ont chacun fait exactement 64 pas avec des
points de contrôle complets. La plage de 5–20 N est testée du point de vue de l'intégration ; ces
contrôles courts ne prouvent pas que le swing-up s'apprend à chaque réglage.

L'implémentation de référence de DeepMind utilise un produit dense de la hauteur du pendule, du
centrage du chariot, de l'amortissement de la vitesse angulaire et d'une petite commande. La
candidate A reprend la structure de sa récompense à un seul pendule pour la physique et l'échelle
d'action de ce projet. Sources :
[cartpole.py](https://github.com/google-deepmind/dm_control/blob/main/dm_control/suite/cartpole.py)
et
[rewards.py](https://github.com/google-deepmind/dm_control/blob/main/dm_control/utils/rewards.py).

La [thèse de McAllister, annexe D.1](https://mlg.eng.cam.ac.uk/pub/pdf/Mca16.pdf), utilise le coût
saturant de la pointe du pendule `1-exp(-d²/(2*lambda²))`. Son échelle au chapitre 5 est de 0.25 m.
Dans cette variante, la pointe est à 2 m du but quand le pendule est en bas : la récompense
complémentaire y vaudrait environ `exp(-32)`, ce qui ne guide presque pas. La candidate B combine
donc un guidage global par la hauteur et un terme local de capture séparé ; cette combinaison est
une hypothèse du projet, pas une formule publiée que l'on pourrait attribuer.

On pose `H=(1+cos(theta))/2`, `T(z;m)=exp(-ln(10)*(z/m)^2)` et `G=(1+T(x;2))/2`. On pose aussi
`e=atan2(sin(theta),cos(theta))` et `C=exp(-[(e/(pi/9))²+(x/0.6)²+0.1*v²+0.1*(omega/2)²])`.

| Profil | Nom | Récompense ordinaire après un pas |
| --- | --- | --- |
| 0 | DeepMindSwingUp | `H*G*(1+T(omega;5))/2*(1-0.2*u²)` |
| 1 | HeightAndCapture | `H*G*(0.6+0.4*C)*(1-0.01*u²)` |

Les deux vont de zéro à un pour des actions bornées valides. Elles récompensent la montée du pendule
sur toute la plage d'angles et sont maximales pour un équilibre centré, immobile et sans effort. La
pénalité d'action maximale de la candidate A est de 20% ; son échelle de vitesse angulaire est de 5
rad/s. La candidate B réserve 60% de sa composante de hauteur au guidage global et 40% à la capture,
avec des échelles de 20 degrés pour l'angle et de 0.6 m pour le chariot ; l'action maximale coûte
1%. Les coûts locaux de vitesse ont les échelles indiquées dans la formule. Une sortie de rail
remplace la récompense par -1 ; une entrée invalide reçoit zéro et n'est pas enregistrée. La
troncature garde la récompense ordinaire. Il n'y a ni bonus de réussite en fin d'épisode ni arrêt
anticipé après une capture.

## Protocole d'expérience figé

Une comparaison préliminaire est limitée à deux profils × cinq algorithmes × trois graines (1111,
2222, 3333) × 10000 transitions d'entraînement : 300000 transitions. Les profils sont classés par
des moyennes algorithme/graine de poids égal : réussite finale, part de captures d'une seconde, plus
longue durée stable, puis RMS de centrage le plus faible pendant les échantillons stables des
épisodes avec capture. En cas d'égalité exacte, le profil 0 est retenu. Le profil retenu, la
physique, l'implémentation, les hyperparamètres et les départs d'évaluation sont figés avant
l'expérience principale.

La présélection n'a produit ni réussite finale ni capture d'une seconde pour aucune des deux
candidates. Le profil A a gagné sur le troisième critère : la plus longue durée stable moyenne était
de 0.000778 s sur les évaluations algorithme/graine, contre zéro pour B. Cet événement très court
est un indice faible, pas un swing-up réussi. Le profil A a été figé sous le nom `DeepMindSwingUp` ;
l'expérience principale ne change plus la récompense.

La comparaison principale utilise DDPG, TD3, SAC, PPO et DQN, chacun pendant exactement 50000
transitions d'entraînement sur les graines 4444, 5555 et 6666 : 15 essais et 750000 transitions. Les
points de contrôle d'évaluation sont à 0, 10000, 25000 et 50000. Les transitions d'évaluation ne
comptent pas dans ces budgets. Des agents natifs indépendants peuvent tourner en même temps dans des
instances PIE séparées ; les algorithmes et les graines partagent la même tâche.

Chaque point de contrôle utilise les mêmes 12 départs fixes. Six ont une position et des vitesses
nulles, avec des écarts d'angle autour du bas de ±0.02, ±0.05 et ±0.10 rad. Les six autres sont ces
quadruplets `(x,v,tilt,omega)` et leurs symétriques de signe opposé : `(0.25,0.30,0.08,0.20)`,
`(0.25,-0.30,0.08,-0.20)` et `(0.40,0,-0.10,0.30)`.

La réussite est définie avant l'entraînement : aucune faute physique pendant tout l'épisode de 20
secondes, et chaque échantillon des cinq dernières secondes respecte `abs(e)<=10 degrees`,
`abs(x)<=0.5 m`, `abs(v)<=0.5 m/s` et `abs(omega)<=0.5 rad/s`. Une capture demande 50 échantillons
stables consécutifs (une seconde). Le temps avant équilibre est l'instant du premier échantillon de
cette fenêtre stable. Passer vite par la verticale ne compte ni comme une capture ni comme une
réussite finale.

Le rapport donne les taux de capture et de réussite finale, le temps avant équilibre, la plus longue
durée stable et la durée stable totale, le temps passé près de la verticale, le RMS de centrage, le
RMS d'erreur d'angle, le RMS de la force et `integral(F² dt)`, plus les sorties de rail et les fins
par limite de temps. Les mesures sur l'épisode entier s'arrêtent à la faute physique ; celles des
cinq dernières secondes n'existent que pour les épisodes complets. Les plages reflètent trois
graines entraînées indépendamment ; répéter des départs fixes n'est pas répéter un entraînement. Les
mesures agrégées font la moyenne des départs dans chaque graine, puis la moyenne des graines
disponibles. Le temps avant équilibre suppose une capture ; les valeurs absentes restent vides dans
le CSV.

Tous les réglages reprennent les adaptateurs natifs actuels : deux couches cachées de 64 unités,
Leaky ReLU et Adam. DDPG/TD3 utilisent un taux de 1e-4 pour l'acteur et de 1e-3 pour le critique, un
gamma de 0.99, un tau de 0.005, une mémoire de rejeu de 100000, des lots de 64, 1000 pas
d'échauffement et un bruit de 0.1. TD3 ajoute un bruit de cible de 0.2, un écrêtage de 0.5 et un
délai de 2. SAC utilise des taux de 3e-4 pour l'acteur, le critique et alpha, un alpha initial de
0.2 et le réglage automatique de l'entropie. PPO utilise des taux de 3e-4 pour l'acteur et la
valeur, un gamma de 0.99, un GAE de 0.95, un écrêtage de 0.2, un coefficient d'entropie nul, des
rollouts de 512, des lots de 64 et dix époques. Les bornes du logarithme d'écart-type de SAC/PPO
sont [-5,1]. DQN utilise `[723,64,64,5]`, un taux de 0.001, un gamma de 0.99, un tau de 0.005, les
mêmes rejeu, lot et échauffement, et un epsilon de 1 à 0.05 avec une décroissance de 0.9999. On
compare ainsi des configurations existantes à budget de transitions égal, sans recherche
d'hyperparamètres et sans garantie d'un temps de calcul égal.

## Validation et preuves

Le test automatique de la dynamique native a réussi. Une référence RK4 indépendante à pas plus petit
diffère d'au plus 1.87e-9 sur les états testés après un pas ; la dérive d'énergie sans force sur 20
secondes est de 2.04e-10 J. Dans de vrais tests PIE des Blueprints, tout a réussi : départs en bas
et avec graine, rotation complète, sens de la force, observations et récompenses finies, sortie de
rail, limites de temps exactes, formules de récompense et catégories périodiques de DQN. Les cinq
adaptateurs ont passé l'alignement action/transition sérialisé, les mises à jour natives, l'arrêt
exact à un budget de sept pas, l'isolation de l'évaluation, l'égalité des actions après chargement
et le rejet des modèles absents ou incompatibles. La carte enregistrée a été rechargée et testée en
PIE. De vraies pressions de touches Slate ont exercé le départ, la pause, l'entraînement,
l'évaluation, le contrôle manuel, la sauvegarde et le chargement.

L'évaluation d'un point de contrôle crée des acteurs temporaires séparés (environnement, runner et
adaptateur), puis charge le modèle sauvegardé. Les agents en entraînement ne reçoivent aucune
action, aucun départ, aucune transition ni aucune mise à jour venant de l'évaluation. Les empreintes
natives du modèle, du rejeu, du rollout, de l'optimiseur et des réseaux en ligne et cible sont
comparées avant et après l'évaluation. Les évaluations finales après chargement doivent reproduire
exactement leurs trajectoires enregistrées. Les essais hors politique doivent compter 49001 mises à
jour natives à 50000 pas ; PPO doit compter 97 mises à jour de rollout et 336 échantillons
conservés, sans pas supplémentaire pour vider ce rollout partiel.

Une politique SAC sauvegardée a aussi été chargée dans une session PIE visible et jouée par le
runner depuis une inclinaison en bas. Après 901 pas d'évaluation (18.02 secondes simulées), le
chariot était à -0.193 m et l'erreur d'angle du pendule valait environ 0.0011 degré, avec des
vitesses presque nulles.

![La politique SAC chargée garde le pendule en équilibre](../Images/cartpole_swingup_sac.png)

## Résultats

Les 45 essais sont terminés : 300000 transitions de présélection et exactement 750000 transitions
d'entraînement principal. Les 15 essais principaux ont enregistré exactement 50000 transitions
chacun. Tous les points de contrôle, les contrôles d'isolation et les comparaisons de trajectoires
après chargement ont réussi. Aucun pas supplémentaire n'a vidé les rollouts de PPO.

| Algorithme | Réussites / 36 | Captures / 36 | Sorties de rail / 36 | Plus longue durée stable (s) | RMS du chariot (m) | RMS d'angle (deg) | RMS de la force (N) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DDPG | 0 | 1 | 5 | 0.031 | 1.092 | 96.059 | 6.054 |
| TD3 | 5 | 5 | 19 | 2.207 | 1.078 | 101.808 | 5.400 |
| SAC | 24 | 36 | 0 | 11.466 | 0.378 | 45.146 | 2.406 |
| PPO | 0 | 0 | 2 | 0.000 | 0.634 | 99.080 | 5.563 |
| DQN | 0 | 0 | 23 | 0.000 | 1.219 | 108.895 | 6.664 |

Les valeurs sont des moyennes sur les trois graines d'entraînement ; les totaux réunissent leurs 12
départs fixes. La plus longue durée stable compte zéro pour les épisodes sans capture.

| Algorithme | Temps avant équilibre (s) | Durée stable totale (s) | Temps près de la verticale (s) | RMS final du chariot (m) | RMS d'angle final (deg) | Intégrale de la force² (N² s) | Fins par limite de temps / 36 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DDPG | 2.340 | 0.031 | 1.671 | 1.317 | 92.740 | 770.645 | 31 |
| TD3 | 4.128 | 2.208 | 2.751 | 0.575 | 51.222 | 158.550 | 17 |
| SAC | 5.107 | 13.177 | 16.117 | 0.301 | 15.008 | 118.813 | 36 |
| PPO | — | 0.000 | 1.674 | 0.553 | 93.104 | 635.104 | 34 |
| DQN | — | 0.000 | 0.833 | 0.980 | 90.557 | 437.806 | 13 |

Le temps avant équilibre suppose une capture d'une seconde. Les mesures finales de chariot et
d'angle utilisent les trajectoires qui contiennent les 1000 échantillons, y compris les politiques
qui survivent sans tenir l'équilibre. Les RMS et l'effort sur l'épisode entier s'arrêtent à la
sortie de rail : un épisode raté court peut donc avoir une intégrale d'effort plus faible. Les
seules fautes étaient des sorties de rail.

| Algorithme | Réussites, graine 4444 / 12 | Réussites, graine 5555 / 12 | Réussites, graine 6666 / 12 |
| --- | --- | --- | --- |
| DDPG | 0 | 0 | 0 |
| TD3 | 0 | 5 | 0 |
| SAC | 0 | 12 | 12 |
| PPO | 0 | 0 | 0 |
| DQN | 0 | 0 | 0 |

SAC a fait une capture d'une seconde sur les 36 départs, sans aucune sortie de rail, mais la graine
4444 a perdu la stabilité finale demandée. Les graines 5555 et 6666 ont réussi les 12 départs. TD3 a
réussi cinq départs avec la graine 5555 et aucun avec les autres. DDPG a fait une brève capture,
sans réussite finale. PPO et DQN n'ont jamais fait de capture d'une seconde dans leurs évaluations
finales.

Ces résultats comparent les configurations existantes sur les départs fixés à l'avance. Trois
graines d'entraînement, avec des résultats aussi dispersés, n'établissent ni un classement universel
des algorithmes ni leur performance sur d'autres départs. DQN utilise aussi une représentation
différente, à 723 entrées. Il n'y a pas eu de recherche d'hyperparamètres.

### Progression par point de contrôle

| Algorithme | Pas | Réussites / 36 | Captures / 36 | Sorties de rail / 36 | Plus longue durée stable (s) |
| --- | --- | --- | --- | --- | --- |
| DDPG | 0 | 0 | 0 | 36 | 0.000 |
| DDPG | 10000 | 0 | 0 | 36 | 0.000 |
| DDPG | 25000 | 0 | 0 | 24 | 0.000 |
| DDPG | 50000 | 0 | 1 | 5 | 0.031 |
| TD3 | 0 | 0 | 0 | 36 | 0.000 |
| TD3 | 10000 | 0 | 0 | 36 | 0.000 |
| TD3 | 25000 | 0 | 0 | 36 | 0.000 |
| TD3 | 50000 | 5 | 5 | 19 | 2.207 |
| SAC | 0 | 0 | 0 | 36 | 0.000 |
| SAC | 10000 | 0 | 0 | 35 | 0.002 |
| SAC | 25000 | 0 | 0 | 0 | 0.019 |
| SAC | 50000 | 24 | 36 | 0 | 11.466 |
| PPO | 0 | 0 | 0 | 36 | 0.000 |
| PPO | 10000 | 0 | 0 | 36 | 0.000 |
| PPO | 25000 | 0 | 0 | 12 | 0.000 |
| PPO | 50000 | 0 | 0 | 2 | 0.000 |
| DQN | 0 | 0 | 0 | 36 | 0.000 |
| DQN | 10000 | 0 | 0 | 24 | 0.000 |
| DQN | 25000 | 0 | 0 | 8 | 0.000 |
| DQN | 50000 | 0 | 0 | 23 | 0.000 |

Le [registre complet de 120 lignes](../DeepRL/research/cartpole_swingup_runs_summary.csv) contient
les compteurs des points de contrôle, les erreurs de centrage et d'angle, les durées, l'effort, les
preuves de mises à jour natives, le traitement des fautes et les préfixes exacts des modèles.

![Courbes moyennes et plages sur trois graines d'entraînement](../DeepRL/research/figures/cartpole_swingup_comparison.png)

### Charger une politique

Les modèles entraînés ne sont pas publiés. Pour jouer un des vôtres, choisissez l'agent
correspondant sur le runner, par exemple `SwingUpAgent_SAC`, mettez son préfixe dans `ModelPath`,
lancez PIE, puis appuyez sur F9 et ensuite sur E. Utilisez un nouveau préfixe avant de sauvegarder
avec F5.

## Étude des hyperparamètres avec le moteur de campagnes natif

Les résultats ci-dessus comparent les algorithmes avec leurs réglages par défaut, sans recherche
d'hyperparamètres. Cette étude ajoute la recherche. Elle suit la méthode de
l'[étude Grid World](GRID_WORLD_STUDY_REPORT.md) :
1. une présélection large, un facteur à la fois, formes de réseau comprises ;
2. une étape resserrée sur cinq graines, avec des combinaisons ;
3. une comparaison sur de nouvelles graines.

Elle a tourné sur un serveur Linux avec le [moteur de campagnes natif](../UserGuide/Campaigns.md).
Chaque essai a utilisé le Blueprint enfant de campagne `BP_CartPoleSwingUpCampaignEnvironment`, le
profil de récompense 0, les 12 départs fixes du protocole figé (`CartPoleSwingUp12`) et la physique
par défaut.

Les valeurs natives par défaut sont celles de la configuration d'octobre :

| Algorithme | Réglages par défaut |
| --- | --- |
| DDPG | Taux d'apprentissage de l'acteur 1e-4, du critique 1e-3, gamma 0.99, tau 0.005, lots de 64, rejeu 100000, 1000 actions d'échauffement uniformes, bruit d'exploration 0.1, couches cachées 64-64 |
| TD3 | Ceux de DDPG, plus un bruit de politique cible de 0.2, un écrêtage du bruit de 0.5 et un délai de politique de 2 |
| SAC | Taux d'apprentissage de l'acteur, du critique et d'alpha 3e-4, gamma 0.99, tau 0.005, lots de 64, rejeu 100000, 1000 actions d'échauffement uniformes, alpha initial 0.2 avec réglage automatique de l'entropie, couches cachées 64-64 |
| PPO | Taux d'apprentissage de l'acteur et de la valeur 3e-4, gamma 0.99, lambda GAE 0.95, écrêtage 0.2, coefficient d'entropie 0, rollout 512, lots de 64, 10 époques, couches cachées 64-64 |

### Étape 1 : présélection facteur par facteur (18 novembre 2026)

**Plan.** L'étape 1 compte 88 configurations : les réglages par défaut de chaque algorithme, plus un
changement à la fois. Chaque algorithme reçoit quatre formes de couches cachées (32-32, 128-128,
64-64-64 et 128-64), et chaque hyperparamètre réglable reçoit une valeur en dessous et une au-dessus
de sa valeur par défaut.

Chaque configuration a tourné sur les graines 1111, 2222 et 3333, pendant 50000 pas d'entraînement,
avec des évaluations à 25000 et 50000 pas. Cela donne 264 essais. Les quatre définitions
`grid_s1_w0` à `grid_s1_w3` ont été équilibrées selon leur coût estimé et ont tourné dans quatre
conteneurs, chacun fixé à son propre cœur physique. La campagne a tourné le 18 novembre 2026 de
13:46 à 23:28 (9 h 42 min, 37.6 heures de machine).

**Contrôles.** Les 264 essais ont tous fait exactement 50000 pas d'entraînement, et l'isolation de
chaque bloc d'évaluation a été vérifiée. Le nombre de mises à jour correspond aux réglages :
- Les agents hors politique ont fait 50000 − échauffement + 1 mises à jour : 49001 avec
  l'échauffement par défaut, 45001 avec un échauffement de 5000 et 49751 avec un échauffement
  de 250.
- PPO a fait 97, 48 et 24 mises à jour pour des rollouts de 512, 1024 et 2048 pas.

Le [registre des essais](../DeepRL/research/cartpole_swingup_grid_s1_runs.csv) a une ligne par
essai, avec les deux points de contrôle.

**Résultats à 50000 pas.** Les tableaux sont classés par réussites finales, puis par plus longue
durée stable. Dans chaque tableau :
- les totaux réunissent 3 graines × 12 départs ;
- les valeurs continues sont des moyennes sur les départs d'une graine, puis sur les graines ;
- les minutes sont le temps réel d'entraînement par essai, sur un cœur du serveur.

SAC :

| Variante | Changement | Réussites / 36 | Par graine (1111 / 2222 / 3333) | Captures / 36 | Sorties de rail / 36 | Plus longue durée stable (s) | RMS d'angle (deg) | Réussites / 36 à 25000 | Minutes par essai |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LR1e-3 | `actorLearningRate` 0.001, `criticLearningRate` 0.001 | 36 | 12 / 12 / 12 | 36 | 0 | 16.57 | 34.8 | 30 | 12.4 |
| RB20K | `replayBufferSize` 20000 | 36 | 12 / 12 / 12 | 36 | 0 | 12.24 | 49.6 | 8 | 12.5 |
| H128x64 | couches cachées 128-64 | 35 | 12 / 11 / 12 | 35 | 1 | 14.87 | 37.1 | 14 | 23.7 |
| H128x128 | couches cachées 128-128 | 34 | 12 / 10 / 12 | 34 | 0 | 14.84 | 37.9 | 23 | 45.1 |
| BS128 | `batchSize` 128 | 33 | 12 / 11 / 10 | 35 | 1 | 11.64 | 35.9 | 9 | 24.6 |
| H64x64x64 | couches cachées 64-64-64 | 24 | 12 / 12 / 0 | 26 | 0 | 11.46 | 42.9 | 21 | 23.4 |
| IA10 | `initialAlpha` 1 | 24 | 12 / 0 / 12 | 36 | 0 | 10.78 | 49.0 | 0 | 12.4 |
| **DÉFAUT** | réglages par défaut | 24 | 12 / 0 / 12 | 24 | 0 | 10.02 | 57.1 | 12 | 12.4 |
| WU5000 | `warmupSteps` 5000 | 24 | 12 / 0 / 12 | 24 | 0 | 9.88 | 61.8 | 0 | 11.4 |
| G995 | `gamma` 0.995 | 24 | 12 / 12 / 0 | 24 | 0 | 9.51 | 63.0 | 0 | 12.4 |
| H32x32 | couches cachées 32-32 | 13 | 12 / 1 / 0 | 15 | 0 | 6.02 | 62.8 | 0 | 3.7 |
| ALR1e-4 | `alphaLearningRate` 0.0001 | 12 | 12 / 0 / 0 | 21 | 0 | 6.16 | 58.8 | 0 | 12.4 |
| IA005 | `initialAlpha` 0.05 | 1 | 1 / 0 / 0 | 30 | 0 | 4.57 | 51.6 | 12 | 12.4 |
| TAU2e-2 | `tau` 0.02 | 0 | 0 / 0 / 0 | 12 | 0 | 1.01 | 86.7 | 0 | 12.4 |
| BS32 | `batchSize` 32 | 0 | 0 / 0 / 0 | 11 | 0 | 0.64 | 70.6 | 12 | 6.3 |
| WU250 | `warmupSteps` 250 | 0 | 0 / 0 / 0 | 10 | 0 | 0.48 | 72.9 | 0 | 12.6 |
| TAU1e-3 | `tau` 0.001 | 0 | 0 / 0 / 0 | 3 | 32 | 0.37 | 90.2 | 0 | 12.4 |
| ALR1e-3 | `alphaLearningRate` 0.001 | 0 | 0 / 0 / 0 | 5 | 0 | 0.29 | 69.2 | 0 | 12.4 |
| G95 | `gamma` 0.95 | 0 | 0 / 0 / 0 | 1 | 3 | 0.08 | 58.9 | 7 | 12.4 |
| LR1e-4 | `actorLearningRate` 0.0001, `criticLearningRate` 0.0001 | 0 | 0 / 0 / 0 | 0 | 0 | 0.00 | 97.0 | 0 | 12.4 |

TD3 :

| Variante | Changement | Réussites / 36 | Par graine (1111 / 2222 / 3333) | Captures / 36 | Sorties de rail / 36 | Plus longue durée stable (s) | RMS d'angle (deg) | Réussites / 36 à 25000 | Minutes par essai |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H128x64 | couches cachées 128-64 | 23 | 0 / 12 / 11 | 23 | 0 | 9.95 | 59.7 | 0 | 16.2 |
| H128x128 | couches cachées 128-128 | 21 | 12 / 0 / 9 | 21 | 0 | 7.66 | 64.6 | 0 | 30.8 |
| G95 | `gamma` 0.95 | 12 | 0 / 12 / 0 | 12 | 24 | 5.50 | 82.5 | 0 | 8.4 |
| TN01 | `targetPolicyNoise` 0.1 | 12 | 0 / 12 / 0 | 12 | 1 | 5.31 | 62.2 | 0 | 8.5 |
| **DÉFAUT** | réglages par défaut | 12 | 12 / 0 / 0 | 12 | 12 | 4.96 | 95.3 | 0 | 8.4 |
| PD4 | `policyDelay` 4 | 4 | 4 / 0 / 0 | 4 | 25 | 1.70 | 98.1 | 0 | 7.4 |
| BS128 | `batchSize` 128 | 0 | 0 / 0 / 0 | 12 | 12 | 1.12 | 64.9 | 1 | 16.8 |
| RB20K | `replayBufferSize` 20000 | 0 | 0 / 0 / 0 | 9 | 15 | 0.95 | 97.1 | 0 | 8.5 |
| WU5000 | `warmupSteps` 5000 | 0 | 0 / 0 / 0 | 4 | 24 | 0.33 | 107.5 | 0 | 7.7 |
| CLR3e-4 | `criticLearningRate` 0.0003 | 0 | 0 / 0 / 0 | 7 | 29 | 0.25 | 124.9 | 0 | 8.4 |
| CLR3e-3 | `criticLearningRate` 0.003 | 0 | 0 / 0 / 0 | 3 | 12 | 0.21 | 85.9 | 0 | 8.5 |
| EN20 | `explorationNoise` 0.2 | 0 | 0 / 0 / 0 | 0 | 24 | 0.07 | 106.6 | 0 | 8.5 |
| G995 | `gamma` 0.995 | 0 | 0 / 0 / 0 | 1 | 35 | 0.07 | 105.0 | 0 | 8.5 |
| EN05 | `explorationNoise` 0.05 | 0 | 0 / 0 / 0 | 1 | 24 | 0.06 | 114.1 | 0 | 8.4 |
| WU250 | `warmupSteps` 250 | 0 | 0 / 0 / 0 | 1 | 12 | 0.05 | 78.5 | 0 | 8.6 |
| PD1 | `policyDelay` 1 | 0 | 0 / 0 / 0 | 0 | 24 | 0.01 | 110.8 | 0 | 10.6 |
| BS32 | `batchSize` 32 | 0 | 0 / 0 / 0 | 0 | 8 | 0.01 | 72.9 | 0 | 4.3 |
| TN04 | `targetPolicyNoise` 0.4 | 0 | 0 / 0 / 0 | 0 | 23 | 0.01 | 106.9 | 0 | 8.5 |
| H32x32 | couches cachées 32-32 | 0 | 0 / 0 / 0 | 0 | 12 | 0.01 | 113.6 | 0 | 2.5 |
| ALR3e-5 | `actorLearningRate` 3e-05 | 0 | 0 / 0 / 0 | 0 | 0 | 0.00 | 101.7 | 0 | 8.5 |
| ALR3e-4 | `actorLearningRate` 0.0003 | 0 | 0 / 0 / 0 | 0 | 24 | 0.00 | 118.4 | 0 | 8.4 |
| H64x64x64 | couches cachées 64-64-64 | 0 | 0 / 0 / 0 | 0 | 36 | 0.00 | 108.5 | 0 | 16.0 |
| TAU1e-3 | `tau` 0.001 | 0 | 0 / 0 / 0 | 0 | 24 | 0.00 | 119.1 | 0 | 8.5 |
| TAU2e-2 | `tau` 0.02 | 0 | 0 / 0 / 0 | 0 | 12 | 0.00 | 111.3 | 0 | 8.4 |

DDPG :

| Variante | Changement | Réussites / 36 | Par graine (1111 / 2222 / 3333) | Captures / 36 | Sorties de rail / 36 | Plus longue durée stable (s) | RMS d'angle (deg) | Réussites / 36 à 25000 | Minutes par essai |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H128x64 | couches cachées 128-64 | 12 | 12 / 0 / 0 | 15 | 0 | 6.11 | 62.2 | 0 | 15.3 |
| H128x128 | couches cachées 128-128 | 12 | 0 / 12 / 0 | 12 | 12 | 5.83 | 92.5 | 12 | 28.7 |
| **DÉFAUT** | réglages par défaut | 10 | 0 / 10 / 0 | 10 | 0 | 4.39 | 75.8 | 0 | 7.9 |
| ALR3e-4 | `actorLearningRate` 0.0003 | 0 | 0 / 0 / 0 | 24 | 12 | 1.97 | 78.7 | 0 | 7.8 |
| H64x64x64 | couches cachées 64-64-64 | 0 | 0 / 0 / 0 | 10 | 2 | 0.93 | 48.8 | 0 | 15.1 |
| BS128 | `batchSize` 128 | 0 | 0 / 0 / 0 | 6 | 8 | 0.59 | 77.3 | 0 | 15.7 |
| RB20K | `replayBufferSize` 20000 | 0 | 0 / 0 / 0 | 1 | 0 | 0.17 | 106.3 | 0 | 7.9 |
| CLR3e-3 | `criticLearningRate` 0.003 | 0 | 0 / 0 / 0 | 1 | 0 | 0.16 | 98.0 | 0 | 7.9 |
| TAU2e-2 | `tau` 0.02 | 0 | 0 / 0 / 0 | 0 | 0 | 0.11 | 118.0 | 0 | 7.9 |
| EN05 | `explorationNoise` 0.05 | 0 | 0 / 0 / 0 | 1 | 12 | 0.06 | 108.1 | 0 | 7.9 |
| ALR3e-5 | `actorLearningRate` 3e-05 | 0 | 0 / 0 / 0 | 0 | 25 | 0.00 | 103.8 | 0 | 7.9 |
| BS32 | `batchSize` 32 | 0 | 0 / 0 / 0 | 0 | 12 | 0.00 | 99.9 | 0 | 4.0 |
| CLR3e-4 | `criticLearningRate` 0.0003 | 0 | 0 / 0 / 0 | 0 | 24 | 0.00 | 124.8 | 0 | 7.9 |
| EN20 | `explorationNoise` 0.2 | 0 | 0 / 0 / 0 | 0 | 0 | 0.00 | 114.5 | 0 | 7.9 |
| G95 | `gamma` 0.95 | 0 | 0 / 0 / 0 | 0 | 36 | 0.00 | 94.4 | 0 | 7.9 |
| G995 | `gamma` 0.995 | 0 | 0 / 0 / 0 | 0 | 19 | 0.00 | 102.8 | 0 | 7.9 |
| H32x32 | couches cachées 32-32 | 0 | 0 / 0 / 0 | 0 | 13 | 0.00 | 125.7 | 0 | 2.3 |
| TAU1e-3 | `tau` 0.001 | 0 | 0 / 0 / 0 | 0 | 33 | 0.00 | 108.5 | 0 | 7.9 |
| WU250 | `warmupSteps` 250 | 0 | 0 / 0 / 0 | 0 | 12 | 0.00 | 108.3 | 0 | 8.0 |
| WU5000 | `warmupSteps` 5000 | 0 | 0 / 0 / 0 | 0 | 0 | 0.00 | 81.3 | 0 | 7.3 |

PPO : aucune des 24 configurations n'a obtenu de réussite finale. Le plus grand nombre de captures
d'une configuration est de 2 sur 36 (couches cachées 128-128), et la plus longue durée stable n'a
pas dépassé 0.16 s. Les lignes de PPO sont dans le registre.

**Lecture.**
- **Par graine, c'est presque toujours tout ou rien.** Une graine réussit 10 à 12 départs, ou
  presque aucun. Avec trois graines, une configuration bouge par paliers d'environ 12 réussites : un
  écart d'une seule graine n'est donc pas une preuve à lui seul.
- **SAC.** Mettre les taux d'apprentissage de l'acteur et du critique à 1e-3 résout les trois
  graines (36/36) et tient l'équilibre le plus longtemps (16.6 s). C'est aussi le seul réglage qui a
  déjà la plupart de ses réussites à 25000 pas (30/36), et il ne coûte pas plus que le réglage par
  défaut.
  - Une mémoire de rejeu de 20000 obtient aussi 36/36, mais plus tard (8/36 à 25000 pas).
  - Des réseaux plus larges (128-64, 128-128) et des lots de 128 obtiennent 33 à 35 sur 36, pour un
    coût par essai deux à quatre fois plus élevé.
  - SAC échoue avec un taux d'apprentissage de 1e-4, avec chacun des deux changements de tau, un
    échauffement de 250, des lots de 32, un gamma de 0.95 ou un taux d'apprentissage d'alpha de
    1e-3.
  - Un alpha initial de 0.05 fait une capture sur 30 départs, mais ne garde le pendule debout que
    sur un seul.
- **TD3 et DDPG.** Seuls les réseaux plus larges battent les réglages par défaut : TD3 obtient 23 et
  21 sur 36 contre 12, et DDPG 12 contre 10, ce qui reste dans le bruit. Presque tous les autres
  changements donnent 0. La graine qui réussit change d'une configuration à l'autre (TD3 par défaut
  12/0/0, gamma 0.95 0/12/0) : ces réussites sont donc fragiles.
- **PPO.** PPO n'apprend pas le swing-up en 50000 pas, quel que soit le réglage. Cela ne fait que 97
  mises à jour de la politique : la limite est donc le budget, pas un hyperparamètre.
- **Les réglages par défaut dépendent de la graine.** Sur les graines 1111 à 3333, ils donnent à SAC
  24, à TD3 12, à DDPG 10 et à PPO 0 réussites sur 36. Sur les graines 4444 à 6666 (campagne native
  du 17 novembre 2026), ils donnaient 21, 0, 0 et 0. Les réussites de TD3 et de DDPG dépendent donc
  de la graine.

### Étape 2 : resserrement (19 novembre 2026)

Chaque configuration retenue finit avec cinq graines, 1111 à 5555. Les configurations déjà mesurées
à l'étape 1 ne tournent que sur les graines 4444 et 5555. Les nouvelles combinaisons tournent sur
les cinq graines.

| Algorithme | Configurations |
| --- | --- |
| SAC | Défaut, taux 1e-3, rejeu 20000, couches cachées 128-64, lots de 128 (deux graines ajoutées) ; taux 1e-3 avec rejeu 20000, taux 1e-3 avec 128-64, et les trois ensemble (cinq graines) |
| TD3 | Défaut, 128-64, 128-128, bruit de politique cible 0.1 (deux graines ajoutées) ; 128-64 avec bruit de politique cible 0.1 (cinq graines) |
| DDPG | Défaut, 128-64, 128-128 (deux graines ajoutées) |
| PPO | Test de budget à 500000 pas : défaut, taux de l'acteur 1e-3, taux de la valeur 1e-3, couches cachées 128-128 (cinq graines ; évaluations à 50000, 100000, 250000 et 500000 pas) |

Les essais hors politique sont évalués à 10000, 25000 et 50000 pas. Les lignes par défaut sur les
graines 4444 et 5555 répètent des essais de la campagne du 17 novembre, avec la même version
compilée et les mêmes réglages.

L'étape 2 compte 20 configurations et 64 essais, répartis entre les quatre définitions `grid_s2_w0`
à `grid_s2_w3`. Ils ont tourné le 19 novembre 2026 de 01:22 à 05:57 (4 h 34 min, 17.4 heures de
machine), avec les résultats dans `results_native_grid_s2_20261119`.

**Contrôles.** Les 64 essais ont tous le nombre attendu de mises à jour : 49001 pour les agents hors
politique et 976 pour PPO à 500000 pas. L'isolation de chaque bloc d'évaluation a été vérifiée. Le
[registre des essais](../DeepRL/research/cartpole_swingup_grid_s2_runs.csv) a une ligne par essai.

**Contrôle de répétition.** Les essais par défaut de DDPG, TD3 et SAC sur les graines 4444 et 5555
sont identiques à ceux de la campagne du 17 novembre. Les compteurs, le retour de chaque épisode
d'évaluation et les sommes des mesures sont tous égaux à 10000, 25000 et 50000 pas ; SAC donne
encore 9 et 0 réussites. Pour PPO sur les mêmes graines, l'évaluation à 50000 pas des essais de
500000 pas est identique à celle du 17 novembre : un budget plus long ne change donc pas les 50000
premiers pas. Les essais se répètent exactement avec cette version compilée ; les essais des étapes
1 et 2 d'une configuration forment donc un seul ensemble de cinq graines.

**Résultats à 50000 pas, graines 1111 à 5555.** Les totaux réunissent 5 graines × 12 départs. Une
graine est « résolue » quand elle réussit au moins 10 de ses 12 départs. Chaque configuration est
comparée graine par graine aux réglages par défaut de son algorithme :
- la colonne « Contre le défaut » compte les graines avec plus, moins et autant de réussites
  finales, et donne le p exact du test des signes bilatéral sur les graines qui diffèrent ;
- l'écart apparié est l'écart moyen de la plus longue durée stable sur les cinq graines.

| Configuration | Réussites / 60 | Par graine (1111 / 2222 / 3333 / 4444 / 5555) | Graines résolues | Captures / 60 | Sorties de rail / 60 | Plus longue durée stable (s) | RMS d'angle (deg) | Réussites / 60 à 25000 | Contre le défaut : meilleures / moins bonnes / égales (p) | Écart apparié de la plus longue durée stable (s) | Minutes par essai |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SAC, taux 1e-3 + rejeu 20000 | 60 | 12 / 12 / 12 / 12 / 12 | 5 | 60 | 0 | 17.62 | 35.1 | 59 | 3 / 0 / 2 (0.25) | +9.32 | 12.4 |
| SAC, taux 1e-3 + couches cachées 128-64 | 60 | 12 / 12 / 12 / 12 / 12 | 5 | 60 | 0 | 15.38 | 34.9 | 55 | 3 / 0 / 2 (0.25) | +7.07 | 25.8 |
| SAC, couches cachées 128-64 | 59 | 12 / 11 / 12 / 12 / 12 | 5 | 59 | 1 | 13.73 | 38.7 | 26 | 3 / 0 / 2 (0.25) | +5.43 | 23.7 |
| SAC, taux 1e-3 + rejeu 20000 + 128-64 | 57 | 12 / 12 / 12 / 12 / 9 | 4 | 57 | 3 | 15.08 | 38.7 | 38 | 3 / 0 / 2 (0.25) | +6.78 | 23.6 |
| SAC, taux 1e-3 | 48 | 12 / 12 / 12 / 0 / 12 | 4 | 48 | 0 | 13.20 | 34.8 | 54 | 2 / 1 / 2 (1.00) | +4.89 | 12.4 |
| SAC, lots de 128 | 45 | 12 / 11 / 10 / 0 / 12 | 4 | 59 | 1 | 11.12 | 35.5 | 18 | 2 / 2 / 1 (1.00) | +2.82 | 24.6 |
| SAC, rejeu 20000 | 36 | 12 / 12 / 12 / 0 / 0 | 3 | 42 | 12 | 7.48 | 68.0 | 8 | 1 / 1 / 3 (1.00) | −0.82 | 12.3 |
| **SAC, défaut** | 33 | 12 / 0 / 12 / 9 / 0 | 2 | 33 | 0 | 8.30 | 59.6 | 12 | — | — | 12.4 |
| TD3, couches cachées 128-64 | 29 | 0 / 12 / 11 / 0 / 6 | 2 | 34 | 0 | 7.69 | 60.1 | 0 | 3 / 1 / 1 (0.63) | +4.71 | 16.1 |
| TD3, couches cachées 128-128 | 21 | 12 / 0 / 9 / 0 / 0 | 1 | 32 | 13 | 4.88 | 73.8 | 0 | 1 / 0 / 4 (1.00) | +1.90 | 30.8 |
| TD3, bruit de politique cible 0.1 | 12 | 0 / 12 / 0 / 0 / 0 | 1 | 12 | 1 | 3.19 | 79.3 | 0 | 1 / 1 / 3 (1.00) | +0.21 | 8.2 |
| **TD3, défaut** | 12 | 12 / 0 / 0 / 0 / 0 | 1 | 12 | 35 | 2.98 | 100.6 | 0 | — | — | 8.4 |
| TD3, 128-64 + bruit de politique cible 0.1 | 7 | 0 / 0 / 0 / 7 / 0 | 0 | 11 | 14 | 2.01 | 90.6 | 0 | 1 / 1 / 3 (1.00) | −0.97 | 16.1 |
| DDPG, couches cachées 128-64 | 20 | 12 / 0 / 0 / 8 / 0 | 1 | 23 | 1 | 6.00 | 67.5 | 6 | 2 / 1 / 2 (1.00) | +3.37 | 15.1 |
| DDPG, couches cachées 128-128 | 12 | 0 / 12 / 0 / 0 / 0 | 1 | 12 | 12 | 3.50 | 84.5 | 12 | 1 / 0 / 4 (1.00) | +0.86 | 28.8 |
| **DDPG, défaut** | 10 | 0 / 10 / 0 / 0 / 0 | 1 | 10 | 0 | 2.63 | 84.9 | 0 | — | — | 7.8 |

Aucune configuration n'a de réussite finale à 10000 pas.

**Test de budget de PPO, graines 1111 à 5555.** Aucune configuration n'a de réussite finale à 50000
ou 100000 pas.

| Configuration | Réussites / 60 à 250000 | Réussites / 60 à 500000 | Par graine à 500000 | Captures / 60 à 500000 | Plus longue durée stable (s) à 500000 | RMS d'angle (deg) à 500000 | Minutes par essai |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PPO, taux de l'acteur 1e-3 | 43 | 47 | 12 / 5 / 9 / 10 / 11 | 47 | 12.42 | 54.4 | 7.6 |
| PPO, couches cachées 128-128 | 4 | 34 | 0 / 2 / 9 / 11 / 12 | 46 | 8.18 | 61.8 | 27.8 |
| **PPO, défaut** | 14 | 12 | 1 / 5 / 1 / 5 / 0 | 12 | 3.16 | 79.8 | 7.6 |
| PPO, taux de la valeur 1e-3 | 8 | 12 | 0 / 12 / 0 / 0 / 0 | 24 | 3.29 | 81.3 | 7.6 |

**Lecture.**
- **SAC.** La meilleure configuration met les taux d'apprentissage à 1e-3 et la mémoire de rejeu
  à 20000. Les cinq graines résolvent les 12 départs, 59 des 60 évaluations réussissent déjà à 25000
  pas, et la plus longue durée stable est de 17.6 s contre 8.3 s pour le réglage par défaut, au même
  coût. Des taux de 1e-3 avec des couches cachées 128-64 obtiennent aussi 60/60, pour un coût
  double.
- **Les gagnants de l'étape 1 reculent sur de nouvelles graines, comme la sélection le laisse
  prévoir.** Les deux changements seuls qui obtenaient 36/36 à l'étape 1 perdent du terrain sur les
  graines 4444 et 5555. Les taux de 1e-3 seuls obtiennent 48/60, car la graine 4444 échoue. La
  mémoire de 20000 seule obtient 36/60, car les deux nouvelles graines échouent. Leur combinaison
  reste solide sur les cinq graines.
- **Cinq graines ne peuvent pas rendre la comparaison significative.** Le réglage par défaut résout
  déjà deux graines : le meilleur résultat possible est donc 3 meilleures, 0 moins bonne et 2
  égales, ce qui donne p = 0.25. C'est pourquoi l'étape 3 utilise dix nouvelles graines.
- **TD3 et DDPG.** Les couches cachées 128-64 donnent à TD3 29/60 contre 12, avec 2 graines résolues
  contre 1, ce qui n'est pas significatif. Ajouter un bruit de politique cible de 0.1 dégrade TD3.
  DDPG avec 128-64 obtient 20/60 contre 10, ce qui reste dans le bruit.
- **PPO.** Le budget était bien la limite. Avec un taux d'apprentissage de l'acteur de 1e-3, PPO
  obtient 43/60 à 250000 pas et 47/60 à 500000 pas. Avec des couches cachées 128-128, il progresse
  encore à 500000 pas (34/60). Les résultats par graine ne montent pas régulièrement : la graine
  2222, avec le taux de 1e-3 pour l'acteur, réussit 12 départs à 250000 pas et 5 à 500000. Un essai
  de 500000 pas prend 7.6 min, contre 12.4 min pour 50000 pas du meilleur SAC, mais PPO a besoin de
  cinq à dix fois plus de pas d'environnement.

### Étape 3 : comparaison sur de nouvelles graines (19 et 20 novembre 2026)

Les configurations retenues et les réglages par défaut de chaque algorithme tournent sur dix graines
jamais utilisées dans cette étude : 7777 à 17776, par pas de 1111. Les graines 1111 à 6666 ont servi
aux étapes 1 et 2 et à la campagne du 17 novembre. Sur de nouvelles graines, la comparaison ne
dépend pas de la sélection faite sur les graines 1111 à 5555.

| Algorithme | Configurations |
| --- | --- |
| SAC | Défaut ; taux 1e-3 avec rejeu 20000 ; taux 1e-3 avec couches cachées 128-64 ; couches cachées 128-64 |
| TD3 | Défaut ; couches cachées 128-64 |
| DDPG | Défaut ; couches cachées 128-64 |
| PPO, 500000 pas | Défaut ; taux de l'acteur 1e-3 ; couches cachées 128-128 ; taux de l'acteur 1e-3 avec couches cachées 128-128 |

Les essais hors politique sont évalués à 25000 et 50000 pas. Les essais de PPO sont évalués à 50000,
100000, 250000 et 500000 pas. Chaque configuration sera comparée à ses réglages par défaut graine
par graine (test des signes sur dix graines) et sur les totaux.

L'étape 3 compte 12 configurations et 120 essais, répartis entre les quatre définitions `grid_s3_w0`
à `grid_s3_w3`. Ils ont tourné de 17:01 le 19 novembre 2026 à 01:14 le 20 novembre (8 h 13 min, 31.8
heures de machine), avec les résultats dans `results_native_grid_s3_20261119`.

**Contrôles.** Les 120 essais ont tous le nombre attendu de mises à jour : 49001 pour les agents
hors politique et 976 pour PPO. L'isolation de chaque bloc d'évaluation a été vérifiée. Le
[registre des essais](../DeepRL/research/cartpole_swingup_grid_s3_runs.csv) a une ligne par essai.

**Résultats à 50000 pas, dix nouvelles graines.** La colonne par graine suit l'ordre 7777, 8888,
9999, 11110, 12221, 13332, 14443, 15554, 16665, 17776. Les totaux réunissent 10 graines × 12
départs. « Graines résolues » et la comparaison avec le réglage par défaut ont la même définition
qu'à l'étape 2.

| Configuration | Réussites / 120 | Par graine | Graines résolues | Captures / 120 | Sorties de rail / 120 | Plus longue durée stable (s) | RMS d'angle (deg) | Réussites / 120 à 25000 | Contre le défaut : meilleures / moins bonnes / égales (p) | Écart apparié de la plus longue durée stable (s) | Minutes par essai |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SAC, taux 1e-3 + couches cachées 128-64 | 100 | 12/12/12/12/0/12/12/12/12/4 | 8 | 112 | 0 | 14.56 | 39.4 | 84 | 5 / 1 / 4 (0.22) | +6.78 | 23.7 |
| SAC, taux 1e-3 + rejeu 20000 | 90 | 12/12/12/9/12/12/6/3/0/12 | 6 | 101 | 10 | 12.43 | 41.8 | 51 | 4 / 2 / 4 (0.69) | +4.65 | 12.3 |
| SAC, couches cachées 128-64 | 59 | 11/12/0/12/12/0/0/0/12/0 | 5 | 59 | 1 | 7.55 | 53.6 | 12 | 4 / 4 / 2 (1.00) | −0.23 | 23.6 |
| **SAC, défaut** | 56 | 0/0/12/12/0/12/8/0/0/12 | 4 | 83 | 0 | 7.78 | 56.1 | 18 | — | — | 12.5 |
| TD3, couches cachées 128-64 | 41 | 0/0/11/0/12/0/6/12/0/0 | 3 | 51 | 32 | 5.12 | 71.5 | 0 | 4 / 1 / 5 (0.38) | +3.49 | 16.1 |
| **TD3, défaut** | 12 | 0/0/0/0/0/0/0/0/0/12 | 1 | 15 | 64 | 1.63 | 96.8 | 0 | — | — | 8.5 |
| DDPG, couches cachées 128-64 | 12 | 0/0/0/12/0/0/0/0/0/0 | 1 | 34 | 11 | 2.21 | 81.4 | 3 | 1 / 0 / 9 (1.00) | +2.18 | 15.1 |
| **DDPG, défaut** | 0 | 0/0/0/0/0/0/0/0/0/0 | 0 | 1 | 36 | 0.02 | 103.7 | 0 | — | — | 7.9 |

À 25000 pas, SAC avec des taux de 1e-3 et des couches cachées 128-64 bat le réglage par défaut sur 7
graines, perd sur 1 et fait jeu égal sur 2 (p 0.07). Avec une mémoire de 20000 à la place, c'est 5 /
2 / 3 (p 0.45), et les couches cachées 128-64 seules donnent 1 / 2 / 7 (p 1.00). Entre les deux
meilleures configurations de SAC à 50000 pas, celle avec 128-64 gagne sur 4 graines et perd sur 2 (p
0.69).

**PPO à 500000 pas, dix nouvelles graines.**

| Configuration | Réussites / 120 à 100000 | à 250000 | à 500000 | Par graine à 500000 | Graines résolues | Captures / 120 | Sorties de rail / 120 | Plus longue durée stable (s) | RMS d'angle (deg) | Contre le défaut : meilleures / moins bonnes / égales (p) | Écart apparié de la plus longue durée stable (s) | Minutes par essai |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PPO, taux de l'acteur 1e-3 | 2 | 62 | 88 | 10/6/12/12/5/12/11/12/0/8 | 6 | 88 | 22 | 11.83 | 57.7 | 9 / 0 / 1 (0.004) | +11.44 | 7.6 |
| PPO, taux de l'acteur 1e-3 + couches cachées 128-128 | 16 | 76 | 65 | 12/0/8/4/0/12/5/0/12/12 | 4 | 65 | 43 | 8.98 | 71.7 | 7 / 0 / 3 (0.016) | +8.58 | 27.6 |
| PPO, couches cachées 128-128 | 0 | 8 | 25 | 0/3/5/11/0/0/3/0/3/0 | 1 | 27 | 54 | 3.28 | 96.1 | 5 / 0 / 5 (0.062) | +2.88 | 28.5 |
| **PPO, défaut** | 0 | 0 | 0 | 0/0/0/0/0/0/0/0/0/0 | 0 | 12 | 51 | 0.39 | 103.5 | — | — | 7.7 |

À 500000 pas, le taux de 1e-3 pour l'acteur seul et le même taux avec des couches cachées 128-128 ne
se distinguent pas : 6 graines meilleures, 3 moins bonnes et 1 égale (p 0.51).

**Réuni avec les graines 1111 à 5555 (15 graines).** Ces chiffres comprennent les graines qui ont
servi à choisir les configurations : ils sont donc optimistes.
- SAC avec des taux de 1e-3 et des couches cachées 128-64 obtient 160/180, avec 13 graines résolues.
  Le réglage par défaut obtient 89/180, avec 6 résolues. La comparaison donne 8 meilleures, 1 moins
  bonne et 6 égales (p 0.039).
- SAC avec des taux de 1e-3 et une mémoire de 20000 obtient 150/180 (p 0.18).
- SAC avec les couches cachées 128-64 seules obtient 118/180 (p 0.55).
- TD3 avec 128-64 obtient 70/180 contre 24 (p 0.18).
- DDPG avec 128-64 obtient 32/180 contre 10 (p 0.63).
- PPO avec un taux de 1e-3 pour l'acteur obtient 135/180 contre 12 à 500000 pas : 13 meilleures, 0
  moins bonne et 2 égales (p 0.0002).

**Lecture.**
- **PPO.** Le taux d'apprentissage de l'acteur de 1e-3 est le seul changement significatif sur de
  nouvelles graines : 88/120 contre 0 à 500000 pas, meilleur sur 9 graines sur 10 (p 0.004). Ajouter
  des couches cachées 128-128 fait apprendre plus vite jusqu'à 250000 pas, mais n'est pas meilleur à
  500000 pas et coûte 3.6 fois plus.
- **SAC.** Le changement utile est le taux d'apprentissage de 1e-3.
  - Avec des couches cachées 128-64, il apprend plus vite : 84/120 contre 18 à 25000 pas (p 0.07).
  - Il résout plus de graines : 8 sur 10 contre 4 à 50000 pas, et 100/120 contre 56, mais avec p
    0.22 sur dix nouvelles graines.
  - Les couches cachées 128-64 seules n'aident pas SAC (59 contre 56).
- **Le gagnant de l'étape 2 recule sur de nouvelles graines.** Les taux de 1e-3 avec une mémoire de
  20000 tombent de 60/60 à 90/120 : le même effet de sélection qu'à l'étape 2.
- **TD3.** Les couches cachées 128-64 aident TD3 à chaque étape (41 contre 12 ici), sans devenir
  significatives (p 0.38).
- **DDPG.** DDPG n'a aucune configuration fiable pour le swing-up en 50000 pas.

### Étape 4 : confirmation sur vingt nouvelles graines (21 novembre 2026)

L'étape 3 laissait les effets sur SAC et TD3 sans significativité, et SAC avec les taux de 1e-3
seuls n'avait jamais tourné sur de nouvelles graines. L'étape 4 lance donc :
- SAC par défaut, avec des taux de 1e-3, et avec des taux de 1e-3 et des couches cachées 128-64 ;
- TD3 par défaut et avec des couches cachées 128-64 ;
- PPO par défaut et avec un taux de 1e-3 pour l'acteur, pendant 1000000 pas, avec des évaluations à
  250000, 500000, 750000 et 1000000 pas.

SAC et TD3 tournent sur vingt graines jamais utilisées (20001 à 41110, par pas de 1111), et PPO sur
les dix premières (20001 à 30000). Chaque ligne a été découpée en blocs de cinq graines pour
équilibrer les quatre conteneurs, et chaque conteneur a commencé par SAC. La campagne a tourné le 21
novembre 2026 de 01:42 à 09:12 (7 h 30 min, 29.4 heures de machine), avec les résultats dans
`results_native_grid_s4_20261121`.

**Contrôles.** Les 120 essais ont tous le nombre attendu de mises à jour : 49001 pour les agents
hors politique et 1953 pour PPO à 1000000 pas. L'isolation de chaque bloc d'évaluation a été
vérifiée. Le [registre des essais](../DeepRL/research/cartpole_swingup_grid_s4_runs.csv) a une ligne
par essai, avec les résultats par graine.

**SAC et TD3, vingt nouvelles graines.** Les totaux réunissent 20 graines × 12 départs. Les
comparaisons avec le réglage par défaut se font graine par graine, comme aux étapes 2 et 3.

| Configuration | Réussites / 240 | Graines résolues | Captures / 240 | Sorties de rail / 240 | Plus longue durée stable (s) | RMS d'angle (deg) | Réussites / 240 à 25000 | Contre le défaut à 50000 : meilleures / moins bonnes / égales (p) | Contre le défaut à 25000 (p) | Minutes par essai |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SAC, taux 1e-3 + couches cachées 128-64 | 218 | 18 | 219 | 0 | 15.25 | 35.1 | 121 | 10 / 2 / 8 (0.039) | 10 / 1 / 9 (0.012) | 23.7 |
| SAC, taux 1e-3 | 192 | 16 | 205 | 0 | 12.75 | 38.5 | 87 | 8 / 2 / 10 (0.11) | 10 / 3 / 7 (0.09) | 12.4 |
| **SAC, défaut** | 156 | 12 | 173 | 16 | 10.12 | 53.4 | 23 | — | — | 12.4 |
| TD3, couches cachées 128-64 | 15 | 1 | 23 | 115 | 0.95 | 106.9 | 0 | 2 / 2 / 16 (1.00) | — | 16.2 |
| **TD3, défaut** | 24 | 2 | 33 | 101 | 1.82 | 92.8 | 0 | — | — | 8.5 |

Entre les deux configurations de SAC avec des taux de 1e-3, les couches cachées 128-64 gagnent sur 3
graines, perdent sur 1 et font jeu égal sur 16 à 50000 pas (p 0.63). À 25000 pas, elles gagnent sur
8, perdent sur 4 et font jeu égal sur 8 (p 0.39).

**PPO, 1000000 pas, dix nouvelles graines.**

| Configuration | Réussites / 120 à 250000 | à 500000 | à 750000 | à 1000000 | Graines résolues à 1000000 | Sorties de rail / 120 à 1000000 | Plus longue durée stable (s) à 1000000 | Minutes par essai |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PPO, taux de l'acteur 1e-3 | 61 | 70 | 62 | 85 | 5 | 11 | 11.70 | 15.2 |
| **PPO, défaut** | 1 | 9 | 31 | 76 | 4 | 21 | 9.93 | 15.2 |

À 1000000 pas, le taux de 1e-3 pour l'acteur est meilleur sur 4 graines, moins bon sur 4 et égal sur
2 (p 1.00).

**Chiffres réunis.**
- Sur les 30 nouvelles graines des étapes 3 et 4, SAC avec des taux de 1e-3 et des couches cachées
  128-64 bat le réglage par défaut sur 15 graines, perd sur 3 et fait jeu égal sur 12 (p 0.008). Il
  résout 13 graines que le réglage par défaut ne résout pas, contre 3 dans l'autre sens (p 0.021).
  L'étape 3 a aidé à choisir cette configuration : ce chiffre est donc un peu optimiste.
- Sur les mêmes 30 graines, TD3 avec 128-64 donne 6 / 3 / 21 contre son réglage par défaut (p 0.51).
- Sur toutes les graines de l'étude, SAC avec des taux de 1e-3 et 128-64 obtient 378/420 (31 graines
  résolues sur 35), contre 245/420 (18 sur 35) pour le réglage par défaut : 18 / 3 / 14 (p 0.001).
  Les taux de 1e-3 seuls obtiennent 240/300 (20 graines sur 25) : 10 / 3 / 12 contre le réglage par
  défaut (p 0.09).

**Lecture.**
- **SAC.** Des taux de 1e-3 avec des couches cachées 128-64 battent le réglage par défaut sur vingt
  nouvelles graines : p 0.039 à 50000 pas et p 0.012 à 25000 pas. C'est le résultat confirmé de
  l'étude pour SAC.
  - Les taux de 1e-3 seuls se placent entre les deux. Ils battent le réglage par défaut sur 8
    graines contre 2 (p 0.11), et on ne peut pas les distinguer de la version 128-64 (3 / 1 / 16).
  - Le taux d'apprentissage apporte donc l'essentiel du gain. Le réseau plus large ajoute un petit
    plus que l'on ne peut pas démontrer, pour un coût double.
- **Le réglage par défaut dépend du jeu de graines.** SAC par défaut résout ici 12 graines sur 20,
  contre 4 sur 10 à l'étape 3.
- **TD3.** L'effet de la largeur ne tient pas : les couches cachées 128-64 obtiennent 15/240 contre
  24 pour le réglage par défaut (2 / 2 / 16). Les gains précédents venaient de la chance des
  graines.
- **PPO.** Le taux de 1e-3 pour l'acteur fait apprendre PPO plus tôt : 61/120 contre 1 à 250000 pas,
  et 70 contre 9 à 500000 pas. À 1000000 pas, le réglage par défaut a rattrapé son retard (76 contre
  85, 4 / 4 / 2). C'est un gain de vitesse, pas une meilleure politique finale. Aucune des deux
  courbes ne monte régulièrement sur toutes les graines.

### Conclusions de l'étude

- **Le moteur.** Les 568 essais des quatre étapes sont tous terminés. Le contrôle de répétition a
  montré que les essais natifs sont reproductibles avec la même version compilée : on peut donc
  réunir des essais de plusieurs campagnes sur la même graine.
- **Par graine, c'est tout ou rien.** Une graine résout presque les 12 départs, ou aucun : le taux
  de réussite d'une configuration repose donc sur peu de résultats indépendants. Chaque gagnant
  choisi sur quelques graines a perdu du terrain sur de nouvelles (étapes 2, 3 et 4), et il a fallu
  vingt nouvelles graines pour confirmer un seul effet.
- **Confirmé pour la tâche de swing-up :**
  - **SAC** avec des taux d'apprentissage de 1e-3 pour l'acteur et le critique et des couches
    cachées 128-64 est meilleur que le réglage par défaut sur de nouvelles graines (p 0.039 sur
    vingt graines, p 0.008 sur trente), et apprend plus tôt. Avec les couches 64-64 par défaut, le
    taux d'apprentissage seul donne l'essentiel de ce gain pour moitié moins cher, mais sa propre
    comparaison avec le réglage par défaut n'est pas significative (p 0.11 sur vingt graines).
  - **PPO** avec un taux d'apprentissage de 1e-3 pour l'acteur atteint, dès 250000 à 500000 pas, le
    niveau que le réglage par défaut atteint à 1000000 pas (significatif à 500000 pas à l'étape 3, p
    0.004). Il n'augmente pas le niveau final.
- **Non confirmé.** TD3 avec des couches cachées 128-64 (réfuté sur vingt nouvelles graines). Toute
  configuration de DDPG en 50000 pas. Les autres changements seuls, y compris une mémoire de 20000
  et des lots de 128 pour SAC.
- **Les valeurs natives par défaut ne changent pas.** Elles gardent les valeurs des articles
  d'origine. Les taux d'apprentissage de l'acteur et du critique de SAC (1e-3) et celui de l'acteur
  de PPO (1e-3) sont documentés comme réglages pour cette tâche dans le
  [guide des algorithmes](../UserGuide/Algorithms.md#starting-settings-versus-measured-settings).
