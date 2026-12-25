# Native Deep RL pour Unreal Engine

[English version](../../README.md). Le README et les études sont traduits en français ; le texte
anglais est la référence.

Entraînez et utilisez des agents d'apprentissage par renforcement dans Unreal Engine, depuis
Blueprint. Les réseaux de neurones, les optimiseurs, les mémoires de rejeu et les algorithmes
d'apprentissage sont écrits en C++ et tournent sur le processeur (CPU). Ni Python, ni PyTorch, ni
TensorFlow ne sont nécessaires.

![Une politique SAC entraînée par le plugin garde le pendule debout dans la démo de swing-up](../Images/cartpole_swingup_sac.png)

*La démo de swing-up : une politique SAC entraînée par le plugin a redressé le pendule et le garde
en équilibre.*

C'est une **bêta**. Le plugin est gratuit et open source, sous [licence MIT](../../LICENSE.txt).

## Algorithmes d'apprentissage

| Algorithme | Espace d'action | Implémentation |
| --- | --- | --- |
| DQN | Discret | En option : Double DQN, Dueling, Noisy Networks, retours à n pas, rejeu priorisé et valeurs distributionnelles C51. Les six ensemble forment Rainbow |
| DDPG | Continu borné | Acteur déterministe et critique Q, rejeu, bruit d'exploration |
| TD3 | Continu borné | Deux critiques, lissage de la politique cible et mises à jour retardées de l'acteur |
| SAC | Continu borné | Politique gaussienne bornée, deux critiques et réglage automatique de l'entropie en option |
| PPO | Continu borné | Mises à jour écrêtées sur politique, politique gaussienne diagonale et GAE |

Les réseaux sont des perceptrons multicouches denses. La page
[Configuration des algorithmes](../UserGuide/Algorithms.md) donne les valeurs par défaut et les
réglages qui ont marché dans nos études. Les résultats dépendent des observations, des récompenses,
des espaces d'action et des budgets d'entraînement : qu'un algorithme soit disponible ne garantit
pas qu'il résolve votre environnement.

## Installation

Il vous faut **Unreal Engine 5.6, 5.7, 5.8 ou 5.9** sous Windows. Aucune des deux méthodes
ci-dessous ne contient de modèle entraîné.

### ZIP compilé

C'est la méthode la plus simple. L'éditeur n'a pas besoin de compilateur, même dans un projet
Blueprint sans C++.

1. Fermez l'éditeur.
2. Téléchargez le ZIP de votre version du moteur depuis les
   [releases](https://github.com/Genialmanos/NativeDeepRL/releases).
3. Extrayez-le dans le dossier `Plugins` de votre projet, pour obtenir
   `<YourProject>/Plugins/NativeDeepRL`. Créez le dossier `Plugins` s'il n'existe pas.
4. Ouvrez le projet et activez **Native Deep RL** dans **Edit > Plugins** si ce n'est pas déjà fait.

Empaqueter un jeu demande toujours les outils C++, et un projet Blueprint sans C++ demande une étape
de plus : voir [Packaged games](../UserGuide/QuickStart.md#packaged-games).

### Code source

Choisissez cette méthode pour modifier le plugin ou pour suivre son développement. Il vous faut un
**projet C++** et les
[outils C++](https://dev.epicgames.com/documentation/en-us/unreal-engine/setting-up-visual-studio-development-environment-for-cplusplus-projects-in-unreal-engine)
de votre version du moteur.

1. Fermez l'éditeur.
2. Placez ce dépôt dans le dossier `Plugins` de votre projet :

   ```text
   cd <YourProject>/Plugins
   git clone https://github.com/Genialmanos/NativeDeepRL.git
   ```

   Gardez tous les dossiers ensemble, `Config` compris.
3. Régénérez les fichiers du projet et compilez la cible éditeur de votre projet.
4. Ouvrez le projet et activez **Native Deep RL** dans **Edit > Plugins** si ce n'est pas déjà fait.

## Essayer les démos

Activez **Show Plugin Content** dans les réglages du Content Browser, puis ouvrez une carte dans
`Deep_Learning_and_Reinforcement_Learning Content/Demo_Plugin/Maps` :

| Carte | Ce qu'elle montre |
| --- | --- |
| `Map_Labyrinth` | Un agent DQN apprend à atteindre un bonus dans une grille. Appuyez sur **Play** : l'entraînement démarre tout seul |
| `Map_CartPole` | Garder un pendule debout sur un chariot mobile, avec DDPG, TD3, SAC, PPO ou DQN |
| `Map_CartPoleSwingUp` | Redresser le pendule depuis le bas, puis le garder en équilibre |
| `Menu` | Choisir une carte, un algorithme et un budget, enregistrer des préréglages, lancer des campagnes. Demande un [réglage du projet](../UserGuide/QuickStart.md#project-settings) |

Le [guide de démarrage](../UserGuide/QuickStart.md) explique l'entraînement, l'évaluation, la
sauvegarde et le chargement.

## Compatibilité

| Moteur et plateforme | État |
| --- | --- |
| Unreal Engine 5.6 à 5.9, Windows | Contrôlé avec 5.6.1, 5.7.4, 5.8.2 et 5.9.0 : éditeur, compilations Development et Shipping, jeux empaquetés |
| Unreal Engine 5.8, Linux | Contrôlé avec 5.8.2 : jeu empaqueté seulement. L'éditeur Linux n'a pas été essayé |
| Versions plus anciennes du moteur | Non prises en charge, et pas prévues pour l'instant. Ouvrez une [issue](https://github.com/Genialmanos/NativeDeepRL/issues) si vous en avez besoin |
| macOS, consoles, mobile | Non pris en charge |

La page [Compatibilité](../../COMPATIBILITY.md) donne la liste des contrôles, leurs limites et la
politique de versions.

## Documentation

### Études en français

- [Étude Grid World](GRID_WORLD_STUDY_REPORT.md) : composants, réglages et comparaison de Rainbow DQN.
- [Récompenses du cart-pole](CartPoleRewardStudy.md) : garder le pendule debout.
- [Swing-up du cart-pole](CartPoleSwingUp.md) : redresser le pendule, et étude des hyperparamètres.
- [Récompense additive](CartPoleAdditiveReward.md) : une formule plus simple, qui n'a pas marché.
- [Freinage selon la hauteur](CartPoleCaptureReward.md) : une variante utile pour SAC.

### Guides et référence

Ces pages sont en anglais.

- [Guide de démarrage](../UserGuide/QuickStart.md) : installation, réglages du projet et démos.
- [Intégration Blueprint](../UserGuide/BlueprintIntegration.md) : brancher votre propre
  environnement.
- [Configuration des algorithmes](../UserGuide/Algorithms.md) : valeurs par défaut, exploration,
  mémoire de rejeu et rollouts.
- [Persistance](../UserGuide/Persistence.md) : sauvegarder et charger des agents, et ce qui n'est
  pas restauré.
- [Campagnes](../UserGuide/Campaigns.md) : lancer des listes d'expériences, y compris sans fenêtre.
- [Exemples](../UserGuide/Examples.md), [limites](../UserGuide/Limitations.md) et
  [aide](../UserGuide/Support.md).
- [Tous les documents](../README.md), avec les mathématiques de chaque algorithme et les résultats
  des études Grid World et cart-pole.

## Contribuer

Les rapports de bug, les questions et les pull requests sont les bienvenus. La page
[Contribuer](../../CONTRIBUTING.md) explique comment compiler et tester le plugin. Le
[journal des changements](../../CHANGELOG.md) liste ce qui change dans chaque version.

## Licence

Le code et les assets originaux sont sous [licence MIT](../../LICENSE.txt), copyright 2026
Génialmanos. Conservez sa notice quand vous les redistribuez. La dynamique du cart-pole suit la
formulation de Gymnasium, dont la licence se trouve dans les
[notices de tiers](../../THIRD_PARTY_NOTICES.md). Unreal Engine garde sa propre licence.
