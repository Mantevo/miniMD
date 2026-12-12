# Rapport `optim-group`

Rapport des différentes tentatives d'optimisation du projet `miniMD`.

## Boucle `neighbor.cpp:l170-180` (commit: `423f47b`)

1. Réécriture de la boucle en évitant les branchements pour permettre au
   compilateur de générer des instructions vecteurisées
2. Extraction de l'expression invariante `halfneigh && !ghost_newton` en
   dehors de la boucle
3. Ajout de la directive OMP `#pragma omp simd` (aucun effet constaté)

**Résultats**

|          | Ratio de vecteurization | Longueur de vecteur utilisée |
|----------|-------------------------|------------------------------|
| Baseline | `0%`                    | `19.44`                      |
| Optimisé | `33.33%`                | `30.56`                      |

## Boucle `force_lj.cpp:l221-242` (commit: `ec4ce7c`)

1. Extraction du calcul invariant `type_i * ntypes`
   en dehors de la boucle (déjà optimisé par GCC)
2. Réorganisation des multiplications pour réduire
   les dépendances dans le calcul de `sr6` et `force`
3. Directive `__restrict` sur les pointeurs `x` et `f`

**Résultats**

|          | Vectorisation | Efficacité | Cycles L1 | Temps force |
|----------|---------------|------------|-----------|-------------|
| Baseline | `22%`         | `61%`      | `4.31`    | `-`         |
| Optim 1  | `22%`         | `61%`      | `4.31`    | `+2.44%`    |
| Optim 2  | `22%`         | `61%`      | `4.31`    | `-0.36%`    |

Résultats physiques affichés identiques.
Aucun gain clair sur les deux mesures par version.
Les modifications ne sont pas retenues.

## Optimisation 5 - `force_lj.cpp:l218-241` (commit: `2318242`)

1. Précalcul des constantes `c12`, `c6`, `e12` et `e6`
2. Simplification du calcul de la force et de l'énergie

**Résultats**

|          | Instructions | Vectorisation | Efficacité | Cycles L1 | Temps force |
|----------|--------------|---------------|------------|-----------|-------------|
| Baseline | `49.50`      | `23%`         | `59%`      | `7.50`    | `-`         |
| Optim 5  | `48.00`      | `25%`         | `60%`      | `7.13`    | `-1.27%`    |

Passage de 7 à 5 instructions pour le calcul de la force après la division.
Apparition de l'instruction `FNMSUB`.
Résultats physiques affichés identiques.
Boucle toujours non vectorisée selon GCC.

## Optimisation 6 - Accumulateurs indépendants (commit: `c4a4050`)

1. Deux groupes d'accumulateurs indépendants
2. Déroulage de la boucle par 2

**Résultats**

|             | Instructions | Vectorisation | Efficacité | Cycles L1 | Temps force |
|-------------|--------------|---------------|------------|-----------|-------------|
| Optim 5     | `48.00`      | `25%`         | `60%`      | `7.13`    | `-`         |
| Optim 5 + 6 | `46.50`      | `24%`         | `59%`      | `6.97`    | `-1.96%`    |

Conservation des instructions `FNMSUB`.
Registres d'accumulation indépendants.
Résultats physiques affichés identiques.
Boucle toujours non vectorisée.

## Optimisation 7 - Padding des données

1. Activation de `PAD4` dans `Makefile.openmpi`
2. Passage de 3 à 4 éléments par atome

**Résultats**

|         | Instructions | Vectorisation | Efficacité | Cycles L1 | Temps force |
|---------|--------------|---------------|------------|-----------|-------------|
| Optim 6 | `46.50`      | `24%`         | `59%`      | `6.97`    | `-`         |
| Optim 7 | `46.50`      | `24%`         | `59%`      | `6.97`    | `-3.62%`    |

Résultats physiques affichés identiques.
Remplacement de `ADD` par `UBFM` dans le calcul des indices.
Pas d'amélioration de la vectorisation.
Augmentation de 33,33% de l'espace par atome dans les tableaux concernés.（3->4）

Temps force médian sur cinq mesures : -3.62%.
Temps total médian : -2.44%.