# Rapport `optim-group`

Rapport des différentes tentatives d'optimisation du projet `miniMD`.

## Boucle `neighbor.cpp:l170-180`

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

## Boucle `force_lj.cpp:l221-242`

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

## Optimisation 5 - `force_lj.cpp:l218-241`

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

## Optimisation 6 - Accumulateurs indépendants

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

