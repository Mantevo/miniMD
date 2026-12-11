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
