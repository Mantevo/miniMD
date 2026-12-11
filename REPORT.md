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

**Résultats**

|          | Vectorisation | Efficacité | Cycles L1 | Temps force |
|----------|---------------|------------|-----------|-------------|
| Baseline | `22%`         | `61%`      | `4.31`    | `-`         |
| Optim 1  | `22%`         | `61%`      | `4.31`    | `+2.44%`    |
| Optim 2  | `22%`         | `61%`      | `4.31`    | `-0.36%`    |

Résultats physiques affichés identiques.
Aucun gain clair sur les deux mesures par version.
Les modifications ne sont pas retenues.

## Optimisation 3 - `force_lj.cpp:l239-258`

1. Vérification de l'égalité des paramètres LJ
2. Extraction des paramètres `cutforcesq`, `sigma6` et `epsilon`
   en dehors des boucles lorsqu'ils sont identiques
3. Suppression du calcul de `type_ij` dans la boucle interne

**Résultats**

|          | Instructions | Vectorisation | Efficacité | Cycles L1 | Temps force |
|----------|--------------|---------------|------------|-----------|-------------|
| Baseline | `32.5`       | `22%`         | `61%`      | `4.31`    | `-`         |
| Optim 3  | `27`         | `24%`         | `62%`      | `4.06`    | `-4.77%`    |

Résultats physiques affichés identiques.
Gain médian de 2.23% sur le temps force.
Tests sur la baseline indépendante.
Optimisation à vérifier sur la version du groupe.
Cas des paramètres différents non testé.