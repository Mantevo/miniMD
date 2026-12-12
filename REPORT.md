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

## Optimisation 3 - `force_lj.cpp:l239-258`

1. Vérification de l'égalité des paramètres LJ
2. Extraction de `cutforcesq`, `sigma6` et `epsilon` en dehors des boucles
3. Suppression du calcul de `type_ij` dans la boucle interne

**Résultats**

|          | Vectorisation | Efficacité | Cycles L1 | Temps force |
|----------|---------------|------------|-----------|-------------|
| Baseline | `22%`         | `61%`      | `4.31`    | `-`         |
| Optim 3  | `24%`         | `62%`      | `4.06`    | `-4.77%`    |

Tests sur la baseline indépendante.
Gain médian de 2.23% sur le temps force.
Résultats physiques affichés identiques.
Cas des paramètres différents non testé.
Optimisation similaire déjà présente dans la version du groupe.

## Optimisation 4 - `force_lj.cpp:l212-235`

1. Remplacement du test de coupure par un masque
2. Utilisation de `rsq_safe` pour le calcul de `sr2`

**Résultats**

|          | Vectorisation | Efficacité | Temps force |
|----------|---------------|------------|-------------|
| Baseline | `23%`         | `59%`      | `-`         |
| Optim 4  | `21%`         | `59%`      | `+1.99%`    |

Tests sur la version du groupe (`68d03dc`), incluant des optimisations assistées par LLM.
Résultats physiques affichés identiques.
Branchements toujours présents dans le code assembleur.
Analyse des chemins incomplète dans CQA.
Aucun gain de performance.
L'optimisation n'est pas retenue.
