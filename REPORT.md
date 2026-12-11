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
