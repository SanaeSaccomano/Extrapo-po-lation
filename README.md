# Unit non-response extrapolation — méthodes comparées

Série de notebooks pédagogiques sur l'**extrapolation en présence de non-réponse par unité**, le problème classique de la statistique d'enquête : on observe une variable cible dans une partie seulement des unités d'une population (régions, pays, établissements), et on veut estimer le total ou imputer les valeurs manquantes.

Chaque notebook présente une famille de méthodes avec :

1. Principe en 2 phrases
2. Hypothèses
3. Formulation mathématique (LaTeX)
4. Implémentation Python commentée
5. Application sur données simulées avec vérité connue
6. Diagnostics (résidus, IC, sensibilité)
7. Avantages / limites pratiques
8. Quand l'utiliser en pratique

L'utilisation d'une **simulation à vérité connue** permet de comparer objectivement chaque méthode à ce qu'elle « devrait » retrouver, et de doser son biais, sa variance et la couverture de son IC.

## Ordre de lecture

| Notebook | Famille | Méthodes couvertes |
|---|---|---|
| [00](notebooks/00_intro_cadre_simulation.ipynb) | Cadre général | Problème statistique, MCAR/MAR/MNAR, simulation à vérité connue |
| [01](notebooks/01_estimateurs_ratio.ipynb) | Estimateurs par ratio | Ratio pooled, stratifié, robuste (médian, Hodges-Lehmann), bootstrap |
| [02](notebooks/02_regression.ipynb) | Régression | OLS, log-log, GLM Gamma, GLM Poisson + offset, choix parcimonieux |
| [03](notebooks/03_small_area_estimation.ipynb) | Small area estimation | Fay-Herriot (fréquentiste et bayésien hiérarchique), EBLUP |
| [04](notebooks/04_imputation_multiple.ipynb) | Imputation multiple | MICE (IterativeImputer), PMM, règles de Rubin |
| [05](notebooks/05_non_parametrique.ipynb) | Non paramétrique | k-NN, Random Forest (Quantile), typologie ACP + K-means |
| [06](notebooks/06_validation_robustesse.ipynb) | Validation | LOO-CV, bootstrap du total, influence, sensibilité MNAR |
| [07](notebooks/07_combinaison_ensembles.ipynb) | Combinaison | Moyenne arithmétique, pondération 1/RMSE, stacking |
| [08](notebooks/08_application_donnees_reelles.ipynb) | Application réelle | Données Eurostat (R&D, PIB, population), masquage artificiel |
| [09](notebooks/09_synthese_recommandations.ipynb) | Synthèse | Grilles de décision, checklist opérationnelle |

## Principe commun

Pour un indicateur $Y$ mesuré dans un sous-ensemble d'unités :

$$\hat{T}_Y = \sum_{i \in \text{obs}} Y_i + \sum_{i \in \text{manquants}} \hat{Y}_i$$

La question est : comment produire $\hat{Y}_i$ pour les unités manquantes. Toutes les méthodes des notebooks 01-05 donnent une réponse différente, avec des hypothèses différentes. Les notebooks 06 et 07 fournissent les outils pour les évaluer et les combiner.

## Cas d'usage

Le cadre s'applique à toute situation où :

- des unités territoriales (pays, régions, départements, établissements) sont connues,
- une variable auxiliaire $X$ (population, effectif, activité) est observée partout,
- une variable cible $Y$ (indicateur économique, social, sanitaire) n'est publiée que pour une partie des unités,
- on souhaite estimer le total ou l'imputer pour les unités manquantes.

Exemples historiques dans la littérature : estimation du chômage par comté aux US (US Census SAIPE), pauvreté par région en UE (Eurostat EU-SILC), éducation par circonscription, production agricole par district. La série utilise ici une simulation synthétique pour l'illustration, et un jeu de données économique réel (indicateurs Eurostat au niveau pays) dans le notebook 08.

## Installation

```bash
pip install -r requirements.txt
jupyter lab
```

## Structure du repo

```
.
├── README.md
├── requirements.txt
├── simulate.py                   # Générateur de données à vérité connue
├── data/
│   └── eurostat_illustrative.csv # Données économiques par pays (2022)
├── notebooks/                    # 10 notebooks exécutables
└── figures/                      # Figures générées par les notebooks
```

## Références clés

- Cochran, W. G. (1977). *Sampling Techniques*, 3rd ed. Wiley.
- Särndal, C.-E., Swensson, B., & Wretman, J. (1992). *Model Assisted Survey Sampling*. Springer.
- Rao, J. N. K., & Molina, I. (2015). *Small Area Estimation*, 2nd ed. Wiley.
- van Buuren, S. (2018). *Flexible Imputation of Missing Data*, 2nd ed. CRC Press.
- Rubin, D. B. (1987). *Multiple Imputation for Nonresponse in Surveys*. Wiley.

## Licence

MIT — voir [LICENSE](LICENSE).
