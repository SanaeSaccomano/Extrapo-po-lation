"""Notebook 09 — Synthèse et grille de décision."""

import sys
sys.path.insert(0, '/root/ehn_work/repo')
from _nbhelper import make_notebook, save


cells = [
("md", r"""# 09 — Synthèse et grille de décision

> **Objectif.** Rassembler dans un seul tableau de bord toutes les méthodes vues dans la série, avec leurs hypothèses, propriétés et conditions d'application, pour guider le choix selon la situation rencontrée.

**Pré-requis.** Les notebooks 00-08.

---
"""),

("md", r"""## 1. Grille de synthèse par famille de méthodes

Un tableau récapitulatif des 7 familles, avec pour chacune : hypothèse principale, complexité, besoin en covariables, robustesse à $n$ petit, aisance de communication.
"""),

("code", r"""import pandas as pd

synthese = pd.DataFrame([
    {
        "Famille": "Ratio pooled (01)",
        "Hypothèse principale": "Y ∝ X, MAR conditionnel à X",
        "Complexité": "Très faible",
        "Covariables": "Aucune (seulement X)",
        "Besoin de n": "n ≥ 5",
        "Robustesse n petit": "⭐⭐⭐⭐⭐",
        "Communicabilité": "⭐⭐⭐⭐⭐",
        "Risque principal": "Biais si lien non proportionnel",
    },
    {
        "Famille": "Ratio stratifié (01)",
        "Hypothèse principale": "Y ∝ X dans chaque strate",
        "Complexité": "Faible",
        "Covariables": "Variable de strate (catégorielle)",
        "Besoin de n": "n_h ≥ 2 par strate",
        "Robustesse n petit": "⭐⭐⭐⭐",
        "Communicabilité": "⭐⭐⭐⭐⭐",
        "Risque principal": "Strates vides, variance ↑",
    },
    {
        "Famille": "Régression OLS/GLM (02)",
        "Hypothèse principale": "Forme fonctionnelle spécifiée",
        "Complexité": "Moyenne",
        "Covariables": "1 à 3 variables continues",
        "Besoin de n": "n ≥ 10",
        "Robustesse n petit": "⭐⭐⭐",
        "Communicabilité": "⭐⭐⭐⭐",
        "Risque principal": "Spécification, extrapolation",
    },
    {
        "Famille": "Small area / Fay-Herriot (03)",
        "Hypothèse principale": "Linéaire dans les covariables + effet aléatoire",
        "Complexité": "Élevée",
        "Covariables": "1 à 3 variables",
        "Besoin de n": "n ≥ 10",
        "Robustesse n petit": "⭐⭐⭐⭐",
        "Communicabilité": "⭐⭐",
        "Risque principal": "Estimation de σ²_u instable",
    },
    {
        "Famille": "Imputation multiple MICE (04)",
        "Hypothèse principale": "MAR entre indicateurs corrélés",
        "Complexité": "Moyenne",
        "Covariables": "Plusieurs indicateurs liés",
        "Besoin de n": "n ≥ 15",
        "Robustesse n petit": "⭐⭐⭐",
        "Communicabilité": "⭐⭐",
        "Risque principal": "Convergence, overfitting",
    },
    {
        "Famille": "Non paramétrique (05)",
        "Hypothèse principale": "Proximité en covariables = proximité en Y",
        "Complexité": "Moyenne",
        "Covariables": "Plusieurs variables standardisées",
        "Besoin de n": "n ≥ 15",
        "Robustesse n petit": "⭐⭐⭐",
        "Communicabilité": "⭐⭐⭐",
        "Risque principal": "Pas d'extrapolation, borné",
    },
    {
        "Famille": "Combinaison d'ensembles (07)",
        "Hypothèse principale": "Erreurs décorrélées entre méthodes",
        "Complexité": "Variable",
        "Covariables": "Celles des méthodes composées",
        "Besoin de n": "Celui des méthodes composées",
        "Robustesse n petit": "⭐⭐⭐⭐",
        "Communicabilité": "⭐⭐⭐",
        "Risque principal": "Perte de lisibilité",
    },
])
synthese.set_index("Famille")
"""),

("md", r"""## 2. Grille de décision : quelle méthode selon le contexte

Trois axes :

1. **Type de données disponibles** : seulement $X$, ou aussi des covariables ? Plusieurs indicateurs corrélés ?
2. **Taille de l'échantillon $n$** : très petit (< 10), moyen (10-20), confortable (> 20).
3. **Objectif** : point-estimation seule, IC défendable, livrable interactif.
"""),

("code", r"""decision = pd.DataFrame([
    {
        "Situation": "Seule variable auxiliaire X, n très petit",
        "1er choix": "Ratio pooled + bootstrap",
        "Backup": "Ratio médian si suspicion d'outlier",
        "À éviter": "Régression ou RF (overfitting)",
    },
    {
        "Situation": "X + 1-2 covariables stables, n ≥ 10",
        "1er choix": "Régression log-log ou GLM Gamma",
        "Backup": "Ratio stratifié si variable catégorielle disponible",
        "À éviter": "RF à max_depth élevé",
    },
    {
        "Situation": "Variabilité par région soupçonnée",
        "1er choix": "Ratio stratifié ou Fay-Herriot spatial",
        "Backup": "Régression + variable région",
        "À éviter": "Ratio global pur (biais régional caché)",
    },
    {
        "Situation": "Plusieurs indicateurs liés, trous différents",
        "1er choix": "MICE (IterativeImputer + Rubin)",
        "Backup": "Régression indicateur par indicateur",
        "À éviter": "Imputation par la moyenne",
    },
    {
        "Situation": "Besoin d'une typologie communicante",
        "1er choix": "ACP + K-means + ratio intra-classe",
        "Backup": "Régression avec effet classe",
        "À éviter": "Méthodes « boîte noire » type RF",
    },
    {
        "Situation": "Besoin d'un IC défendable face à un auditeur",
        "1er choix": "Bootstrap + ensemble pondéré 1/RMSE",
        "Backup": "Fay-Herriot (institutionnel)",
        "À éviter": "IC analytique sans vérifier les hypothèses",
    },
])
decision.set_index("Situation")
"""),

("md", r"""## 3. Checklist opérationnelle en 8 points

Pour tout projet d'extrapolation, dans l'ordre :

1. **Caractériser la non-réponse** : MCAR / MAR / MNAR ? Cartographier les pays manquants vs observés sur les covariables (notebook 00).
2. **Fixer la métrique d'évaluation** : erreur sur le total, erreur par unité, couverture IC — avant de choisir une méthode (notebook 06).
3. **Baseline obligatoire** : le ratio pooled + bootstrap. Toute méthode retenue doit faire mieux (notebook 01).
4. **Deux à trois méthodes alternatives** choisies selon le contexte (notebooks 02-05).
5. **Évaluation par LOO** sur les unités observées + Monte Carlo sur des réplications simulées (notebook 06).
6. **Combinaison en ensemble** si les méthodes sont proches et décorrélées (notebook 07).
7. **Analyse de sensibilité** : MNAR léger, retrait d'une unité influente, robustesse aux covariables (notebook 06).
8. **Livrable** : point estimé + IC + fourchette méthodes + description honnête des limites.

C'est la séquence standard recommandée par la plupart des manuels de small area estimation et de méthodologie d'enquête (Rao & Molina 2015, Buuren 2018, Särndal et al. 1992).
"""),

("md", r"""## 4. Résultats observés sur la simulation (vérité connue)

Récapitulatif des erreurs sur le total pour chaque famille, avec la simulation de référence (seed = 42). Pour plus de robustesse, le notebook 06 montre les résultats sur 50 réplications."""),

("code", r"""# Exécution rapide des méthodes principales sur la simulation
import sys
sys.path.insert(0, '..')
import numpy as np
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import RandomForestRegressor
from simulate import simulate_regional_data

df = simulate_regional_data(seed=42)
obs = df[df["observed"] == 1].reset_index(drop=True)
mis = df[df["observed"] == 0]
true_total = df["Y_true"].sum()
Z = ["log_X", "log_income", "struct_share"]

# Ratio pooled
R = obs["Y"].sum()/obs["X"].sum()
T_ratio = R * df["X"].sum()

# Régression log-log
fit = sm.OLS(np.log(obs["Y"]), sm.add_constant(obs[Z])).fit()
Y_ll = np.exp(fit.predict(sm.add_constant(mis[Z])) + fit.mse_resid/2)
T_loglog = obs["Y"].sum() + Y_ll.sum()

# k-NN
scaler = StandardScaler().fit(obs[Z])
nbrs = NearestNeighbors(n_neighbors=3).fit(scaler.transform(obs[Z]))
_, idx = nbrs.kneighbors(scaler.transform(mis[Z]))
Y_knn = obs["Y"].values[idx].mean(axis=1)
T_knn = obs["Y"].sum() + Y_knn.sum()

# Random Forest
rf = RandomForestRegressor(n_estimators=300, max_depth=3, min_samples_leaf=2, random_state=0)
rf.fit(obs[Z], obs["Y"])
Y_rf = rf.predict(mis[Z])
T_rf = obs["Y"].sum() + Y_rf.sum()

# Ensemble arithmétique
T_ens = np.mean([T_ratio, T_loglog, T_knn, T_rf])

results = pd.DataFrame([
    {"Méthode": "Ratio pooled", "T̂": T_ratio, "Erreur rel.": (T_ratio - true_total)/true_total},
    {"Méthode": "Régression log-log", "T̂": T_loglog, "Erreur rel.": (T_loglog - true_total)/true_total},
    {"Méthode": "k-NN (k=3)", "T̂": T_knn, "Erreur rel.": (T_knn - true_total)/true_total},
    {"Méthode": "Random Forest", "T̂": T_rf, "Erreur rel.": (T_rf - true_total)/true_total},
    {"Méthode": "Ensemble arith.", "T̂": T_ens, "Erreur rel.": (T_ens - true_total)/true_total},
    {"Méthode": "VRAIE VALEUR", "T̂": true_total, "Erreur rel.": 0.0},
]).set_index("Méthode")

results.style.format({"T̂": "{:,.0f}", "Erreur rel.": "{:+.2%}"})
"""),

("md", r"""## 5. Trois principes à retenir

**Principe 1 — La simplicité est souvent la meilleure option.**
Le ratio pooled avec IC bootstrap bat la régression naïve dans la majorité des cas avec $n$ petit. Les méthodes sophistiquées n'ajoutent de la valeur que si elles exploitent une information structurelle que le ratio ignore (covariables, effets région, corrélation entre indicateurs).

**Principe 2 — La vraie évaluation est prédictive, pas en ajustement.**
Un $R^2$ élevé en ajustement sur les observés n'implique rien sur la qualité des prédictions hors-échantillon. Toujours faire du LOO ou du Monte Carlo. C'est contre-intuitif mais essentiel.

**Principe 3 — L'IC est souvent plus important que le point-estimé.**
Deux méthodes peuvent donner des points proches mais des IC très différents. Dans une décision publique, un IC honnête vaut mieux qu'un point précis mais sur-vendu. Toujours propager l'incertitude : variance des paramètres **ET** variance hors-échantillon **ET** sensibilité au mécanisme de non-réponse.
"""),

("md", r"""## 6. Pour aller plus loin

- **Petite dimension, peu de données** : explorer les modèles bayésiens hiérarchiques avec priors faiblement informatifs (PyMC, Stan).
- **Historique temporel** : passer en time-series ou dynamic Fay-Herriot (Rao & Yu 1994) — exploite les mesures antérieures des pays actuellement manquants.
- **Information spatiale** : Spatial Fay-Herriot (Pratesi & Salvati 2008) si les pays voisins ont des valeurs corrélées.
- **Robustesse à MNAR** : Heckman two-step ou modèles de mélange — nécessite modéliser le mécanisme de manquement explicitement.
- **Mise en production** : wrapper des méthodes retenues dans un package versionné, avec tests automatisés sur la simulation de référence.
"""),

("md", r"""## Références clés de la série

- Cochran, W. G. (1977). *Sampling Techniques*, 3rd ed. Wiley.
- Särndal, C.-E., Swensson, B., & Wretman, J. (1992). *Model Assisted Survey Sampling*. Springer.
- Rao, J. N. K., & Molina, I. (2015). *Small Area Estimation*, 2nd ed. Wiley.
- van Buuren, S. (2018). *Flexible Imputation of Missing Data*, 2nd ed. CRC Press.
- Rubin, D. B. (1987). *Multiple Imputation for Nonresponse in Surveys*. Wiley.
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning*, 2nd ed. Springer.
- Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
"""),
]

nb = make_notebook(cells)
save(nb, '/root/ehn_work/repo/notebooks/09_synthese_recommandations.ipynb')
print("Notebook 09 créé")
