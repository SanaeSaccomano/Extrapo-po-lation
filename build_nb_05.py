"""Notebook 05 — Méthodes non paramétriques."""

import sys
sys.path.insert(0, '/root/ehn_work/repo')
from _nbhelper import make_notebook, save


cells = [
("md", r"""# 05 — Méthodes non paramétriques : k-NN, forêts aléatoires, typologie

> **Objectif.** Explorer trois méthodes qui ne reposent pas sur un modèle paramétrique de la relation $Y \mid \mathbf{Z}$ : le $k$-plus-proches-voisins (voisinage en espace des covariables), la forêt aléatoire (décision par partitionnement récursif), et une approche par typologie (ACP + clustering puis imputation intra-classe). Elles sont utiles quand on ne veut pas supposer de forme fonctionnelle et quand les covariables sont nombreuses ou de nature hétérogène.

**Pré-requis.** Notebooks 00, 02.

---
"""),

("md", r"""## 1. k-plus-proches-voisins (k-NN)

### 1.1 Principe en deux phrases

Pour imputer la valeur $Y_i$ d'une unité manquante, on identifie les $k$ unités observées les plus proches dans l'espace des covariables $\mathbf{Z}$ (après standardisation), et on prend la moyenne (ou la médiane) de leurs $Y$. C'est l'**analogue non paramétrique** de la régression : on suppose que des unités proches en covariables ont des $Y$ proches, sans exiger de forme linéaire ou gaussienne.

### 1.2 Choix de la distance

$$d(i, j) = \sqrt{\sum_{\ell = 1}^{p} \left(\frac{Z_i^{(\ell)} - Z_j^{(\ell)}}{\sigma_\ell}\right)^2}$$

Standardisation obligatoire : sans elle, la variable à plus grande variance écrase les autres. Pour des covariables catégorielles, utiliser la distance de Gower.

### 1.3 Choix de $k$

- $k = 1$ : copie la valeur du voisin le plus proche. Très variable, pas de lissage.
- $k = 3-5$ : compromis habituel pour petit $n$.
- $k = n$ : équivaut à la moyenne globale. Trop lisse.

En général on choisit $k$ par **validation croisée** sur les unités observées (voir notebook 06). Règle empirique : $k \approx \sqrt{n}$.

### 1.4 Avantages / limites

| ✅ | ❌ |
|---|---|
| Aucune hypothèse de forme fonctionnelle | Mauvais en haute dimension (curse of dimensionality) |
| Facile à expliquer : « on utilise les voisins » | Pas d'interprétation en coefficients |
| Interpole, extrapole prudemment | Prédiction plafonnée par le max observé |
| Robuste à l'hétéroscédasticité | Pas d'IC naturel — nécessite bootstrap |
"""),

("code", r"""import sys
sys.path.insert(0, '..')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from simulate import simulate_regional_data

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import RandomForestRegressor
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

sns.set_theme(style="whitegrid", context="notebook")

df = simulate_regional_data(seed=42)
obs = df[df["observed"] == 1].copy()
mis = df[df["observed"] == 0].copy()
true_total = df["Y_true"].sum()

Z_cols = ["log_X", "log_income", "struct_share"]
"""),

("code", r"""def knn_imputation(obs_df, mis_df, Z_cols_list, Y_col, k=5, agg="mean"):
    '''Imputation k-NN avec standardisation.'''
    scaler = StandardScaler().fit(obs_df[Z_cols_list])
    Z_obs_s = scaler.transform(obs_df[Z_cols_list])
    Z_mis_s = scaler.transform(mis_df[Z_cols_list])

    nbrs = NearestNeighbors(n_neighbors=k).fit(Z_obs_s)
    _, idx = nbrs.kneighbors(Z_mis_s)

    Y_obs_vals = obs_df[Y_col].values
    if agg == "mean":
        Y_imp = Y_obs_vals[idx].mean(axis=1)
    elif agg == "median":
        Y_imp = np.median(Y_obs_vals[idx], axis=1)
    else:
        raise ValueError(agg)
    return Y_imp


for k in [1, 3, 5, 7]:
    Y_imp = knn_imputation(obs, mis, Z_cols, "Y", k=k)
    T_hat = obs["Y"].sum() + Y_imp.sum()
    err = (T_hat - true_total)/true_total
    print(f"k = {k:2d}  →  T̂ = {T_hat:>10,.0f}   erreur rel = {err:+.2%}")

print(f"\nVrai total : {true_total:,}")
"""),

("md", r"""### 1.5 IC bootstrap pour k-NN

Le bootstrap sur les observations rééchantillonne les voisins disponibles et donne un IC."""),

("code", r"""def knn_bootstrap(obs_df, mis_df, Z_cols_list, Y_col, k=5, B=500, seed=0):
    rng = np.random.default_rng(seed)
    n = len(obs_df)
    totals = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)
        obs_b = obs_df.iloc[idx]
        Y_imp = knn_imputation(obs_b, mis_df, Z_cols_list, Y_col, k=k)
        totals[b] = obs_df[Y_col].sum() + Y_imp.sum()
    lo, hi = np.percentile(totals, [2.5, 97.5])
    return totals, lo, hi


Y_imp_5 = knn_imputation(obs, mis, Z_cols, "Y", k=5)
T_knn = obs["Y"].sum() + Y_imp_5.sum()
_, lo_knn, hi_knn = knn_bootstrap(obs, mis, Z_cols, "Y", k=5)
print(f"k-NN (k=5), T̂    : {T_knn:,.0f}")
print(f"IC bootstrap 95%  : [{lo_knn:,.0f} ; {hi_knn:,.0f}]")
print(f"Vrai total        : {true_total:,}")
"""),

("md", r"""## 2. Forêt aléatoire (Random Forest)

### 2.1 Principe en deux phrases

On construit un ensemble d'arbres de décision indépendants, chacun entraîné sur un bootstrap des unités observées et sur un sous-ensemble aléatoire des covariables à chaque nœud. La prédiction est la **moyenne** sur tous les arbres. L'imputation d'une unité manquante est son passage dans la forêt.

### 2.2 Pourquoi ça peut mieux marcher qu'OLS

- Capture automatiquement les **non-linéarités** et les **interactions** entre covariables.
- Résiste aux outliers (chaque arbre partitionne).
- Pas de problème d'extrapolation sauvage (chaque prédiction est une moyenne de valeurs observées).

### 2.3 Attention avec $n$ petit

- Avec $n = 10$, chaque arbre est très peu profond. Beaucoup d'arbres (ex. 500) compensent partiellement.
- Risque d'**overfitting** sur le bruit : limiter la profondeur maximale (`max_depth=3`) et exiger un minimum de feuilles (`min_samples_leaf=2`).
- Pas d'interprétation en coefficients, mais `feature_importances_` donne une indication des variables utiles.
"""),

("code", r"""rf = RandomForestRegressor(
    n_estimators=500,
    max_depth=3,
    min_samples_leaf=2,
    random_state=0,
)
rf.fit(obs[Z_cols], obs["Y"])
Y_pred_rf = rf.predict(mis[Z_cols])
T_hat_rf = obs["Y"].sum() + Y_pred_rf.sum()

print(f"T̂ Random Forest : {T_hat_rf:,.0f}")
print(f"Erreur rel.      : {(T_hat_rf - true_total)/true_total:+.2%}")
print(f"\nImportance des variables :")
for col, imp in zip(Z_cols, rf.feature_importances_):
    print(f"  {col:15s}  {imp:.3f}")
"""),

("md", r"""### 2.4 IC par bootstrap des arbres (Quantile Random Forest)

Plutôt qu'une moyenne sur les arbres, on peut prendre les quantiles (Meinshausen, 2006) : chaque arbre vote pour une valeur, on prend les percentiles 2.5-97.5 % des votes. Cela fournit un IC crédible sans bootstrap externe."""),

("code", r"""# Récupération des prédictions individuelles de chaque arbre
tree_preds = np.array([tree.predict(mis[Z_cols]) for tree in rf.estimators_])
# tree_preds shape (500 arbres, K_mis unités)

Y_pred_median = np.median(tree_preds, axis=0)
Y_pred_lo = np.percentile(tree_preds, 2.5, axis=0)
Y_pred_hi = np.percentile(tree_preds, 97.5, axis=0)

T_med = obs["Y"].sum() + Y_pred_median.sum()
T_lo = obs["Y"].sum() + Y_pred_lo.sum()
T_hi = obs["Y"].sum() + Y_pred_hi.sum()
print(f"T̂ QRF (médiane) : {T_med:,.0f}")
print(f"IC 95% des arbres: [{T_lo:,.0f} ; {T_hi:,.0f}]")
print(f"Vrai total       : {true_total:,}")
"""),

("md", r"""## 3. Typologie : ACP + classification puis imputation intra-classe

### 3.1 Principe en deux phrases

On projette toutes les unités dans l'espace des covariables standardisées, on les regroupe en $H$ classes homogènes, et pour chaque unité manquante on impute la **moyenne (ou médiane) de la classe** à laquelle elle appartient. C'est une version **non-paramétrique de la stratification** du notebook 01, où les strates sont construites à partir des données plutôt que définies a priori.

### 3.2 Pourquoi c'est intéressant

Produit un **sous-produit interprétable** : la carte des classes est une typologie. En plus de servir à l'imputation, c'est une représentation utile pour la communication (« la filière se segmente en 4 profils de pays »). Dans notre cas pédagogique, on voit par exemple apparaître un groupe « gros pays riches », un groupe « petits pays à faible intensité », etc.

### 3.3 Choix du nombre de classes

- Visuellement via le **coude** de l'inertie (K-means scree plot).
- Statistiquement via le **silhouette score** ou le **gap statistic**.
- En pratique : 3 à 5 classes avec $n = 28$, pas plus.
"""),

("code", r"""# Standardisation
X_all = df[Z_cols].values
X_std = StandardScaler().fit_transform(X_all)

# ACP pour visualisation
pca = PCA(n_components=2).fit(X_std)
X_pca = pca.transform(X_std)

# K-means à 4 classes
H = 4
km = KMeans(n_clusters=H, random_state=0, n_init=10).fit(X_std)
df["class"] = km.labels_

# Visualisation
fig, ax = plt.subplots(figsize=(8, 5))
colors = plt.cm.Set1(np.arange(H))
for h in range(H):
    mask = df["class"] == h
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1], color=colors[h], s=100, alpha=0.6,
               label=f"Classe {h+1}", edgecolor="black" if df.loc[mask, "observed"].iloc[0] == 1 else "none")
# Annoter les unités
for i, row in df.iterrows():
    ax.annotate(row["iso3"], (X_pca[i, 0], X_pca[i, 1]), fontsize=7, alpha=0.6,
                ha="center", va="center")
ax.set_xlabel(f"CP1 ({pca.explained_variance_ratio_[0]:.0%})")
ax.set_ylabel(f"CP2 ({pca.explained_variance_ratio_[1]:.0%})")
ax.set_title("Typologie des unités (ACP + K-means)")
ax.legend()
plt.tight_layout()
plt.savefig("../figures/05_typology.png", dpi=120, bbox_inches="tight")
plt.show()
"""),

("code", r"""# Imputation intra-classe : chaque unité manquante prend la moyenne de sa classe
def typology_imputation(df_all, class_col, obs_col, Y_col):
    df_work = df_all.copy()
    df_work[Y_col + "_imp"] = df_work[Y_col]
    for h, grp in df_work.groupby(class_col):
        obs_in_class = grp[grp[obs_col] == 1]
        if len(obs_in_class) == 0:
            # fallback : moyenne globale
            class_mean = df_work.loc[df_work[obs_col] == 1, Y_col].mean()
        else:
            class_mean = obs_in_class[Y_col].mean()
        mis_idx = grp[grp[obs_col] == 0].index
        df_work.loc[mis_idx, Y_col + "_imp"] = class_mean
    return df_work[Y_col + "_imp"].sum()


T_typ = typology_imputation(df, "class", "observed", "Y")
print(f"T̂ typologie     : {T_typ:,.0f}")
print(f"Erreur rel.      : {(T_typ - true_total)/true_total:+.2%}")
print(f"\nRépartition observé/manquant par classe :")
print(df.groupby("class")["observed"].agg(["sum", "count"]).rename(columns={"sum": "n_obs", "count": "n_total"}))
"""),

("md", r"""### 3.4 Variante : ratio intra-classe

Au lieu d'une simple moyenne, appliquer le ratio pooled par classe (comme dans la stratification du notebook 01) :

$$\hat{Y}_i = \hat{R}_h \cdot X_i, \qquad \hat{R}_h = \frac{\sum_{j \in \text{classe}\,h \cap s} Y_j}{\sum_{j \in \text{classe}\,h \cap s} X_j}$$

C'est **meilleur** quand $Y$ est proportionnel à $X$ : on exploite la taille connue de l'unité manquante plutôt que de lui attribuer la moyenne brute de la classe.
"""),

("code", r"""df_work = df.copy()
df_work["Y_imp"] = df_work["Y"]
for h, grp in df_work.groupby("class"):
    obs_h = grp[grp["observed"] == 1]
    if len(obs_h) > 0:
        R_h = obs_h["Y"].sum() / obs_h["X"].sum()
    else:
        R_h = df_work.loc[df_work["observed"] == 1, "Y"].sum() / df_work.loc[df_work["observed"] == 1, "X"].sum()
    mis_idx = grp[grp["observed"] == 0].index
    df_work.loc[mis_idx, "Y_imp"] = R_h * df_work.loc[mis_idx, "X"]

T_ratio_typ = df_work["Y_imp"].sum()
print(f"T̂ ratio × typologie : {T_ratio_typ:,.0f}")
print(f"Erreur rel.          : {(T_ratio_typ - true_total)/true_total:+.2%}")
"""),

("md", r"""## 4. Pièges

1. **k-NN non standardisé.** Si une covariable est en milliers et une autre en %, la distance ne reflète que la première. Toujours standardiser.

2. **Random Forest avec peu de données et profondeur illimitée.** Overfitting garanti. Limiter `max_depth` et `min_samples_leaf`.

3. **Typologie : classes vides.** Si une classe ne contient que des unités manquantes, l'imputation retombe sur une moyenne globale : la typologie n'apporte plus rien pour ces unités.

4. **Prédictions non positives.** Les méthodes non paramétriques peuvent produire des prédictions > max observé ou < min observé. Pour une variable de comptage, prévoir un plancher à zéro.

5. **Interprétation illusoire.** La classification K-means donne des groupes, mais ce ne sont pas des « types sociologiques » — juste des régions compactes de l'espace des covariables. Attention à la communication.
"""),

("md", r"""## 5. Quand utiliser en pratique

**k-NN** : quand on ne fait pas confiance aux hypothèses paramétriques et qu'on a au moins $n \ge 20$. Simple à défendre.

**Random Forest** : quand les covariables sont nombreuses (10+) ou de nature hétérogène (quantitatives et catégorielles), et qu'on soupçonne des interactions.

**Typologie** : quand on produit un **livrable à double usage** — l'imputation ET la carte des profils. Très utile pour la communication grand public ou la vulgarisation.

**Dans tous les cas** : combiner avec une méthode paramétrique (ratio ou régression) via les ensembles du notebook 07, pour obtenir le meilleur des deux mondes.
"""),

("md", r"""## Références

- Fix, E., & Hodges, J. L. (1951). "Discriminatory analysis: Nonparametric discrimination". Technical Report 4, USAF School of Aviation Medicine. (Article fondateur de k-NN.)
- Breiman, L. (2001). "Random Forests". *Machine Learning*, 45(1), 5–32.
- Meinshausen, N. (2006). "Quantile regression forests". *Journal of Machine Learning Research*, 7, 983–999.
- Hartigan, J. A., & Wong, M. A. (1979). "Algorithm AS 136: A K-means clustering algorithm". *Applied Statistics*, 28(1), 100–108.
- Jolliffe, I. T. (2002). *Principal Component Analysis*, 2nd edition. Springer.
"""),
]

nb = make_notebook(cells)
save(nb, '/root/ehn_work/repo/notebooks/05_non_parametrique.ipynb')
print("Notebook 05 créé")
