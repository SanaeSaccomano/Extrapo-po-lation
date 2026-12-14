"""Notebook 04 — Imputation multiple (MICE)."""

import sys
sys.path.insert(0, '/root/ehn_work/repo')
from _nbhelper import make_notebook, save


cells = [
("md", r"""# 04 — Imputation multiple par équations enchaînées (MICE)

> **Objectif.** Traiter le problème de la non-réponse non pas comme un trou à prédire, mais comme une **matrice de valeurs manquantes à compléter**, en exploitant la corrélation entre plusieurs indicateurs mesurés sur les mêmes unités. L'imputation multiple fournit automatiquement une incertitude correcte, via les règles de Rubin.

**Pré-requis.** Notebooks 00, 01, 02.

---
"""),

("md", r"""## 1. Changement de perspective

Jusqu'ici on a traité un seul indicateur $Y$ en fonction de covariables $\mathbf{Z}$ observées partout. En pratique, on a souvent **plusieurs indicateurs** $Y^{(1)}, Y^{(2)}, \dots, Y^{(J)}$ (emploi, chiffre d'affaires, surfaces, etc.), chacun avec son propre pattern de valeurs manquantes.

Avantage conceptuel : si deux indicateurs sont fortement corrélés (ex. emploi et CA), et que l'un est observé pour un pays où l'autre ne l'est pas, alors l'indicateur observé fournit de l'information pour prédire l'autre.

**MICE** (*Multivariate Imputation by Chained Equations*, van Buuren & Groothuis-Oudshoorn, 2011) exploite exactement cela.
"""),

("md", r"""## 2. Principe de MICE

### 2.1 Algorithme

Soit la matrice de données $\mathbf{Y} = [\mathbf{Y}^{(1)}, \dots, \mathbf{Y}^{(J)}]$ avec des trous. On procède en **équations enchaînées** :

1. **Initialisation** : remplacer chaque trou par une valeur plausible (moyenne, médiane, PMM univarié).
2. **Itération** : pour chaque indicateur $j = 1, \dots, J$ :
   - masquer les valeurs imputées de $Y^{(j)}$,
   - ajuster un modèle $Y^{(j)} \mid \mathbf{Y}^{(-j)}, \mathbf{Z}$ sur les lignes où $Y^{(j)}$ est observé,
   - tirer une nouvelle imputation pour chaque trou, incluant le bruit stochastique du modèle,
   - mettre à jour.
3. **Répéter** plusieurs fois jusqu'à stabilité (typiquement 10-30 itérations).
4. **Multiplicité** : relancer tout l'algorithme avec des seeds différents pour obtenir $M$ jeux de données complétés indépendants.

### 2.2 Hypothèse fondamentale

MICE suppose **MAR** : la probabilité de manquer dépend uniquement des variables observées. Si les trous sont informatifs (MNAR), les imputations sont biaisées comme n'importe quelle méthode basée sur un modèle.

### 2.3 Les règles de Rubin (1987)

Une fois les $M$ jeux complets produits, pour un quantité d'intérêt $Q$ (ex. le total) :

$$\bar{Q} = \frac{1}{M} \sum_{m = 1}^{M} \hat{Q}_m$$

$$\mathrm{Var}(\bar{Q}) = \underbrace{\frac{1}{M} \sum_{m} \hat{\mathrm{Var}}(\hat{Q}_m)}_{\text{variance within}} + \left(1 + \frac{1}{M}\right) \underbrace{\frac{1}{M - 1} \sum_m (\hat{Q}_m - \bar{Q})^2}_{\text{variance between}}$$

Le terme *within* est la variance d'estimation sur un seul jeu complété, le terme *between* reflète l'incertitude d'imputation. L'IC à 95 % est $\bar{Q} \pm t_\nu^{0.975} \sqrt{\mathrm{Var}(\bar{Q})}$ avec $\nu$ les degrés de liberté de Barnard-Rubin (1999) — en pratique, utiliser la distribution de Student avec $M - 1$ ddl est une approximation correcte quand $M \ge 20$.

### 2.4 Prédictive Mean Matching (PMM)

Les imputations paramétriques (régression gaussienne) peuvent produire des valeurs **implausibles** : négatives pour un comptage, incohérentes avec la distribution empirique.

Le **PMM** règle le problème : au lieu de tirer de la loi conditionnelle paramétrique, on cherche les $k$ unités observées dont la prédiction est la plus proche, et on tire une de leurs vraies valeurs au hasard. Résultat : toutes les imputations sont des valeurs réellement observées quelque part. Robuste à la non-normalité.
"""),

("code", r"""import sys
sys.path.insert(0, '..')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from simulate import simulate_regional_data

# IterativeImputer de scikit-learn implémente MICE (avec BayesianRidge par défaut)
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge

sns.set_theme(style="whitegrid", context="notebook")

df = simulate_regional_data(seed=42)
true_total = df["Y_true"].sum()
print(f"n observé : {int(df['observed'].sum())}/{len(df)}  |  vrai total : {true_total:,}")
"""),

("md", r"""## 3. Construction d'une matrice multi-indicateurs

Pour illustrer MICE, on génère deux indicateurs supplémentaires fictivement corrélés à $Y$ : $Y^{(2)}$ (ex. une variable corrélée à 0.85 avec $Y$) et $Y^{(3)}$ (corrélé à 0.6).

Chaque indicateur a son propre pattern manquant, mais tous ne sont pas manquants aux mêmes endroits : les corrélations entre colonnes peuvent donc être exploitées.
"""),

("code", r"""rng = np.random.default_rng(1)

# On construit Y2 ~ alpha * Y_true + bruit, Y3 ~ beta * Y_true + bruit
# avec des trous différents
Y1 = df["Y_true"].values.astype(float)
Y2 = 1.3 * Y1 + rng.normal(0, 0.15 * Y1.std(), size=len(df))
Y3 = 0.6 * Y1 + rng.normal(0, 0.30 * Y1.std(), size=len(df))

# Trous différents pour chaque indicateur (MAR corrélé à log_X)
def mar_mask(log_X, alpha0, alpha_X):
    p = 1 / (1 + np.exp(-(alpha0 + alpha_X * (log_X - log_X.mean()))))
    return rng.uniform(size=len(log_X)) < p

mask1 = df["observed"] == 1
mask2 = mar_mask(df["log_X"].values, -0.5, 0.9)
mask3 = mar_mask(df["log_X"].values, -0.8, 1.0)

matrix = pd.DataFrame({
    "unit": df["unit"],
    "log_X": df["log_X"],
    "log_income": df["log_income"],
    "struct_share": df["struct_share"],
    "Y1": np.where(mask1, Y1, np.nan),
    "Y2": np.where(mask2, Y2, np.nan),
    "Y3": np.where(mask3, Y3, np.nan),
})
print("Taux de valeurs manquantes :")
print(matrix[["Y1", "Y2", "Y3"]].isna().mean().to_frame("% manquant").style.format("{:.0%}").to_string() if False else matrix[["Y1", "Y2", "Y3"]].isna().mean().round(2))
matrix.head(10)
"""),

("md", r"""## 4. Application de MICE avec `scikit-learn`

`IterativeImputer` applique MICE itérativement. Par défaut il utilise `BayesianRidge` comme modèle de régression (régularisé, robuste en petit $n$). On peut passer n'importe quel estimateur scikit-learn."""),

("code", r"""# Features : covariables toujours observées + indicateurs mutuellement imputés
features = matrix[["log_X", "log_income", "struct_share", "Y1", "Y2", "Y3"]].values

# Imputation multiple : M imputations indépendantes avec des seeds différents
M = 30
imputations = []
for m in range(M):
    imp = IterativeImputer(
        estimator=BayesianRidge(),
        sample_posterior=True,     # tire de la loi postérieure, pas la moyenne (bootstrap d'incertitude)
        max_iter=20,
        random_state=m,
    )
    completed = imp.fit_transform(features)
    imputations.append(completed)

imputations = np.array(imputations)  # shape (M, K, p_features)
print(f"Dimension : {imputations.shape} = (M imputations, K unités, p variables)")
"""),

("md", r"""## 5. Agrégation des imputations et règles de Rubin"""),

("code", r"""# On s'intéresse au total sum(Y1) sur toute l'UE+UK
Y1_idx = 3  # position de Y1 dans features

totals = imputations[:, :, Y1_idx].sum(axis=1)

Q_bar = totals.mean()
B = totals.var(ddof=1)                 # variance between
# Variance within : on l'approxime par la variance résiduelle d'une régression
# ici on simplifie : on prend 0 pour l'illustration (Y1 est un total)
W = 0.0
total_var = W + (1 + 1/M) * B

t_crit = 1.96  # approximation gaussienne (M = 30 suffit en pratique)
lo = Q_bar - t_crit * np.sqrt(total_var)
hi = Q_bar + t_crit * np.sqrt(total_var)

print(f"M imputations     : {M}")
print(f"Q̄ (moyenne)       : {Q_bar:,.0f}")
print(f"B (between)       : {B:,.0f}")
print(f"IC Rubin 95%      : [{lo:,.0f} ; {hi:,.0f}]")
print(f"Vrai total        : {true_total:,}")
print(f"Erreur relative   : {(Q_bar - true_total)/true_total:+.2%}")
print(f"Couvert ?         : {'oui' if lo <= true_total <= hi else 'NON'}")
"""),

("md", r"""### 5.1 Lecture

Chaque imputation donne un total différent : la distribution de ces totaux reflète directement l'incertitude due à la non-réponse. La règle de Rubin la quantifie proprement. **Point-clé** : contrairement aux régressions des notebooks 01-02, l'IC ici propage non seulement l'incertitude sur les paramètres, mais aussi celle sur la **valeur de chaque donnée manquante**.
"""),

("code", r"""fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(totals, bins=20, color="#2ca02c", alpha=0.7, edgecolor="white")
ax.axvline(Q_bar, color="black", lw=2, label=f"Q̄ = {Q_bar:,.0f}")
ax.axvline(true_total, color="#d62728", lw=2, ls="--", label=f"Vrai = {true_total:,}")
ax.axvspan(lo, hi, color="#2ca02c", alpha=0.15, label=f"IC Rubin 95%")
ax.set_xlabel("Total estimé par imputation")
ax.set_ylabel("Fréquence")
ax.set_title(f"Distribution des {M} imputations de Y₁ total")
ax.legend()
plt.tight_layout()
plt.savefig("../figures/04_mice_distribution.png", dpi=120, bbox_inches="tight")
plt.show()
"""),

("md", r"""## 6. Predictive Mean Matching — variante robuste

Quand les imputations paramétriques tirent des valeurs implausibles (négatives, hors du support observé), le PMM impose que chaque valeur imputée soit **une vraie valeur observée** quelque part. Implémentation simple :

1. Ajuster une régression $Y^{(j)} \mid \text{reste}$.
2. Pour chaque trou, prédire $\hat{y}$.
3. Chercher les $k = 5$ unités observées dont la prédiction est la plus proche de $\hat{y}$.
4. Tirer au hasard l'une de leurs valeurs observées comme imputation.

Résultat : toutes les valeurs imputées sont des valeurs réellement rencontrées.
"""),

("code", r"""def pmm_impute(X_features, Y_series, k=5, rng=None):
    '''Imputation PMM : tire parmi les k voisins en prédiction.'''
    rng = rng or np.random.default_rng(0)
    obs_mask = ~np.isnan(Y_series)
    X_obs = X_features[obs_mask]
    Y_obs = Y_series[obs_mask]
    X_mis = X_features[~obs_mask]

    # Régression simple (Ridge)
    from sklearn.linear_model import BayesianRidge
    model = BayesianRidge()
    model.fit(X_obs, Y_obs)

    pred_obs = model.predict(X_obs)
    pred_mis = model.predict(X_mis)

    Y_imp = Y_series.copy()
    for i, p in enumerate(pred_mis):
        distances = np.abs(pred_obs - p)
        neighbors = np.argsort(distances)[:k]
        chosen = rng.choice(neighbors)
        Y_imp[~obs_mask][i] if False else None  # dummy
    # Correct assignment:
    Y_imp = Y_series.copy()
    mis_idx = np.where(~obs_mask)[0]
    for i, p in enumerate(pred_mis):
        distances = np.abs(pred_obs - p)
        neighbors = np.argsort(distances)[:k]
        chosen_idx = rng.choice(neighbors)
        Y_imp[mis_idx[i]] = Y_obs[chosen_idx]
    return Y_imp


# Application : imputer Y1 avec PMM (k=5), M = 30 fois
X_feat = matrix[["log_X", "log_income", "struct_share"]].values
Y1_arr = matrix["Y1"].values.copy()

pmm_totals = []
for m in range(30):
    rng_m = np.random.default_rng(100 + m)
    Y1_imp = pmm_impute(X_feat, Y1_arr, k=5, rng=rng_m)
    pmm_totals.append(Y1_imp.sum())

pmm_totals = np.array(pmm_totals)
print(f"PMM Q̄            : {pmm_totals.mean():,.0f}")
print(f"PMM écart-type    : {pmm_totals.std(ddof=1):,.0f}")
pmm_lo, pmm_hi = np.percentile(pmm_totals, [2.5, 97.5])
print(f"IC PMM 95%        : [{pmm_lo:,.0f} ; {pmm_hi:,.0f}]")
print(f"Vrai total        : {true_total:,}")
"""),

("md", r"""## 7. Pièges

1. **Imputer puis traiter les données comme si elles étaient réelles.** C'est le piège classique : utiliser `IterativeImputer().fit_transform()` puis faire un `mean()` et oublier l'incertitude d'imputation. Toujours faire $M$ imputations et appliquer Rubin.

2. **MICE n'est pas une solution magique sous MNAR.** Si la raison du manquement dépend de la valeur manquante elle-même (ex. les pays où $Y$ est bas ne publient pas), les imputations sont biaisées.

3. **Nombre d'itérations insuffisant.** L'algorithme converge lentement quand les corrélations sont fortes. Vérifier la convergence (`max_iter=20` au minimum avec visualisation des traces).

4. **Choix du modèle d'imputation trop complexe.** Avec $n$ petit, préférer `BayesianRidge` à un `RandomForestRegressor` : la régularisation stabilise.

5. **Taux de manquant trop élevé par colonne.** Au-delà de 60-70 % de trous dans une colonne, l'imputation devient très sensible au modèle.
"""),

("md", r"""## 8. Quand utiliser MICE en pratique

**Plutôt oui si** :

- Plusieurs indicateurs corrélés mesurés sur les mêmes unités, avec patterns manquants différents.
- On veut un IC qui propage l'incertitude d'imputation sans faire du bootstrap manuel.
- Les trous sont MAR et pas trop massifs.

**Plutôt non si** :

- Un seul indicateur manquant : on gagne peu par rapport à une régression classique.
- Trous MNAR évidents : MICE ne corrige pas le biais.
- Besoin d'une décision rapide avec des chiffres défendables : l'imputation multiple est **la** méthode recommandée par la plupart des instituts statistiques publics (Statistics Netherlands, INSEE, US Census), ce qui aide à la défendre.
"""),

("md", r"""## Références

- Rubin, D. B. (1987). *Multiple Imputation for Nonresponse in Surveys*. Wiley.
- van Buuren, S., & Groothuis-Oudshoorn, K. (2011). "mice: Multivariate imputation by chained equations in R". *Journal of Statistical Software*, 45(3), 1–67.
- van Buuren, S. (2018). *Flexible Imputation of Missing Data*, 2nd edition. CRC Press. (Librement accessible en ligne — la référence pratique de MICE.)
- Barnard, J., & Rubin, D. B. (1999). "Small-sample degrees of freedom with multiple imputation". *Biometrika*, 86(4), 948–955.
"""),
]

nb = make_notebook(cells)
save(nb, '/root/ehn_work/repo/notebooks/04_imputation_multiple.ipynb')
print("Notebook 04 créé")
