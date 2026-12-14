"""Notebook 07 — Combinaison d'ensembles."""

import sys
sys.path.insert(0, '/root/ehn_work/repo')
from _nbhelper import make_notebook, save


cells = [
("md", r"""# 07 — Combinaison d'estimateurs : ensembles pondérés et stacking

> **Objectif.** Quand plusieurs méthodes concurrentes donnent des estimations proches mais pas identiques, les **combiner** de manière pondérée est souvent meilleur que de retenir la meilleure. Ce notebook présente trois stratégies : moyenne arithmétique, moyenne pondérée inverse de l'erreur LOO, et *stacking*.

**Pré-requis.** Notebooks 00-06.

---
"""),

("md", r"""## 1. Pourquoi combiner

### 1.1 Résultat théorique classique

Soient $\hat{T}_1, \dots, \hat{T}_M$ des estimateurs sans biais indépendants de variances $\sigma_m^2$. La combinaison optimale $\hat{T}^\star = \sum w_m \hat{T}_m$ avec $w_m \propto 1/\sigma_m^2$ a pour variance :

$$\mathrm{Var}(\hat{T}^\star) = \left(\sum_m \frac{1}{\sigma_m^2}\right)^{-1} \le \min_m \sigma_m^2$$

L'ensemble fait **toujours au moins aussi bien** que le meilleur estimateur, et typiquement **strictement mieux** si les estimateurs ont des erreurs décorrélées.

### 1.2 En pratique

Les estimateurs ne sont pas indépendants (ils utilisent les mêmes données). La formule optimale ne s'applique pas telle quelle, mais le **principe** reste : combiner des méthodes qui exploitent des aspects différents des données est plus robuste qu'en choisir une seule.

### 1.3 Trois stratégies

| Stratégie | Poids | Commentaire |
|---|---|---|
| Moyenne arithmétique | $w_m = 1/M$ | Baseline, souvent très compétitif. |
| Inverse de l'erreur LOO | $w_m \propto 1/\mathrm{RMSE}_m^{\mathrm{LOO}}$ | Pondération simple, défendable. |
| Stacking | $w_m$ optimisé sur les prédictions LOO | Techniquement optimal mais nécessite plus de calibration. |
"""),

("code", r"""import sys
sys.path.insert(0, '..')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from simulate import simulate_regional_data

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

sns.set_theme(style="whitegrid", context="notebook")

df = simulate_regional_data(seed=42)
obs = df[df["observed"] == 1].copy().reset_index(drop=True)
mis = df[df["observed"] == 0].copy()
true_total = df["Y_true"].sum()
Z_log = ["log_X", "log_income", "struct_share"]
"""),

("md", r"""## 2. Génération des prédictions LOO pour chaque méthode

Pour pondérer, il faut d'abord savoir à quel point chaque méthode se trompe. On génère les prédictions LOO pour chaque méthode et pour chaque unité observée, qui serviront à la fois à :

- calculer la RMSE LOO pour la pondération,
- faire le stacking.
"""),

("code", r"""def ratio_predict(train, pred_X):
    R = train["Y"].sum() / train["X"].sum()
    return R * pred_X


def ols_log_predict(train, Z_cols, pred_df):
    X_t = sm.add_constant(train[Z_cols], has_constant='add')
    fit = sm.OLS(np.log(train["Y"]), X_t).fit()
    X_p = sm.add_constant(pred_df[Z_cols], has_constant='add')
    return np.exp(fit.predict(X_p) + fit.mse_resid/2)


def knn_predict(train, Z_cols, pred_df, k=3):
    scaler = StandardScaler().fit(train[Z_cols])
    nbrs = NearestNeighbors(n_neighbors=min(k, len(train))).fit(scaler.transform(train[Z_cols]))
    _, idx = nbrs.kneighbors(scaler.transform(pred_df[Z_cols]))
    return train["Y"].values[idx].mean(axis=1)


def rf_predict(train, Z_cols, pred_df):
    rf = RandomForestRegressor(n_estimators=300, max_depth=3, min_samples_leaf=2, random_state=0)
    rf.fit(train[Z_cols], train["Y"])
    return rf.predict(pred_df[Z_cols])


methods = {
    "Ratio pooled": lambda tr, pr: ratio_predict(tr, pr["X"]),
    "OLS log-log": lambda tr, pr: ols_log_predict(tr, Z_log, pr),
    "k-NN (k=3)": lambda tr, pr: knn_predict(tr, Z_log, pr, k=3),
    "Random Forest": lambda tr, pr: rf_predict(tr, Z_log, pr),
}

# Prédictions LOO : pour chaque unité observée, chaque méthode
loo_pred = pd.DataFrame(index=obs.index, columns=list(methods.keys()), dtype=float)
for i in obs.index:
    train = obs.drop(index=i)
    test = obs.loc[[i]]
    for name, fn in methods.items():
        pred = fn(train, test)
        loo_pred.loc[i, name] = float(np.asarray(pred)[0])

# RMSE LOO par méthode
rmse_loo = {m: np.sqrt(((loo_pred[m] - obs["Y"])**2).mean()) for m in methods}
rmse_series = pd.Series(rmse_loo).sort_values()
print("RMSE LOO par méthode :")
print(rmse_series.apply(lambda x: f"{x:,.1f}"))
"""),

("md", r"""## 3. Prédictions finales pour les unités manquantes"""),

("code", r"""final_pred = pd.DataFrame(index=mis.index, columns=list(methods.keys()), dtype=float)
for name, fn in methods.items():
    final_pred[name] = np.asarray(fn(obs, mis))

totals = {
    m: obs["Y"].sum() + final_pred[m].sum()
    for m in methods
}
pd.Series(totals, name="T̂").to_frame().style.format("{:,.0f}")
"""),

("md", r"""## 4. Stratégie 1 : moyenne arithmétique"""),

("code", r"""T_hat_mean = np.mean(list(totals.values()))
err_mean = (T_hat_mean - true_total)/true_total
print(f"T̂ moyenne arith. : {T_hat_mean:,.0f}")
print(f"Erreur rel.       : {err_mean:+.2%}")
print(f"Vrai total        : {true_total:,}")
"""),

("md", r"""## 5. Stratégie 2 : pondération par 1 / RMSE LOO

$$w_m = \frac{1/\mathrm{RMSE}_m}{\sum_{m'} 1/\mathrm{RMSE}_{m'}}$$

Les méthodes avec faible RMSE LOO ont plus de poids. Simple, défendable (« chaque méthode a un poids proportionnel à sa précision prédictive mesurée »).
"""),

("code", r"""inv_rmse = {m: 1/rmse_loo[m] for m in methods}
total_inv = sum(inv_rmse.values())
weights_rmse = {m: inv_rmse[m]/total_inv for m in methods}

pd.Series(weights_rmse).to_frame("Poids").style.format("{:.0%}")
"""),

("code", r"""T_hat_rmse = sum(weights_rmse[m] * totals[m] for m in methods)
err_rmse = (T_hat_rmse - true_total)/true_total
print(f"T̂ pondéré 1/RMSE : {T_hat_rmse:,.0f}")
print(f"Erreur rel.       : {err_rmse:+.2%}")
"""),

("md", r"""## 6. Stratégie 3 : stacking

### 6.1 Principe

Le stacking (Wolpert, 1992 ; Breiman, 1996) ajuste un modèle **méta** sur les prédictions LOO. Chaque méthode produit une colonne $\hat{Y}_i^{(m)}$ (sa prédiction LOO pour l'unité $i$). On ajuste :

$$Y_i = w_0 + w_1 \hat{Y}_i^{(1)} + \dots + w_M \hat{Y}_i^{(M)} + \varepsilon_i$$

avec contrainte $w_m \ge 0$ et $\sum w_m = 1$ (on peut relâcher si on accepte extrapolation).

Résultat : les méthodes qui prédisent bien **dans les régions de données qui comptent** ont plus de poids ; celles redondantes avec d'autres sont évincées.

### 6.2 Avec $n$ petit : attention à l'overfitting

Le stacking peut surapprendre : $M$ coefficients à estimer sur $n$ points c'est peu. On régularise avec un Ridge, ou on utilise la combinaison pondérée simple (§5) qui est **presque toujours dans les 2% du stacking optimal** avec peu de données.
"""),

("code", r"""from scipy.optimize import minimize

def stack_loss(w, pred_loo, y_true):
    w = np.maximum(w, 0)
    if w.sum() == 0:
        return 1e18
    w = w / w.sum()
    pred = pred_loo @ w
    return np.mean((pred - y_true)**2)


pred_loo_mat = loo_pred.values
y_obs_vec = obs["Y"].values
M = pred_loo_mat.shape[1]

w0 = np.ones(M) / M
res = minimize(stack_loss, w0, args=(pred_loo_mat, y_obs_vec),
               bounds=[(0, 1)]*M, method="L-BFGS-B")
w_stack = np.maximum(res.x, 0)
w_stack /= w_stack.sum()

weights_stack = dict(zip(methods.keys(), w_stack))
pd.Series(weights_stack).to_frame("Poids").style.format("{:.0%}")
"""),

("code", r"""T_hat_stack = sum(weights_stack[m] * totals[m] for m in methods)
err_stack = (T_hat_stack - true_total)/true_total
print(f"T̂ stacking       : {T_hat_stack:,.0f}")
print(f"Erreur rel.       : {err_stack:+.2%}")
"""),

("md", r"""## 7. Synthèse comparative"""),

("code", r"""summary_rows = [
    *[{"Stratégie": f"Méthode isolée — {m}", "T̂": totals[m],
       "Erreur rel.": (totals[m] - true_total)/true_total} for m in methods],
    {"Stratégie": "Ensemble — moyenne arith.", "T̂": T_hat_mean,
     "Erreur rel.": err_mean},
    {"Stratégie": "Ensemble — poids 1/RMSE", "T̂": T_hat_rmse,
     "Erreur rel.": err_rmse},
    {"Stratégie": "Ensemble — stacking", "T̂": T_hat_stack,
     "Erreur rel.": err_stack},
]
comp = pd.DataFrame(summary_rows).set_index("Stratégie")
comp.style.format({"T̂": "{:,.0f}", "Erreur rel.": "{:+.2%}"})
"""),

("code", r"""fig, ax = plt.subplots(figsize=(9, 5))
y_pos = np.arange(len(comp))
colors = ["#1f77b4"]*len(methods) + ["#2ca02c"]*3
ax.barh(y_pos, comp["T̂"], color=colors, alpha=0.7)
ax.axvline(true_total, color="#d62728", ls="--", lw=2, label=f"Vrai total ({true_total:,})")
ax.set_yticks(y_pos)
ax.set_yticklabels(comp.index)
ax.set_xlabel("Total estimé")
ax.legend()
ax.set_title("Méthodes isolées (bleu) vs ensembles (vert)")
plt.tight_layout()
plt.savefig("../figures/07_ensembles.png", dpi=120, bbox_inches="tight")
plt.show()
"""),

("md", r"""## 8. Pièges

1. **Combiner des méthodes très corrélées n'apporte rien.** Si OLS et log-log prédisent presque la même chose sur chaque unité, les combiner revient à les dédoubler. Vérifier la corrélation des prédictions LOO avant de combiner.

2. **Stacking avec $n$ très petit.** Risque d'overfitting. Préférer la pondération simple 1/RMSE ou la moyenne arithmétique.

3. **Oublier les contraintes.** Un stacking sans contrainte peut sortir des poids négatifs, ce qui équivaut à un modèle linéaire sur les prédictions et peut extrapoler au-delà des plages observées. Imposer $w_m \ge 0$ et $\sum w_m = 1$.

4. **Interpréter les poids comme une mesure d'importance.** Ils ne reflètent pas directement la « qualité » absolue de chaque méthode — seulement leur contribution marginale dans ce mélange particulier.
"""),

("md", r"""## 9. Quand utiliser en pratique

**Toujours faire au minimum la moyenne arithmétique** quand on a 3-4 méthodes concurrentes qui donnent des résultats proches : c'est une forme simple de robustesse qui réduit la variance sans coût.

**Préférer la pondération 1/RMSE** si on peut défendre la RMSE LOO comme métrique transparente.

**Garder le stacking** pour les cas où on a plus de données ($n \ge 30$) et où on peut valider sur un vrai hold-out.

**Communiquer** : les ensembles sont souvent perçus comme des « boîtes noires ». Toujours présenter en plus les méthodes individuelles et dire laquelle contribue le plus.
"""),

("md", r"""## Références

- Wolpert, D. H. (1992). "Stacked generalization". *Neural Networks*, 5(2), 241–259.
- Breiman, L. (1996). "Stacked regressions". *Machine Learning*, 24(1), 49–64.
- Bates, J. M., & Granger, C. W. J. (1969). "The combination of forecasts". *Operational Research Quarterly*, 20(4), 451–468. (Article fondateur de la combinaison de prévisions.)
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning*, 2nd ed. Section 8.8. Springer.
"""),
]

nb = make_notebook(cells)
save(nb, '/root/ehn_work/repo/notebooks/07_combinaison_ensembles.ipynb')
print("Notebook 07 créé")
