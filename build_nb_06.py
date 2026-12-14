"""Notebook 06 — Validation et analyse de robustesse."""

import sys
sys.path.insert(0, '/root/ehn_work/repo')
from _nbhelper import make_notebook, save


cells = [
("md", r"""# 06 — Validation et analyse de robustesse

> **Objectif.** Formaliser l'évaluation comparative des méthodes : validation croisée leave-one-out, bootstrap du total, analyse de l'influence des unités, et sensibilité aux hypothèses. Ce notebook est le **test** qu'on applique à toutes les méthodes des notebooks précédents pour choisir laquelle retenir.

**Pré-requis.** Notebooks 00-05.

---
"""),

("md", r"""## 1. Trois questions distinctes à ne pas confondre

Quand on compare des méthodes d'estimation, trois choses sont évaluées, et il faut les séparer :

1. **Biais** : en espérance, la méthode retrouve-t-elle le vrai total ?
2. **Variance** : combien la méthode fluctue-t-elle d'un échantillon à l'autre ?
3. **Couverture de l'IC** : l'intervalle à 95 % contient-il le vrai total dans 95 % des cas ?

Ces trois propriétés **ne vont pas toujours ensemble**. Une méthode peut être non biaisée mais à grande variance (ratio médian). Une autre peut être à variance faible mais biaisée (régression avec covariable mal choisie). Une troisième peut avoir un IC trop étroit (sous-couverture) parce qu'elle oublie une source d'incertitude.

**Règle de lecture** : ne jamais regarder le seul chiffre point. Toujours la triple paire biais / variance / couverture.
"""),

("md", r"""## 2. Validation croisée leave-one-out (LOO)

### 2.1 Principe

Pour chaque unité observée $i \in s$ :

1. La retirer temporairement.
2. Avec les $n - 1$ unités restantes, prédire $\hat{Y}_i$.
3. Mesurer l'erreur $(Y_i - \hat{Y}_i)^2$.

La **RMSE LOO** $\sqrt{\frac{1}{n} \sum_i (Y_i - \hat{Y}_i^{(-i)})^2}$ est un estimateur quasi-non-biaisé de l'erreur de prédiction hors-échantillon. Elle permet de **classer les méthodes** sans utiliser la vérité connue (c'est **la** manière de choisir en pratique, puisque la vérité est inconnue en vrai).

### 2.2 Différence avec la validation croisée k-fold

Avec $n = 10$, on ne peut pas se permettre de perdre plusieurs observations à chaque pli. Le LOO maximise la taille du jeu d'entraînement à chaque itération ; c'est le **choix recommandé pour petit $n$** (Burman, 1989 ; Shao, 1993).

### 2.3 Interprétation

Une méthode avec faible RMSE LOO n'est pas nécessairement sans biais sur le **total** — elle est juste bonne à prédire $Y_i$ en moyenne. Pour l'évaluation du total, on complète avec le bootstrap (§3).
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
from sklearn.linear_model import BayesianRidge

sns.set_theme(style="whitegrid", context="notebook")

df = simulate_regional_data(seed=42)
obs = df[df["observed"] == 1].copy().reset_index(drop=True)
mis = df[df["observed"] == 0].copy()
true_total = df["Y_true"].sum()
"""),

("code", r"""# Dictionnaire de méthodes à tester
def predict_ratio(obs_train, obs_pred_X):
    R = obs_train["Y"].sum() / obs_train["X"].sum()
    return R * obs_pred_X

def predict_ols_log(obs_train, Z_cols, obs_pred):
    X_t = sm.add_constant(obs_train[Z_cols], has_constant='add')
    fit = sm.OLS(np.log(obs_train["Y"]), X_t).fit()
    X_p = sm.add_constant(obs_pred[Z_cols], has_constant='add')
    return np.exp(fit.predict(X_p) + fit.mse_resid / 2)

def predict_knn(obs_train, Z_cols, obs_pred, k=3):
    scaler = StandardScaler().fit(obs_train[Z_cols])
    nbrs = NearestNeighbors(n_neighbors=min(k, len(obs_train))).fit(scaler.transform(obs_train[Z_cols]))
    _, idx = nbrs.kneighbors(scaler.transform(obs_pred[Z_cols]))
    return obs_train["Y"].values[idx].mean(axis=1)

def predict_rf(obs_train, Z_cols, obs_pred):
    rf = RandomForestRegressor(n_estimators=300, max_depth=3, min_samples_leaf=2, random_state=0)
    rf.fit(obs_train[Z_cols], obs_train["Y"])
    return rf.predict(obs_pred[Z_cols])

Z_log = ["log_X", "log_income", "struct_share"]


def loo_rmse(obs_df, Z_cols, predict_fn, **kwargs):
    '''RMSE leave-one-out.'''
    errors = []
    for i in range(len(obs_df)):
        train = obs_df.drop(index=i)
        test = obs_df.loc[[i]]
        pred = predict_fn(train, Z_cols, test, **kwargs) if predict_fn != predict_ratio \
               else predict_ratio(train, test["X"])
        y_true = test["Y"].values[0]
        errors.append(float(pred.iloc[0] if hasattr(pred, "iloc") else pred[0]) - y_true)
    return np.sqrt(np.mean(np.array(errors)**2))


methods = {
    "Ratio pooled": (predict_ratio, {}),
    "OLS log-log": (predict_ols_log, {}),
    "k-NN (k=3)": (predict_knn, {"k": 3}),
    "Random Forest": (predict_rf, {}),
}

rows = []
for name, (fn, kwargs) in methods.items():
    rmse = loo_rmse(obs, Z_log, fn, **kwargs)
    rel_rmse = rmse / obs["Y"].mean()
    rows.append({"Méthode": name, "RMSE LOO": rmse, "RMSE / Ȳ": rel_rmse})

pd.DataFrame(rows).set_index("Méthode").style.format({"RMSE LOO": "{:,.0f}", "RMSE / Ȳ": "{:.1%}"})
"""),

("md", r"""### 2.4 Lecture

La RMSE relative à la moyenne de $Y$ permet de comparer sur une échelle sans dimension. Une méthode avec RMSE/$\bar{Y}$ < 30 % est « bonne » ; au-delà de 50 %, c'est médiocre.

**Attention** : la RMSE LOO évalue la prédiction unité par unité. Pour le **total**, les erreurs peuvent se compenser (méthode à faible biais sur le total mais haute RMSE unité par unité) ou se cumuler. Pour le total, on complète avec la simulation Monte Carlo (§4).
"""),

("md", r"""## 3. Bootstrap du total pour évaluer couverture et largeur d'IC

Pour chaque méthode, on calcule un IC à 95 % par bootstrap, et on note si le vrai total y est inclus. Répété sur plusieurs seeds de simulation, cela mesure la **couverture empirique**.
"""),

("code", r"""def bootstrap_total(obs_df, mis_df, Z_cols, predict_fn, kwargs, B=200, seed=0):
    rng = np.random.default_rng(seed)
    n = len(obs_df)
    totals = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)
        obs_b = obs_df.iloc[idx].reset_index(drop=True)
        if predict_fn == predict_ratio:
            pred = predict_ratio(obs_b, mis_df["X"])
            Y_imp = np.asarray(pred)
        else:
            pred = predict_fn(obs_b, Z_cols, mis_df, **kwargs)
            Y_imp = np.asarray(pred)
        totals[b] = obs_df["Y"].sum() + Y_imp.sum()
    lo, hi = np.percentile(totals, [2.5, 97.5])
    return totals, lo, hi


boot_rows = []
for name, (fn, kwargs) in methods.items():
    _, lo, hi = bootstrap_total(obs, mis, Z_log, fn, kwargs, B=200)
    if fn == predict_ratio:
        T_hat = obs["Y"].sum() + (obs["Y"].sum()/obs["X"].sum() * mis["X"]).sum()
    else:
        pred = fn(obs, Z_log, mis, **kwargs)
        T_hat = obs["Y"].sum() + float(np.asarray(pred).sum())
    boot_rows.append({
        "Méthode": name, "T̂": T_hat, "IC bas": lo, "IC haut": hi,
        "Largeur %": (hi - lo)/T_hat,
        "Couvre vrai": lo <= true_total <= hi,
    })

pd.DataFrame(boot_rows).set_index("Méthode").style.format({
    "T̂": "{:,.0f}", "IC bas": "{:,.0f}", "IC haut": "{:,.0f}", "Largeur %": "{:.1%}"
})
"""),

("md", r"""## 4. Évaluation par réplication Monte Carlo

Un seul jeu simulé peut tromper : la méthode « meilleure » dépend de la réalisation aléatoire. On réplique $M = 100$ fois (nouveaux seeds) et on calcule, pour chaque méthode :

- **Biais relatif moyen** : $\mathbb{E}[(\hat{T} - T) / T]$.
- **Écart-type relatif** : dispersion.
- **Couverture empirique de l'IC 95%** : fraction des réplications où l'IC contient le vrai total.
"""),

("code", r"""def run_one_replication(seed):
    df_s = simulate_regional_data(seed=seed)
    obs_s = df_s[df_s["observed"] == 1].reset_index(drop=True)
    mis_s = df_s[df_s["observed"] == 0]
    true_s = df_s["Y_true"].sum()

    out = {"true": true_s}
    for name, (fn, kwargs) in methods.items():
        try:
            if fn == predict_ratio:
                pred = predict_ratio(obs_s, mis_s["X"])
            else:
                pred = fn(obs_s, Z_log, mis_s, **kwargs)
            T = obs_s["Y"].sum() + float(np.asarray(pred).sum())
            _, lo, hi = bootstrap_total(obs_s, mis_s, Z_log, fn, kwargs, B=100, seed=seed+1)
            out[name] = (T, lo, hi)
        except Exception:
            out[name] = (np.nan, np.nan, np.nan)
    return out


M = 50
reps = [run_one_replication(s) for s in range(M)]

summary_rows = []
for name in methods:
    biases = []
    widths = []
    cov = []
    for r in reps:
        T, lo, hi = r[name]
        if np.isnan(T):
            continue
        biases.append((T - r["true"])/r["true"])
        widths.append((hi - lo)/T)
        cov.append(1 if lo <= r["true"] <= hi else 0)
    summary_rows.append({
        "Méthode": name,
        "Biais moyen": np.mean(biases),
        "Écart-type biais": np.std(biases),
        "Couverture IC 95%": np.mean(cov),
        "Largeur IC rel.": np.mean(widths),
    })

mc_summary = pd.DataFrame(summary_rows).set_index("Méthode")
mc_summary.style.format({
    "Biais moyen": "{:+.2%}", "Écart-type biais": "{:.2%}",
    "Couverture IC 95%": "{:.0%}", "Largeur IC rel.": "{:.1%}"
})
"""),

("md", r"""### 4.1 Lecture du tableau Monte Carlo

- **Biais moyen** : négatif = sous-estime, positif = surestime. Au-delà de $\pm 5 \%$ c'est problématique.
- **Écart-type biais** : variabilité de la méthode. Plus bas = plus fiable.
- **Couverture IC 95 %** : doit être proche de 95 %. En dessous de 85 %, l'IC est trop étroit (sur-confiance). Au-dessus de 97 %, il est trop large (sous-utilisé).
- **Largeur IC rel.** : largeur de l'IC en % du point estimé. Plus petit = plus informatif.

Le **triangle magique** : on veut faible biais, faible écart-type, et couverture proche de 95 %. Si une méthode excelle sur deux critères mais échoue sur le troisième, c'est souvent un signal d'overfitting ou de sous-estimation de l'incertitude.
"""),

("md", r"""## 5. Analyse de l'influence des unités

### 5.1 Chaque unité observée peut peser lourd

Avec $n = 10$, une unité atypique (grande taille, ratio extrême) peut tirer toute l'estimation. On mesure son influence en comparant $\hat{T}$ avec et sans cette unité :

$$I_i = \hat{T}_Y^{(-i)} - \hat{T}_Y$$
"""),

("code", r"""T_full = obs["Y"].sum()/obs["X"].sum() * df["X"].sum()

influence = []
for i in range(len(obs)):
    obs_wo = obs.drop(index=i)
    T_wo = obs_wo["Y"].sum()/obs_wo["X"].sum() * df["X"].sum()
    influence.append({
        "Unité": obs.loc[i, "unit"],
        "Y_i / X_i": obs.loc[i, "Y"]/obs.loc[i, "X"],
        "T̂ sans cette unité": T_wo,
        "Influence": T_wo - T_full,
        "% du T̂ complet": (T_wo - T_full)/T_full,
    })
pd.DataFrame(influence).sort_values("Influence", key=abs, ascending=False).style.format({
    "Y_i / X_i": "{:.4f}", "T̂ sans cette unité": "{:,.0f}",
    "Influence": "{:+,.0f}", "% du T̂ complet": "{:+.1%}"
})
"""),

("md", r"""### 5.2 Lecture

Si une unité à elle seule change le total de plus de 5-10 %, c'est un signal d'alerte : on documente le choix de la garder (ou pas) et on présente la fourchette avec/sans.
"""),

("md", r"""## 6. Analyse de sensibilité au pattern de non-réponse

Les résultats ci-dessus supposent **MAR**. En pratique on ne sait pas si c'est vrai. On teste la sensibilité en simulant une déviation **MNAR** : les unités avec faible $Y$ ont une probabilité plus faible d'être observées.

Si la méthode reste correcte sous une déviation MNAR modérée, elle est robuste. Si elle s'effondre, on doit préférer une approche qui modélise explicitement le mécanisme (Heckman, ou imputation avec modèle du manquement).
"""),

("code", r"""def simulate_mnar(seed, mnar_strength=0.5):
    '''Déviation MNAR : les unités à Y faible ont moins de chances d'être observées.'''
    df_s = simulate_regional_data(seed=seed)
    # Reconstruire le mécanisme de réponse en ajoutant un terme en log(Y_true)
    y_centered = np.log(df_s["Y_true"]) - np.log(df_s["Y_true"]).mean()
    logit_p = -1.0 + 0.9 * (df_s["log_X"] - df_s["log_X"].mean()) \
              + 1.1 * (df_s["log_income"] - df_s["log_income"].mean()) \
              + mnar_strength * y_centered
    p_obs = 1/(1 + np.exp(-logit_p))
    rng = np.random.default_rng(seed + 10000)
    df_s["observed"] = (rng.uniform(size=len(df_s)) < p_obs).astype(int)
    df_s["Y"] = np.where(df_s["observed"] == 1, df_s["Y_true"], np.nan)
    return df_s


# On regarde l'effet sur le ratio pooled
strengths = [0, 0.3, 0.6, 1.0]
rng_seeds = range(30)

sens_rows = []
for s in strengths:
    biases = []
    for seed in rng_seeds:
        df_sim = simulate_mnar(seed, s)
        obs_s = df_sim[df_sim["observed"] == 1]
        if len(obs_s) < 3:
            continue
        T_hat = obs_s["Y"].sum()/obs_s["X"].sum() * df_sim["X"].sum()
        biases.append((T_hat - df_sim["Y_true"].sum())/df_sim["Y_true"].sum())
    sens_rows.append({"MNAR strength": s, "Biais moyen": np.mean(biases)})
pd.DataFrame(sens_rows).set_index("MNAR strength").style.format({"Biais moyen": "{:+.2%}"})
"""),

("md", r"""### 6.1 Lecture

Plus la force MNAR augmente, plus la méthode sous-estime : les unités à faible $Y$ manquent de plus en plus, et leur reflet dans les observés devient de moins en moins représentatif. **C'est une sous-estimation structurelle** qu'aucune méthode reposant sur $X$ et covariables ne peut corriger.

Dans un rapport public : afficher cette analyse de sensibilité comme garde-fou (« sous une déviation MNAR de force 0.5, notre estimation serait biaisée de X% »).
"""),

("md", r"""## 7. Comment lire ce notebook en pratique

**La méthode à retenir n'est pas celle avec le meilleur point-estimé.** C'est celle avec le meilleur **compromis biais / variance / couverture**, confirmé par :

1. RMSE LOO acceptable (prédiction individuelle correcte).
2. Biais Monte Carlo proche de zéro sur le total.
3. Couverture IC proche de 95 %.
4. Robustesse à l'exclusion d'une unité influente.
5. Robustesse à une déviation MNAR modérée.

Une méthode peut être retenue même si elle n'est pas la meilleure sur chaque critère, à condition d'être **transparente** sur ses limites. Les instituts statistiques publient typiquement 1-2 méthodes avec leurs diagnostics complets, pas un seul chiffre « magique ».
"""),

("md", r"""## Références

- Burman, P. (1989). "A comparative study of ordinary cross-validation, v-fold cross-validation and the repeated learning-testing methods". *Biometrika*, 76(3), 503–514.
- Shao, J. (1993). "Linear model selection by cross-validation". *JASA*, 88(422), 486–494.
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning*, 2nd ed. Chapter 7 (Model assessment and selection). Springer.
- Rubin, D. B. (1976). "Inference and missing data". *Biometrika*, 63(3), 581–592.
- Heckman, J. J. (1979). "Sample selection bias as a specification error". *Econometrica*, 47(1), 153–161.
"""),
]

nb = make_notebook(cells)
save(nb, '/root/ehn_work/repo/notebooks/06_validation_robustesse.ipynb')
print("Notebook 06 créé")
