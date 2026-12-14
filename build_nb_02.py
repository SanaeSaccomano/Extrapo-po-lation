"""Notebook 02 — Régression."""

import sys
sys.path.insert(0, '/root/ehn_work/repo')
from _nbhelper import make_notebook, save


cells = [
("md", r"""# 02 — Régression

> **Objectif.** Modéliser explicitement la relation entre la variable cible $Y$ et un vecteur de covariables $\mathbf{Z}$ (incluant la variable auxiliaire $X$), puis prédire $Y$ pour les pays manquants. On couvre l'OLS, le log-log, et deux GLM (Gamma log-link, Poisson / quasi-Poisson) adaptés aux données strictement positives ou de comptage.

**Pré-requis.** Notebooks 00, 01.

---
"""),

("md", r"""## 1. Cadre général : la régression comme imputation

### 1.1 L'estimateur par régression

Soit $f(\mathbf{Z}_i; \boldsymbol{\theta})$ un modèle du lien $Y \mid \mathbf{Z}$. On ajuste $\hat{\boldsymbol{\theta}}$ sur les pays observés et on impute :

$$\hat{Y}_i = f(\mathbf{Z}_i; \hat{\boldsymbol{\theta}}) \quad \text{pour } i \in \bar{s}$$

Le total estimé devient :

$$\hat{T}_Y^{\text{reg}} = \sum_{i \in s} Y_i + \sum_{i \in \bar{s}} f(\mathbf{Z}_i; \hat{\boldsymbol{\theta}})$$

### 1.2 Pourquoi c'est potentiellement meilleur que le ratio

L'estimateur par ratio simple suppose $Y \propto X$. La régression permet :

- une relation **non proportionnelle** (intercept non nul, convexité),
- l'usage de **covariables supplémentaires** (revenu/hab, population, part secteur, etc.),
- une **estimation explicite** de la variance de prédiction.

### 1.3 Pourquoi ça peut échouer avec $n$ petit

Avec $n = 10$ pays observés, chaque covariable supplémentaire mange un degré de liberté. Au-delà de 2-3 covariables, l'overfitting devient sévère et les prédictions pour les pays manquants ont une variance très grande. On formalise ce risque avec le **BIC** ou la **validation croisée**.

### 1.4 Hypothèses

| Hypothèse | Rôle | Diagnostic |
|---|---|---|
| Spécification correcte de $f$ | Biais | Résidus vs prédictions, QQ-plot |
| Pas de confusion résiduelle | Biais | Variable omise ? |
| Transférabilité (MAR + support) | Biais hors-échantillon | Comparer distributions $\mathbf{Z}$ obs vs manquants |
| Variance de prédiction bien estimée | IC | Bootstrap des coefficients + variance résiduelle |
"""),

("code", r"""import sys
sys.path.insert(0, '..')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.genmod.families import Gamma, Poisson, Gaussian
from statsmodels.genmod.families.links import Log, Identity
from simulate import simulate_regional_data as simulate

sns.set_theme(style="whitegrid", context="notebook")

df = simulate(seed=42)
obs = df[df["observed"] == 1].copy()
mis = df[df["observed"] == 0].copy()
true_total = df["Y_true"].sum()
T_X_all = df["X"].sum()
print(f"n observé : {len(obs)}   |   vrai total : {true_total:,}")
"""),

("md", r"""## 2. Régression linéaire (OLS)

### 2.1 Modèle

$$Y_i = \beta_0 + \beta_1 X_i + \beta_2 Z_i^{(1)} + \dots + \varepsilon_i, \quad \varepsilon_i \sim \mathcal{N}(0, \sigma^2)$$

### 2.2 Problèmes typiques avec des variables économiques

- $Y$ strictement positif ($> 0$) → l'OLS peut prédire des valeurs négatives.
- Hétéroscédasticité : la variance de $Y$ croît avec $X$ (gros pays → plus de dispersion absolue).
- Distribution très asymétrique (log-normale) → résidus non normaux.

C'est pour ces trois raisons qu'on passe souvent au log-log (§3) ou aux GLM (§4-5).
"""),

("code", r"""Z_cols = ["X", "log_income", "struct_share"]

X_obs = sm.add_constant(obs[Z_cols])
y_obs = obs["Y"]

ols_fit = sm.OLS(y_obs, X_obs).fit()
print(ols_fit.summary().tables[1])

# Prédictions pour les pays manquants
X_mis = sm.add_constant(mis[Z_cols])
Y_pred_ols = ols_fit.predict(X_mis)

T_hat_ols = obs["Y"].sum() + Y_pred_ols.sum()
print(f"\nT̂ OLS       : {T_hat_ols:,.0f}")
print(f"Vrai total   : {true_total:,}")
print(f"Erreur rel.  : {(T_hat_ols - true_total)/true_total:+.2%}")
"""),

("md", r"""### 2.3 Diagnostic rapide des résidus"""),

("code", r"""fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].scatter(ols_fit.fittedvalues, ols_fit.resid, color="#1f77b4")
axes[0].axhline(0, color="k", ls="--")
axes[0].set_xlabel("Valeurs prédites")
axes[0].set_ylabel("Résidus")
axes[0].set_title("Résidus vs prédictions")

sm.qqplot(ols_fit.resid, line="45", fit=True, ax=axes[1])
axes[1].set_title("QQ-plot des résidus")

plt.tight_layout()
plt.savefig("../figures/02_ols_diagnostics.png", dpi=120, bbox_inches="tight")
plt.show()
"""),

("md", r"""## 3. Régression log-log

### 3.1 Modèle

$$\log Y_i = \alpha_0 + \alpha_1 \log X_i + \alpha_2 Z_i^{(1)} + \dots + \varepsilon_i, \quad \varepsilon_i \sim \mathcal{N}(0, \sigma^2)$$

### 3.2 Avantages

- **$\hat{Y}_i = \exp(\alpha_0 + \alpha_1 \log X_i + \dots + \sigma^2/2) > 0$** garanti (si on fait la correction de biais de retour log-normal).
- Les coefficients s'interprètent en **élasticités** : $\alpha_1 = $ variation relative de $Y$ pour 1 % de variation de $X$.
- Si $Y = \beta X$ (ratio pur), $\alpha_1 = 1$ ; on peut tester cette hypothèse directement.

### 3.3 Correction de biais de retour à l'échelle originale

La relation $\log Y \sim \mathcal{N}(\mu, \sigma^2)$ implique $\mathbb{E}[Y] = \exp(\mu + \sigma^2/2)$, pas $\exp(\mu)$. **Oublier cette correction sous-estime systématiquement $Y$ de $\exp(-\sigma^2/2)$**, soit ~10 % pour $\sigma = 0.45$.
"""),

("code", r"""df_obs = obs.copy()
df_obs["log_Y"] = np.log(df_obs["Y"])

Z_log = ["log_X", "log_income", "struct_share"]
X_obs_log = sm.add_constant(df_obs[Z_log])
y_log = df_obs["log_Y"]

loglog_fit = sm.OLS(y_log, X_obs_log).fit()
print(loglog_fit.summary().tables[1])

sigma2 = loglog_fit.mse_resid

# Prédictions avec correction du biais log-normal
X_mis_log = sm.add_constant(mis[Z_log])
log_Y_pred = loglog_fit.predict(X_mis_log)
Y_pred_loglog = np.exp(log_Y_pred + sigma2 / 2)  # correction

T_hat_loglog = obs["Y"].sum() + Y_pred_loglog.sum()
print(f"\nσ² résiduel  : {sigma2:.4f}  (correction = {np.exp(sigma2/2):.3f}×)")
print(f"T̂ log-log    : {T_hat_loglog:,.0f}")
print(f"Vrai total   : {true_total:,}")
print(f"Erreur rel.  : {(T_hat_loglog - true_total)/true_total:+.2%}")

# Test de l'hypothèse alpha_1 = 1 (proportionnalité à X)
t_stat = (loglog_fit.params["log_X"] - 1) / loglog_fit.bse["log_X"]
from scipy import stats as sstats
p_val = 2 * (1 - sstats.t.cdf(abs(t_stat), df=loglog_fit.df_resid))
print(f"\nTest α₁ = 1 : t = {t_stat:.2f}, p = {p_val:.3f}")
"""),

("md", r"""## 4. GLM Gamma log-link

### 4.1 Modèle

$$Y_i \sim \mathrm{Gamma}(\mu_i, \phi), \qquad \log \mu_i = \beta_0 + \beta_1 Z_i^{(1)} + \dots$$

La famille Gamma modélise des variables continues strictement positives dont la **variance croît proportionnellement au carré de la moyenne** : $\mathrm{Var}(Y) = \phi \mu^2$. C'est très cohérent avec des indicateurs économiques (erreurs multiplicatives plutôt qu'additives).

### 4.2 Avantages sur le log-OLS

- Prédiction directe de $\mathbb{E}[Y]$, pas besoin de la correction $\sigma^2 / 2$.
- Les résidus de Pearson ont une interprétation standardisée.
- Code en une ligne avec `statsmodels`.

### 4.3 Attention

- Sensible aux outliers (comme toute vraisemblance paramétrique).
- Avec $n = 10$, l'estimation de $\phi$ est bruitée.
"""),

("code", r"""glm_gamma = sm.GLM(y_obs, X_obs, family=Gamma(link=Log())).fit()
print(glm_gamma.summary().tables[1])

Y_pred_gamma = glm_gamma.predict(X_mis)
T_hat_gamma = obs["Y"].sum() + Y_pred_gamma.sum()
print(f"\nT̂ Gamma log : {T_hat_gamma:,.0f}")
print(f"Erreur rel. : {(T_hat_gamma - true_total)/true_total:+.2%}")
"""),

("md", r"""## 5. GLM Poisson / quasi-Poisson

### 5.1 Modèle

$$Y_i \sim \mathrm{Poisson}(\mu_i), \qquad \log \mu_i = \beta_0 + \beta_1 \log X_i + \dots$$

Adapté aux **comptages** (nombre d'comptage cible, nombre de naissances). Suppose $\mathrm{Var}(Y) = \mu$ (équidispersion).

### 5.2 Quasi-Poisson : correction de la surdispersion

Les indicateurs économiques sont presque toujours **surdispersés** ($\mathrm{Var}(Y) > \mu$). La quasi-Poisson relâche la contrainte :

$$\mathrm{Var}(Y_i) = \phi \mu_i, \qquad \hat{\phi} = \frac{1}{n - p} \sum_i \frac{(Y_i - \hat{\mu}_i)^2}{\hat{\mu}_i}$$

Les coefficients sont inchangés, mais les écarts-types sont multipliés par $\sqrt{\hat{\phi}}$.

### 5.3 Offset : exploiter la variable auxiliaire

Quand on sait que $Y$ est proportionnel à $X$ en ordre de grandeur, on inclut $\log X$ comme **offset** (coefficient fixé à 1). Le modèle devient :

$$\log \mu_i = \log X_i + \beta_0 + \beta_1 Z_i^{(1)} + \dots$$

Ce qui équivaut à modéliser le ratio $\log(Y/X)$ en fonction des covariables, avec la variance d'un comptage. **Très utile pour les comptages normalisés** (ratio d'intensité, taux par unité).
"""),

("code", r"""# Poisson avec offset log(X) : modélise le ratio Y/X
Z_poisson = ["log_income", "struct_share"]
X_obs_p = sm.add_constant(obs[Z_poisson])
offset_obs = np.log(obs["X"])

glm_poisson = sm.GLM(obs["Y"], X_obs_p, family=Poisson(), offset=offset_obs).fit()

# Correction quasi-Poisson : dispersion estimée
pearson_resid = (obs["Y"] - glm_poisson.fittedvalues) / np.sqrt(glm_poisson.fittedvalues)
phi_hat = np.sum(pearson_resid**2) / (len(obs) - glm_poisson.df_model - 1)
print(f"Dispersion φ̂ = {phi_hat:.1f}  (surdispersion si > 1)")

print(glm_poisson.summary().tables[1])

# Prédictions
X_mis_p = sm.add_constant(mis[Z_poisson])
offset_mis = np.log(mis["X"])
Y_pred_poisson = glm_poisson.predict(X_mis_p, offset=offset_mis)

T_hat_poisson = obs["Y"].sum() + Y_pred_poisson.sum()
print(f"\nT̂ Poisson+offset : {T_hat_poisson:,.0f}")
print(f"Erreur rel.       : {(T_hat_poisson - true_total)/true_total:+.2%}")
"""),

("md", r"""## 6. Choix de covariables parcimonieux

### 6.1 Règle de pouce avec $n = 10$

Avec $n$ répondants et $p$ coefficients, la variance d'un coefficient explose dès que $p$ approche $n/5 \approx 2$. En pratique : **au plus 2-3 covariables en plus de l'intercept**.

### 6.2 Critère BIC pour la sélection

Le critère bayésien d'information :

$$\mathrm{BIC} = -2 \log \mathcal{L}(\hat{\boldsymbol{\theta}}) + p \log n$$

pénalise plus fort qu'AIC (facteur $\log n$ au lieu de 2). Avec $n$ petit c'est plus prudent.

### 6.3 Alternative : LASSO

La régularisation L1 (`sklearn.linear_model.Lasso`) effectue la sélection automatiquement. Avec $n = 10$, régler $\lambda$ par validation croisée leave-one-out — on verra ça dans le notebook 06.
"""),

("code", r"""# Parcours systématique : 1, 2, 3 covariables parmi {log_X, log_income, struct_share}
from itertools import combinations

candidates = ["log_X", "log_income", "struct_share"]
rows = []
for k in range(1, len(candidates) + 1):
    for combo in combinations(candidates, k):
        X_mat = sm.add_constant(obs[list(combo)])
        fit = sm.OLS(np.log(obs["Y"]), X_mat).fit()
        rows.append({
            "Variables": ", ".join(combo),
            "p": k + 1,
            "R² ajusté": fit.rsquared_adj,
            "AIC": fit.aic,
            "BIC": fit.bic,
        })
pd.DataFrame(rows).sort_values("BIC").style.format({
    "R² ajusté": "{:.3f}", "AIC": "{:.1f}", "BIC": "{:.1f}"
})
"""),

("md", r"""### 6.4 Lecture

- Le modèle à BIC minimal est généralement plus parcimonieux que le R² ajusté maximal.
- Ne pas sur-interpréter : avec $n = 10$, les BIC se valent souvent à moins d'une unité.
- Préférer **la stabilité** : refaire la sélection sur des bootstraps et garder les variables fréquemment retenues.
"""),

("md", r"""## 7. Intervalle de confiance pour $\hat{T}_Y$

### 7.1 Deux sources d'incertitude

$$\mathrm{Var}(\hat{T}_Y) = \underbrace{\mathrm{Var}\left(\sum_{\bar{s}} \hat{Y}_i\right)}_{\text{paramètres}} + \underbrace{\mathbb{E}\left[\sum_{\bar{s}} \sigma_i^2\right]}_{\text{résidus hors-échantillon}}$$

Le premier terme vient de l'incertitude sur $\hat{\boldsymbol{\theta}}$, le second du fait que même avec les vrais paramètres, chaque $Y_i$ est bruité.

### 7.2 En pratique : bootstrap du jeu complet

Le plus simple : rééchantillonner les pays observés, réajuster le modèle, générer $\hat{Y}_i$ avec un bruit aléatoire tiré du modèle. C'est la **bootstrap paramétrique** avec simulation de la variance résiduelle.
"""),

("code", r"""def bootstrap_regression(obs_df, mis_df, Z_cols_list, obs_Y_col, B=1000, seed=0):
    '''Bootstrap de l'estimateur par régression log-log (avec correction).'''
    rng = np.random.default_rng(seed)
    n = len(obs_df)
    estimates = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)
        obs_b = obs_df.iloc[idx]
        X_b = sm.add_constant(obs_b[Z_cols_list], has_constant='add')
        try:
            fit = sm.OLS(np.log(obs_b[obs_Y_col]), X_b).fit()
            X_mis = sm.add_constant(mis_df[Z_cols_list], has_constant='add')
            log_pred = fit.predict(X_mis)
            # Bruit résiduel
            sigma = np.sqrt(fit.mse_resid)
            noise = rng.normal(0, sigma, size=len(mis_df))
            Y_pred = np.exp(log_pred + noise)
            estimates[b] = obs_df[obs_Y_col].sum() + Y_pred.sum()
        except Exception:
            estimates[b] = np.nan
    estimates = estimates[~np.isnan(estimates)]
    return estimates


boot_reg = bootstrap_regression(obs, mis, Z_log, "Y", B=800)
lo, hi = np.percentile(boot_reg, [2.5, 97.5])
print(f"T̂ log-log (point) : {T_hat_loglog:,.0f}")
print(f"IC bootstrap 95%  : [{lo:,.0f} ; {hi:,.0f}]")
print(f"Largeur relative  : {(hi - lo)/T_hat_loglog:.1%}")
print(f"Vrai total        : {true_total:,}")
print(f"Couvert ?         : {'oui' if lo <= true_total <= hi else 'NON'}")
"""),

("md", r"""## 8. Synthèse comparative sur ce jeu de données"""),

("code", r"""summary_rows = [
    {"Méthode": "OLS linéaire", "T̂": T_hat_ols,
     "Erreur rel": (T_hat_ols - true_total)/true_total},
    {"Méthode": "Log-log (corrigé)", "T̂": T_hat_loglog,
     "Erreur rel": (T_hat_loglog - true_total)/true_total},
    {"Méthode": "GLM Gamma log-link", "T̂": T_hat_gamma,
     "Erreur rel": (T_hat_gamma - true_total)/true_total},
    {"Méthode": "GLM Poisson + offset", "T̂": T_hat_poisson,
     "Erreur rel": (T_hat_poisson - true_total)/true_total},
]
comp = pd.DataFrame(summary_rows).set_index("Méthode")
comp.style.format({"T̂": "{:,.0f}", "Erreur rel": "{:+.2%}"})
"""),

("md", r"""## 9. Trois pièges à éviter

1. **Oublier la correction de biais du retour à l'échelle originale** en log-OLS (le fameux $\exp(\sigma^2/2)$). Sur un $\sigma = 0.5$, c'est 13 % de sous-estimation systématique du total.

2. **Mettre trop de covariables avec $n$ petit**. Le modèle « meilleur en $R^2$ ajusté » est souvent moins bon en prédiction hors-échantillon. Préférer le BIC et surtout la validation croisée (notebook 06).

3. **Extrapoler hors du support des covariables observées**. Si les pays manquants ont un revenu/hab bien plus bas que le minimum observé, le modèle linéaire extrapole — ce qui est parfois absurde. Vérifier systématiquement la distribution des $\mathbf{Z}_i$ dans $\bar{s}$ par rapport à $s$.
"""),

("md", r"""## 10. Quand utiliser la régression

**Plutôt oui si** :

- Au moins une covariable (hors $X$) contient de l'information crédible sur $Y$.
- $n \ge 10$ et $p \le 3$.
- On veut un modèle parlant (coefficients interprétables).

**Plutôt non si** :

- Les pays manquants sont systématiquement hors du support des covariables observées (extrapolation risquée).
- On a plusieurs indicateurs corrélés et on veut exploiter leurs liens → MICE (notebook 04).
- On a un historique de valeurs par pays sur plusieurs années → small area estimation Fay-Herriot (notebook 03).
"""),

("md", r"""## Références

- McCullagh, P., & Nelder, J. A. (1989). *Generalized Linear Models*, 2nd edition. Chapman & Hall.
- Wooldridge, J. M. (2010). *Econometric Analysis of Cross Section and Panel Data*. MIT Press.
- Duan, N. (1983). "Smearing estimate: a nonparametric retransformation method". *JASA*, 78(383), 605–610. (Pour la correction de biais log-OLS non paramétrique.)
- Cameron, A. C., & Trivedi, P. K. (1998). *Regression Analysis of Count Data*. Cambridge. (Poisson, quasi-Poisson.)
"""),
]

nb = make_notebook(cells)
save(nb, '/root/ehn_work/repo/notebooks/02_regression.ipynb')
print("Notebook 02 créé")
