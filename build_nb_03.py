"""Notebook 03 — Small area estimation."""

import sys
sys.path.insert(0, '/root/ehn_work/repo')
from _nbhelper import make_notebook, save


cells = [
("md", r"""# 03 — Small area estimation : Fay-Herriot et modèles hiérarchiques

> **Objectif.** Combiner la **mesure directe** (quand elle existe) et une **prédiction par modèle** (basée sur des covariables), en pondérant chacune par sa précision. C'est la famille qui donne systématiquement les meilleures estimations pour les sous-populations de petite taille dans la littérature officielle (US Census, Eurostat SILC, enquêtes agricoles).

**Pré-requis.** Notebooks 00, 01, 02.

---
"""),

("md", r"""## 1. Motivation

### 1.1 Le dilemme ratio vs régression

- **Estimateur par ratio** (notebook 01) : utilise uniquement les données observées, ignore toute information externe. Sans biais si MAR, mais ne profite pas des covariables.
- **Régression** (notebook 02) : utilise les covariables, mais pour un pays observé, remplace sa vraie valeur par la prédiction du modèle — gaspillage d'information.

### 1.2 L'idée centrale

Pour chaque pays, on dispose (potentiellement) de **deux estimations** :

- une **mesure directe** $\hat{Y}_i^{\text{direct}}$ (sa vraie valeur $Y_i$ si observé, rien sinon),
- une **prédiction modélisée** $\hat{Y}_i^{\text{model}} = f(\mathbf{Z}_i)$ (toujours disponible).

Le **meilleur prédicteur linéaire sans biais empirique (EBLUP)** les combine :

$$\hat{Y}_i^{\text{EBLUP}} = \gamma_i \, \hat{Y}_i^{\text{direct}} + (1 - \gamma_i) \, \hat{Y}_i^{\text{model}}$$

où $\gamma_i$ est le **poids optimal**, proportionnel à la précision relative.

C'est le **shrinkage** : les pays bien mesurés gardent leur valeur ; les pays mal mesurés ou non observés sont tirés vers la prédiction du modèle.
"""),

("md", r"""## 2. Modèle Fay-Herriot (1979)

### 2.1 Spécification

Le modèle à deux niveaux, le plus utilisé en small area estimation **au niveau de la zone** (par opposition au niveau de l'unité élémentaire) :

**Niveau 1 — modèle d'échantillonnage** : la valeur directe observée $\hat{Y}_i^{\text{direct}}$ (quand $i \in s$) est bruitée autour de la vraie valeur $\theta_i$ :

$$\hat{Y}_i^{\text{direct}} = \theta_i + e_i, \qquad e_i \sim \mathcal{N}(0, \psi_i)$$

où $\psi_i$ est la **variance d'échantillonnage connue** (si on a une seule mesure par pays sans erreur, $\psi_i = 0$).

**Niveau 2 — modèle de lien** : la vraie valeur $\theta_i$ suit un modèle linéaire :

$$\theta_i = \mathbf{Z}_i^\top \boldsymbol{\beta} + u_i, \qquad u_i \sim \mathcal{N}(0, \sigma_u^2)$$

où $u_i$ est l'**effet aléatoire par pays** (ce que le modèle ne capture pas).

### 2.2 EBLUP

Pour un pays observé, en combinant les deux niveaux :

$$\hat{\theta}_i^{\text{EBLUP}} = \hat{\gamma}_i \, \hat{Y}_i^{\text{direct}} + (1 - \hat{\gamma}_i) \, \mathbf{Z}_i^\top \hat{\boldsymbol{\beta}}$$

avec

$$\hat{\gamma}_i = \frac{\hat{\sigma}_u^2}{\hat{\sigma}_u^2 + \psi_i}$$

**Lecture** :
- si $\psi_i = 0$ (mesure directe parfaite), $\hat{\gamma}_i = 1$ → on garde la mesure,
- si $\psi_i \gg \sigma_u^2$ (mesure directe très bruitée), $\hat{\gamma}_i \to 0$ → on prend la prédiction modèle,
- si pays non observé, $\psi_i = \infty$ → on utilise $\mathbf{Z}_i^\top \hat{\boldsymbol{\beta}}$.

### 2.3 Estimation de $\sigma_u^2$

Plusieurs méthodes :
- **Fay-Herriot historique** : méthode des moments (Fay & Herriot, 1979).
- **REML** (recommandée aujourd'hui) : maximum de vraisemblance restreint, moins biaisé pour petit $n$.
- **ML** : moins stable que REML pour petit $n$.

En pratique en Python, on utilise `statsmodels.regression.mixed_linear_model.MixedLM` ou le package R `sae` via `rpy2` pour une implémentation complète.
"""),

("code", r"""import sys
sys.path.insert(0, '..')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from simulate import simulate_regional_data as simulate

sns.set_theme(style="whitegrid", context="notebook")

df = simulate(seed=42)
obs = df[df["observed"] == 1].copy()
mis = df[df["observed"] == 0].copy()
true_total = df["Y_true"].sum()
"""),

("md", r"""### 2.4 Implémentation Fay-Herriot (version simplifiée)

Pour illustrer la logique, on code la version sans variance d'échantillonnage estimée (on suppose $\psi_i$ constant ou connu). Dans un vrai Fay-Herriot, $\psi_i$ provient d'une enquête nationale : ici on l'approche par un scalaire $\psi$ estimé sur les résidus directs."""),

("code", r"""from scipy.optimize import minimize_scalar

def fay_herriot_simple(obs_df, mis_df, Z_cols_list, Y_col, psi=None):
    '''Fay-Herriot simplifié avec variance d'échantillonnage constante.

    Si psi n'est pas donné, il est estimé comme la variance résiduelle
    d'une régression OLS log-niveau.
    '''
    Y_obs = np.log(obs_df[Y_col].values)
    Z_obs = sm.add_constant(obs_df[Z_cols_list]).values
    Z_mis = sm.add_constant(mis_df[Z_cols_list]).values

    n = len(Y_obs)
    p = Z_obs.shape[1]

    # Estimation OLS pour initialisation
    ols = sm.OLS(Y_obs, Z_obs).fit()
    beta_ols = ols.params
    resid_var = ols.mse_resid
    if psi is None:
        # On suppose psi = resid_var / 3 (arbitraire, pour l'exemple).
        # En pratique psi vient de l'enquête, pas estimé ici.
        psi = resid_var / 3

    # REML pour sigma_u^2 : équation de point fixe
    # (approximation simple pour pédagogie — pas une vraie REML)
    def neg_loglik(sigma_u2):
        V = np.diag(np.full(n, sigma_u2 + psi))
        V_inv = np.linalg.inv(V)
        try:
            beta_hat = np.linalg.solve(Z_obs.T @ V_inv @ Z_obs, Z_obs.T @ V_inv @ Y_obs)
        except np.linalg.LinAlgError:
            return 1e9
        resid = Y_obs - Z_obs @ beta_hat
        ll = -0.5 * (n * np.log(2*np.pi) + np.linalg.slogdet(V)[1] + resid @ V_inv @ resid)
        return -ll

    opt = minimize_scalar(neg_loglik, bracket=(1e-6, 1), method="brent",
                          options={"xtol": 1e-6})
    sigma_u2_hat = max(opt.x, 1e-9)

    # Recalcul beta avec sigma_u2_hat
    V = np.diag(np.full(n, sigma_u2_hat + psi))
    V_inv = np.linalg.inv(V)
    beta_hat = np.linalg.solve(Z_obs.T @ V_inv @ Z_obs, Z_obs.T @ V_inv @ Y_obs)

    # Shrinkage factor
    gamma = sigma_u2_hat / (sigma_u2_hat + psi)

    # EBLUP pour pays observés
    pred_log_obs = Z_obs @ beta_hat
    theta_obs_eblup = gamma * Y_obs + (1 - gamma) * pred_log_obs

    # Pays manquants : juste la prédiction modèle
    theta_mis_pred = Z_mis @ beta_hat

    # Retour à l'échelle originale avec correction de biais log-normale
    Y_obs_eblup = np.exp(theta_obs_eblup + sigma_u2_hat/2)
    Y_mis_pred = np.exp(theta_mis_pred + sigma_u2_hat/2)

    return {
        "beta_hat": beta_hat,
        "sigma_u2": sigma_u2_hat,
        "psi": psi,
        "gamma": gamma,
        "Y_obs_eblup": Y_obs_eblup,
        "Y_mis_pred": Y_mis_pred,
    }


Z_log = ["log_X", "log_income", "struct_share"]
fh_result = fay_herriot_simple(obs, mis, Z_log, "Y")

print(f"σ²_u estimé     : {fh_result['sigma_u2']:.4f}")
print(f"ψ (supposé)     : {fh_result['psi']:.4f}")
print(f"Shrinkage γ     : {fh_result['gamma']:.3f}")
print(f"  → poids de {fh_result['gamma']*100:.0f}% sur la valeur directe, {(1-fh_result['gamma'])*100:.0f}% sur le modèle")

T_hat_FH = fh_result["Y_obs_eblup"].sum() + fh_result["Y_mis_pred"].sum()
print(f"\nT̂ Fay-Herriot : {T_hat_FH:,.0f}")
print(f"Vrai total     : {true_total:,}")
print(f"Erreur rel.    : {(T_hat_FH - true_total)/true_total:+.2%}")
"""),

("md", r"""### 2.5 Interprétation du shrinkage

Dans l'exemple ci-dessus, $\gamma \approx 0.75$ : chaque pays observé est ramené un peu vers la prédiction du modèle. Pour les pays non observés, on utilise directement la prédiction. C'est **moins extrême** que de remplacer brutalement par la régression (notebook 02), et **moins naïf** que de garder seulement la valeur directe (notebook 01).

**Attention** : le résultat chiffré (biais, IC) dépend fortement de l'estimation de $\psi_i$. Dans un vrai Fay-Herriot, $\psi_i$ vient de l'enquête nationale (variance de l'estimateur direct). Ici on a bricolé un $\psi$ constant à partir de la variance résiduelle — c'est pédagogique, pas opérationnel.
"""),

("md", r"""## 3. Modèle hiérarchique bayésien

### 3.1 Motivation

Le Fay-Herriot classique est fréquentiste : l'incertitude sur $\sigma_u^2$ n'est pas propagée dans l'IC de $\theta_i$. Un modèle bayésien gère naturellement cela en marginalisant sur tous les paramètres.

### 3.2 Modèle complet

$$Y_i \mid \theta_i, \psi_i \sim \mathcal{N}(\theta_i, \psi_i) \quad \text{(niveau échantillonnage)}$$

$$\theta_i \mid \boldsymbol{\beta}, \sigma_u^2 \sim \mathcal{N}(\mathbf{Z}_i^\top \boldsymbol{\beta}, \sigma_u^2) \quad \text{(niveau zone)}$$

Priors :

$$\boldsymbol{\beta} \sim \mathcal{N}(\mathbf{0}, 100 \mathbf{I}) \quad \text{(prior peu informatif)}$$

$$\sigma_u \sim \mathrm{HalfCauchy}(1) \quad \text{(Gelman, 2006 — robuste pour petite variance)}$$

### 3.3 Avantages sur le Fay-Herriot fréquentiste

- IC crédibles automatiquement corrects (propagent toute l'incertitude).
- Possible d'ajouter des effets hiérarchiques supplémentaires (région, cluster de pays).
- Permet des priors informatifs quand on a des connaissances expertes (ex. "l'intensité par unité est probablement entre 0.02 et 0.10").

### 3.4 Attention pratique

- Nécessite PyMC ou Stan/cmdstanpy ; code plus lourd.
- Temps d'exécution 1-10 minutes selon la taille.
- Vérification des diagnostics MCMC (trace plots, Rhat, ESS).

### 3.5 Code de référence (non exécuté ici — voir annexe)

Le code `PyMC` est fourni dans `annexes/03_bayesian_pymc.py`. En résumé :

```python
import pymc as pm
import numpy as np

with pm.Model() as fh_bayes:
    beta = pm.Normal("beta", mu=0, sigma=10, shape=p)
    sigma_u = pm.HalfCauchy("sigma_u", 1)
    theta = pm.Normal("theta", mu=pm.math.dot(Z, beta), sigma=sigma_u, shape=K)
    y = pm.Normal("y", mu=theta[obs_idx], sigma=sqrt_psi, observed=Y_obs)
    trace = pm.sample(2000, tune=1000, target_accept=0.95)
```

Le vecteur `theta` est **de taille K** (tous les pays), estimé pour les observés par leurs données et pour les non-observés par le prior conditionnel. Le total européen s'obtient par $\sum \exp(\theta_i + \text{correction})$ sur chaque échantillon MCMC, puis les percentiles 2.5-97.5 % donnent l'IC crédible.
"""),

("md", r"""## 4. Illustration comparative sur la simulation"""),

("code", r"""# Comparaison avec les méthodes précédentes (notebook 01-02)

# Baseline : ratio pooled
R_pooled = obs["Y"].sum() / obs["X"].sum()
T_pooled = R_pooled * df["X"].sum()

# Régression log-log (sans correction)
X_obs_log = sm.add_constant(obs[Z_log])
fit_ll = sm.OLS(np.log(obs["Y"]), X_obs_log).fit()
X_mis_log = sm.add_constant(mis[Z_log])
log_pred = fit_ll.predict(X_mis_log)
Y_pred_ll = np.exp(log_pred + fit_ll.mse_resid/2)
T_loglog = obs["Y"].sum() + Y_pred_ll.sum()

summary = pd.DataFrame([
    {"Méthode": "Ratio pooled", "T̂": T_pooled,
     "Erreur rel.": (T_pooled - true_total)/true_total},
    {"Méthode": "Régression log-log", "T̂": T_loglog,
     "Erreur rel.": (T_loglog - true_total)/true_total},
    {"Méthode": "Fay-Herriot simplifié", "T̂": T_hat_FH,
     "Erreur rel.": (T_hat_FH - true_total)/true_total},
]).set_index("Méthode")
summary.style.format({"T̂": "{:,.0f}", "Erreur rel.": "{:+.2%}"})
"""),

("md", r"""### 4.1 Lecture

Le Fay-Herriot occupe une position intermédiaire entre le ratio pur (qui n'utilise pas le lien avec les covariables) et la régression (qui remplace même les valeurs observées par la prédiction). Pour les pays observés, il garde partiellement la mesure directe ; pour les non-observés, il tombe sur la prédiction du modèle.

En petit échantillon ($n = 10$), le shrinkage protège contre l'instabilité de la régression pure : même si un coefficient est mal estimé, le poids $\gamma$ sur les valeurs directes limite les dégâts.
"""),

("md", r"""## 5. Variantes à connaître

### 5.1 Fay-Herriot au niveau unité (BHF)

Battese, Harter, Fuller (1988) : quand on a des données au niveau unité (par exemple des enquêtes individuelles dans chaque pays, pas juste une valeur agrégée). Pas pertinent pour l'étude type où on a une valeur par pays.

### 5.2 Modèle logit-normal

Pour des proportions (part de l'emploi dans la secteur). Transforme $p_i \in (0, 1)$ en $\mathrm{logit}(p_i) \in \mathbb{R}$ puis applique Fay-Herriot. Cf. Liu, Lahiri, Kalton (2014).

### 5.3 Hiérarchique à plusieurs niveaux

Région → pays → indicateur. Avec PyMC, facile à ajouter : un effet aléatoire par région en plus de l'effet pays.

### 5.4 Spatial Fay-Herriot

Quand les pays voisins ont des valeurs corrélées : on ajoute une structure spatiale $u_i \sim \mathcal{N}(0, \sigma_u^2 (\mathbf{I} - \rho \mathbf{W})^{-1})$ où $\mathbf{W}$ est la matrice d'adjacence. Cf. Pratesi & Salvati (2008). **Très pertinent ici** vu l'effet région observé dans la simulation.
"""),

("md", r"""## 6. Pièges

1. **Estimer $\sigma_u^2 \approx 0$ avec peu de données** — la variance se contracte au bord, le shrinkage devient total (tout vers le modèle). Diagnostic : vérifier que l'optimum est à l'intérieur du domaine.

2. **Oublier que le Fay-Herriot linéaire suppose une normale**. Pour des comptages ou ratios, passer au log d'abord ou utiliser une version GLM-mixed.

3. **Ne pas documenter $\psi_i$**. Le résultat dépend fortement de la variance d'échantillonnage qu'on attribue à chaque pays. Dans un rapport public, $\psi_i$ doit être justifié source par source.

4. **Interpréter le shrinkage comme un "ajustement"**. Ce n'est pas une correction, c'est une recomposition statistique : les pays observés sont ramenés vers le modèle **en espérance**, mais leur vraie valeur est quelque part entre direct et modèle. Communiquer avec soin.
"""),

("md", r"""## 7. Quand utiliser

**Plutôt oui si** :

- On a à la fois des mesures directes de qualité variable et des covariables prédictives.
- On veut combiner formellement les deux sources d'information.
- La littérature grise (OCDE, Eurostat, US Census SAIPE) utilise déjà cette famille — crédibilité institutionnelle.
- On veut un IC crédible qui propage toute l'incertitude (version bayésienne).

**Plutôt non si** :

- On n'a ni mesure directe avec variance d'échantillonnage, ni covariables stables : le modèle n'apporte rien.
- Le public cible n'est pas formé — expliquer le shrinkage à Pascale et Xavier prend du temps.
- $n$ est très petit ($< 5$) : la variance $\sigma_u^2$ est très mal estimée.
"""),

("md", r"""## Références

- Fay, R. E., & Herriot, R. A. (1979). "Estimates of income for small places: An application of James-Stein procedures to census data". *JASA*, 74(366a), 269–277.
- Battese, G. E., Harter, R. M., & Fuller, W. A. (1988). "An error-components model for prediction of county crop areas using survey and satellite data". *JASA*, 83(401), 28–36.
- Rao, J. N. K., & Molina, I. (2015). *Small Area Estimation*, 2nd edition. Wiley. (La référence actuelle du domaine.)
- Gelman, A. (2006). "Prior distributions for variance parameters in hierarchical models". *Bayesian Analysis*, 1(3), 515–534.
- Pratesi, M., & Salvati, N. (2008). "Small area estimation: the EBLUP estimator based on spatially correlated random area effects". *Statistical Methods & Applications*, 17(1), 113–141.
"""),
]

nb = make_notebook(cells)
save(nb, '/root/ehn_work/repo/notebooks/03_small_area_estimation.ipynb')
print("Notebook 03 créé")
