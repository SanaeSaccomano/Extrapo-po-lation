"""Builds notebook 01 — Estimateurs par ratio."""

import sys
sys.path.insert(0, '/root/ehn_work/repo')
from _nbhelper import make_notebook, save


cells = [
("md", r"""# 01 — Estimateurs par ratio

> **Objectif.** Formaliser la famille d'estimateurs la plus simple et la plus répandue en présence d'une variable auxiliaire exhaustive : le ratio proportionnel, ses variantes stratifiée et robuste, et leur IC bootstrap. C'est la base contre laquelle toutes les méthodes plus sophistiquées des notebooks suivants doivent faire au moins aussi bien.

**Pré-requis.** Notebook 00 (cadre général, simulation, métriques).

---
"""),

("md", r"""## 1. Estimateur par ratio simple (expansion directe)

### 1.1 Définition

Soit $X_i$ une variable auxiliaire observée pour tous les $K$ pays, et $Y_i$ la variable cible observée seulement pour les $n$ pays de $s$.

L'**estimateur par ratio** du total $T_Y$ s'écrit :

$$\boxed{\hat{T}_Y^{\text{ratio}} = \hat{R} \cdot T_X, \qquad \hat{R} = \frac{\sum_{i \in s} Y_i}{\sum_{i \in s} X_i}}$$

De manière équivalente, l'estimateur applique le ratio moyen pondéré $\hat{R}$ aux $X_i$ des pays manquants :

$$\hat{T}_Y^{\text{ratio}} = \sum_{i \in s} Y_i + \hat{R} \sum_{i \in \bar{s}} X_i$$

Les deux écritures sont strictement identiques lorsque $T_X$ est connu, puisque $T_X = \sum_{i \in s} X_i + \sum_{i \in \bar{s}} X_i$.

### 1.2 Hypothèse clé

L'estimateur est **approximativement sans biais** si le ratio moyen est le même dans $s$ et dans $\bar{s}$ :

$$\mathbb{E}[Y_i / X_i \mid i \in s] \approx \mathbb{E}[Y_i / X_i \mid i \in \bar{s}]$$

Autrement dit, il faut que le mécanisme de non-réponse ne soit **pas corrélé au ratio** $r_i = Y_i / X_i$. Si les pays manquants ont une intensité systématiquement plus faible (ou plus forte), l'estimateur est biaisé.

### 1.3 Variance analytique

Pour un échantillonnage aléatoire simple avec $n$ répondants sur $K$, Cochran (1977, chapitre 6) donne la variance approximative :

$$\mathrm{Var}(\hat{T}_Y^{\text{ratio}}) \approx \frac{K^2}{n}\left(1 - \frac{n}{K}\right) \cdot \frac{1}{n - 1} \sum_{i \in s} (Y_i - \hat{R} X_i)^2$$

Dans un cas de non-réponse MAR dépendant de $X$ ou de covariables, cette formule n'est plus vraiment valide. En pratique on préfère le **bootstrap** (§3) qui ne suppose pas un mécanisme de sondage particulier.
"""),

("code", r"""import sys
sys.path.insert(0, '..')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from simulate import simulate_regional_data as simulate

sns.set_theme(style="whitegrid", context="notebook")
rng = np.random.default_rng(0)

df = simulate(seed=42)
obs = df[df["observed"] == 1].copy()
mis = df[df["observed"] == 0].copy()
true_total = df["Y_true"].sum()
print(f"Pays observés : {len(obs)}/{len(df)}")
print(f"Vrai total Y   : {true_total:,}")
"""),

("code", r"""def ratio_estimator(obs_X, obs_Y, total_X):
    '''Estimateur par ratio: T_hat = (sum Y / sum X) * sum X (total).'''
    R_hat = obs_Y.sum() / obs_X.sum()
    return R_hat * total_X


T_hat = ratio_estimator(obs["X"], obs["Y"], df["X"].sum())
R_hat = obs["Y"].sum() / obs["X"].sum()

print(f"Ratio estimé R̂   : {R_hat:.5f}")
print(f"Vrai ratio moyen : {(df['Y_true'].sum()/df['X'].sum()):.5f}")
print(f"Total estimé T̂ : {T_hat:,.0f}")
print(f"Vrai total T    : {true_total:,.0f}")
print(f"Erreur relative : {(T_hat - true_total)/true_total:+.2%}")
"""),

("md", r"""## 2. Bootstrap pour intervalle de confiance

L'IC analytique de Cochran repose sur des hypothèses de sondage qui ne sont pas respectées quand les pays ne sont pas tirés aléatoirement (c'est notre cas : les pays répondants sont ceux qui publient). On utilise donc le **bootstrap non paramétrique** sur les pays :

1. Tirer avec remise $n$ pays parmi les $n$ répondants.
2. Recalculer $\hat{R}^{(b)}$ et $\hat{T}_Y^{(b)}$.
3. Répéter $B = 2000$ fois.
4. L'IC à 95 % est donné par les percentiles 2.5 % et 97.5 % de $\{\hat{T}_Y^{(b)}\}$.

C'est l'approche recommandée par Efron & Tibshirani (1993, *An Introduction to the Bootstrap*).
"""),

("code", r"""def bootstrap_ci(obs_X, obs_Y, total_X, B=2000, alpha=0.05, seed=0):
    '''IC bootstrap du total estimé par ratio.'''
    rng = np.random.default_rng(seed)
    n = len(obs_X)
    obs_X = np.asarray(obs_X)
    obs_Y = np.asarray(obs_Y)
    estimates = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)
        R_b = obs_Y[idx].sum() / obs_X[idx].sum()
        estimates[b] = R_b * total_X
    lo = np.percentile(estimates, 100 * alpha / 2)
    hi = np.percentile(estimates, 100 * (1 - alpha / 2))
    return estimates, lo, hi


boot_est, lo, hi = bootstrap_ci(obs["X"], obs["Y"], df["X"].sum())

print(f"Estimation ponctuelle : {T_hat:,.0f}")
print(f"IC bootstrap 95%      : [{lo:,.0f} ; {hi:,.0f}]")
print(f"Largeur relative      : {(hi - lo)/T_hat:.1%}")
print(f"Vrai total            : {true_total:,.0f}")
print(f"Couvert par l'IC ?    : {'oui' if lo <= true_total <= hi else 'NON'}")
"""),

("code", r"""fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(boot_est, bins=50, color="#1f77b4", alpha=0.7, edgecolor="white")
ax.axvline(T_hat, color="black", lw=2, label=f"Estimation ponctuelle ({T_hat:,.0f})")
ax.axvline(true_total, color="#d62728", lw=2, ls="--", label=f"Vrai total ({true_total:,.0f})")
ax.axvspan(lo, hi, color="#1f77b4", alpha=0.15, label=f"IC 95% [{lo:,.0f} ; {hi:,.0f}]")
ax.set_xlabel("Estimation bootstrap de T_Y")
ax.set_ylabel("Fréquence")
ax.set_title("Distribution bootstrap de l'estimateur par ratio")
ax.legend(loc="upper right")
plt.tight_layout()
plt.savefig("../figures/01_bootstrap_ratio.png", dpi=120, bbox_inches="tight")
plt.show()
"""),

("md", r"""## 3. Estimateur par ratio stratifié

### 3.1 Motivation

Si l'intensité $r_i = Y_i / X_i$ varie **systématiquement** entre groupes de pays (par exemple Nord-Ouest vs Est), appliquer un unique ratio moyen biaise les estimations dans les deux sens. On gagne à calculer un ratio **par strate** et à sommer :

$$\hat{T}_Y^{\text{strat}} = \sum_{h = 1}^{H} \hat{R}_h \cdot T_X^{(h)}, \qquad \hat{R}_h = \frac{\sum_{i \in s_h} Y_i}{\sum_{i \in s_h} X_i}$$

où $h$ indexe les strates, $s_h$ l'échantillon observé dans la strate $h$, et $T_X^{(h)} = \sum_{i \in h} X_i$ le total de $X$ dans la strate.

### 3.2 Problème pratique : strates vides ou quasi-vides

Avec $n = 10$ pays répondants et 4 régions, certaines strates peuvent n'avoir qu'un ou zéro répondant. On applique alors deux garde-fous :

- **Agrégation des strates vides** : fusionner avec la strate la plus proche (ex. Nord + Ouest).
- **Lissage vers la moyenne globale** : si $n_h < n_\text{min}$ (par ex. 2), utiliser une moyenne pondérée entre $\hat{R}_h$ et le ratio global $\hat{R}$. C'est une forme simple de small area estimation (voir notebook 03).

### 3.3 Hypothèse clé

L'hypothèse MAR devient conditionnelle à la strate : au sein de chaque strate, pays observés et manquants ont le même ratio moyen. Hypothèse plus faible et donc plus plausible que celle du ratio simple.
"""),

("code", r"""def stratified_ratio(df_all, strata_col, obs_col, X_col, Y_col, min_n=2):
    '''Estimateur par ratio stratifié avec garde-fou sur les strates vides.

    df_all : toutes les unités (observées et non)
    strata_col : nom de la colonne de stratification
    obs_col : indicateur d'observation (1/0)
    X_col, Y_col : variables auxiliaire et cible
    min_n : taille minimale d'une strate pour utiliser son ratio seul;
            sinon on lisse vers le ratio global pooled.
    '''
    # ratio global pour le lissage
    obs_global = df_all[df_all[obs_col] == 1]
    R_global = obs_global[Y_col].sum() / obs_global[X_col].sum()

    total = 0.0
    details = []
    for h, grp in df_all.groupby(strata_col):
        obs_h = grp[grp[obs_col] == 1]
        n_h = len(obs_h)
        if n_h >= min_n:
            R_h = obs_h[Y_col].sum() / obs_h[X_col].sum()
            source = "ratio strate"
        elif n_h == 1:
            # lissage: moitié ratio local, moitié global
            R_local = obs_h[Y_col].iloc[0] / obs_h[X_col].iloc[0]
            R_h = 0.5 * R_local + 0.5 * R_global
            source = "lissage 50/50"
        else:
            # strate vide: retomber sur ratio global
            R_h = R_global
            source = "ratio global"
        T_X_h = grp[X_col].sum()
        total += R_h * T_X_h
        details.append({
            "strate": h, "n_h": n_h, "R_h": R_h, "T_X_h": T_X_h,
            "contrib_T_hat": R_h * T_X_h, "source": source,
        })
    return total, pd.DataFrame(details)


T_hat_strat, strat_details = stratified_ratio(df, "region", "observed", "X", "Y")
print(strat_details.to_string(index=False))
print(f"\nTotal stratifié : {T_hat_strat:,.0f}")
print(f"Vrai total     : {true_total:,.0f}")
print(f"Erreur relative: {(T_hat_strat - true_total)/true_total:+.2%}")
print(f"(Rappel ratio simple : {T_hat:,.0f}, erreur {(T_hat - true_total)/true_total:+.2%})")
"""),

("md", r"""### 3.4 Bootstrap du ratio stratifié

Le bootstrap doit respecter la stratification : on rééchantillonne **à l'intérieur de chaque strate** pour conserver la structure d'échantillonnage."""),

("code", r"""def bootstrap_stratified(df_all, strata_col, obs_col, X_col, Y_col,
                         B=2000, alpha=0.05, min_n=2, seed=0):
    rng = np.random.default_rng(seed)
    estimates = np.empty(B)
    obs_global = df_all[df_all[obs_col] == 1]
    R_global_hat = obs_global[Y_col].sum() / obs_global[X_col].sum()
    for b in range(B):
        total = 0.0
        for h, grp in df_all.groupby(strata_col):
            obs_h = grp[grp[obs_col] == 1]
            n_h = len(obs_h)
            if n_h == 0:
                R_h = R_global_hat
            elif n_h == 1:
                R_local = obs_h[Y_col].iloc[0] / obs_h[X_col].iloc[0]
                R_h = 0.5 * R_local + 0.5 * R_global_hat
            else:
                idx = rng.integers(0, n_h, n_h)
                obs_b = obs_h.iloc[idx]
                R_h = obs_b[Y_col].sum() / obs_b[X_col].sum()
            total += R_h * grp[X_col].sum()
        estimates[b] = total
    lo = np.percentile(estimates, 100 * alpha / 2)
    hi = np.percentile(estimates, 100 * (1 - alpha / 2))
    return estimates, lo, hi


boot_strat, lo_strat, hi_strat = bootstrap_stratified(df, "region", "observed", "X", "Y")
print(f"Ratio stratifié : {T_hat_strat:,.0f}")
print(f"IC 95%          : [{lo_strat:,.0f} ; {hi_strat:,.0f}]")
print(f"Largeur relative: {(hi_strat - lo_strat)/T_hat_strat:.1%}")
print(f"Vrai total      : {true_total:,.0f}")
"""),

("md", r"""## 4. Estimateur par ratio robuste

### 4.1 Motivation

Le ratio pooled $\hat{R} = \sum Y_i / \sum X_i$ est **implicitement pondéré par $X$** : les grands pays ont plus de poids. Si un grand pays a un ratio atypique (un pays A avec 0.030, un pays B avec 0.031), cela tire tout l'estimateur vers lui.

Des estimateurs robustes évitent ce biais en utilisant le **ratio médian** ou d'autres statistiques L :

$$\hat{R}^{\text{med}} = \mathrm{median}\{Y_i / X_i : i \in s\}$$

### 4.2 Trimmed mean

Entre la médiane (très robuste mais peu efficace) et la moyenne (efficace mais sensible aux outliers), la **moyenne tronquée** à $\alpha$% supprime les $\alpha / 2$% d'extrêmes de chaque côté :

$$\hat{R}^{\text{trim}, \alpha} = \mathrm{mean}(\{r_i\}_\text{triés après troncature})$$

### 4.3 Estimateur de Hodges-Lehmann

Le pseudo-médian de Hodges-Lehmann (1963) est la médiane des moyennes deux à deux :

$$\hat{R}^{\text{HL}} = \mathrm{median}\{(r_i + r_j)/2 : 1 \le i \le j \le n\}$$

Il a un **point de rupture de 29 %** (robuste à l'inclusion de ~29 % d'outliers) et une efficacité de ~95 % par rapport à la moyenne sous normalité, ce qui en fait un très bon compromis.

### 4.4 Attention à la perte de propriété d'auto-pondération

Appliquer le ratio médian au total $T_X$ perd la propriété « cohérente avec $X$ » du ratio pooled. En pratique on compare les trois et on comprend ce que la différence veut dire.
"""),

("code", r"""from scipy import stats

ratios = obs["Y"].values / obs["X"].values
R_pooled = obs["Y"].sum() / obs["X"].sum()
R_median = np.median(ratios)
R_trimmed = stats.trim_mean(ratios, proportiontocut=0.1)

# Hodges-Lehmann
def hodges_lehmann(x):
    x = np.asarray(x)
    pairs = (x[:, None] + x[None, :]) / 2
    # Prendre seulement la partie triangulaire supérieure (i <= j)
    i, j = np.triu_indices_from(pairs)
    return np.median(pairs[i, j])


R_HL = hodges_lehmann(ratios)

print(f"Ratios individuels observés : {np.sort(ratios).round(4)}")
print()
print(f"R pooled (pondéré par X)  : {R_pooled:.5f}")
print(f"R moyen arithmétique      : {ratios.mean():.5f}")
print(f"R médian                  : {R_median:.5f}")
print(f"R trimmed mean (10%)      : {R_trimmed:.5f}")
print(f"R Hodges-Lehmann          : {R_HL:.5f}")
print(f"Vrai ratio moyen simulé   : {(df['Y_true'].sum()/df['X'].sum()):.5f}")
"""),

("code", r"""T_X_all = df["X"].sum()
estimators = {
    "Ratio pooled": R_pooled,
    "Médian": R_median,
    "Trimmed mean (10%)": R_trimmed,
    "Hodges-Lehmann": R_HL,
}

results = []
for name, R in estimators.items():
    T_hat_r = R * T_X_all
    rel_err = (T_hat_r - true_total) / true_total
    results.append({"Estimateur": name, "R̂": R, "T̂": T_hat_r, "Erreur relative": rel_err})

pd.DataFrame(results).set_index("Estimateur").style.format({
    "R̂": "{:.5f}", "T̂": "{:,.0f}", "Erreur relative": "{:+.2%}"
})
"""),

("md", r"""### 4.5 IC bootstrap pour les estimateurs robustes

Le bootstrap s'étend sans modification : rééchantillonner les pays observés, recalculer le ratio robuste, répéter."""),

("code", r"""def bootstrap_robust(obs_X, obs_Y, total_X, estimator, B=2000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    n = len(obs_X)
    obs_X = np.asarray(obs_X)
    obs_Y = np.asarray(obs_Y)
    estimates = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)
        ratios = obs_Y[idx] / obs_X[idx]
        if estimator == "median":
            R_b = np.median(ratios)
        elif estimator == "trimmed":
            R_b = stats.trim_mean(ratios, 0.1)
        elif estimator == "HL":
            R_b = hodges_lehmann(ratios)
        else:
            raise ValueError(estimator)
        estimates[b] = R_b * total_X
    lo = np.percentile(estimates, 100 * alpha / 2)
    hi = np.percentile(estimates, 100 * (1 - alpha / 2))
    return estimates, lo, hi


methods_results = []
for label, kind, R in [("Médian", "median", R_median),
                        ("Trimmed 10%", "trimmed", R_trimmed),
                        ("Hodges-Lehmann", "HL", R_HL)]:
    est, lo_r, hi_r = bootstrap_robust(obs["X"], obs["Y"], T_X_all, kind)
    T_r = R * T_X_all
    methods_results.append({
        "Méthode": label, "T̂": T_r, "IC bas": lo_r, "IC haut": hi_r,
        "Largeur %": (hi_r - lo_r)/T_r, "Couvert vrai": lo_r <= true_total <= hi_r,
    })

pd.DataFrame(methods_results).style.format({
    "T̂": "{:,.0f}", "IC bas": "{:,.0f}", "IC haut": "{:,.0f}", "Largeur %": "{:.1%}"
})
"""),

("md", r"""## 5. Comparaison des quatre variantes sur la simulation

On compare systématiquement :

- Ratio simple (pooled)
- Ratio stratifié par région
- Ratio médian
- Hodges-Lehmann
"""),

("code", r"""summary_rows = []

# 1. Pooled
est, lo_p, hi_p = bootstrap_ci(obs["X"], obs["Y"], T_X_all)
summary_rows.append({
    "Méthode": "Ratio pooled", "T̂": T_hat,
    "IC_bas": lo_p, "IC_haut": hi_p,
    "Erreur rel": (T_hat - true_total)/true_total,
    "Largeur rel": (hi_p - lo_p)/T_hat,
    "Couvre": lo_p <= true_total <= hi_p,
})
# 2. Stratifié
summary_rows.append({
    "Méthode": "Ratio stratifié (région)", "T̂": T_hat_strat,
    "IC_bas": lo_strat, "IC_haut": hi_strat,
    "Erreur rel": (T_hat_strat - true_total)/true_total,
    "Largeur rel": (hi_strat - lo_strat)/T_hat_strat,
    "Couvre": lo_strat <= true_total <= hi_strat,
})
# 3. Médian
est_m, lo_m, hi_m = bootstrap_robust(obs["X"], obs["Y"], T_X_all, "median")
T_med = R_median * T_X_all
summary_rows.append({
    "Méthode": "Ratio médian", "T̂": T_med,
    "IC_bas": lo_m, "IC_haut": hi_m,
    "Erreur rel": (T_med - true_total)/true_total,
    "Largeur rel": (hi_m - lo_m)/T_med,
    "Couvre": lo_m <= true_total <= hi_m,
})
# 4. HL
est_hl, lo_hl, hi_hl = bootstrap_robust(obs["X"], obs["Y"], T_X_all, "HL")
T_hl = R_HL * T_X_all
summary_rows.append({
    "Méthode": "Hodges-Lehmann", "T̂": T_hl,
    "IC_bas": lo_hl, "IC_haut": hi_hl,
    "Erreur rel": (T_hl - true_total)/true_total,
    "Largeur rel": (hi_hl - lo_hl)/T_hl,
    "Couvre": lo_hl <= true_total <= hi_hl,
})

comp = pd.DataFrame(summary_rows).set_index("Méthode")
comp.style.format({
    "T̂": "{:,.0f}", "IC_bas": "{:,.0f}", "IC_haut": "{:,.0f}",
    "Erreur rel": "{:+.1%}", "Largeur rel": "{:.1%}"
})
"""),

("code", r"""fig, ax = plt.subplots(figsize=(10, 4.5))
y_pos = np.arange(len(comp))
ax.errorbar(comp["T̂"], y_pos,
            xerr=[comp["T̂"] - comp["IC_bas"], comp["IC_haut"] - comp["T̂"]],
            fmt='o', color="#1f77b4", capsize=5, markersize=10)
ax.axvline(true_total, color="#d62728", ls="--", lw=2, label=f"Vrai total ({true_total:,})")
ax.set_yticks(y_pos)
ax.set_yticklabels(comp.index)
ax.set_xlabel("Estimation de T_Y avec IC bootstrap 95%")
ax.set_title("Comparaison des estimateurs par ratio")
ax.legend()
plt.tight_layout()
plt.savefig("../figures/01_ratio_comparison.png", dpi=120, bbox_inches="tight")
plt.show()
"""),

("md", r"""## 6. Étude de robustesse par réplications

Pour éviter les conclusions sur un seul jeu simulé, on **répète la simulation** $M = 200$ fois (seeds différents). Pour chaque méthode on mesure :

- **Biais moyen** : $\overline{\hat{T} - T}$.
- **RMSE** : $\sqrt{\mathbb{E}(\hat{T} - T)^2}$.
- **Couverture empirique de l'IC 95%** : fraction des réplications où l'IC contient le vrai total.

C'est la **vraie** manière de comparer : un IC à 95 % qui couvre 95 % des cas est bien calibré, un IC à 95 % qui ne couvre que 60 % des cas est trop étroit, un IC qui couvre 100 % est trop large.
"""),

("code", r"""def run_once(seed):
    df = simulate(seed=seed)
    obs = df[df["observed"] == 1]
    T_X = df["X"].sum()
    T_true = df["Y_true"].sum()

    out = {"T_true": T_true, "n_obs": len(obs)}

    # Pooled
    _, lo, hi = bootstrap_ci(obs["X"].values, obs["Y"].values, T_X, B=500, seed=seed+1)
    T_p = obs["Y"].sum()/obs["X"].sum() * T_X
    out["pooled"] = (T_p, lo, hi)

    # Stratifié
    _, lo, hi = bootstrap_stratified(df, "region", "observed", "X", "Y", B=500, seed=seed+2)
    T_s, _ = stratified_ratio(df, "region", "observed", "X", "Y")
    out["stratified"] = (T_s, lo, hi)

    # Médian
    _, lo, hi = bootstrap_robust(obs["X"].values, obs["Y"].values, T_X, "median", B=500, seed=seed+3)
    T_m = np.median(obs["Y"].values/obs["X"].values) * T_X
    out["median"] = (T_m, lo, hi)

    # HL
    _, lo, hi = bootstrap_robust(obs["X"].values, obs["Y"].values, T_X, "HL", B=500, seed=seed+4)
    T_hl = hodges_lehmann(obs["Y"].values/obs["X"].values) * T_X
    out["HL"] = (T_hl, lo, hi)

    return out


M = 200
replications = [run_once(s) for s in range(M)]

methods = ["pooled", "stratified", "median", "HL"]
rows = []
for m in methods:
    errs = [(r[m][0] - r["T_true"]) / r["T_true"] for r in replications]
    cov = [1 if r[m][1] <= r["T_true"] <= r["m" if False else m][2] else 0 for r in replications]
    cov = [1 if r[m][1] <= r["T_true"] <= r[m][2] else 0 for r in replications]
    widths = [(r[m][2] - r[m][1]) / r[m][0] for r in replications]
    rows.append({
        "Méthode": m,
        "Biais moyen": np.mean(errs),
        "RMSE": np.sqrt(np.mean(np.array(errs)**2)),
        "Couverture IC 95%": np.mean(cov),
        "Largeur IC moyenne": np.mean(widths),
    })
pd.DataFrame(rows).set_index("Méthode").style.format({
    "Biais moyen": "{:+.2%}", "RMSE": "{:.2%}",
    "Couverture IC 95%": "{:.1%}", "Largeur IC moyenne": "{:.1%}"
})
"""),

("md", r"""### 6.1 Lecture des résultats

Ce qu'on peut attendre, et qu'on vérifie empiriquement sur ce DGP :

- **Pooled** : biais faible (l'hypothèse MAR conditionnelle à $X$ est bien respectée), IC relativement étroit, couverture proche de 95 % sous un modèle bien calibré.
- **Stratifié** : réduit le biais résiduel lié à l'effet région, mais la variance augmente (strates petites). Résultat net ambigu, dépend de la force de l'effet strate.
- **Médian** : plus de biais si la distribution des ratios est asymétrique (ce qui est fréquent), mais plus robuste aux outliers.
- **Hodges-Lehmann** : bon compromis biais/variance en général.

Le choix se joue sur deux critères : **la structure du DGP** (effets groupes forts → stratifié ; outliers nets → HL) et **la préférence pour le biais vs la variance** (petit $n$ → privilégier le robuste).
"""),

("md", r"""## 7. Trois pièges fréquents

1. **Confondre « IC pour $\hat{R}$ » et « IC pour $\hat{T}_Y$ ».** Le bootstrap du ratio donne une incertitude sur $\hat{R}$ ; appliqué à un $T_X$ connu sans erreur, c'est aussi l'incertitude sur $\hat{T}_Y$. Si $T_X$ était lui-même estimé, il faudrait propager son incertitude.

2. **Oublier que le ratio pooled est pondéré par $X$.** En présence d'un grand pays avec un ratio atypique, le pooled est tiré vers lui. Si c'est voulu (le grand pays est représentatif des manquants à cause de sa taille), tant mieux. Si c'est subi, préférer un robuste.

3. **Confondre « strate du cadre » et « cluster observé ».** Si on stratifie après avoir observé qui est répondant, on ne fait pas de la stratification mais du post-stratifiement — l'IC analytique n'est pas le même. Le bootstrap par strate reste valide dans les deux cas.
"""),

("md", r"""## 8. Quand utiliser les estimateurs par ratio

**Plutôt oui si** :

- Le lien $Y \propto X$ est approximativement linéaire par l'origine.
- L'hypothèse MAR conditionnelle à $X$ (ou à $X$ + strate) est plausible.
- On a besoin d'un estimateur simple à défendre et à communiquer.
- On veut une **borne basse** réaliste (version pooled).

**Plutôt non si** :

- Le ratio varie fortement avec une covariable autre que la strate (préférer régression, notebook 02).
- Il y a de forts effets propres par pays et un historique disponible (préférer small area estimation, notebook 03).
- On veut combiner plusieurs sources de données et exploiter la corrélation entre indicateurs (préférer MICE, notebook 04).
"""),

("md", r"""## Références

- Cochran, W. G. (1977). *Sampling Techniques*, 3rd edition. Wiley. Chapitre 6.
- Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Hodges, J. L., & Lehmann, E. L. (1963). "Estimates of location based on rank tests". *The Annals of Mathematical Statistics*, 34(2), 598–611.
- Särndal, C.-E., Swensson, B., & Wretman, J. (1992). *Model Assisted Survey Sampling*. Springer. Chapitres 6-7.
"""),
]

nb = make_notebook(cells)
save(nb, '/root/ehn_work/repo/notebooks/01_estimateurs_ratio.ipynb')
print("Notebook 01 créé")
