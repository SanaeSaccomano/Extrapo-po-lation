"""Builds notebook 00 — Cadre général et simulation."""

import sys
sys.path.insert(0, '/root/ehn_work/repo')
from _nbhelper import make_notebook, save


cells = [
("md", r"""# 00 — Cadre général et simulation à vérité connue

> **Objectif du notebook.** Poser le problème statistique commun à toute la série : on observe une variable cible $Y$ dans un sous-ensemble d'unités (pays) et on veut produire un total global $\hat{T}_Y$ en estimant les valeurs manquantes. On introduit aussi la simulation à **vérité connue** qui sert de banc d'essai à toutes les méthodes des notebooks suivants.

**Lecture préalable recommandée.** [`README.md`](../README.md) pour l'ordre de lecture et la logique de la série.

---
"""),

("md", r"""## 1. Le problème statistique

On dispose de $K$ unités (ici des pays). Pour chaque unité $i = 1, \dots, K$ :

- une variable auxiliaire $X_i$ **observée partout** (ex. population, mesure d'activité),
- des covariables $\mathbf{Z}_i$ observées partout (ex. revenu/hab, population, variables Eurostat),
- une variable cible $Y_i$ **observée uniquement si** l'unité est répondante : $R_i = 1$.

On note :
- $s = \{i : R_i = 1\}$ : l'échantillon des unités répondantes, de taille $n$,
- $\bar{s} = \{i : R_i = 0\}$ : les unités non répondantes, de taille $K - n$.

L'objet d'intérêt est le **total** sur l'ensemble des unités :

$$T_Y = \sum_{i = 1}^{K} Y_i = \underbrace{\sum_{i \in s} Y_i}_{\text{observé}} + \underbrace{\sum_{i \in \bar{s}} Y_i}_{\text{inconnu}}$$

Tous les estimateurs étudiés dans cette série prennent la forme générique :

$$\boxed{\hat{T}_Y = \sum_{i \in s} Y_i + \sum_{i \in \bar{s}} \hat{Y}_i}$$

La question centrale, pour chaque méthode, est **comment construire $\hat{Y}_i$** pour les unités non répondantes.
"""),

("md", r"""### Pourquoi c'est subtil

Trois hypothèses implicites conditionnent la validité :

1. **Mécanisme de non-réponse.** Si la probabilité d'être répondant dépend de $Y$ lui-même (MNAR, *missing not at random*), aucune méthode purement basée sur $X$ et $\mathbf{Z}$ ne corrige le biais. Si elle ne dépend que des variables observées (MAR, *missing at random*), il est théoriquement possible de corriger. Si elle est indépendante de tout (MCAR), tout est simple.

2. **Transférabilité du lien $X \to Y$.** On suppose que la relation $Y = f(X, \mathbf{Z})$ estimée sur $s$ s'applique à $\bar{s}$. Ce n'est pas trivial : si les pays non répondants sont structurellement différents (Est, Sud, agriculture vs loisir), le lien peut changer.

3. **Taille d'échantillon.** Avec $n \approx 10$, la variance des estimateurs est grande. Les modèles sophistiqués peuvent être moins fiables que les simples à cause de l'incertitude de calage.

Chaque famille de méthodes gère ces trois tensions différemment. L'objet des notebooks 01 à 05 est de les comparer.
"""),

("md", r"""## 2. Cadre théorique : rappel

### 2.1 Mécanisme de non-réponse (Rubin, 1976)

Soit $Y$ la variable cible et $R$ l'indicateur de réponse.

| Type | Définition | Conséquence |
|---|---|---|
| **MCAR** | $P(R = 1 \mid Y, X, \mathbf{Z}) = P(R = 1)$ | La non-réponse ne crée pas de biais. Un estimateur naïf (moyenne des répondants) est sans biais. |
| **MAR** | $P(R = 1 \mid Y, X, \mathbf{Z}) = P(R = 1 \mid X, \mathbf{Z})$ | Correction possible en conditionnant sur $X, \mathbf{Z}$. |
| **MNAR** | Dépend aussi de $Y$ | Pas de correction sans modèle du mécanisme (très sensible aux hypothèses). |

Référence : Rubin, D. B. (1976). "Inference and missing data". *Biometrika*, 63(3), 581–592.

### 2.2 Variable auxiliaire et estimateur par ratio

Lorsque $X$ et $Y$ sont corrélés et que $X$ est connu partout, l'estimateur par ratio (Cochran, 1977) :

$$\hat{T}_Y^{\text{ratio}} = \hat{R}_{Y/X} \cdot T_X, \qquad \hat{R}_{Y/X} = \frac{\sum_{i \in s} Y_i}{\sum_{i \in s} X_i}$$

est **approximativement sans biais** si l'hypothèse MAR tient conditionnellement à $X$. C'est la base de tous les notebooks 01 à 05.

### 2.3 Variance et bootstrap

Avec un petit $n$, la variance analytique de ces estimateurs est peu fiable. On utilise :

- **Bootstrap non paramétrique** (Efron, 1979) : rééchantillonner $n$ pays avec remise, recalculer l'estimateur, répéter.
- **Jackknife** (leave-one-out) : retirer un pays, recalculer, agréger.

Ces méthodes restent valides sous l'hypothèse MAR et ne nécessitent pas de modèle explicite de la variance.
"""),

("md", r"""## 3. Simulation à vérité connue

Pour pouvoir **noter** chaque méthode, on travaille sur un jeu de données simulé où $Y$ est généré pour tous les pays, puis masqué selon un mécanisme MAR explicite. On peut ainsi comparer :

- l'estimateur de total $\hat{T}_Y$ produit par la méthode,
- au vrai total $T_Y = \sum_{i = 1}^{K} Y_i^{\text{true}}$.

### 3.1 Modèle génératif

Pour chaque pays $i$ :

$$\log X_i \sim \mathcal{N}(\mu_X, \sigma_X^2), \quad X_i = \exp(\log X_i)$$

$$G_i \sim \mathcal{N}(\mu_G, \sigma_G^2) + \delta_{\text{region}(i)}^G \quad \text{(log-revenu/hab)}$$

$$W_i \sim \mathrm{Beta}(\alpha_W, \beta_W) + \delta_{\text{region}(i)}^W \quad \text{(part d'une composante structurelle)}$$

$$\log r_i = \log r_0 + \beta_G (G_i - \bar{G}) - \beta_W W_i + \delta_{\text{region}(i)}^r + \varepsilon_i$$

$$Y_i^{\text{true}} = r_i \cdot X_i$$

avec $\varepsilon_i \sim \mathcal{N}(0, \sigma_r^2)$. L'intensité $r_i = Y_i / X_i$ varie **par pays** en fonction du PIB (plus élevé = ratio plus élevé : économie de services), du poids de l'usage travail (plus élevé = ratio plus bas), et d'un effet région.

### 3.2 Mécanisme de non-réponse (MAR)

$$\mathrm{logit}\, P(R_i = 1) = \alpha_0 + \alpha_X (\log X_i - \overline{\log X}) + \alpha_G (G_i - \bar{G})$$

La probabilité d'être observé croît avec la taille du effectif total **et** le revenu/hab — comme on l'observe souvent dans les séries internationales où les pays grands et riches publient plus de statistiques.

### 3.3 Pourquoi cette structure

- Le lien $r_i(X, \mathbf{Z})$ non constant permet aux méthodes de régression de montrer leur valeur par rapport au ratio simple.
- L'effet région permet de tester les méthodes stratifiées.
- Le mécanisme MAR corrélé à $X$ et à $G$ reflète la réalité et respecte les hypothèses des estimateurs par ratio et par régression.
- Un $\sigma_r^2$ non nul empêche toute méthode de parfaitement retrouver la vérité : on peut comparer les erreurs résiduelles.
"""),

("code", r"""import sys
sys.path.insert(0, '..')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from simulate import simulate_regional_data as simulate, summary, SimConfig

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.max_columns", 20)
"""),

("md", "### 3.4 Génération du jeu de données"),

("code", r"""df = simulate(seed=42)
df.head(10)
"""),

("code", r"""summary(df)"""),

("md", r"""On a 11 pays observés sur 28, qui couvrent environ 67 % du effectif total total. Le ratio pooled observé est 0.0252, à comparer avec la véritable intensité moyenne que l'on peut maintenant calculer car $Y^{\text{true}}$ est connu."""),

("code", r"""true_total = df["Y_true"].sum()
observed_sum = df.loc[df["observed"] == 1, "Y"].sum()
naive_pooled = observed_sum / df.loc[df["observed"] == 1, "X"].sum()
true_pooled = true_total / df["X"].sum()

print(f"Vrai total Y    : {true_total:,.0f}")
print(f"Somme observée  : {observed_sum:,.0f}  ({observed_sum/true_total:.1%} du vrai total)")
print(f"Ratio pooled obs: {naive_pooled:.4f}")
print(f"Ratio pooled vrai: {true_pooled:.4f}")
print(f"Écart relatif   : {(naive_pooled - true_pooled)/true_pooled:+.1%}")
"""),

("md", r"""### 3.5 Pattern de non-réponse

Les pays non observés sont systématiquement plus petits et/ou plus pauvres. C'est un biais d'observation réaliste et c'est exactement ce que l'estimateur par ratio est censé corriger."""),

("code", r"""fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

for ax, var, title in [
    (axes[0], "log_X", "Taille du effectif total (log)"),
    (axes[1], "log_income", "Log-revenu par habitant"),
]:
    for status, color, label in [(1, "#1f77b4", "Observé"),
                                   (0, "#d62728", "Manquant")]:
        sub = df[df["observed"] == status]
        ax.scatter(sub[var], np.random.default_rng(1).uniform(0, 1, len(sub)),
                   color=color, label=label, alpha=0.8, s=60)
    ax.set_title(title)
    ax.set_yticks([])
    ax.legend(loc="upper left", frameon=True)

fig.suptitle("Pays observés vs manquants selon taille et PIB", y=1.02)
plt.tight_layout()
plt.savefig("../figures/00_coverage_pattern.png", dpi=120, bbox_inches="tight")
plt.show()
"""),

("md", r"""### 3.6 Lien X ↔ Y

Le vrai lien est quasi-linéaire mais avec une **dispersion importante de l'intensité $r_i = Y_i / X_i$ entre pays**. C'est pour cette dispersion que les méthodes vont différer : plus elles la modélisent finement, mieux elles estiment les pays manquants."""),

("code", r"""fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

ax = axes[0]
ax.scatter(df["X"], df["Y_true"], color="gray", alpha=0.5, s=60, label="Vrai (Y_true)")
obs = df[df["observed"] == 1]
ax.scatter(obs["X"], obs["Y"], color="#1f77b4", s=80, label="Observé (Y)")
ax.set_xlabel("X (effectif total)")
ax.set_ylabel("Y")
ax.set_xscale("log")
ax.set_yscale("log")
ax.legend()
ax.set_title("Relation X ↔ Y (log-log)")

ax = axes[1]
df["r"] = df["Y_true"] / df["X"]
sns.kdeplot(data=df, x="r", ax=ax, color="gray", fill=True, alpha=0.4, label="Vrai r")
obs_r = obs["Y"] / obs["X"]
sns.rugplot(obs_r, ax=ax, color="#1f77b4", height=0.1, lw=2, label="r des pays observés")
ax.set_xlabel("Intensité r = Y / X")
ax.legend()
ax.set_title("Distribution de l'intensité par pays")

plt.tight_layout()
plt.savefig("../figures/00_X_Y_relationship.png", dpi=120, bbox_inches="tight")
plt.show()
"""),

("md", r"""### 3.7 Vérité à retenir pour les notebooks suivants

Toutes les méthodes vont tenter d'approcher ce total :"""),

("code", r"""print(f"VRAI TOTAL Y = {true_total:,}")
print(f"(stocké dans df['Y_true'].sum())")
"""),

("md", r"""## 4. Métriques d'évaluation communes

Pour comparer les méthodes de manière objective, on utilise trois mesures :

- **Erreur relative sur le total** : $(\hat{T}_Y - T_Y) / T_Y$ — biais observé.
- **Couverture de l'intervalle à 95 %** : la fraction des 100 réplications dans lesquelles le vrai total est dans l'IC produit. Un IC à 95 % honnête doit couvrir ~95 % des cas.
- **Largeur relative de l'IC** : $(U - L) / \hat{T}_Y$ — précision.

Ces trois métriques apparaîtront dans chaque notebook. Elles seront agrégées dans le notebook de synthèse."""),

("code", r"""def evaluate(est_total, true_total, lo=None, hi=None):
    rel_err = (est_total - true_total) / true_total
    out = {
        "est": est_total,
        "true": true_total,
        "rel_err": rel_err,
    }
    if lo is not None and hi is not None:
        out["lo"] = lo
        out["hi"] = hi
        out["covered"] = 1 if lo <= true_total <= hi else 0
        out["rel_width"] = (hi - lo) / est_total if est_total != 0 else np.nan
    return out


# Sanity check with the naive pooled estimator applied blindly:
naive_est = naive_pooled * df["X"].sum()
evaluate(naive_est, true_total)
"""),

("md", r"""L'estimateur naïf « ratio pooled sur $X$ total » produit déjà une estimation du bon ordre de grandeur. Sa grande limite, qui va motiver tout ce qui suit : il ne fournit pas d'intervalle de confiance et il suppose que les pays manquants ressemblent aux pays observés.

Le prochain notebook (01) formalise cet estimateur comme estimateur par ratio au sens de Cochran (1977), lui donne un IC bootstrap, et étudie ses variantes (stratifié, robuste, médian).
"""),

("md", r"""## Références

- Cochran, W. G. (1977). *Sampling Techniques*, 3rd edition. Wiley. (Chapitre 6, estimateurs par ratio.)
- Efron, B. (1979). "Bootstrap Methods: Another Look at the Jackknife". *The Annals of Statistics*, 7(1), 1–26.
- Rubin, D. B. (1976). "Inference and missing data". *Biometrika*, 63(3), 581–592.
- Särndal, C.-E., Swensson, B., & Wretman, J. (1992). *Model Assisted Survey Sampling*. Springer.
"""),
]

nb = make_notebook(cells)
save(nb, '/root/ehn_work/repo/notebooks/00_intro_cadre_simulation.ipynb')
print("Notebook 00 créé")
