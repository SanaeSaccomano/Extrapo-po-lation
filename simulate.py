"""Simulated territorial dataset for unit non-response extrapolation.

This module generates a synthetic dataset to illustrate the classical
problem of **unit non-response** at the area level: an economic
indicator :math:`Y` is measured for a subset of territorial units and
one wants to estimate the aggregate (or impute :math:`Y` for the
non-responding units).

The simulation uses the 27 EU Member States plus the United Kingdom
as a familiar geographic frame, but the data-generating process is
entirely synthetic — it does *not* mimic any particular statistical
series. Readers are encouraged to think of :math:`Y` as any economic
indicator typically available in Eurostat's regional accounts
(unemployment, R&D expenditure, GDP per capita, business demography,
etc.) that could realistically present gaps for small or peripheral
countries.

Why a ground-truth simulation?
------------------------------
Each method evaluated in the notebooks produces an estimate of the
total :math:`T_Y = \\sum_i Y_i`. Because :math:`Y_i^{\\mathrm{true}}`
is known for every unit, the estimate can be compared to the actual
total, which makes the methods directly comparable and the
pedagogical cost of each one explicit.

The generative model
--------------------
For each unit :math:`i = 1, \\dots, K`:

* auxiliary size :math:`X_i \\sim \\mathrm{LogNormal}(\\mu_X, \\sigma_X^2)`
  — think of this as a population or activity measure known from
  census data,
* log-income per capita :math:`G_i \\sim \\mathcal{N}(\\mu_G, \\sigma_G^2)`
  shifted by region,
* structural share :math:`W_i \\sim \\mathrm{Beta}(\\alpha, \\beta)`
  shifted by region — plays the role of an economic composition
  variable (e.g. share of agriculture, of services),
* unit-level intensity :math:`r_i = r_0 \\cdot \\exp(\\beta_G G_i^c
  - \\beta_W W_i + \\varepsilon_i)` with :math:`\\varepsilon_i \\sim
  \\mathcal{N}(0, \\sigma_r^2)`, :math:`G_i^c = G_i - \\bar{G}`
* true target :math:`Y_i^\\text{true} = r_i X_i`
* observation indicator :math:`R_i \\sim \\mathrm{Bernoulli}(p_i)` with
  :math:`\\mathrm{logit}(p_i) = \\alpha_0 + \\alpha_X \\log X_i + \\alpha_G G_i^c`

The ``logit`` for being observed increases with both size and
economic development, which mirrors the stylised fact that large
and wealthy jurisdictions publish statistics more often than small
or peripheral ones. This is a textbook **MAR** (missing at random)
mechanism with respect to :math:`X` and :math:`G`.

Example
-------
>>> from simulate import simulate_regional_data
>>> df = simulate_regional_data(seed=42)
>>> df.head()

References
----------
Särndal, C.-E., Swensson, B., & Wretman, J. (1992).
    Model Assisted Survey Sampling. Springer.
Rao, J. N. K., & Molina, I. (2015). Small Area Estimation,
    2nd edition. Wiley.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd


UNIT_NAMES = [
    "Austria", "Belgium", "Bulgaria", "Croatia", "Cyprus", "Czechia",
    "Denmark", "Estonia", "Finland", "France", "Germany", "Greece",
    "Hungary", "Ireland", "Italy", "Latvia", "Lithuania", "Luxembourg",
    "Malta", "Netherlands", "Poland", "Portugal", "Romania", "Slovakia",
    "Slovenia", "Spain", "Sweden", "United Kingdom",
]

ISO3 = [
    "AUT", "BEL", "BGR", "HRV", "CYP", "CZE",
    "DNK", "EST", "FIN", "FRA", "DEU", "GRC",
    "HUN", "IRL", "ITA", "LVA", "LTU", "LUX",
    "MLT", "NLD", "POL", "PRT", "ROU", "SVK",
    "SVN", "ESP", "SWE", "GBR",
]

REGION = {
    "AUT": "west", "BEL": "west", "DEU": "west", "FRA": "west",
    "IRL": "west", "LUX": "west", "NLD": "west", "GBR": "west",
    "DNK": "north", "EST": "north", "FIN": "north", "LVA": "north",
    "LTU": "north", "SWE": "north",
    "CYP": "south", "ESP": "south", "GRC": "south", "ITA": "south",
    "MLT": "south", "PRT": "south",
    "BGR": "east", "HRV": "east", "CZE": "east", "HUN": "east",
    "POL": "east", "ROU": "east", "SVK": "east", "SVN": "east",
}


@dataclass
class SimConfig:
    """Parameters of the data-generating process.

    All parameters have defaults calibrated so the simulated dataset
    looks like a plausible economic indicator at the national level:
    auxiliary totals spanning roughly three orders of magnitude, an
    intensity around 0.04 (so :math:`Y/X \\approx 4 \\%`), and about
    10 observed units out of 28 under the default MAR mechanism.
    """

    mu_log_X: float = 10.5
    sigma_log_X: float = 1.5

    mu_G: float = 10.0
    sigma_G: float = 0.6

    alpha_W: float = 1.5
    beta_W: float = 6.0

    r0: float = 0.04
    beta_G: float = 0.5
    beta_W: float = 0.8
    sigma_r: float = 0.25

    alpha_0: float = -1.0
    alpha_X: float = 0.9
    alpha_G: float = 1.1

    seed: int = 42

    region_effect: dict = field(
        default_factory=lambda: {
            "west": 0.10, "north": 0.05, "south": -0.10, "east": -0.25,
        }
    )


def simulate_regional_data(
    cfg: Optional[SimConfig] = None,
    *,
    seed: Optional[int] = None,
    return_truth: bool = True,
) -> pd.DataFrame:
    """Simulate a territorial-unit dataset with unit non-response.

    Parameters
    ----------
    cfg : SimConfig, optional
        Simulation parameters. If ``None``, the default calibration is
        used.
    seed : int, optional
        Overrides ``cfg.seed`` if provided.
    return_truth : bool, default True
        If True, the returned frame keeps the columns ``Y_true`` and
        ``observed``, so a method's estimate of :math:`\\sum_i Y_i`
        can be compared to :math:`\\sum_i Y_i^\\text{true}`.

    Returns
    -------
    pandas.DataFrame
        One row per unit with columns:

        * ``unit``, ``iso3``, ``region``
        * ``X`` : auxiliary size (always observed)
        * ``log_X`` : :math:`\\log X`
        * ``log_income`` : log of income per capita (covariate)
        * ``struct_share`` : structural composition variable (covariate)
        * ``Y_true`` : true target value (ground truth)
        * ``observed`` : 1 if the unit responds, 0 otherwise
        * ``Y`` : revealed target (equal to ``Y_true`` when
          ``observed == 1``, NaN otherwise)
    """
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(seed if seed is not None else cfg.seed)

    K = len(ISO3)
    df = pd.DataFrame({
        "unit": UNIT_NAMES,
        "iso3": ISO3,
    })
    df["region"] = df["iso3"].map(REGION)

    df["log_X"] = rng.normal(cfg.mu_log_X, cfg.sigma_log_X, size=K)
    df["X"] = np.exp(df["log_X"]).round().astype(int)

    region_income_shift = {"west": 0.25, "north": 0.30, "south": -0.10, "east": -0.45}
    df["log_income"] = rng.normal(cfg.mu_G, cfg.sigma_G, size=K) + df["region"].map(region_income_shift)

    base_W = rng.beta(cfg.alpha_W, cfg.beta_W, size=K)
    region_W_shift = df["region"].map({"west": -0.02, "north": -0.02, "south": 0.03, "east": 0.25})
    df["struct_share"] = np.clip(base_W + region_W_shift, 0.0, 0.9)

    g_centered = df["log_income"] - df["log_income"].mean()
    region_eff = df["region"].map(cfg.region_effect)
    eps = rng.normal(0.0, cfg.sigma_r, size=K)
    log_r = (
        np.log(cfg.r0)
        + cfg.beta_G * g_centered
        - cfg.beta_W * df["struct_share"]
        + region_eff
        + eps
    )
    r = np.exp(log_r)
    df["Y_true"] = (r * df["X"]).round().astype(int)

    logit_p = (
        cfg.alpha_0
        + cfg.alpha_X * (df["log_X"] - df["log_X"].mean())
        + cfg.alpha_G * g_centered
    )
    p_obs = 1.0 / (1.0 + np.exp(-logit_p))
    df["observed"] = (rng.uniform(size=K) < p_obs).astype(int)
    df["Y"] = np.where(df["observed"] == 1, df["Y_true"], np.nan)

    df = df.sort_values("unit").reset_index(drop=True)
    cols = ["unit", "iso3", "region", "X", "log_X", "log_income",
            "struct_share", "Y_true", "observed", "Y"]
    return df[cols] if return_truth else df[[c for c in cols if c not in ("Y_true", "observed")]]


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Quick coverage summary of a simulated dataset."""
    obs = df[df["observed"] == 1]
    s_x_obs = obs["X"].sum()
    s_x_all = df["X"].sum()
    s_y_obs = obs["Y"].sum()
    s_y_true = df["Y_true"].sum()
    return pd.DataFrame({
        "n_observed": [len(obs)],
        "n_total": [len(df)],
        "share_X_covered": [s_x_obs / s_x_all],
        "pooled_ratio_obs": [s_y_obs / s_x_obs],
        "sum_Y_true": [s_y_true],
        "sum_Y_observed": [s_y_obs],
    })


# Backwards compatibility — notebooks 00/01/02 originally used this name
simulate_eu_like = simulate_regional_data


if __name__ == "__main__":
    df = simulate_regional_data()
    print(df.to_string())
    print()
    print(summary(df).to_string(index=False))
