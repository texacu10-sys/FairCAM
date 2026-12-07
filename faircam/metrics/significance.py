# -*- coding: utf-8 -*-
# FairCAM · Framework for Intersectional Analysis and Quantification of Equity Metrics
# Copyright (C) 2026 César Alejandro Millán González · Universidad del Cauca
#
# Este programa es software libre: puede redistribuirlo o modificarlo bajo los
# términos de la GNU Affero General Public License, versión 3 o posterior, tal
# como la publica la Free Software Foundation. Se distribuye con la esperanza de
# que resulte útil, SIN NINGUNA GARANTÍA. Véase el archivo LICENSE.

"""
Collection of methods which can be used to numerically or analytically compute p-values and confidence intervals.

This module provides four functions to sample and generate distributions required for estimating p_values:
  - `permutation_statistic`
  - `permutation_binned_statistic`
  - `bootstrap_statistic`
  - `bootstrap_binned_statistic`

The functions, `resampling_p_value`, `resampling_interval` can be use these distributions to
carry out p-value tests or obtain a confidence interval.

Las distribuciones por permutación representan la hipótesis nula de igualdad de distribuciones
y se combinan con `permutation_p_value`. Las distribuciones bootstrap remuestrean cada muestra
por separado, de modo que sirven para intervalos de confianza de la distancia y no como
distribución nula de una prueba.
"""

import hashlib
from typing import Callable, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest, norm


def binominal_proportion_p_value(p_obs: float, p_null: float, n: int, alternative: str = "two-sided") -> float:
    """Calculate an exact p-value for an observed binomial proportion of a sample.

    Args:
        p_obs (float):
            Observed proportion of successes.
        p_null (float):
            Expected proportion of sucesses under null hypothesis.
        n (int):
            Sample size.
        alternative (str, optional):
            Indicates the alternative hypothesis. One of "two-sided", "greater", "less".
            Defaults to "two-sided".

    Returns:
        float:
            The p-value under the null hypothesis.
    """

    # binomtest devuelve un objeto cuyo atributo pvalue contiene el valor p
    k = int(np.ceil(p_obs * n))
    return float(binomtest(k, int(n), p_null, alternative).pvalue)


def binominal_proportion_interval(
    p: float, n: int, cl: float = 0.95, method: str = "clopper-pearson"
) -> Tuple[float, float]:
    """Calculate an approximate confidence interval for a binomial proportion of a sample.

    Args:
        p (float):
            Proportion of successes.
        n (int):
            Sample size.
        cl (float, optional):
            Confidence level of the interval.
        method (str, optional):
            Approximation method. One of "normal", "clopper-pearson", "agresti-coull".
            Defaults to "clopper-pearson".

    Returns:
        Tuple[float, float]:
            A tuple containing the confidence interval.
    """

    k = n * p
    alpha = 1 - cl
    z = norm.ppf(1 - alpha / 2)

    if method == "normal":
        low = p - z * np.sqrt(p * (1 - p) / n)
        high = p + z * np.sqrt(p * (1 - p) / n)

    elif method == "clopper-pearson":
        low = beta.ppf(alpha / 2, k, n - k + 1)
        high = beta.ppf(1 - alpha / 2, k + 1, n - k)

    elif method == "agresti-coull":
        n_ = n + z ** 2
        p_ = 1 / n_ * (k + z ** 2 / 2)
        low = p_ - z * np.sqrt(p_ * (1 - p_) / n_)
        high = p_ + z * np.sqrt(p_ * (1 - p_) / n_)

    else:
        raise ValueError("'method' argument must be one of 'normal', 'clopper-pearson', 'agresti-coull'.")

    return low, high


def permutation_statistic(
    x: pd.Series,
    y: pd.Series,
    statistic: Callable[[pd.Series, pd.Series], float],
    n_perm: int = 100,
) -> np.ndarray:
    """
    Performs the sampling for a two sample permutation test.

    Args:
        x (pd.Series):
            First data sample.
        y (pd.Series):
            Second data sample.
        statistic (Callable[[pd.Series, pd.Series], float]):
            Function that computes the test statistic.
        n_perm (int):
            Number of permutations.

    Returns:
        np.ndarray:
            The distribution of the statistic on a n_perm permutations of samples.
    """

    joint = np.concatenate((x, y))
    t_null = np.empty(n_perm)

    for i in range(n_perm):
        perm = np.random.permutation(joint)
        x_sample = perm[: len(x)]
        y_sample = perm[len(x) :]
        t_null[i] = statistic(x_sample, y_sample)

    return t_null


def bootstrap_statistic(
    x: pd.Series,
    y: pd.Series,
    statistic: Callable[[pd.Series, pd.Series], float],
    n_samples: int = 100,
    sample_size: Optional[int] = None,
) -> np.ndarray:
    """Compute the samples of a statistic estimate using the bootstrap method.

    Args:
        x (pd.Series):
            First data sample.
        y (pd.Series):
            Second data sample.
        statistic (Callable[[pd.Series, pd.Series], float]):
            Function that computes the test statistic.
        n_samples (int, optional):
            Number of bootstrap samples to perform.
        sample_size (Optional[int], optional):
            Number of data samples in a bootstrap sample.

    Returns:
        np.ndarray:
            The bootstrap samples.
    """

    if sample_size is None:
        sample_size = min(len(x), len(y))

    statistic_samples = np.empty(n_samples)
    for i in range(n_samples):
        x_sample = x.sample(sample_size, replace=True)
        y_sample = y.sample(sample_size, replace=True)
        statistic_samples[i] = statistic(x_sample, y_sample)

    return statistic_samples


def bootstrap_binned_statistic(
    h_x: pd.Series, h_y: pd.Series, statistic: Callable[[pd.Series, pd.Series], float], n_samples: int = 1000
) -> np.ndarray:
    """Compute the samples of a binned statistic estimate using the bootstrap method.

    Args:
        h_x (pd.Series):
            First histogram.
        h_y (pd.Series):
            Second histogram.
        statistic (Callable[[pd.Series, pd.Series], float]):
            Function that computes the statistic.
        n_samples (int, optional):
            Number of bootstrap samples to perform.

    Returns:
        np.ndarray:
            The bootstrap samples.
    """

    statistic_samples = np.empty(n_samples)

    n_x = h_x.sum()
    n_y = h_y.sum()

    with np.errstate(divide="ignore", invalid="ignore"):
        p_x = np.nan_to_num(h_x / n_x)
        p_y = np.nan_to_num(h_y / n_y)

    x_samples = np.random.multinomial(n_x, p_x, size=n_samples)
    y_samples = np.random.multinomial(n_y, p_y, size=n_samples)

    for i in range(n_samples):
        statistic_samples[i] = statistic(x_samples[i], y_samples[i])

    return statistic_samples


def permutation_binned_statistic(
    h_x: pd.Series,
    h_y: pd.Series,
    statistic: Callable[[np.ndarray, np.ndarray], float],
    n_perm: int = 99999,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Distribución nula de un estadístico sobre histogramas, por permutación de las etiquetas de grupo.

    Bajo la hipótesis nula de que las dos muestras proceden de la misma distribución, la pertenencia
    de cada registro a uno u otro grupo es intercambiable. El histograma del primer grupo sigue
    entonces una distribución hipergeométrica multivariada con los conteos conjuntos y h_x.sum()
    extracciones; muestrearla equivale a permutar las etiquetas de grupo sin recorrer los registros.

    Args:
        h_x (pd.Series):
            Histograma de conteos (no normalizado) del primer grupo.
        h_y (pd.Series):
            Histograma de conteos del segundo grupo, alineado con h_x.
        statistic (Callable[[np.ndarray, np.ndarray], float]):
            Función que recibe dos histogramas de conteos y devuelve el estadístico.
        n_perm (int, optional):
            Número de permutaciones. Defaults to 99999.
        rng (Optional[np.random.Generator], optional):
            Generador de números aleatorios. Si es None, la semilla se deriva de los dos
            histogramas, de modo que el resultado es reproducible con cualquier valor de n_jobs.

    Returns:
        np.ndarray:
            n_perm valores del estadístico bajo la hipótesis nula.
    """
    x_samples, y_samples = permutation_binned_samples(h_x, h_y, n_perm=n_perm, rng=rng)
    return np.array([statistic(x_samples[i], y_samples[i]) for i in range(n_perm)])


def permutation_binned_samples(
    h_x: pd.Series,
    h_y: pd.Series,
    n_perm: int = 99999,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Histogramas de conteos de los dos grupos tras n_perm permutaciones de las etiquetas de grupo.

    Véase `permutation_binned_statistic`. Devuelve dos matrices (n_perm × número de categorías)
    para que las métricas puedan calcular la distancia de todas las réplicas a la vez.

    Args:
        h_x (pd.Series):
            Histograma de conteos (no normalizado) del primer grupo.
        h_y (pd.Series):
            Histograma de conteos del segundo grupo, alineado con h_x.
        n_perm (int, optional):
            Número de permutaciones. Defaults to 99999.
        rng (Optional[np.random.Generator], optional):
            Generador de números aleatorios. Si es None, la semilla se deriva de los dos
            histogramas, de modo que el resultado es reproducible con cualquier valor de n_jobs.

    Returns:
        Tuple[np.ndarray, np.ndarray]:
            Conteos permutados del primer y del segundo grupo.
    """
    h_x = np.asarray(h_x, dtype=np.int64)
    h_y = np.asarray(h_y, dtype=np.int64)
    if rng is None:
        # Semilla derivada de los dos histogramas: el valor p no depende del orden de ejecución
        # ni de n_jobs y se repite de forma idéntica en cualquier corrida con los mismos datos.
        semilla = hashlib.sha256(h_x.tobytes() + h_y.tobytes() + str(n_perm).encode()).digest()
        rng = np.random.default_rng(int.from_bytes(semilla[:8], "little"))
    total = h_x + h_y
    x_samples = rng.multivariate_hypergeometric(total, int(h_x.sum()), size=n_perm)
    return x_samples, total - x_samples


def permutation_p_value(t_obs: float, t_null: np.ndarray) -> float:
    """Valor p de una prueba de permutación sobre la magnitud del estadístico.

    Se calcula como (1 + b) / (1 + B), con b el número de réplicas nulas cuyo valor absoluto es
    mayor o igual que el del valor observado y B el número de réplicas. Sumar uno incluye la
    observación entre las permutaciones posibles e impide un valor p igual a cero
    (Phipson y Smyth, 2010, Stat Appl Genet Mol Biol 9(1), art. 39). El menor valor p
    alcanzable es 1 / (1 + B).

    Args:
        t_obs (float):
            Valor observado del estadístico.
        t_null (np.ndarray):
            Réplicas del estadístico bajo la hipótesis nula.

    Returns:
        float:
            El valor p.
    """
    t_null = np.abs(np.asarray(t_null, dtype=float))
    t_obs = abs(float(t_obs))
    tolerancia = 1e-12 * max(1.0, t_obs)
    return float((1 + np.sum(t_null >= t_obs - tolerancia)) / (1 + len(t_null)))


def resampling_p_value(t_obs: float, t_distribution: pd.Series, alternative: str = "two-sided") -> float:
    """Compute a p-value using a resampled test statistic distribution.

    Args:
        t_obs (float):
            Observed value of the test statistic.
        t_distribution (pd.Series):
            Samples of test statistic distribution under the null hypothesis.
        alternative (str, optional):
            Indicates the alternative hypothesis. One of "two-sided", "greater", "less".
            Defaults to "two-sided".

    Returns:
        float:
            The p-value under the null hypothesis.
    """

    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError("'alternative' argument must be one of 'two-sided', 'greater', 'less'")

    n_samples = len(t_distribution)

    if alternative == "two-sided":
        p = np.sum(np.abs(t_distribution) >= np.abs(t_obs)) / n_samples

    elif alternative == "greater":
        p = np.sum(t_distribution >= t_obs) / n_samples

    else:
        p = np.sum(t_distribution < t_obs) / n_samples

    return p


def resampling_interval(t_obs: float, t_distribution: pd.Series, cl: float = 0.95):
    """Compute a confidence interval using a distribution of the test statistic
    on resampled data.

    Args:
        t_obs (float):
            Observed value of the test statistic.
        t_distribution (pd.Series):
            Samples of test statistic distribution.
        cl (float, optional):
            Confidence level of the interval.

    Returns:
        Tuple[float, float]:
            A tuple containing the confidence interval.
    """

    percentiles = 100 * (1 - cl) / 2, 100 * (1 - (1 - cl) / 2)
    delta = t_distribution - t_obs
    d1, d2 = np.percentile(delta, percentiles)
    return t_obs + d1, t_obs + d2
