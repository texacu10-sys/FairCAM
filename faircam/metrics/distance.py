# -*- coding: utf-8 -*-
# FairCAM · Framework for Intersectional Analysis and Quantification of Equity Metrics
# Copyright (C) 2026 César Alejandro Millán González · Universidad del Cauca
#
# Este programa es software libre: puede redistribuirlo o modificarlo bajo los
# términos de la GNU Affero General Public License, versión 3 o posterior, tal
# como la publica la Free Software Foundation. Se distribuye con la esperanza de
# que resulte útil, SIN NINGUNA GARANTÍA. Véase el archivo LICENSE.

"""
Collection of metrics, tests that measure the distance, or similarity, between two univariate distributions.
"""

import inspect
import warnings
from abc import ABC, abstractmethod
from typing import Dict, Optional, Type, Union

import numpy as np
import pandas as pd
import pyemd
from scipy.spatial.distance import jensenshannon
from scipy.stats import entropy, kruskal, ks_2samp

from .. import utils
from ..metrics import significance as pv


class DistanceMetric(ABC):
    """
    Base class for distance metrics that compare samples from two distributions.

    Computes the distance between the probability distributions of x and y with respect to the
    target attribute.

    Subclasses must implement a distance method.
    """

    _class_dict: Dict[str, Type["DistanceMetric"]] = {}

    def __init__(self, **kwargs):
        """Initialize distance metric."""
        ...

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)

        if not inspect.isabstract(cls):
            cls_id = cls._get_id()
            if cls_id:
                cls._class_dict[cls_id] = cls
            else:
                cls._class_dict[cls.__name__] = cls

    def __call__(self, x: pd.Series, y: pd.Series) -> Optional[float]:
        """Calculate the distance between two distributions.

        Args:
            x (pd.Series):
                The data in the column representing the first group.
            y (pd.Series):
                The data in the column representing the second group.

        Returns:
            Optional[float]:
                The computed distance.
        """

        if not self.check_input(x, y):
            return None

        return self.distance(x, y)

    @abstractmethod
    def check_input(self, x: pd.Series, y: pd.Series) -> bool:
        """Check whether the input is valid. Returns False if x and y have different dtypes by default.

        Args:
            x (pd.Series):
                The data in the column representing the first group.
            y (pd.Series):
                The data in the column representing the second group.

        Returns:
            bool:
                Whether or not the input is valid.
        """
        ...

    @abstractmethod
    def distance(self, x: pd.Series, y: pd.Series) -> float:
        """Distance between the distribution of numerical data in x and y. Derived classes must implement this.

        Args:
            x (pd.Series):
                Numerical data in a column.
            y (pd.Series):
                Numerical data in a column.

        Returns:
            float:
                The computed distance.
        """
        ...

    def p_value(self, x: pd.Series, y: pd.Series) -> float:
        """Returns a p-value for the test that x and y are sampled from the same distribution.

        Args:
            x (pd.Series):
                Numerical data in a column.
            y (pd.Series):
                Numerical data in a column.

        Returns:
            float:
                The computed p-value.
        """

        raise NotImplementedError()

    @property
    @abstractmethod
    def id(self) -> str:
        """
        A string identifier for the method. Used by faircam.metrics.stat_distance().
        Derived classes must implement this.
        """
        ...

    @classmethod
    def _get_id(cls) -> str:
        return cls().id


class ContinuousDistanceMetric(DistanceMetric):
    """
    Base class for distance metrics on continuous data.

    Subclasses must implement a distance method.
    """

    def __init__(self, p_value_test="permutation", n_perm: int = 999):
        """Initialize continuous distance metric.

        Args:
            p_value_test (str, optional):
                Método de remuestreo para el valor p. "permutation" permuta las etiquetas de grupo y
                representa la hipótesis nula de igualdad de distribuciones. "bootstrap" se conserva
                por compatibilidad con fairlens: remuestrea cada muestra por separado, de modo que
                su distribución no representa la hipótesis nula y no debe emplearse como prueba.
                Las métricas con prueba propia, como Kolmogorov-Smirnov, lo ignoran.
                Defaults to "permutation".
            n_perm (int, optional):
                Número de permutaciones; el menor valor p alcanzable es 1 / (1 + n_perm).
                Defaults to 999.
        """

        self.p_value_test = p_value_test
        self.n_perm = n_perm

    def check_input(self, x: pd.Series, y: pd.Series) -> bool:
        x_dtype = utils.infer_dtype(x).dtype
        y_dtype = utils.infer_dtype(y).dtype

        return x_dtype in ["int64", "float64"] and y_dtype in ["int64", "float64"]

    def p_value(self, x: pd.Series, y: pd.Series) -> float:
        if self.p_value_test == "permutation":
            t_null = pv.permutation_statistic(x, y, self.distance, n_perm=self.n_perm)
            return pv.permutation_p_value(self.distance(x, y), t_null)
        elif self.p_value_test == "bootstrap":
            warnings.warn(
                "p_value_test='bootstrap' no representa la hipótesis nula de igualdad de distribuciones; "
                "se conserva solo por compatibilidad con fairlens.",
                RuntimeWarning,
            )
            ts_distribution = pv.bootstrap_statistic(x, y, self.distance, n_samples=1000)
            return pv.resampling_p_value(self.distance(x, y), ts_distribution)
        else:
            raise ValueError('p_value_test must be one of ["permutation", "bootstrap"]')


class CategoricalDistanceMetric(DistanceMetric):
    """
    Base class for distance metrics on categorical data.

    Continuous data is automatically binned to create histograms, bin edges can be provided as an argument
    and will be used to bin continous data. If the data has been pre-binned and consists of pd.Intervals
    for instance, the histograms will be computed using the counts of each bin, and the bin_edges, if given,
    will be used in metrics such as EarthMoversDistanceCategorical to compute the distance space.

    Subclasses must implement a distance_pdf method.
    """

    def __init__(self, bin_edges: Optional[np.ndarray] = None, n_perm: int = 99999):
        """Initialize categorical distance metric.

        Args:
            bin_edges (Optional[np.ndarray], optional):
                A numpy array of bin edges used to bin continuous data or to indicate bins of pre-binned data
                to metrics which take the distance space into account.
                i.e. For bins [0-5, 5-10, 10-15, 15-20], bin_edges would be [0, 5, 10, 15, 20].
                See numpy.histogram_bin_edges() for more information.
            n_perm (int, optional):
                Número de permutaciones de la prueba del valor p. El menor valor p alcanzable es
                1 / (1 + n_perm) y el error típico de Monte Carlo de un valor p es
                raíz(p (1 - p) / n_perm). Con 99 999 permutaciones, la corrección de Bonferroni
                admite familias de hasta 5 000 comparaciones con alfa = 0,05. Defaults to 99999.
        """

        self.bin_edges = bin_edges
        self.n_perm = n_perm

    def check_input(self, x: pd.Series, y: pd.Series) -> bool:
        x_dtype = utils.infer_dtype(x).dtype
        y_dtype = utils.infer_dtype(y).dtype

        return x_dtype == y_dtype

    def distance(self, x: pd.Series, y: pd.Series) -> float:
        (p, q), bin_edges = utils.zipped_hist((x, y), bin_edges=self.bin_edges, ret_bins=True)

        return self.distance_pdf(p, q, bin_edges)

    @abstractmethod
    def distance_pdf(self, p: pd.Series, q: pd.Series, bin_edges: Optional[np.ndarray]) -> float:
        """Distance between 2 aligned normalized histograms. Derived classes must implement this.

        Args:
            p (pd.Series):
                A normalized histogram.
            q (pd.Series):
                A normalized histogram.
            bin_edges (Optional[np.ndarray]):
                bin_edges for binned continuous data. Used by metrics such as Earth Mover's Distance to compute the
                distance metric space.

        Returns:
            float:
                The computed distance.
        """
        ...

    def p_value(self, x: pd.Series, y: pd.Series) -> float:
        """Valor p de la prueba de permutación de las etiquetas de grupo, con la distancia de la métrica.

        La hipótesis nula es que x e y proceden de la misma distribución. La distribución nula se
        obtiene por permutación exacta de las etiquetas de grupo (muestreo hipergeométrico
        multivariado de los histogramas) y el valor p es (1 + b) / (1 + n_perm).
        """
        (h_x, h_y), bin_edges = utils.zipped_hist((x, y), bin_edges=self.bin_edges, normalize=False, ret_bins=True)
        h_x = np.asarray(h_x, dtype=np.int64)
        h_y = np.asarray(h_y, dtype=np.int64)
        x_samples, y_samples = pv.permutation_binned_samples(h_x, h_y, n_perm=self.n_perm)

        def normalizar(c):
            c = np.atleast_2d(c).astype(np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.nan_to_num(c / c.sum(axis=1, keepdims=True))

        t_obs = self.distance_pdf_batch(normalizar(h_x), normalizar(h_y), bin_edges)[0]
        t_null = self.distance_pdf_batch(normalizar(x_samples), normalizar(y_samples), bin_edges)

        return pv.permutation_p_value(t_obs, t_null)

    def distance_pdf_batch(self, p: np.ndarray, q: np.ndarray, bin_edges: Optional[np.ndarray]) -> np.ndarray:
        """Distancia fila a fila entre dos matrices de histogramas normalizados.

        La implementación por defecto aplica distance_pdf a cada fila; las métricas con forma
        cerrada la sustituyen por un cálculo vectorizado con el mismo resultado.
        """
        return np.array([self.distance_pdf(p[i], q[i], bin_edges) for i in range(len(p))])


class MeanDistance(ContinuousDistanceMetric):
    """
    The difference between the means of the two distributions.
    """

    def distance(self, x: pd.Series, y: pd.Series) -> float:
        return abs(x.mean() - y.mean())

    @property
    def id(self) -> str:
        return "mean"


class BinomialDistance(ContinuousDistanceMetric):
    """
    Difference distance between two binary data samples.
    i.e p_x - p_y, where p_x, p_y are the probabilities of success in x and y, respectively.
    The p-value computed is for the null hypothesis is that the probability of success is p_y.
    Data is assumed to be a series of 1, 0 (success, failure) Bernoulli random variates.
    """

    def check_input(self, x: pd.Series, y: pd.Series) -> bool:
        return utils.infer_distr_type(pd.concat((x, y))).is_binary()

    def distance(self, x: pd.Series, y: pd.Series) -> float:
        return x.mean() - y.mean()

    def p_value(self, x: pd.Series, y: pd.Series) -> float:
        p_obs = x.mean()
        p_null = y.mean()
        n = len(x)

        return pv.binominal_proportion_p_value(p_obs, p_null, n)

    @property
    def id(self) -> str:
        return "binomial"


class KolmogorovSmirnovDistance(ContinuousDistanceMetric):
    """
    Kolmogorov-Smirnov (KS) distance between two data samples.
    """

    def distance(self, x: pd.Series, y: pd.Series) -> float:
        return ks_2samp(x, y)[0]

    def p_value(self, x: pd.Series, y: pd.Series) -> float:
        return ks_2samp(x, y)[1]

    @property
    def id(self) -> str:
        return "ks_distance"


class KruskalWallis(ContinuousDistanceMetric):
    def distance(self, x: pd.Series, y: pd.Series) -> float:
        return kruskal(x, y)[0]

    def p_value(self, x: pd.Series, y: pd.Series) -> float:
        return kruskal(x, y)[1]

    @property
    def id(self) -> str:
        return "kruskal"


class EarthMoversDistance(CategoricalDistanceMetric):
    """
    Earth movers distance (EMD), aka Wasserstein 1-distance, for categorical data.

    Using EarthMoversDistance on the raw data is faster and recommended.
    """

    def distance_pdf(self, p: pd.Series, q: pd.Series, bin_edges: Optional[np.ndarray]) -> float:
        distance_matrix = 1 - np.eye(len(p))

        if bin_edges is not None:
            # Use pair-wise euclidean distances between bin centers for scale data
            bin_centers = np.mean([bin_edges[:-1], bin_edges[1:]], axis=0)
            xx, yy = np.meshgrid(bin_centers, bin_centers)
            distance_matrix = np.abs(xx - yy)

        p = np.array(p).astype(np.float64)
        q = np.array(q).astype(np.float64)
        distance_matrix = distance_matrix.astype(np.float64)

        return pyemd.emd(p, q, distance_matrix)

    def distance_pdf_batch(self, p: np.ndarray, q: np.ndarray, bin_edges: Optional[np.ndarray]) -> np.ndarray:
        if bin_edges is None:
            # Con costo de transporte 1 entre categorías distintas, la EMD coincide con la distancia
            # de variación total: 1 - suma(min(p, q)) = suma(|p - q|) / 2.
            return 0.5 * np.abs(p - q).sum(axis=1)
        return super().distance_pdf_batch(p, q, bin_edges)

    @property
    def id(self) -> str:
        return "emd"


class KullbackLeiblerDivergence(CategoricalDistanceMetric):
    """
    Kullback–Leibler Divergence or Relative Entropy between two probability distributions.
    """

    def distance_pdf(self, p: pd.Series, q: pd.Series, bin_edges: Optional[np.ndarray]) -> float:
        return entropy(np.array(p), np.array(q))

    def distance_pdf_batch(self, p: np.ndarray, q: np.ndarray, bin_edges: Optional[np.ndarray]) -> np.ndarray:
        return entropy(p, q, axis=1)

    @property
    def id(self) -> str:
        return "kl_divergence"


class JensenShannonDivergence(CategoricalDistanceMetric):
    """
    Jensen-Shannon Divergence between two probability distributions.
    """

    def distance_pdf(self, p: pd.Series, q: pd.Series, bin_edges: Optional[np.ndarray]) -> float:
        return jensenshannon(p, q)

    def distance_pdf_batch(self, p: np.ndarray, q: np.ndarray, bin_edges: Optional[np.ndarray]) -> np.ndarray:
        return jensenshannon(p, q, axis=1)

    @property
    def id(self) -> str:
        return "js_divergence"


class Norm(CategoricalDistanceMetric):
    """
    LP Norm between two probability distributions.
    """

    def __init__(self, bin_edges: Optional[np.ndarray] = None, ord: Union[str, int] = 2):
        """
        Args:
            bin_edges (Optional[np.ndarray], optional):
                A list of bin edges used to bin continuous data by or to indicate bins of pre-binned data.
                Defaults to None.
            ord (Union[str, int], optional):
                The order of the norm. Possible values include positive numbers, 'fro', 'nuc'.
                See numpy.linalg.norm for more details. Defaults to 2.
        """

        super().__init__(bin_edges=bin_edges)
        self.ord = ord

    def distance_pdf(self, p: pd.Series, q: pd.Series, bin_edges: Optional[np.ndarray]) -> float:
        return np.linalg.norm(p - q, ord=self.ord)

    def distance_pdf_batch(self, p: np.ndarray, q: np.ndarray, bin_edges: Optional[np.ndarray]) -> np.ndarray:
        return np.linalg.norm(p - q, ord=self.ord, axis=1)

    @property
    def id(self) -> str:
        return "norm"


class HellingerDistance(CategoricalDistanceMetric):
    """
    Hellinger distance between two probability distributions.
    """

    def distance_pdf(self, p: pd.Series, q: pd.Series, bin_edges: Optional[np.ndarray]) -> float:
        return np.linalg.norm(np.sqrt(p) - np.sqrt(q)) / np.sqrt(2)

    def distance_pdf_batch(self, p: np.ndarray, q: np.ndarray, bin_edges: Optional[np.ndarray]) -> np.ndarray:
        return np.linalg.norm(np.sqrt(p) - np.sqrt(q), axis=1) / np.sqrt(2)

    @property
    def id(self) -> str:
        return "hellinger"

class StandardizedMeanDifference(ContinuousDistanceMetric): # Assuming ContinuousDistanceMetric base
    def distance(self, x: pd.Series, y: pd.Series) -> float:
        if len(x) < 2 or len(y) < 2: return np.nan # Need variance
        mean_x, mean_y = x.mean(), y.mean()
        # Pooled standard deviation
        std_x, std_y = x.std(), y.std()
        n_x, n_y = len(x), len(y)
        pooled_std = np.sqrt(((n_x - 1) * std_x**2 + (n_y - 1) * std_y**2) / (n_x + n_y - 2))
        if pooled_std == 0: return 0.0 if mean_x == mean_y else np.inf
        return abs(mean_x - mean_y) / pooled_std

    @property
    def id(self) -> str:
        return "smd"