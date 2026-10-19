# -*- coding: utf-8 -*-
# FairCAM · Framework for Intersectional Analysis and Quantification of Equity Metrics
# Copyright (C) 2026 César Alejandro Millán González · Universidad del Cauca
#
# Este programa es software libre: puede redistribuirlo o modificarlo bajo los
# términos de la GNU Affero General Public License, versión 3 o posterior, tal
# como la publica la Free Software Foundation. Se distribuye con la esperanza de
# que resulte útil, SIN NINGUNA GARANTÍA. Véase el archivo LICENSE.

# inequality_association_metrics.py
import numpy as np
import pandas as pd
from sklearn.metrics import mutual_info_score
from sklearn.preprocessing import LabelEncoder
from scipy.stats import entropy # Para la entropía de Shannon

def theil_index(values: pd.Series) -> float:
    """
    Calculates Theil's T Index for a given series of values (e.g., income, scores).
    Theil's T Index is a measure of inequality. It is 0 for perfect equality
    and increases with inequality. It is sensitive to transfers at the higher end.
    Assumes non-negative values.

    Args:
        values (pd.Series): A pandas Series containing non-negative numeric data.

    Returns:
        float: The Theil T Index. Returns np.nan if input is unsuitable.
    """
    values = values.dropna()
    if values.empty:
        return np.nan
    
    if np.any(values < 0):
        # print("Warning: Theil Index not defined for negative values. Returning np.nan.")
        return np.nan

    n = len(values)
    if n == 0:
        return np.nan

    # Replace zeros with a very small number to avoid log(0) if they are part of the distribution
    # and overall mean is not zero. If all values are zero, inequality is zero.
    if np.all(values == 0):
        return 0.0

    mean_val = np.mean(values)
    if mean_val == 0: # Should be caught by np.all(values == 0) but as a safeguard
        return 0.0

    # Standard Theil T formula: (1/N) * sum( (x_i / mean_x) * log(x_i / mean_x) )
    # We only sum over x_i > 0 to avoid log(0)
    relevant_values = values[values > 0]
    if len(relevant_values) == 0: # All values were zero or negative (latter handled)
        return 0.0

    # La media se calcula sobre la totalidad de los valores no nulos. Un valor de cero aporta
    # una contribución nula al sumatorio, de modo que el filtrado por valores positivos no
    # altera el resultado.

    with np.errstate(divide='ignore', invalid='ignore'): # Handles log(0) if any x_i is 0
        terms = (relevant_values / mean_val) * np.log(relevant_values / mean_val)
    
    # If all relevant_values were equal to mean_val, terms would be 1 * log(1) = 0.
    # If values are very small relative to mean (e.g. if mean is inflated by outliers not in relevant_values - not typical)
    # then log can be negative.
    
    theil_t = np.sum(terms) / n
    
    if np.isnan(theil_t) or np.isinf(theil_t):
        return np.nan # Or a large number if that's preferred for inf
    return theil_t

def shannon_entropy_categorical(series: pd.Series, base: float = 2) -> float:
    """
    Calculates Shannon Entropy for a categorical pandas Series.
    Higher values indicate more diversity (categories are more evenly distributed).

    Args:
        series (pd.Series): A pandas Series containing categorical data.
        base (float): The logarithmic base to use for the entropy calculation.

    Returns:
        float: The Shannon Entropy. Returns np.nan if input is unsuitable.
    """
    series = series.dropna()
    if series.empty:
        return np.nan
    
    counts = series.value_counts()
    proportions = counts / len(series)
    
    if proportions.empty: # Should not happen if series is not empty, but as a safeguard
        return 0.0
        
    return entropy(proportions, base=base)

def gini_impurity_categorical(series: pd.Series) -> float:
    """
    Calculates Gini Impurity for a categorical pandas Series.
    Gini Impurity is a measure of misclassification if labels were randomly assigned
    according to the distribution of labels in the set.
    0 means all elements belong to one class (perfectly pure).
    Higher values (max 1 - 1/k for k classes, or 0.5 for 2 classes) mean more impurity/diversity.

    Args:
        series (pd.Series): A pandas Series containing categorical data.

    Returns:
        float: The Gini Impurity. Returns np.nan if input is unsuitable.
    """
    series = series.dropna()
    if series.empty:
        return np.nan
        
    counts = series.value_counts()
    proportions = counts / len(series)
    
    if proportions.empty:
        return 0.0 # Or np.nan if preferred
        
    gini = 1 - np.sum(proportions**2)
    return gini

def simpson_concentration_categorical(series: pd.Series) -> float:
    """
    Calculates Simpson's Concentration Index (D) for a categorical pandas Series.
    It measures the probability that two individuals selected at random from the
    sample will belong to the same category.
    Higher values (max 1) indicate higher concentration (lower diversity).
    A value of 1 means all elements belong to one class.

    Args:
        series (pd.Series): A pandas Series containing categorical data.

    Returns:
        float: The Simpson Concentration Index (D). Returns np.nan if input is unsuitable.
    """
    series = series.dropna()
    if series.empty:
        return np.nan

    counts = series.value_counts()
    proportions = counts / len(series)

    if proportions.empty:
        return 1.0 # Or np.nan if preferred; if no data, could be seen as max concentration in "no category"
        
    simpson_d = np.sum(proportions**2)
    return simpson_d

# El índice de diversidad de Simpson corresponde al complemento de esta concentración (1 - D).


def mutual_information_discrete(series1: pd.Series, series2: pd.Series) -> float:
    """
    Calculates Mutual Information between two discrete pandas Series.
    MI measures the mutual dependence between the two variables.
    It is 0 if the variables are independent and increases with dependence.

    Args:
        series1 (pd.Series): First discrete pandas Series.
        series2 (pd.Series): Second discrete pandas Series.

    Returns:
        float: The Mutual Information score. Returns np.nan if input is unsuitable.
    """
    if series1.empty or series2.empty or len(series1) != len(series2):
        return np.nan

    # Drop NaNs pairwise to ensure alignment and handle missing data
    combined = pd.DataFrame({'s1': series1, 's2': series2}).dropna()
    if combined.empty:
        return np.nan

    s1_cleaned = combined['s1']
    s2_cleaned = combined['s2']

    if s1_cleaned.nunique() <= 1 or s2_cleaned.nunique() <= 1:
        # MI is typically 0 if one variable is constant, as there's no uncertainty to reduce.
        return 0.0
        
    # sklearn's mutual_info_score expects numerical labels, but works with objects by encoding.
    # However, to be safe and explicit:
    le1 = LabelEncoder()
    s1_encoded = le1.fit_transform(s1_cleaned)
    
    le2 = LabelEncoder()
    s2_encoded = le2.fit_transform(s2_cleaned)
    
    return mutual_info_score(s1_encoded, s2_encoded)