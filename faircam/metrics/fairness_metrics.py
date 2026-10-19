# -*- coding: utf-8 -*-
# FairCAM · Framework for Intersectional Analysis and Quantification of Equity Metrics
# Copyright (C) 2026 César Alejandro Millán González · Universidad del Cauca
#
# Este programa es software libre: puede redistribuirlo o modificarlo bajo los
# términos de la GNU Affero General Public License, versión 3 o posterior, tal
# como la publica la Free Software Foundation. Se distribuye con la esperanza de
# que resulte útil, SIN NINGUNA GARANTÍA. Véase el archivo LICENSE.

# group_fairness_metrics.py

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

def _get_confusion_matrix_components(y_true_mc, y_pred_mc, positive_label):
    """
    Helper to get TP, FP, FN, TN for a multi-class problem using One-vs-Rest.
    
    Args:
        y_true_mc: Array of true multi-class labels.
        y_pred_mc: Array of predicted multi-class labels.
        positive_label: The label to be considered as 'positive' for this calculation.
    """
    if len(y_true_mc) == 0 or len(y_pred_mc) == 0: # Handle empty groups
        return 0, 0, 0, 0

    # Convert to binary based on the positive_label
    y_true_binary = (np.array(y_true_mc) == positive_label).astype(int)
    y_pred_binary = (np.array(y_pred_mc) == positive_label).astype(int)

    # Now use the binary labels with sklearn's confusion_matrix
    # Ensure labels=[0, 1] to handle cases where one class might be missing in a small slice
    cm = confusion_matrix(y_true_binary, y_pred_binary, labels=[0, 1])
    
    # cm is [[tn, fp], [fn, tp]]
    tn, fp, fn, tp = cm.ravel()
    return tp, fp, fn, tn

def selection_rate(y_pred_mc, positive_label):
    """Calculates P(Ŷ=positive_label) for a multi-class scenario."""
    if len(y_pred_mc) == 0: return 0.0
    y_pred_binary = (np.array(y_pred_mc) == positive_label).astype(int)
    return np.mean(y_pred_binary)

def true_positive_rate(y_true_mc, y_pred_mc, positive_label):
    """TPR = TP / (TP + FN) for the specified positive_label."""
    tp, fp, fn, tn = _get_confusion_matrix_components(y_true_mc, y_pred_mc, positive_label)
    if (tp + fn) == 0: return 0.0 # Or np.nan if preferred for undefined cases
    return tp / (tp + fn)

def false_positive_rate(y_true_mc, y_pred_mc, positive_label):
    """FPR = FP / (FP + TN) for the specified positive_label."""
    tp, fp, fn, tn = _get_confusion_matrix_components(y_true_mc, y_pred_mc, positive_label)
    if (fp + tn) == 0: return 0.0 # Or np.nan
    return fp / (fp + tn)

def false_negative_rate(y_true_mc, y_pred_mc, positive_label):
    """FNR = FN / (TP + FN) for the specified positive_label."""
    tp, fp, fn, tn = _get_confusion_matrix_components(y_true_mc, y_pred_mc, positive_label)
    if (tp + fn) == 0: return 0.0 # Or np.nan
    return fn / (tp + fn)
    
def true_negative_rate(y_true_mc, y_pred_mc, positive_label):
    """TNR = TN / (TN + FP) for the specified positive_label."""
    tp, fp, fn, tn = _get_confusion_matrix_components(y_true_mc, y_pred_mc, positive_label)
    if (tn + fp) == 0: return 0.0 # Or np.nan
    return tn / (tn + fp)

def positive_predictive_value(y_true_mc, y_pred_mc, positive_label):
    """PPV = TP / (TP + FP) for the specified positive_label."""
    tp, fp, fn, tn = _get_confusion_matrix_components(y_true_mc, y_pred_mc, positive_label)
    if (tp + fp) == 0: return 0.0 # Or np.nan
    return tp / (tp + fp)

# --- Group Parity Metrics (OvR) ---
def statistical_parity_difference(y_pred_group_mc, y_pred_ref_mc, positive_label):
    """P(Ŷ=positive|G=group) - P(Ŷ=positive|G=ref)"""
    sr_group = selection_rate(y_pred_group_mc, positive_label)
    sr_ref = selection_rate(y_pred_ref_mc, positive_label)
    return sr_group - sr_ref

def disparate_impact_ratio(y_pred_group_mc, y_pred_ref_mc, positive_label):
    """[P(Ŷ=positive|G=group) / P(Ŷ=positive|G=ref)]"""
    sr_group = selection_rate(y_pred_group_mc, positive_label)
    sr_ref = selection_rate(y_pred_ref_mc, positive_label)
    if sr_ref == 0: 
        return np.inf if sr_group > 0 else 1.0 # Consistent with binary version
    return sr_group / sr_ref

# --- Error Rate Parity Metrics (OvR) ---
def equal_opportunity_difference(y_true_group_mc, y_pred_group_mc, y_true_ref_mc, y_pred_ref_mc, positive_label):
    """TPR_group(positive) - TPR_ref(positive)"""
    tpr_group = true_positive_rate(y_true_group_mc, y_pred_group_mc, positive_label)
    tpr_ref = true_positive_rate(y_true_ref_mc, y_pred_ref_mc, positive_label)
    return tpr_group - tpr_ref

def false_positive_rate_difference(y_true_group_mc, y_pred_group_mc, y_true_ref_mc, y_pred_ref_mc, positive_label):
    """FPR_group(positive) - FPR_ref(positive)"""
    fpr_group = false_positive_rate(y_true_group_mc, y_pred_group_mc, positive_label)
    fpr_ref = false_positive_rate(y_true_ref_mc, y_pred_ref_mc, positive_label)
    return fpr_group - fpr_ref

def false_negative_rate_difference(y_true_group_mc, y_pred_group_mc, y_true_ref_mc, y_pred_ref_mc, positive_label):
    """FNR_group(positive) - FNR_ref(positive)"""
    fnr_group = false_negative_rate(y_true_group_mc, y_pred_group_mc, positive_label)
    fnr_ref = false_negative_rate(y_true_ref_mc, y_pred_ref_mc, positive_label)
    return fnr_group - fnr_ref
           
def true_negative_rate_difference(y_true_group_mc, y_pred_group_mc, y_true_ref_mc, y_pred_ref_mc, positive_label):
    """TNR_group(positive) - TNR_ref(positive)"""
    tnr_group = true_negative_rate(y_true_group_mc, y_pred_group_mc, positive_label)
    tnr_ref = true_negative_rate(y_true_ref_mc, y_pred_ref_mc, positive_label)
    return tnr_group - tnr_ref

def equalized_odds_difference(y_true_group_mc, y_pred_group_mc, y_true_ref_mc, y_pred_ref_mc, positive_label):
    """Avg(|TPR_diff(positive)|, |FPR_diff(positive)|)"""
    tpr_group = true_positive_rate(y_true_group_mc, y_pred_group_mc, positive_label)
    tpr_ref = true_positive_rate(y_true_ref_mc, y_pred_ref_mc, positive_label)
    fpr_group = false_positive_rate(y_true_group_mc, y_pred_group_mc, positive_label)
    fpr_ref = false_positive_rate(y_true_ref_mc, y_pred_ref_mc, positive_label)
    
    abs_tpr_diff = abs(tpr_group - tpr_ref)
    abs_fpr_diff = abs(fpr_group - fpr_ref)
    return (abs_tpr_diff + abs_fpr_diff) / 2.0

def average_odds_difference(y_true_group_mc, y_pred_group_mc, y_true_ref_mc, y_pred_ref_mc, positive_label):
    """((FPR_group(pos) - FPR_ref(pos)) + (TPR_group(pos) - TPR_ref(pos))) / 2"""
    fpr_diff = false_positive_rate(y_true_group_mc, y_pred_group_mc, positive_label) - \
               false_positive_rate(y_true_ref_mc, y_pred_ref_mc, positive_label)
    tpr_diff = true_positive_rate(y_true_group_mc, y_pred_group_mc, positive_label) - \
               true_positive_rate(y_true_ref_mc, y_pred_ref_mc, positive_label)
    return (fpr_diff + tpr_diff) / 2.0

def balanced_error_rate(y_true_mc, y_pred_mc, positive_label):
    """0.5 * (FPR(positive) + FNR(positive))"""
    fpr = false_positive_rate(y_true_mc, y_pred_mc, positive_label)
    fnr = false_negative_rate(y_true_mc, y_pred_mc, positive_label)
    return 0.5 * (fpr + fnr)

def balanced_error_rate_difference(y_true_group_mc, y_pred_group_mc, y_true_ref_mc, y_pred_ref_mc, positive_label):
    """BER_group(positive) - BER_ref(positive)"""
    ber_group = balanced_error_rate(y_true_group_mc, y_pred_group_mc, positive_label)
    ber_ref = balanced_error_rate(y_true_ref_mc, y_pred_ref_mc, positive_label)
    return ber_group - ber_ref

# --- Predictive Rate Parity Metrics (OvR) ---
def predictive_parity_difference(y_true_group_mc, y_pred_group_mc, y_true_ref_mc, y_pred_ref_mc, positive_label):
    """PPV_group(positive) - PPV_ref(positive)"""
    ppv_group = positive_predictive_value(y_true_group_mc, y_pred_group_mc, positive_label)
    ppv_ref = positive_predictive_value(y_true_ref_mc, y_pred_ref_mc, positive_label)
    return ppv_group - ppv_ref

# --- Odds Ratio (OvR) ---
def odds_ratio(y_true_group_mc, y_pred_group_mc, y_true_ref_mc, y_pred_ref_mc, positive_label, continuity_correction=True, correction_value=0.5):
    """Odds_Ratio_group(positive) / Odds_Ratio_ref(positive)

    Las odds se derivan del PPV: odds = TP / FP. Cuando FP = 0 las odds son
    infinitas y cuando TP = 0 son cero, produciendo valores degenerados que
    impiden calcular estadísticos agregados y sesgan los máximos reportados.

    Con continuity_correction=True se aplica Haldane-Anscombe:
        odds = (TP + c) / (FP + c)

    Referencias: Haldane (1956), Ann Hum Genet 20(4):309-311;
                 Anscombe (1956), Biometrika 43(3-4):461-464.
    """

    if continuity_correction:
        tp_g, fp_g, _, _ = _get_confusion_matrix_components(
            y_true_group_mc, y_pred_group_mc, positive_label)
        tp_r, fp_r, _, _ = _get_confusion_matrix_components(
            y_true_ref_mc, y_pred_ref_mc, positive_label)
        c = correction_value
        return ((tp_g + c) / (fp_g + c)) / ((tp_r + c) / (fp_r + c))


    ppv_group = positive_predictive_value(y_true_group_mc, y_pred_group_mc, positive_label)
    ppv_ref = positive_predictive_value(y_true_ref_mc, y_pred_ref_mc, positive_label)

    if ppv_group == 1.0: odds_group = np.inf
    elif ppv_group == 0.0: odds_group = 0.0
    else: odds_group = ppv_group / (1.0 - ppv_group)
    
    if ppv_ref == 1.0: odds_ref = np.inf
    elif ppv_ref == 0.0: odds_ref = 0.0
    else: odds_ref = ppv_ref / (1.0 - ppv_ref)

    if odds_ref == 0:
        return np.inf if odds_group > 0 else 1.0
    if odds_ref == np.inf and odds_group == np.inf:
        return 1.0
    if odds_ref == np.inf and odds_group != np.inf:
        return 0.0
        
    return odds_group / odds_ref