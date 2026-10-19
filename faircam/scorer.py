# -*- coding: utf-8 -*-
# FairCAM · Framework for Intersectional Analysis and Quantification of Equity Metrics
# Copyright (C) 2026 César Alejandro Millán González · Universidad del Cauca
#
# Este programa es software libre: puede redistribuirlo o modificarlo bajo los
# términos de la GNU Affero General Public License, versión 3 o posterior, tal
# como la publica la Free Software Foundation. Se distribuye con la esperanza de
# que resulte útil, SIN NINGUNA GARANTÍA. Véase el archivo LICENSE.

import numpy as np
import logging
from itertools import combinations
from typing import Mapping, Optional, Sequence, Tuple, List, Dict, Any
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.stats.multitest import multipletests

from . import utils
from .metrics.unified import stat_distance
from .plot.distr import mult_distr_plot
from .sensitive.detection import detect_names_df
from .metrics import fairness_metrics as gfm
from .metrics import inequality_metrics as iam

# Configuración del logger para registrar información y depuración
glogger = logging.getLogger(__name__)

def calculate_score(df_dist: pd.DataFrame) -> float:
    """
    Calcula la distancia estadística media ponderada de todos los grupos.
    - df_dist: DataFrame con columnas 'Distance' y 'Counts'.
    Retorna 0.0 si no hay datos.
    """
    if df_dist.empty:
        return 0.0
    return (df_dist["Distance"].abs() * df_dist["Counts"]).sum() / df_dist["Counts"].sum()


class FairnessScorer:
    """
    Clase para analizar un DataFrame y cuantificar métricas de equidad, incluyendo interseccionalidad.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        target_attr: str,
        sensitive_attrs: Optional[Sequence[str]] = None,
        detect_sensitive: bool = False,
        distr_type: Optional[str] = None,
        sensitive_distr_types: Optional[Mapping[str, str]] = None,
        min_count: int = 10,
        max_comb: Optional[int] = None,
        n_jobs: int = 1,
        binning_method: str = "quantile",
        n_bins: int = 5,
    ):
        # Copiar datos y parámetros
        self.df = df.copy()
        self.target_attr = target_attr
        self.min_count = min_count
        self.max_comb = max_comb or len(sensitive_attrs or [])
        self.n_jobs = n_jobs
        self.binning_method = binning_method
        self.n_bins = n_bins

        # Detección de atributos sensibles
        if sensitive_attrs is None or detect_sensitive:
            attr_dict = detect_names_df(self.df, deep_search=True)
            auto_attrs = [k for k, v in attr_dict.items() if v is not None]
            sensitive_attrs = sorted(set((sensitive_attrs or []) + auto_attrs))
        self.sensitive_attrs = sensitive_attrs or []
        if not self.sensitive_attrs:
            glogger.warning("No se detectaron atributos sensibles; las puntuaciones serán cero.")

        # Inferir distribución del atributo objetivo
        self.distr_type = (
            utils.DistrType(distr_type)
            if distr_type
            else utils.infer_distr_type(self.df[target_attr])
        )

        # Inferir distribución de atributos sensibles
        t: Dict[str, str] = sensitive_distr_types or {}
        self.sensitive_distr_types = [
            utils.DistrType(t[attr]) if attr in t else utils.infer_distr_type(self.df[attr])
            for attr in self.sensitive_attrs
        ]

        # Reportar tipos
        glogger.info(f"Target '{target_attr}': {self.distr_type}")
        for attr, dt in zip(self.sensitive_attrs, self.sensitive_distr_types):
            glogger.info(f"Sensitive '{attr}': {dt}")

    def _bin_continuous(self, col: pd.Series, distr_type: utils.DistrType) -> pd.Series:
        """
        Binning de una serie:
        - Para continuos: pd.qcut o pd.cut según binning_method.
        - Para datetime: solo si el dtype del Series es datetime.
        - En otros casos, retorna la serie original.
        """
        # Verificar dtype real de columna antes de parsear fechas
        if distr_type.is_datetime():
            if not pd.api.types.is_datetime64_any_dtype(col):
                # No es columna datetime; no parseamos
                return col
        # Continuos
        if distr_type.is_continuous():
            if self.binning_method == "quantile":
                return pd.qcut(col, q=self.n_bins, duplicates="drop").astype(str)
            else:
                return pd.cut(col, bins=self.n_bins).astype(str)
        return col

    def _compute_group_distance(
        self,
        df: pd.DataFrame,
        group_mask: pd.Series,
        method: str,
        metric: str,
        p_value: bool
    ) -> Optional[Dict]:
        count = group_mask.sum()
        if count < self.min_count:
            return None

        other_mask = ~group_mask if method == "dist_to_rest" else pd.Series(True, index=df.index)

        resp = stat_distance(df, self.target_attr, group_mask, other_mask, mode=metric, p_value=p_value)

        if p_value:
            # Desempaquetar (dist, p)
            try:
                dist, p = resp
            except Exception:
                raise ValueError(f"stat_distance devolvió {resp!r} al pedir p_value=True")
        else:
            # stat_distance sin p_value suele devolver sólo la distancia
            from numbers import Number
            if isinstance(resp, Number):
                dist = resp
            else:
                dist = resp[0]
            p = np.nan

        group_name = ", ".join(f"{a}={v}" for a, v in zip(self.current_combo, self.current_values))
        return {
            "Group": group_name,
            "Distance": dist,
            "Counts": count,
            "Proportion": count / len(df),
            "P-Value": p
        }

    def _compute_for_combo(
        self, df: pd.DataFrame, combo: Tuple[str, ...], metric: str, method: str, p_value: bool
    ) -> List[Dict]:
        self.current_combo = combo
        results = []
        for _, row in df[list(combo)].drop_duplicates().iterrows():
            self.current_values = row.tolist()
            mask = np.logical_and.reduce([df[attr] == val for attr, val in zip(combo, self.current_values)])
            res = self._compute_group_distance(df, pd.Series(mask, index=df.index), method, metric, p_value)
            if res:
                results.append(res)
        return results

    def distribution_score(
        self,
        metric: str = "auto",
        method: str = "dist_to_rest",
        p_value: bool = False,
    ) -> pd.DataFrame:
        df = self.df[self.sensitive_attrs + [self.target_attr]].dropna()
        for attr, dt in zip(self.sensitive_attrs, self.sensitive_distr_types):
            df[attr] = self._bin_continuous(df[attr], dt)
        if self.distr_type.is_binary():
            df[self.target_attr] = pd.factorize(df[self.target_attr])[0]
        combos, counts = [], {attr: df[attr].value_counts() for attr in self.sensitive_attrs}
        for k in range(1, min(self.max_comb, len(self.sensitive_attrs)) + 1):
            for combo in combinations(self.sensitive_attrs, k):
                if any(counts[attr].get(val, 0) >= self.min_count for attr in combo for val in counts[attr].index):
                    combos.append(combo)
        tasks = (delayed(self._compute_for_combo)(df, combo, metric, method, p_value) for combo in combos)
        results = Parallel(n_jobs=self.n_jobs)(tasks)
        records = [r for sub in results for r in sub if r]
        df_dist = pd.DataFrame(records)
        if p_value and not df_dist.empty:
            df_dist["P-Value"] = multipletests(df_dist["P-Value"], method="bonferroni")[1]
        return df_dist

    def demographic_report(
        self,
        metric: str = "auto",
        method: str = "dist_to_rest",
        alpha: Optional[float] = 0.05,
        max_rows: int = 10,
        hide_positive: bool = False,
    ):
        df_dist = self.distribution_score(metric=metric, method=method, p_value=(alpha is not None))
        if df_dist.empty:
            glogger.warning("No hay subgrupos tras aplicar filtros.")
            return
        if alpha is not None:
            df_dist = df_dist[df_dist["P-Value"] < alpha]
        if hide_positive:
            df_dist = df_dist[df_dist["Distance"] < 0]
        df_dist = df_dist.sort_values("P-Value")
        df_dist["Distance"] = df_dist["Distance"].round(3)
        df_dist["P-Value"] = df_dist["P-Value"].apply(lambda p: f"{p:.2e}")
        score = calculate_score(df_dist)
        glogger.info("--- Reporte Demográfico ---")
        glogger.info(df_dist.head(max_rows).to_string(index=False))
        glogger.info(f"Puntuación global (weighted mean): {score}")

    def plot_distributions(
        self,
        **kwargs
    ):
        mult_distr_plot(self.df, self.target_attr, self.sensitive_attrs, **kwargs)


    def _get_subgroup_data(self, df: pd.DataFrame, combo: Tuple[str, ...], values: List[Any], 
                           true_label_col: str, pred_label_col_name: Optional[str] = None): # Renombrado para claridad interna
        """Helper to get true and predicted labels for a defined subgroup."""
        mask = pd.Series(True, index=df.index)
        for attr, val in zip(combo, values):
            # Asegurar que la comparación sea robusta, especialmente si val puede no ser string
            # o si df[attr] no es consistentemente string después del binning.
            # _bin_continuous devuelve string, así que df[attr] debería ser string para attrs binneados.
            mask &= (df[attr].astype(str) == str(val))
        
        y_true = df.loc[mask, true_label_col].to_numpy()
        y_pred = None
        if pred_label_col_name:
            y_pred = df.loc[mask, pred_label_col_name].to_numpy()
        return y_true, y_pred, mask

    def fairness_report(
        self,
        true_label_col: str,    # Nombre de la columna de etiquetas verdaderas (puede ser multiclase)
        pred_label_col: str,    # Nombre de la columna de etiquetas predichas (puede ser multiclase)
        reference_group_def: Optional[Dict[str, Any]] = None, # Definición del grupo de referencia
        metrics_to_compute: Optional[List[str]] = None,      # Métricas específicas a calcular
        min_group_count: Optional[int] = None                # Mínimo de muestras para un grupo
    ) -> pd.DataFrame:
        """
        Calcula métricas de equidad de grupo para varios subgrupos formados por atributos sensibles
        contra un grupo de referencia o el resto de la población.
        Maneja variables objetivo multiclase iterando a través de cada clase usando One-vs-Rest (OvR).
        """
        if not self.sensitive_attrs:
            glogger.warning("No se definieron atributos sensibles. No se puede generar el reporte de equidad de grupo.")
            return pd.DataFrame()

        # El DataFrame recibido en la inicialización contiene las etiquetas verdaderas y las
        # predichas sobre la partición de evaluación.
        df_processed = self.df.copy()
        
        # Validar que las columnas existen en df_processed (que es self.df)
        required_cols_in_df = [true_label_col, pred_label_col] + self.sensitive_attrs
        for col in required_cols_in_df:
            if col not in df_processed.columns:
                glogger.error(f"La columna requerida '{col}' no se encuentra en el DataFrame proporcionado a FairnessScorer.")
                return pd.DataFrame()

        min_count_internal = min_group_count if min_group_count is not None else self.min_count

        # Preprocesar atributos sensibles (binning) en df_processed si no se hizo globalmente en __init__ para este df
        # Si self.df ya tiene los atributos sensibles procesados por __init__, esta sección podría ser redundante
        # o necesitar ajustarse para asegurar que opera sobre las columnas correctas de self.df.
        # Por simplicidad, asumimos que self.sensitive_attrs son los nombres de las columnas
        # en self.df que ya están listas para ser usadas (o son binneadas por _bin_continuous).
        # La lógica de __init__ ya debería haber preparado self.df y self.sensitive_distr_types.
        # Sin embargo, si los atributos sensibles en self.df no son strings después de __init__, 
        # podrían necesitar conversión aquí antes de formar nombres de grupo o máscaras.

        # Para el reporte de equidad, los atributos sensibles en self.df deberían estar en el formato
        # que _bin_continuous los deja (strings) o como estaban si eran categóricos.
        # Vamos a asegurar que sean tratados como strings para la formación de grupos.
        for attr in self.sensitive_attrs:
            if attr in df_processed.columns and df_processed[attr].dtype != 'object' and df_processed[attr].dtype != 'string':
                # Si no son string (ej. pd.Categorical de pd.cut sin .astype(str)), convertirlos
                # Esta conversión debe ser cuidadosa para no perder el sentido de los bins
                # La lógica de _bin_continuous en __init__ ya debería devolver string.
                # Si FairnessScorer se instancia con un df_test_for_fairness que ya tiene
                # 'Edad_Rangos' como string, esto está bien.
                if pd.api.types.is_categorical_dtype(df_processed[attr]):
                     df_processed[attr] = df_processed[attr].astype(str)
                # Si son números (como Etnia=0,1,2,3), también convertirlos a str para nombres de grupo
                elif pd.api.types.is_numeric_dtype(df_processed[attr]):
                     df_processed[attr] = df_processed[attr].astype(str)


        unique_positive_labels = df_processed[true_label_col].dropna().unique()
        if len(unique_positive_labels) == 0:
            glogger.warning(f"No se encontraron etiquetas únicas en true_label_col '{true_label_col}' tras NaNs.")
            return pd.DataFrame()

        all_metrics_results = []

        # --- Preparar datos de referencia (multiclase) ---
        y_true_ref_mc_data = df_processed[true_label_col].to_numpy()
        y_pred_ref_mc_data = df_processed[pred_label_col].to_numpy() # pred_label_col es el string del nombre de la columna
        ref_group_name = "Overall Population"

        if reference_group_def:
            ref_mask = pd.Series(True, index=df_processed.index)
            ref_group_items = []
            valid_ref_group = True
            for attr_ref, val_ref in reference_group_def.items():
                if attr_ref not in self.sensitive_attrs:
                    glogger.warning(f"Atributo '{attr_ref}' del grupo de referencia no está en sensitive_attrs. Omitiendo.")
                    continue
                if attr_ref not in df_processed.columns: # Chequeo extra
                    glogger.error(f"Atributo '{attr_ref}' del grupo de referencia no encontrado en DataFrame.")
                    valid_ref_group = False
                    break
                ref_mask &= (df_processed[attr_ref].astype(str) == str(val_ref))
                ref_group_items.append(f"{attr_ref}={val_ref}")
            
            if not valid_ref_group or not ref_group_items:
                 glogger.warning("Definición de grupo de referencia inválida o vacía. Usando 'Overall Population'.")
            else:
                current_ref_group_name_temp = ", ".join(ref_group_items)
                if ref_mask.sum() < min_count_internal:
                    glogger.warning(f"Grupo de referencia '{current_ref_group_name_temp}' tiene {ref_mask.sum()} muestras (mínimo {min_count_internal}). Usando 'Overall Population'.")
                else:
                    ref_group_name = current_ref_group_name_temp
                    y_true_ref_mc_data = df_processed.loc[ref_mask, true_label_col].to_numpy()
                    y_pred_ref_mc_data = df_processed.loc[ref_mask, pred_label_col].to_numpy()
        
        # Bucle principal OvR
        for positive_label_iterator in unique_positive_labels:
            glogger.info(f"Calculando métricas de equidad con '{positive_label_iterator}' como la clase positiva.")

            for k_combinations in range(1, min(self.max_comb, len(self.sensitive_attrs)) + 1):
                for combo_attrs in combinations(self.sensitive_attrs, k_combinations):
                    # unique_value_combinations = df_processed[list(combo_attrs)].drop_duplicates()
                    # Mejorado para manejar NaNs en atributos sensibles que forman el combo:
                    df_combo_no_na = df_processed[list(combo_attrs)].dropna()
                    if df_combo_no_na.empty:
                        continue
                    unique_value_combinations = df_combo_no_na.drop_duplicates()

                    for _, row_attr_values in unique_value_combinations.iterrows():
                        current_group_attr_values = row_attr_values.tolist()
                        group_name_parts = [f"{attr}={val}" for attr, val in zip(combo_attrs, current_group_attr_values)]
                        current_group_name = ", ".join(group_name_parts)

                        y_true_group_mc, y_pred_group_mc, group_mask = self._get_subgroup_data(
                            df_processed, combo_attrs, current_group_attr_values, 
                            true_label_col, 
                            pred_label_col # pred_label_col (string) se pasa aquí
                        )
                        
                        group_counts = len(y_true_group_mc) # o group_mask.sum() si y_true_group_mc puede tener NaNs de otras cols
                        if group_counts < min_count_internal:
                            continue
                        
                        if reference_group_def is None and group_mask.all(): 
                            continue
                        if reference_group_def and current_group_name == ref_group_name:
                            continue

                        metrics_row = {
                            "Group": current_group_name,
                            "Positive_Class_Analyzed": positive_label_iterator,
                            "Counts": group_counts,
                            "Reference_Group": ref_group_name
                        }
                        
                        default_metrics_list = [
                            'statistical_parity_difference', 'disparate_impact_ratio',
                            'equal_opportunity_difference', 'false_positive_rate_difference',
                            'false_negative_rate_difference', 'true_negative_rate_difference',
                            'equalized_odds_difference', 'average_odds_difference',
                            'predictive_parity_difference', 'balanced_error_rate_difference',
                            'odds_ratio'
                        ]
                        metrics_to_run = metrics_to_compute if metrics_to_compute is not None else default_metrics_list

                        for metric_name in metrics_to_run:
                            metric_func = getattr(gfm, metric_name, None)
                            if metric_func:
                                try:
                                    if metric_name in ["statistical_parity_difference", "disparate_impact_ratio"]:
                                        metrics_row[metric_name] = metric_func(
                                            y_pred_group_mc, y_pred_ref_mc_data, positive_label_iterator
                                        )
                                    elif metric_name in [ # Métricas que necesitan 5 argumentos
                                        "equal_opportunity_difference", "false_positive_rate_difference",
                                        "false_negative_rate_difference", "true_negative_rate_difference",
                                        "equalized_odds_difference", "average_odds_difference",
                                        "predictive_parity_difference", "balanced_error_rate_difference",
                                        "odds_ratio"
                                    ]:
                                        metrics_row[metric_name] = metric_func(
                                            y_true_group_mc, y_pred_group_mc,
                                            y_true_ref_mc_data, y_pred_ref_mc_data,
                                            positive_label_iterator
                                        )
                                    elif metric_name in [ # Métricas de un solo grupo que usan y_true, y_pred
                                        "true_positive_rate", "false_positive_rate", 
                                        "false_negative_rate", "true_negative_rate", 
                                        "positive_predictive_value", "balanced_error_rate"
                                    ]:
                                        metrics_row[metric_name] = metric_func(
                                            y_true_group_mc, y_pred_group_mc, positive_label_iterator
                                        )
                                    elif metric_name == "selection_rate": # Métrica de un solo grupo que solo usa y_pred
                                         metrics_row[metric_name] = metric_func(
                                             y_pred_group_mc, positive_label_iterator
                                         )
                                    else:
                                        glogger.warning(f"Métrica '{metric_name}' tiene un patrón de llamada no reconocido y fue omitida.")
                                        metrics_row[metric_name] = np.nan
                                except Exception as e:
                                    import traceback
                                    glogger.error(f"Error calculando métrica '{metric_name}' para grupo '{current_group_name}' (Clase Positiva: {positive_label_iterator}): {e}\n{traceback.format_exc()}")
                                    metrics_row[metric_name] = np.nan
                            else:
                                glogger.warning(f"Función de métrica '{metric_name}' no encontrada en el módulo fairness_metrics (gfm).")
                        
                        all_metrics_results.append(metrics_row)

        if not all_metrics_results:
            glogger.info("No se calcularon métricas. Esto podría ser debido a tamaños de grupo pequeños u otros filtros.")
        return pd.DataFrame(all_metrics_results)

    def _discretize_target_for_mi(self, target_series: pd.Series, n_bins: int = 5) -> pd.Series:
        """Discretizes a continuous target series for Mutual Information calculation."""
        # Si ya es categórico o binario por naturaleza, o tiene pocas categorías únicas, no binnear.
        if hasattr(self, 'distr_type') and (self.distr_type.is_categorical() or self.distr_type.is_binary()):
            return target_series.astype(str)
        if target_series.nunique(dropna=True) <= n_bins * 1.5: # Umbral ajustado
            return target_series.astype(str)
        try:
            # Usar .dropna() antes de qcut para evitar error con NaNs si target_series es un slice
            binned_target = pd.qcut(target_series.dropna(), q=n_bins, duplicates="drop")
            # Reindexar para que coincida con el índice original de target_series y mantener NaNs donde estaban
            return binned_target.reindex(target_series.index).astype(str)
        except Exception as e:
            glogger.warning(f"Could not discretize target for MI using qcut (bins={n_bins}): {e}. Falling back to string conversion.")
            return target_series.astype(str)

    def calculate_association_inequality_report(
        self,
        metrics_to_compute: Optional[List[str]] = None,
        min_group_count_inequality: Optional[int] = None, # Reutilizado para diversidad
        min_group_count_association: Optional[int] = None,
        mi_target_bins: int = 5,
        shannon_entropy_base: float = 2 # Base para la entropía de Shannon
    ) -> pd.DataFrame:
        """
        Calculates inequality/diversity metrics for the target attribute within subgroups,
        and association metrics (Mutual Information) between subgroups (as features)
        and the target attribute, or individual sensitive attributes and the target attribute.

        Args:
            metrics_to_compute (Optional[List[str]]): List of metrics to calculate.
                Available: "theil_index_subgroup", "shannon_entropy_subgroup_target",
                           "gini_impurity_subgroup_target", "simpson_concentration_subgroup_target",
                           "mi_subgroup_vs_target", "mi_individual_attr_vs_target".
                Defaults to all applicable if None.
            min_group_count_inequality (Optional[int]): Min count for subgroup inequality/diversity.
            min_group_count_association (Optional[int]): Min count for subgroup MI.
            mi_target_bins (int): Number of bins for discretizing continuous target for MI.
            shannon_entropy_base (float): Base for Shannon entropy calculation.

        Returns:
            pd.DataFrame: DataFrame with calculated metrics.
        """
        if not self.sensitive_attrs:
            glogger.warning("No sensitive attributes defined. Cannot generate association/inequality report.")
            return pd.DataFrame()

        df_processed = self.df.copy()

        temp_df_for_binning = df_processed[self.sensitive_attrs + [self.target_attr]].dropna(subset=self.sensitive_attrs)
        for attr, dt in zip(self.sensitive_attrs, self.sensitive_distr_types):
            if attr in temp_df_for_binning.columns:
                binned_values = self._bin_continuous(temp_df_for_binning[attr], dt).astype(str)
                # Asegurar alineación de índices al asignar de vuelta a df_processed
                df_processed[attr] = binned_values.reindex(df_processed.index)
            else: # Si el atributo no estaba en temp_df_for_binning (ej. todo NaNs)
                df_processed[attr] = pd.Series(index=df_processed.index, dtype=str)


        all_results = []
        
        available_metrics = [
            "theil_index_subgroup", "shannon_entropy_subgroup_target",
            "gini_impurity_subgroup_target", "simpson_concentration_subgroup_target",
            "mi_subgroup_vs_target", "mi_individual_attr_vs_target"
        ]
        if metrics_to_compute is None:
            metrics_to_run = available_metrics
        else:
            metrics_to_run = [m for m in metrics_to_compute if m in available_metrics]

        min_ineq_div_count = min_group_count_inequality if min_group_count_inequality is not None else self.min_count
        min_assoc_count = min_group_count_association if min_group_count_association is not None else self.min_count

        # --- Subgroup-based metrics ---
        subgroup_metrics_requested = any(m in metrics_to_run for m in [
            "theil_index_subgroup", "shannon_entropy_subgroup_target",
            "gini_impurity_subgroup_target", "simpson_concentration_subgroup_target",
            "mi_subgroup_vs_target"
        ])

        if subgroup_metrics_requested:
            target_for_mi = df_processed[self.target_attr] # Original target
            # Discretizar target para MI si es continuo y MI se va a calcular
            if any(m.startswith("mi_") for m in metrics_to_run):
                target_for_mi = self._discretize_target_for_mi(target_for_mi, n_bins=mi_target_bins)
            
            processed_target_full_length_for_mi = pd.Series(index=df_processed.index, dtype=object)
            processed_target_full_length_for_mi.update(target_for_mi) # Para MI

            for k_combinations in range(1, min(self.max_comb, len(self.sensitive_attrs)) + 1):
                for combo_attrs in combinations(self.sensitive_attrs, k_combinations):
                    # Asegurar que se usen los atributos procesados de df_processed
                    # unique_value_combinations = df_processed[list(combo_attrs)].drop_duplicates().dropna() # Dropna aquí para evitar filas con NaN en attrs sensibles
                    
                    # Evitar iterar sobre filas con NaN en los atributos de la combinación actual
                    df_combo_no_na = df_processed[list(combo_attrs)].dropna()
                    if df_combo_no_na.empty:
                        continue
                    unique_value_combinations = df_combo_no_na.drop_duplicates()

                    for _, row_attr_values in unique_value_combinations.iterrows():
                        current_group_attr_values = row_attr_values.tolist()
                        group_name = ", ".join(f"{attr}={val}" for attr, val in zip(combo_attrs, current_group_attr_values))
                        
                        group_mask = pd.Series(True, index=df_processed.index)
                        for attr_idx, attr_name in enumerate(combo_attrs):
                            group_mask &= (df_processed[attr_name] == current_group_attr_values[attr_idx])
                        
                        group_counts = group_mask.sum()
                        target_values_subgroup = df_processed.loc[group_mask, self.target_attr]

                        # 1. Theil Index (para target numérico)
                        if "theil_index_subgroup" in metrics_to_run:
                            if group_counts >= min_ineq_div_count:
                                if self.distr_type.is_continuous() or self.distr_type.is_binary():
                                    theil_val = iam.theil_index(target_values_subgroup.dropna())
                                    all_results.append({
                                        "Item": group_name, "Metric_Type": "Inequality (Numeric Target)",
                                        "Metric_Name": "Theil_Index_In_Subgroup", "Value": theil_val,
                                        "Subgroup_Counts": group_counts
                                    })
                                else:
                                    glogger.debug(f"Theil Index not computed for group '{group_name}' as target '{self.target_attr}' is {self.distr_type}, not continuous/binary.")
                            else:
                                glogger.debug(f"Skipping Theil Index for group '{group_name}' due to insufficient samples ({group_counts} < {min_ineq_div_count}).")
                        
                        # 2. Métricas de Diversidad/Concentración Categórica (para target categórico/binario)
                        if self.distr_type.is_categorical() or self.distr_type.is_binary():
                            if "shannon_entropy_subgroup_target" in metrics_to_run:
                                if group_counts >= min_ineq_div_count:
                                    entropy_val = iam.shannon_entropy_categorical(target_values_subgroup.dropna(), base=shannon_entropy_base)
                                    all_results.append({
                                        "Item": group_name, "Metric_Type": "Diversity (Categorical Target)",
                                        "Metric_Name": "Shannon_Entropy_In_Subgroup", "Value": entropy_val,
                                        "Subgroup_Counts": group_counts
                                    })
                            if "gini_impurity_subgroup_target" in metrics_to_run:
                                if group_counts >= min_ineq_div_count:
                                    gini_val = iam.gini_impurity_categorical(target_values_subgroup.dropna())
                                    all_results.append({
                                        "Item": group_name, "Metric_Type": "Diversity (Categorical Target)",
                                        "Metric_Name": "Gini_Impurity_In_Subgroup", "Value": gini_val,
                                        "Subgroup_Counts": group_counts
                                    })
                            if "simpson_concentration_subgroup_target" in metrics_to_run:
                                if group_counts >= min_ineq_div_count:
                                    simpson_val = iam.simpson_concentration_categorical(target_values_subgroup.dropna())
                                    all_results.append({
                                        "Item": group_name, "Metric_Type": "Concentration (Categorical Target)",
                                        "Metric_Name": "Simpson_Concentration_In_Subgroup", "Value": simpson_val,
                                        "Subgroup_Counts": group_counts
                                    })
                        elif any(m in metrics_to_run for m in ["shannon_entropy_subgroup_target", "gini_impurity_subgroup_target", "simpson_concentration_subgroup_target"]):
                             glogger.debug(f"Categorical diversity metrics not computed for group '{group_name}' as target '{self.target_attr}' is {self.distr_type}, not categorical/binary.")


                        # 3. Mutual Information (Subgrupo vs Target)
                        if "mi_subgroup_vs_target" in metrics_to_run:
                            if group_counts >= min_assoc_count and (len(df_processed) - group_counts) >= min_assoc_count:
                                subgroup_indicator = group_mask.astype(int)
                                mi_val = iam.mutual_information_discrete(processed_target_full_length_for_mi, subgroup_indicator)
                                all_results.append({
                                    "Item": group_name, "Metric_Type": "Association",
                                    "Metric_Name": "MI_Subgroup_Indicator_vs_Target", "Value": mi_val,
                                    "Subgroup_Counts": group_counts
                                })
                            else:
                                glogger.debug(f"Skipping MI (Subgroup vs Target) for group '{group_name}' due to insufficient samples in group or complement.")
        
        # --- Individual Sensitive Attribute vs. Target Metrics (MI) ---
        if "mi_individual_attr_vs_target" in metrics_to_run:
            target_for_mi_overall = df_processed[self.target_attr]
            if any(m.startswith("mi_") for m in metrics_to_run): # Check if MI calculation is actually happening
                 target_for_mi_overall = self._discretize_target_for_mi(target_for_mi_overall, n_bins=mi_target_bins)

            processed_target_overall_full_length = pd.Series(index=df_processed.index, dtype=object)
            processed_target_overall_full_length.update(target_for_mi_overall)

            for sens_attr in self.sensitive_attrs:
                sensitive_attr_series = df_processed[sens_attr].astype(str) # Asegurar que sea string
                mi_val = iam.mutual_information_discrete(processed_target_overall_full_length, sensitive_attr_series)
                all_results.append({
                    "Item": sens_attr, "Metric_Type": "Association",
                    "Metric_Name": "MI_Sensitive_Attribute_vs_Target", "Value": mi_val,
                    "Subgroup_Counts": len(df_processed)
                })

        if not all_results:
            glogger.info("No association/inequality/diversity metrics were calculated. Check target type and subgroup sizes.")
        return pd.DataFrame(all_results)