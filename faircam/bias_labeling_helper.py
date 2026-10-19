# -*- coding: utf-8 -*-
# FairCAM · Framework for Intersectional Analysis and Quantification of Equity Metrics
# Copyright (C) 2026 César Alejandro Millán González · Universidad del Cauca
#
# Este programa es software libre: puede redistribuirlo o modificarlo bajo los
# términos de la GNU Affero General Public License, versión 3 o posterior, tal
# como la publica la Free Software Foundation. Se distribuye con la esperanza de
# que resulte útil, SIN NINGUNA GARANTÍA. Véase el archivo LICENSE.

# Etiquetado de filas sesgadas para la generación condicionada de datos sintéticos.
#
# El módulo implementa dos criterios de selección sobre el informe de equidad.
#
# El criterio de umbral identifica las combinaciones subgrupo-clase cuyas métricas superan los
# valores definidos en la configuración del caso de uso.
#
# El criterio de amplificación interseccional identifica una combinación (g, k) de nivel 3 cuando
# el Odds Ratio crece de forma progresiva a través de los niveles de intersección:
#
#     OR(g,k) > max{ OR(p,k) : p ⊂ g, |p| = 2 } > max{ OR(m,k) : m ⊂ g, |m| = 1 }
#
# Dicho criterio hace que la selección para la mitigación coincida con la detección del efecto
# compuesto, de manera que la intervención actúa sobre las combinaciones donde la intersección
# añade disparidad respecto de sus atributos por separado.
#
# El módulo emite una advertencia cuando la cobertura de la máscara resultante supera el
# umbral definido, dado que una máscara que abarca casi la totalidad de los registros deja
# constante la columna de pertenencia y el condicionamiento pierde contraste.

import re
import math
from itertools import combinations
from typing import Dict, List, Tuple, Optional, Callable, Any, Iterable
from collections import defaultdict

import numpy as np
import pandas as pd

__all__ = [
    "parse_group_to_condition",
    "collect_conditions",
    "PhaseContractError",
    "validate_fairness_report",
    "validate_dataset_for_labeling",
    "select_amplified_combinations_multimodel",
    "compute_amplification_detail",
    "select_amplified_combinations",
    "auto_infer_derived_specs",
    "build_mask_for_condition",
    "label_biased_rows_autonomic",
    "compute_generation_quota",
    "assign_pool_to_quota",
    "print_report",
]

# Columnas canónicas del fairness_report producido por la Fase 3 de FairCAM.
GROUP_COL = "Group"
CLASS_COL = "Positive_Class_Analyzed"
COUNTS_COL = "Counts"
OR_COL = "odds_ratio"

# Esquema del detalle de amplificación (idéntico a amplification_detail.csv).
AMPLIFICATION_COLUMNS = [
    "Group", "Class", "Max_marginal_OR", "Max_pair_OR",
    "Triple_OR", "Counts", "Factor_vs_marginal",
]


# -------------------------
# Parsing y utilities
# -------------------------
def parse_group_to_condition(group_str: str) -> Dict[str, str]:
    cond = {}
    if pd.isna(group_str):
        return cond
    s = str(group_str).replace('"', '').replace("\n", " ").strip()
    parts = [p.strip() for p in s.split(",") if p.strip()]
    for p in parts:
        if "=" in p:
            k, v = p.split("=", 1)
            cond[k.strip()] = v.strip()
    return cond


def _condition_key(cond: Dict[str, str]) -> Tuple[Tuple[str, str], ...]:
    """Clave canónica, independiente del orden de los atributos."""
    return tuple(sorted(cond.items()))


# -------------------------
# Criterio C3: amplificación interseccional
# -------------------------
def compute_amplification_detail(fairness_report: pd.DataFrame,
                                 level: int = 3,
                                 group_col: str = GROUP_COL,
                                 class_col: str = CLASS_COL,
                                 counts_col: str = COUNTS_COL,
                                 or_col: str = OR_COL) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Evalúa el criterio C3 sobre todas las combinaciones subgrupo-clase de nivel `level`.

    Para cada subgrupo g de nivel L y cada clase k se recuperan, desde el mismo
    fairness_report, los Odds Ratio de todos los subconjuntos propios de g de
    tamaño L-1 (pares, si L = 3) y de tamaño 1 (marginales). Se marca (g, k)
    cuando se cumple la cadena estricta

        OR(g,k) > max OR(pares) > max OR(marginales)

    y los tres valores son finitos. La finitud está garantizada tras la corrección
    de continuidad de Haldane-Anscombe aplicada en metrics/fairness_metrics.py;
    aun así se verifica explícitamente.

    Devuelve (detalle, diagnóstico). El detalle conserva el esquema de
    amplification_detail.csv y contiene solo las combinaciones seleccionadas.
    """
    for col in (group_col, class_col, or_col):
        if col not in fairness_report.columns:
            raise KeyError(
                f"El fairness_report no contiene la columna '{col}'. "
                f"Columnas disponibles: {list(fairness_report.columns)}"
            )

    rep = fairness_report.copy()
    rep["_cond"] = rep[group_col].apply(parse_group_to_condition)
    rep["_k"] = rep["_cond"].apply(len)

    # Índice (subconjunto de atributos, clase) -> OR, para consulta de constituyentes.
    or_index: Dict[Tuple[frozenset, Any], float] = {}
    for cond, cls, orv in zip(rep["_cond"], rep[class_col], rep[or_col]):
        or_index[(frozenset(cond.items()), cls)] = orv

    rows: List[Dict[str, Any]] = []
    n_evaluated = 0
    n_incomplete = 0        # algún constituyente ausente del reporte (bajo min_count)
    n_non_finite = 0        # algún OR nulo o infinito
    target = rep[rep["_k"] == level]

    for _, r in target.iterrows():
        n_evaluated += 1
        items = list(r["_cond"].items())
        cls = r[class_col]

        subsets_pair = [frozenset(c) for c in combinations(items, level - 1)]
        subsets_single = [frozenset([c]) for c in items]

        try:
            or_pairs = [or_index[(s, cls)] for s in subsets_pair]
            or_singles = [or_index[(s, cls)] for s in subsets_single]
        except KeyError:
            n_incomplete += 1
            continue

        triple_or = r[or_col]
        values = [triple_or] + or_pairs + or_singles
        if any(v is None or not np.isfinite(v) for v in values):
            n_non_finite += 1
            continue

        max_pair = max(or_pairs)
        max_marginal = max(or_singles)

        if triple_or > max_pair > max_marginal:
            rows.append({
                "Group": r[group_col],
                "Class": cls,
                "Max_marginal_OR": max_marginal,
                "Max_pair_OR": max_pair,
                "Triple_OR": triple_or,
                "Counts": r[counts_col] if counts_col in rep.columns else np.nan,
                "Factor_vs_marginal": triple_or / max_marginal if max_marginal else np.nan,
            })

    detail = pd.DataFrame(rows, columns=AMPLIFICATION_COLUMNS)
    diagnostics = {
        "level": level,
        "rows_in_report": int(len(rep)),
        "combinations_at_level": int(n_evaluated),
        "combinations_selected": int(len(detail)),
        "subgroups_selected": int(detail["Group"].nunique()) if len(detail) else 0,
        "skipped_incomplete_constituents": int(n_incomplete),
        "skipped_non_finite_or": int(n_non_finite),
    }
    return detail, diagnostics


def select_amplified_combinations(fairness_report: pd.DataFrame,
                                  level: int = 3,
                                  **kwargs) -> Tuple[List[Dict[str, str]], pd.DataFrame, Dict[str, Any]]:
    """Devuelve (condiciones únicas, detalle, diagnóstico) bajo el criterio C3.

    Las condiciones se deduplican por subgrupo conservando el orden de aparición:
    un mismo subgrupo puede amplificar en varias clases, pero la máscara sobre el
    dataset se construye una sola vez por subgrupo.
    """
    detail, diagnostics = compute_amplification_detail(fairness_report, level=level, **kwargs)

    conditions: List[Dict[str, str]] = []
    seen = set()
    for g in detail["Group"]:
        cond = parse_group_to_condition(g)
        key = _condition_key(cond)
        if key not in seen:
            seen.add(key)
            conditions.append(cond)

    diagnostics["conditions_unique"] = len(conditions)
    return conditions, detail, diagnostics



def select_amplified_combinations_multimodel(reports: Dict[str, pd.DataFrame],
                                             mode: str = "single",
                                             reference_model: Optional[str] = None,
                                             level: int = 3
                                             ) -> Tuple[List[Dict[str, str]], pd.DataFrame, Dict[str, Any]]:
    """Aplica C3 a varios modelos y combina los resultados.

    mode="single"       → usa solo `reference_model`. Es el modo operativo para
                          generar el dataset mitigado: una única máscara.
    mode="intersection" → combinaciones que amplifican en TODOS los modelos.
                          Hallazgo robusto, máscara más conservadora.
    mode="union"        → combinaciones que amplifican en AL MENOS un modelo.

    Devuelve (condiciones, detalle_consolidado, diagnóstico). El detalle incluye la
    columna Models con la lista de modelos en que cada combinación amplifica.
    """
    if mode not in {"single", "intersection", "union"}:
        raise ValueError("mode debe ser 'single', 'intersection' o 'union'.")
    if mode == "single":
        if reference_model is None or reference_model not in reports:
            raise ValueError(f"mode='single' requiere reference_model presente en {list(reports)}.")

    per_model: Dict[str, pd.DataFrame] = {}
    for name, fr in reports.items():
        _, detail, _ = select_amplified_combinations(fr, level=level)
        detail = detail.copy()
        detail.insert(0, "Model", name)
        per_model[name] = detail

    keysets = {n: set(zip(d["Group"], d["Class"])) for n, d in per_model.items()}
    if mode == "single":
        selected = keysets[reference_model]
    elif mode == "intersection":
        selected = set.intersection(*keysets.values()) if keysets else set()
    else:
        selected = set.union(*keysets.values()) if keysets else set()

    consolidated = pd.concat(per_model.values(), ignore_index=True)
    consolidated = consolidated[
        [k in selected for k in zip(consolidated["Group"], consolidated["Class"])]
    ]
    membership = (consolidated.groupby(["Group", "Class"])["Model"]
                  .apply(lambda s: ", ".join(sorted(s))).rename("Models").reset_index())
    consolidated = consolidated.merge(membership, on=["Group", "Class"], how="left")

    conditions, seen = [], set()
    for g, _ in sorted(selected):
        cond = parse_group_to_condition(g)
        key = _condition_key(cond)
        if key not in seen:
            seen.add(key)
            conditions.append(cond)

    diagnostics = {
        "mode": mode,
        "reference_model": reference_model,
        "per_model": {n: {"combinations": len(d), "subgroups": d["Group"].nunique()}
                      for n, d in per_model.items()},
        "combinations_selected": len(selected),
        "subgroups_selected": len({g for g, _ in selected}),
        "conditions_unique": len(conditions),
    }
    return conditions, consolidated, diagnostics


# -------------------------
# Contrato entre fases: validación de entradas
# -------------------------
class PhaseContractError(ValueError):
    """La entrega de una fase no satisface lo que requiere la fase siguiente."""


REQUIRED_REPORT_COLUMNS = [GROUP_COL, CLASS_COL, COUNTS_COL, OR_COL]


def validate_fairness_report(fairness_report: pd.DataFrame,
                             level: int = 3,
                             criterion: str = "amplification",
                             expected_n_classes: Optional[int] = None,
                             max_degenerate_or_pct: float = 5.0,
                             strict: bool = True) -> Dict[str, Any]:
    """Verifica que la Fase 3 entregue lo que la Fase 5 necesita.

    Comprueba, en este orden:
      1. Columnas obligatorias presentes.
      2. Ausencia de filas duplicadas (Group, Clase).
      3. Cadena `Group` parseable en todas las filas.
      4. Presencia de todos los niveles 1..level.
      5. Completitud de constituyentes: cada combinación de nivel `level` tiene en
         el reporte todos sus subconjuntos de tamaño level-1 y 1, para su misma clase.
         Sin esto el criterio C3 es incalculable y se degradaría en silencio.
      6. Proporción de Odds Ratio degenerados (infinitos, cero o nulos). Un valor
         alto delata un reporte anterior a la corrección de Haldane-Anscombe.
      7. Contigüidad de las etiquetas de clase y, si se indica, su número esperado.

    strict=True eleva PhaseContractError ante cualquier fallo bloqueante.
    Devuelve siempre el diccionario de diagnóstico.
    """
    errors: List[str] = []
    warnings_: List[str] = []

    missing_cols = [c for c in REQUIRED_REPORT_COLUMNS if c not in fairness_report.columns]
    if missing_cols:
        msg = (f"El reporte carece de las columnas obligatorias {missing_cols}. "
               f"La Fase 3 debe entregar al menos {REQUIRED_REPORT_COLUMNS}.")
        if strict:
            raise PhaseContractError(msg)
        errors.append(msg)
        return {"ok": False, "errors": errors, "warnings": warnings_}

    rep = fairness_report.copy()
    rep["_cond"] = rep[GROUP_COL].apply(parse_group_to_condition)
    rep["_k"] = rep["_cond"].apply(len)

    n_unparsable = int((rep["_k"] == 0).sum())
    if n_unparsable:
        errors.append(f"{n_unparsable} filas con columna '{GROUP_COL}' no parseable "
                      f"(se espera 'Attr=valor, Attr=valor').")

    dup = rep.duplicated(subset=[GROUP_COL, CLASS_COL]).sum()
    if dup:
        errors.append(f"{int(dup)} filas duplicadas en ({GROUP_COL}, {CLASS_COL}). "
                      f"El índice de Odds Ratio quedaría ambiguo.")

    levels = sorted(rep["_k"].unique())
    level_counts = {int(k): int(v) for k, v in rep["_k"].value_counts().sort_index().items()}

    or_series = pd.to_numeric(rep[OR_COL], errors="coerce")
    degenerate = (~np.isfinite(or_series)) | (or_series == 0)
    degenerate_pct = 100.0 * degenerate.mean() if len(rep) else 0.0

    classes = sorted(pd.unique(rep[CLASS_COL]))
    n_classes = len(classes)
    expected_contiguous = list(range(n_classes))
    if [int(c) for c in classes] != expected_contiguous:
        warnings_.append(f"Etiquetas de clase no contiguas: {classes}. Tras la fusión C9→C4 "
                         f"deben ser C0–C{n_classes - 1} sin saltos.")
    if expected_n_classes is not None and n_classes != expected_n_classes:
        errors.append(f"El reporte tiene {n_classes} clases y se esperaban {expected_n_classes}. "
                      f"Verifique que no esté mezclando la corrida de 11 clases con la de 10.")

    incomplete: List[Tuple[str, Any, str]] = []
    if criterion == "amplification":
        for lv in range(1, level):
            if lv not in level_counts:
                errors.append(f"El reporte no contiene combinaciones de nivel {lv}. "
                              f"El criterio de amplificación las requiere para comparar "
                              f"contra el nivel {level}.")
        if level not in level_counts:
            errors.append(f"El reporte no contiene combinaciones de nivel {level}; "
                          f"no hay nada que evaluar.")

        or_index = {(frozenset(c.items()), cls): v
                    for c, cls, v in zip(rep["_cond"], rep[CLASS_COL], rep[OR_COL])}
        for _, r in rep[rep["_k"] == level].iterrows():
            items = list(r["_cond"].items())
            cls = r[CLASS_COL]
            for size in (level - 1, 1):
                for sub in combinations(items, size):
                    if (frozenset(sub), cls) not in or_index:
                        incomplete.append((r[GROUP_COL], cls,
                                           ", ".join(f"{k}={v}" for k, v in sub)))
        if incomplete:
            warnings_.append(
                f"{len(incomplete)} constituyentes ausentes del reporte; sus combinaciones de "
                f"nivel {level} se descartarán. Causa habitual: el subconjunto no superó min_count."
            )
        if degenerate_pct > max_degenerate_or_pct:
            errors.append(
                f"{degenerate_pct:.1f} % de los Odds Ratio son degenerados (infinito, cero o nulo), "
                f"por encima del máximo admitido de {max_degenerate_or_pct:.1f} %. "
                f"El reporte parece anterior a la corrección de continuidad de Haldane-Anscombe; "
                f"regenérelo con la corrida definitiva."
            )

    diagnostics = {
        "ok": not errors,
        "rows": int(len(rep)),
        "subgroups": int(rep[GROUP_COL].nunique()),
        "levels_present": levels,
        "level_counts": level_counts,
        "n_classes": n_classes,
        "classes": [int(c) for c in classes],
        "min_counts": int(pd.to_numeric(rep[COUNTS_COL], errors="coerce").min()),
        "degenerate_or_pct": float(degenerate_pct),
        "incomplete_constituents": len(incomplete),
        "errors": errors,
        "warnings": warnings_,
    }

    if errors and strict:
        raise PhaseContractError(
            "El fairness_report no satisface el contrato de la Fase 5:\n  - "
            + "\n  - ".join(errors)
        )
    return diagnostics


def validate_dataset_for_labeling(df: pd.DataFrame,
                                  conditions: List[Dict[str, str]],
                                  derived_keys: Optional[Iterable[str]] = None,
                                  strict: bool = True) -> Dict[str, Any]:
    """Verifica que el dataset resuelva todas las claves que exigen las condiciones.

    Una clave se considera resuelta si es columna del dataset o si existe una
    especificación derivada capaz de construirla. Las claves no resueltas son el
    origen del fallo silencioso más peligroso del etiquetado: la condición
    {Edad_Rangos=65-94, Sexo=1, Etnia=0} degenera en {Sexo=1} y marca medio dataset
    sin emitir error alguno.
    """
    derived_keys = set(derived_keys or [])
    required = sorted({k for c in conditions for k in c})
    unresolved = [k for k in required
                  if k not in df.columns and k not in derived_keys
                  and re.sub(r'_Rangos$', '', k) not in df.columns]

    diagnostics = {
        "ok": not unresolved,
        "required_keys": required,
        "resolved_keys": [k for k in required if k not in unresolved],
        "unresolved_keys": unresolved,
    }
    if unresolved and strict:
        raise PhaseContractError(
            f"El dataset no resuelve las claves {unresolved}, exigidas por las condiciones de "
            f"subgrupo. Añádalas al DataFrame o provea una especificación derivada; de lo "
            f"contrario las condiciones se evaluarían parcialmente y sobre-marcarían el dataset."
        )
    return diagnostics


# -------------------------
# Recolección de condiciones
# -------------------------
def collect_conditions(bias_df: pd.DataFrame,
                       criterion: str = "threshold",
                       sesgo_col: str = "SESGO",
                       intersection_col: str = "intersection_level",
                       intersec_values: Optional[Iterable[str]] = None,
                       fairness_report: Optional[pd.DataFrame] = None,
                       level: int = 3,
                       return_report: bool = False):
    """Recolecta las condiciones de subgrupo que se marcarán como sesgadas.

    criterion="threshold" exige SESGO == True, nivel de intersección >= 2 y marca de
        interseccionalidad, de modo que depende de columnas que un dataframe externo aporta.

    criterion="amplification" → criterio C3. Se calcula íntegramente desde el
        fairness_report, sin usar SESGO ni interseccionalidad. Si no se pasa
        `fairness_report`, se asume que `bias_df` ES el fairness_report completo,
        ya que se requieren los OR de los niveles 1 y 2 para comparar contra el 3.

    return_report=False (por defecto) devuelve únicamente la lista de condiciones. Con
        True devuelve (condiciones, reporte_de_seleccion). La cobertura de la máscara no se
        calcula en esta función, dado que no recibe el conjunto de datos: la completa
        label_biased_rows_autonomic.
    """
    criterion = str(criterion).strip().lower()

    if criterion == "amplification":
        source = fairness_report if fairness_report is not None else bias_df
        conditions, detail, diagnostics = select_amplified_combinations(source, level=level)
        report = {
            "criterion": "amplification",
            "definition": "OR(g,k) > max OR(pares) > max OR(marginales)",
            "combinations_selected": diagnostics["combinations_selected"],
            "subgroups_selected": diagnostics["subgroups_selected"],
            "conditions_unique": diagnostics["conditions_unique"],
            "coverage_pct": None,          # la completa label_biased_rows_autonomic
            "detail": detail,
            "diagnostics": diagnostics,
        }
        return (conditions, report) if return_report else conditions

    if criterion != "threshold":
        raise ValueError(
            f"criterion='{criterion}' no reconocido. Valores admitidos: "
            f"'threshold' o 'amplification'."
        )

    if intersec_values is None:
        intersec_values = {"Sí", "Si", "sí", "si", "Yes", "True", True}
    biased_df = bias_df[
        (bias_df.get(sesgo_col, False) == True) &
        (bias_df.get(intersection_col, 0) >= 2) &
        (bias_df.get("interseccionalidad", "").isin(intersec_values))
    ]
    conditions = biased_df[GROUP_COL].apply(parse_group_to_condition).tolist()

    if not return_report:
        return conditions

    unique_keys = {_condition_key(c) for c in conditions if c}
    report = {
        "criterion": "threshold",
        "definition": "SESGO == True y nivel de intersección >= 2",
        "combinations_selected": len(conditions),
        "subgroups_selected": len(unique_keys),
        "conditions_unique": len(unique_keys),
        "coverage_pct": None,
        "detail": None,
        "diagnostics": {},
    }
    return conditions, report


# -------------------------
# Derived auto-inference
# -------------------------
def _value_is_range_token(token: str) -> bool:
    return re.match(r'^\s*\d+\s*-\s*\d+\s*$', token) is not None


def _extract_range_numbers(token: str) -> Tuple[int, int]:
    nums = re.findall(r'\d+', token)
    return int(nums[0]), int(nums[1])


def _resolve_base_col(out: pd.DataFrame, key: str, base_col_candidate: Optional[str]) -> str:
    """Resuelve la columna base de la que se deriva `key`.

    No se aplica ningún respaldo heurístico. La versión anterior recurría a
    select_dtypes(...)[0], es decir, a la primera columna numérica del DataFrame,
    lo que construía silenciosamente un derivado a partir de una variable
    arbitraria y sin relación con el atributo sensible.
    """
    if base_col_candidate and base_col_candidate in out.columns:
        return base_col_candidate
    candidate = re.sub(r'_Rangos$', '', key)
    if candidate in out.columns:
        return candidate
    raise PhaseContractError(
        f"No se pudo resolver la columna base del derivado '{key}'. Se buscó "
        f"'{candidate}' sin éxito. Añada esa columna al dataset, o provea "
        f"derived_specs={{'{key}': handler}} de forma explícita."
    )


def _make_exact_range_handler(key: str, range_tokens: List[str],
                              open_ended_extremes: bool = True) -> Callable:
    """Asigna la etiqueta de rango por pertenencia literal al intervalo cerrado [lo, hi].

    Es la semántica que usa el fairness_report: la etiqueta '24-34' comprende las
    edades 24 a 34 inclusive. Los intervalos se ordenan por extremo inferior y, en
    caso de solape, gana el primero.

    open_ended_extremes=True (por defecto) extiende el primer intervalo hacia -inf y el
    último hacia +inf, de manera que la totalidad de los registros recibe etiqueta. Sin dicha
    apertura, los valores que quedan fuera del recorrido nominal de los rangos declarados no
    se etiquetan, situación que se presenta cuando el tratamiento de valores atípicos aguas
    arriba deja observaciones por encima del extremo superior.
    """
    intervals = sorted({_extract_range_numbers(t) for t in range_tokens})
    labels = [f"{lo}-{hi}" for lo, hi in intervals]

    bounds = [[float(lo), float(hi)] for lo, hi in intervals]
    if open_ended_extremes and bounds:
        bounds[0][0] = -math.inf
        bounds[-1][1] = math.inf

    def handler(df: pd.DataFrame, extra: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
        out = df.copy()
        base_col = _resolve_base_col(out, key, (extra or {}).get("base_col"))
        base = pd.to_numeric(out[base_col], errors="coerce")
        assigned = pd.Series(pd.NA, index=out.index, dtype="object")
        for (lo, hi), label in zip(bounds, labels):
            m = (base >= lo) & (base <= hi) & assigned.isna()
            assigned[m] = label
        out[key] = assigned
        return out

    handler.faircam_labels = labels
    handler.faircam_bounds = bounds
    return handler


def auto_infer_derived_specs(conditions_list: List[Dict[str, str]],
                             df_columns: List[str],
                             prefer_fixed_bins: Optional[Dict[str, List[float]]] = None,
                             range_mode: str = "exact",
                             open_ended_extremes: bool = True
                             ) -> Tuple[Dict[str, Callable], Dict[str, Any]]:
    """Deduce las columnas derivadas (p. ej. Edad_Rangos) a partir de las condiciones.

    range_mode="exact" (por defecto): cada token de rango se traduce a pertenencia al
        intervalo cerrado [lo, hi], de modo que un valor pertenece al rango que lo declara.

    range_mode="cut_edges": los extremos de la totalidad de los rangos se fusionan en un
        único vector de cortes sobre el cual se aplica pd.cut con intervalos semiabiertos
        (lo, hi]. Dicho tratamiento genera categorías espurias en las fronteras entre rangos
        contiguos, las cuales capturan el extremo inferior de cada rango legítimo y desplazan
        registros entre categorías. Se conserva por compatibilidad y no resulta recomendable
        para análisis nuevos.
    """
    prefer_fixed_bins = prefer_fixed_bins or {}
    range_mode = str(range_mode).strip().lower()
    if range_mode not in {"exact", "cut_edges"}:
        raise ValueError(f"range_mode='{range_mode}' no reconocido. Use 'exact' o 'cut_edges'.")

    derived_specs: Dict[str, Callable] = {}
    auto_report: Dict[str, Any] = {"derived_attempts": {}, "warnings": [], "range_mode": range_mode}

    tokens_by_key = defaultdict(set)
    for cond in conditions_list:
        for k, v in cond.items():
            if k not in df_columns:
                for token in re.split(r'\||;|/', v):
                    token = token.strip()
                    if token:
                        tokens_by_key[k].add(token)

    for key, tokens in tokens_by_key.items():
        range_tokens = [t for t in tokens if _value_is_range_token(t)]
        if not range_tokens:
            auto_report["warnings"].append(
                f"No se detectaron tokens tipo rango para '{key}'; no se crea derived automáticamente."
            )
            continue

        if key in prefer_fixed_bins:
            bins_local = list(prefer_fixed_bins[key])

            def handler_factory(bins_l, key_l):
                def handler(df, extra=None):
                    out = df.copy()
                    base_col = _resolve_base_col(out, key_l, (extra or {}).get("base_col"))
                    labels = [f"{int(bins_l[i])}-{int(bins_l[i + 1])}" for i in range(len(bins_l) - 1)]
                    out[key_l] = pd.cut(out[base_col], bins=bins_l, labels=labels, include_lowest=True)
                    return out
                return handler

            derived_specs[key] = handler_factory(bins_local, key)
            auto_report["derived_attempts"][key] = {"method": "fixed_bins", "bins": bins_local}
            continue

        if range_mode == "exact":
            handler = _make_exact_range_handler(key, range_tokens,
                                                open_ended_extremes=open_ended_extremes)
            derived_specs[key] = handler
            auto_report["derived_attempts"][key] = {
                "method": "exact_intervals",
                "labels": handler.faircam_labels,
                "bounds": handler.faircam_bounds,
                "open_ended_extremes": open_ended_extremes,
            }
            continue

        # range_mode == "cut_edges": tratamiento por vector de cortes compartido
        edges = set()
        for rt in range_tokens:
            lo, hi = _extract_range_numbers(rt)
            edges.add(lo); edges.add(hi)
        edges_list = sorted(edges)
        min_edge = min(edges_list) if edges_list else 0
        max_edge = max(edges_list) if edges_list else 200
        edges_sorted = edges_list.copy()
        if edges_sorted and edges_sorted[0] > 0:
            edges_sorted = [0] + edges_sorted
        unique_edges = sorted(set(edges_sorted))
        bins = unique_edges if len(unique_edges) >= 2 else [min_edge, max_edge]
        if bins[-1] < max_edge:
            bins.append(max_edge)
        bins = sorted(list(dict.fromkeys(bins)))
        labels = [f"{int(bins[i])}-{int(bins[i + 1])}" for i in range(len(bins) - 1)]

        def make_handler(local_bins, local_labels, key_l):
            def handler(df, extra=None):
                out = df.copy()
                base_col = _resolve_base_col(out, key_l, (extra or {}).get("base_col"))
                out[key_l] = pd.cut(out[base_col], bins=local_bins, labels=local_labels, include_lowest=True)
                return out
            return handler

        derived_specs[key] = make_handler(bins, labels, key)
        auto_report["derived_attempts"][key] = {"method": "deduced_bins", "bins": bins, "labels": labels}
        auto_report["warnings"].append(
            f"'{key}' usa range_mode='cut_edges' (heredado). Genera categorías espurias en los "
            f"extremos inferiores de cada rango; use range_mode='exact' salvo que reproduzca una corrida antigua."
        )

    return derived_specs, auto_report



# -------------------------
# Planificación de cuotas de generación (Fase 5, salida cuantitativa)
# -------------------------
# El etiquetado booleano responde "qué registros pertenecen a una combinación
# amplificada". La cuota responde "cuántos registros necesita cada combinación".
# Ambas comparten unidad de análisis (el par subgrupo-clase) y primitivas
# (parse_group_to_condition, build_mask_for_condition), por lo que residen en el
# mismo módulo. El entrenamiento de generadores queda fuera de FairCAM.

QUOTA_COLUMNS = ["Group", "Class", "cell_size", "quota", "Factor_vs_marginal"]


def compute_generation_quota(df: pd.DataFrame,
                             amplification_detail: pd.DataFrame,
                             target_col: str,
                             alpha: float = 1.0,
                             class_map: Optional[Dict[Any, Any]] = None,
                             restrict_index: Optional[pd.Index] = None,
                             derived_specs: Optional[Dict[str, Callable]] = None,
                             range_mode: str = "exact",
                             open_ended_extremes: bool = True,
                             strict: bool = True
                             ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Calcula cuántas filas sintéticas requiere cada combinación subgrupo-clase.

    La cuota se define como n_c = alpha * |celda_c|, donde |celda_c| es el número
    de registros que pertenecen simultáneamente al subgrupo y a la clase de la
    combinación c. Dimensionar por combinación —y no mediante una cifra global—
    mantiene la unidad de intervención alineada con la unidad de detección del
    criterio de amplificación, y reparte el esfuerzo en proporción al tamaño de
    cada celda, en la línea de la asignación adaptativa de ADASYN.

    restrict_index limita el cálculo a un subconjunto de filas. Debe usarse para
    restringirlo a la PARTICIÓN DE ENTRENAMIENTO: la generación nunca debe
    dimensionarse ni alimentarse desde la partición de prueba.

    class_map aplica una fusión de clases antes de contar (por ejemplo {9: 4}
    cuando dos categorías diagnósticas son equivalentes). Las etiquetas se
    reindexan a 0..K-1 conservando el orden, igual que en la Fase 3.
    """
    if alpha <= 0:
        raise ValueError(f"alpha debe ser positivo; se recibió {alpha}.")
    if target_col not in df.columns:
        raise PhaseContractError(f"La columna objetivo '{target_col}' no está en el dataset.")

    faltantes = [c for c in ("Group", "Class") if c not in amplification_detail.columns]
    if faltantes:
        raise PhaseContractError(
            f"El detalle de amplificación carece de {faltantes}. Se espera la salida de "
            f"select_amplified_combinations()."
        )

    work = df if restrict_index is None else df.loc[restrict_index]
    conditions = [parse_group_to_condition(g) for g in amplification_detail["Group"].unique()]

    auto_derived, _ = auto_infer_derived_specs(
        conditions, work.columns.tolist(),
        range_mode=range_mode, open_ended_extremes=open_ended_extremes
    )
    specs: Dict[str, Callable] = {}
    if isinstance(derived_specs, dict):
        specs.update(derived_specs)
    specs.update(auto_derived)

    work = work.copy()
    for name, handler in specs.items():
        work = handler(work, {"conditions": conditions, "base_col": None})

    y = work[target_col]
    if class_map:
        y = y.replace(class_map)
    codes = {v: i for i, v in enumerate(sorted(pd.unique(y.dropna())))}
    y = y.map(codes)

    filas, vacias = [], []
    for _, r in amplification_detail.iterrows():
        cond = parse_group_to_condition(r["Group"])
        mask, _, missing = build_mask_for_condition(work, cond)
        if missing and strict:
            raise PhaseContractError(
                f"La condición {cond} referencia claves no resueltas {missing}."
            )
        cell = int((mask & (y == r["Class"])).sum())
        if cell == 0:
            vacias.append((r["Group"], r["Class"]))
        filas.append({
            "Group": r["Group"],
            "Class": r["Class"],
            "cell_size": cell,
            "quota": int(round(cell * alpha)),
            "Factor_vs_marginal": r.get("Factor_vs_marginal", np.nan),
        })

    quota = pd.DataFrame(filas, columns=QUOTA_COLUMNS).sort_values(
        "quota", ascending=False).reset_index(drop=True)

    if vacias and strict:
        raise PhaseContractError(
            f"{len(vacias)} combinaciones tienen celda vacía en la partición indicada "
            f"(p. ej. {vacias[0]}). Revise la fusión de clases o el subconjunto de filas."
        )

    diagnostics = {
        "alpha": alpha,
        "n_combinations": int(len(quota)),
        "n_subgroups": int(quota["Group"].nunique()),
        "rows_considered": int(len(work)),
        "total_cells": int(quota["cell_size"].sum()),
        "total_quota": int(quota["quota"].sum()),
        "growth_pct_vs_considered": round(100 * quota["quota"].sum() / len(work), 2) if len(work) else 0.0,
        "empty_cells": vacias,
        "class_map": class_map or {},
        # Imprescindible propagarlo: si assign_pool_to_quota recalculara los códigos a
        # partir del excedente, un excedente que no cubriera todas las clases produciría
        # una recodificación distinta y las cuotas no coincidirían con ninguna fila.
        "class_codes": codes,
    }
    return quota, diagnostics


def assign_pool_to_quota(pool: pd.DataFrame,
                         quota: pd.DataFrame,
                         target_col: str,
                         class_map: Optional[Dict[Any, Any]] = None,
                         class_codes: Optional[Dict[Any, int]] = None,
                         derived_specs: Optional[Dict[str, Callable]] = None,
                         range_mode: str = "exact",
                         open_ended_extremes: bool = True,
                         shuffle_seed: Optional[int] = 42
                         ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Selecciona del excedente generado las filas que llenan cada cuota.

    Recorre las combinaciones de menor a mayor cuota, de modo que las celdas
    pequeñas —las más difíciles de cubrir— tengan prioridad sobre un excedente
    compartido. Cada fila del excedente se asigna a una sola combinación.

    Devuelve (filas_seleccionadas, informe_de_llenado). El informe incluye la tasa
    de llenado por combinación, que es en sí un resultado experimental: una técnica
    incapaz de alcanzar la cuota en las celdas pequeñas evidencia su limitación para
    cubrir regiones minoritarias del espacio de características.
    """
    conditions = [parse_group_to_condition(g) for g in quota["Group"].unique()]
    auto_derived, _ = auto_infer_derived_specs(
        conditions, pool.columns.tolist(),
        range_mode=range_mode, open_ended_extremes=open_ended_extremes
    )
    specs: Dict[str, Callable] = {}
    if isinstance(derived_specs, dict):
        specs.update(derived_specs)
    specs.update(auto_derived)

    work = pool.copy()
    for name, handler in specs.items():
        work = handler(work, {"conditions": conditions, "base_col": None})

    if shuffle_seed is not None:
        work = work.sample(frac=1, random_state=shuffle_seed)

    y = work[target_col]
    if class_map:
        y = y.replace(class_map)
    if class_codes is None:
        class_codes = {v: i for i, v in enumerate(sorted(pd.unique(y.dropna())))}
    y = y.map(class_codes)

    disponible = pd.Series(True, index=work.index)
    seleccion, informe = [], []

    for _, r in quota.sort_values("quota").iterrows():
        cond = parse_group_to_condition(r["Group"])
        mask, _, _ = build_mask_for_condition(work, cond)
        candidatos = work.index[mask & (y == r["Class"]) & disponible]
        n_obj = int(r["quota"])
        elegidos = candidatos[:n_obj]
        disponible.loc[elegidos] = False
        seleccion.extend(elegidos)
        informe.append({
            "Group": r["Group"], "Class": r["Class"],
            "quota": n_obj, "available": int(len(candidatos)),
            "filled": int(len(elegidos)),
            "fill_rate": round(len(elegidos) / n_obj, 4) if n_obj else np.nan,
        })

    seleccionadas = pool.loc[seleccion].copy() if seleccion else pool.iloc[0:0].copy()
    return seleccionadas, pd.DataFrame(informe).sort_values("fill_rate")


# -------------------------
# Matching logic
# -------------------------
def _value_to_list(val: str, separators: Optional[Iterable[str]] = None) -> List[str]:
    if separators is None:
        separators = ["|", ";", "/"]
    for sep in separators:
        if sep in val:
            return [v.strip() for v in val.split(sep) if v.strip()]
    return [val.strip()]


def _is_comparator_token(s: str) -> Optional[Tuple[str, float]]:
    s = s.strip()
    m = re.match(r'^(>=|<=|>|<)\s*([0-9.+-]+)$', s)
    if m:
        return (m.group(1), float(m.group(2)))
    return None


def build_mask_for_condition(df: pd.DataFrame,
                             condition: Dict[str, str],
                             permissive_cfg: Optional[Dict[str, Any]] = None,
                             custom_matchers: Optional[Dict[str, Callable]] = None
                             ) -> Tuple[pd.Series, bool, List[str]]:
    if permissive_cfg is None:
        permissive_cfg = {"case_insensitive": True, "split_value_separators": ["|", ";", "/"],
                          "numeric_tolerance": None, "allow_range_syntax": True, "allow_comparators": True}
    custom_matchers = custom_matchers or {}

    mask = pd.Series(True, index=df.index)
    used_any = False
    missing = []

    for k, v in condition.items():
        if k not in df.columns:
            missing.append(k)
            continue
        s = df[k]
        if k in custom_matchers:
            used_any = True
            mask &= custom_matchers[k](s, v)
            continue
        vals = _value_to_list(v, permissive_cfg.get("split_value_separators"))

        if pd.api.types.is_numeric_dtype(s.dtype):
            col_mask = pd.Series(False, index=df.index)
            for token in vals:
                comp = _is_comparator_token(token) if permissive_cfg.get("allow_comparators", True) else None
                if comp:
                    op, num = comp
                    used_any = True
                    if op == ">":
                        col_mask |= (s > num)
                    elif op == "<":
                        col_mask |= (s < num)
                    elif op == ">=":
                        col_mask |= (s >= num)
                    elif op == "<=":
                        col_mask |= (s <= num)
                    continue
                if permissive_cfg.get("allow_range_syntax", True) and re.match(r'^\s*\d+\s*-\s*\d+\s*$', token):
                    lo, hi = [float(x) for x in re.findall(r'\d+', token)]
                    col_mask |= ((s >= lo) & (s <= hi))
                    used_any = True
                    continue
                try:
                    num = float(token)
                    if permissive_cfg.get("numeric_tolerance") is not None:
                        tol = permissive_cfg["numeric_tolerance"]
                        delta = (abs(s - num) <= tol) | (abs(s - num) <= abs(num * tol))
                        col_mask |= delta.fillna(False)
                    else:
                        col_mask |= (s == num)
                    used_any = True
                except Exception:
                    pass
            mask &= col_mask
        else:
            # Columnas categóricas o de texto (incluye los derivados de rango).
            if isinstance(s.dtype, pd.CategoricalDtype):
                s = s.astype(str)
            s_str = s.astype(str).fillna("")
            if permissive_cfg.get("case_insensitive", True):
                s_str = s_str.str.strip().str.lower()
                vals_norm = [t.strip().lower() for t in vals]
            else:
                s_str = s_str.str.strip()
                vals_norm = [t.strip() for t in vals]
            col_mask = pd.Series(False, index=df.index)
            for token in vals_norm:
                col_mask |= (s_str == token)
            mask &= col_mask
            used_any = True

    return mask, used_any, missing


# -------------------------
# Main API: labeling autonomic
# -------------------------
def label_biased_rows_autonomic(df_raw: pd.DataFrame,
                                bias_df: pd.DataFrame,
                                criterion: str = "threshold",
                                fairness_report: Optional[pd.DataFrame] = None,
                                level: int = 3,
                                derived_specs: Optional[Dict[str, Callable]] = None,
                                permissive_cfg: Optional[Dict[str, Any]] = None,
                                custom_matchers: Optional[Dict[str, Callable]] = None,
                                ignore_invalid_groups: bool = True,
                                on_missing_keys: str = "error",
                                validate: bool = True,
                                strict: bool = True,
                                expected_n_classes: Optional[int] = None,
                                verbose: bool = True,
                                prefer_fixed_bins: Optional[Dict[str, List[float]]] = None,
                                range_mode: str = "exact",
                                open_ended_extremes: bool = True,
                                coverage_warning_threshold: float = 90.0,
                                return_report: bool = True
                                ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Añade la columna booleana is_biased_group al dataset.

    criterion="amplification" aplica el criterio C3. En ese caso `bias_df` debe ser
    el fairness_report completo (o pasarse por `fairness_report`), porque el criterio
    necesita los OR de los niveles 1 y 2 además del nivel 3.

    Emite advertencia explícita si la cobertura de la máscara supera
    coverage_warning_threshold: una máscara casi total deja la columna
    is_biased_group prácticamente constante y anula el contraste que requiere
    toda generación condicionada (CVAE, CTGAN condicionado, cGAN).
    """
    if on_missing_keys not in {"error", "skip", "partial"}:
        raise ValueError("on_missing_keys debe ser 'error', 'skip' o 'partial'.")

    df = df_raw.copy()

    report_diagnostics = None
    if validate:
        source = fairness_report if fairness_report is not None else bias_df
        report_diagnostics = validate_fairness_report(
            source, level=level, criterion=str(criterion).strip().lower(),
            expected_n_classes=expected_n_classes, strict=strict
        )
        if verbose:
            for w in report_diagnostics.get("warnings", []):
                print(f"Advertencia: {w}")

    conditions_list, selection_report = collect_conditions(
        bias_df,
        criterion=criterion,
        fairness_report=fairness_report,
        level=level,
        return_report=True,
    )

    auto_derived, auto_report = auto_infer_derived_specs(
        conditions_list, df.columns.tolist(),
        prefer_fixed_bins=prefer_fixed_bins, range_mode=range_mode,
        open_ended_extremes=open_ended_extremes
    )
    derived_specs_final: Dict[str, Callable] = {}
    if isinstance(derived_specs, dict):
        derived_specs_final.update(derived_specs)
    derived_specs_final.update(auto_derived)

    df_after_derived = df.copy()
    for name, handler in derived_specs_final.items():
        try:
            df_after_derived = handler(df_after_derived, {"conditions": conditions_list, "base_col": None})
        except PhaseContractError:
            raise
        except Exception as e:
            if strict:
                raise PhaseContractError(
                    f"Fallo al construir el derivado '{name}': {e}. Con strict=False se omitiría, "
                    f"pero las condiciones que usan '{name}' quedarían sin evaluar."
                ) from e
            if verbose:
                print(f"Error aplicando derived handler '{name}': {e}")
    df = df_after_derived

    dataset_diagnostics = None
    if validate:
        dataset_diagnostics = validate_dataset_for_labeling(
            df, conditions_list, derived_keys=derived_specs_final.keys(), strict=strict
        )

    df["is_biased_group"] = False
    applied_groups, ignored_groups, groups_details = [], [], []
    missing_keys_summary = defaultdict(int)

    for i, cond in enumerate(conditions_list, start=1):
        if not cond:
            if verbose:
                print(f"Grupo {i} vacío, ignorado.")
            ignored_groups.append({"index": i, "reason": "empty"})
            continue
        mask, is_valid, missing = build_mask_for_condition(
            df, cond, permissive_cfg=permissive_cfg, custom_matchers=custom_matchers
        )
        for m in missing:
            missing_keys_summary[m] += 1
        if missing and on_missing_keys != "partial":
            detalle = (f"Grupo {i} {cond}: claves no resueltas {missing}. La condición se "
                       f"evaluaría solo con {[k for k in cond if k not in missing]}, "
                       f"sobre-marcando el dataset.")
            if on_missing_keys == "error":
                raise PhaseContractError(detalle)
            ignored_groups.append({"index": i, "condition": cond, "missing_keys": missing,
                                   "reason": "missing_keys"})
            if verbose:
                print(f"Advertencia: {detalle} Se omite.")
            continue
        if not is_valid:
            ignored_groups.append({"index": i, "condition": cond, "missing_keys": missing})
            if ignore_invalid_groups:
                if verbose:
                    print(f"Advertencia: grupo {i} ignorado (ninguna clave válida). Faltantes: {missing}")
                continue
        matched = int(mask.sum())
        groups_details.append({"index": i, "condition": cond, "matched_rows": matched, "missing_keys": missing})
        if matched > 0:
            df.loc[mask, "is_biased_group"] = True
            applied_groups.append({"index": i, "condition": cond, "matched_rows": matched})
            if verbose:
                print(f"• Grupo {i} aplicado: {matched} filas.")
        else:
            if verbose:
                print(f"• Grupo {i} no marcó filas.")

    empty_conditions = [g for g in groups_details if g["matched_rows"] == 0]
    if empty_conditions and strict and validate:
        raise PhaseContractError(
            f"{len(empty_conditions)} condiciones no coincidieron con ninguna fila del dataset "
            f"(p. ej. {empty_conditions[0]['condition']}). Indica desalineación entre las "
            f"categorías del reporte y las del dataset: verifique codificación y discretización."
        )

    rows_biased = int(df["is_biased_group"].sum())
    total_rows = len(df)
    coverage_pct = 100.0 * rows_biased / total_rows if total_rows > 0 else 0.0
    selection_report["coverage_pct"] = coverage_pct

    coverage_warning = None
    if coverage_pct > coverage_warning_threshold:
        coverage_warning = (
            f"Cobertura de la máscara = {coverage_pct:.2f} % (> {coverage_warning_threshold:.0f} %). "
            f"La columna is_biased_group queda casi constante y el condicionamiento aguas abajo "
            f"pierde señal de contraste: la generación sintética condicionada será inoperante. "
            f"Considere criterion='amplification' (C3)."
        )
        if verbose:
            print(f"\nAdvertencia: {coverage_warning}\n")

    report = {
        "criterion": selection_report["criterion"],
        "selection": selection_report,
        "contract_report": report_diagnostics,
        "contract_dataset": dataset_diagnostics,
        "empty_conditions": empty_conditions,
        "coverage_warning": coverage_warning,
        "derived_specs_auto": auto_report,
        "derived_specs_final_keys": list(derived_specs_final.keys()),
        "groups_total": len(conditions_list),
        "groups_applied": len(applied_groups),
        "groups_ignored": len(ignored_groups),
        "groups_details": groups_details,
        "applied_groups": applied_groups,
        "ignored_groups": ignored_groups,
        "missing_keys_summary": dict(missing_keys_summary),
        "rows_biased": rows_biased,
        "rows_total": total_rows,
        "rows_biased_pct": coverage_pct,
    }

    if verbose:
        print_report(report)
    return (df, report) if return_report else (df, {})


def print_report(report: Dict[str, Any]) -> None:
    print("\n--- Bias Labeling Helper Report ---")
    sel = report.get("selection", {})
    if sel:
        print(f"Criterio: {sel.get('criterion')}  [{sel.get('definition')}]")
        print(f"Combinaciones subgrupo-clase seleccionadas: {sel.get('combinations_selected')}")
        print(f"Subgrupos únicos: {sel.get('subgroups_selected')}")
        diag = sel.get("diagnostics") or {}
        if diag.get("skipped_incomplete_constituents"):
            print(f" - descartadas por constituyente ausente: {diag['skipped_incomplete_constituents']}")
        if diag.get("skipped_non_finite_or"):
            print(f" - descartadas por OR no finito: {diag['skipped_non_finite_or']}")
    ds = report.get("derived_specs_auto", {})
    if ds and ds.get("derived_attempts"):
        print(f"Derived specs (range_mode={ds.get('range_mode')}):")
        for k, v in ds["derived_attempts"].items():
            print(f" - {k}: {v}")
    print(f"Groups total: {report.get('groups_total', 0)}")
    print(f"Groups applied: {report.get('groups_applied', 0)}")
    print(f"Groups ignored: {report.get('groups_ignored', 0)}")
    print(f"Rows biased: {report.get('rows_biased', 0)} / {report.get('rows_total', 0)} "
          f"({report.get('rows_biased_pct', 0.0):.2f}%)")
    missing = report.get("missing_keys_summary", {})
    if missing:
        print("Missing keys summary (columnas referenciadas en el reporte pero ausentes en el DF):")
        for k, v in missing.items():
            print(f" - {k}: referenciada en {v} grupos")
    if report.get("coverage_warning"):
        print(f"Advertencia: {report['coverage_warning']}")
    print("--- End Report ---\n")
