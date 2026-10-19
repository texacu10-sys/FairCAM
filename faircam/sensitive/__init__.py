# -*- coding: utf-8 -*-
# FairCAM · Framework for Intersectional Analysis and Quantification of Equity Metrics
# Copyright (C) 2026 César Alejandro Millán González · Universidad del Cauca
#
# Este programa es software libre: puede redistribuirlo o modificarlo bajo los
# términos de la GNU Affero General Public License, versión 3 o posterior, tal
# como la publica la Free Software Foundation. Se distribuye con la esperanza de
# que resulte útil, SIN NINGUNA GARANTÍA. Véase el archivo LICENSE.

"""
Sensitive attribute and proxy detection.
"""

from .correlation import find_column_correlation, find_sensitive_correlations
from .detection import detect_names_df, load_config

__all__ = ["find_column_correlation", "find_sensitive_correlations", "detect_names_df", "load_config"]
