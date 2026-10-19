# -*- coding: utf-8 -*-
# FairCAM · Framework for Intersectional Analysis and Quantification of Equity Metrics
# Copyright (C) 2026 César Alejandro Millán González · Universidad del Cauca
#
# Este programa es software libre: puede redistribuirlo o modificarlo bajo los
# términos de la GNU Affero General Public License, versión 3 o posterior, tal
# como la publica la Free Software Foundation. Se distribuye con la esperanza de
# que resulte útil, SIN NINGUNA GARANTÍA. Véase el archivo LICENSE.

"""
Change the plotting styles.
"""

import seaborn as sns


def use_style():
    """Set the default seaborn style to a predefined style that works well with the package."""

    sns.reset_defaults()
    sns.set_style("darkgrid")
    sns.set(font="Verdana")
    sns.set_context("paper")


def reset_style():
    """Restore the seaborn style to its defaults."""

    sns.reset_defaults()
