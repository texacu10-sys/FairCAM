# FairCAM

**Framework for Intersectional Analysis and Quantification of Equity Metrics**

Spanish version: [README.es.md](README.es.md)

FairCAM is an open-source Python framework for exhaustive intersectional fairness analysis in
multidimensional tabular datasets. It identifies and quantifies the bias that arises from the
intersection of sensitive attributes, which cannot be detected by analyzing those attributes
separately.

The framework comprises 14 functional modules (4,792 lines of code, including license headers)
organized into four packages, and it integrates five sequential phases that operate on both the
data space and the model prediction space.

---

## Purpose

Current practice for addressing intersectionality relies on analyzing each sensitive attribute
separately and averaging the measured disparity values, which may have opposite signs, so that
the inequality remains hidden. FairCAM evaluates every combination of a demographic subgroup and
a category of the target variable, which allows it to detect intersectional behavior.

The framework handles non-binary sensitive attributes (with no restriction on the number of
categories) and multiclass target variables through One-vs-Rest decomposition.

---

## Installation

```bash
git clone https://github.com/texacu10-sys/FairCAM.git
cd FairCAM
pip install -r requirements.txt
pip install .
```

Requires Python 3.10 or later.

---

## Usage

```python
import pandas as pd
from faircam import FairnessScorer

d = pd.read_csv("data.csv")

scorer = FairnessScorer(
    df=d,
    target_attr="diagnosis",
    sensitive_attrs=["age", "sex", "ethnicity"],
    min_count=10,
    max_comb=3,
)

# Phase 2 · distributional analysis
distrib = scorer.distribution_score(metric="auto", p_value=True)

# Phase 3 · model fairness evaluation
report = scorer.fairness_report(
    true_label_col="y_true",
    pred_label_col="y_pred",
    min_group_count=50,
)
```

The template notebook `examples/faircam_diabetes_130us.ipynb` runs the five phases on a public
dataset.

---

## Phases

| Phase | Purpose |
|---|---|
| 1 | Analyzer configuration: target variable, sensitive attributes, minimum support, and intersection order |
| 2 | Distributional analysis: distance between each subgroup and the rest of the population, with a permutation p-value and Bonferroni correction |
| 3 | Model fairness evaluation: eleven metrics per subgroup-class combination under One-vs-Rest |
| 4 | Inequality and association analysis: internal characterization of each subgroup |
| 5 | Labeling for mitigation: labeling of the combinations with disparity |

---

## Architecture

| Package | Modules | Lines | Function |
|---|---|---|---|
| `faircam/` (root) | `scorer.py`, `utils.py`, `bias_labeling_helper.py` | 2,190 | Orchestration, cross-cutting utilities, and automated labeling |
| `metrics/` | `fairness_metrics.py`, `distance.py`, `inequality_metrics.py`, `significance.py`, `correlation.py`, `unified.py` | 1,671 | 11 fairness metrics, 10 statistical distance metrics, 5 inequality metrics, permutation tests, and Bonferroni correction |
| `sensitive/` | `detection.py`, `correlation.py` | 458 | Detection of sensitive attributes and correlation between them |
| `plot/` | `distr.py`, `heatmap.py`, `style.py` | 473 | Visualization of distributions and reports |

Line counts include the license header of each module.

---

## Implemented metrics

**Group fairness (11), with One-vs-Rest decomposition for multiclass variables**

Statistical parity difference · Disparate impact ratio · Equal opportunity difference ·
False positive rate difference · False negative rate difference · True negative rate difference ·
Equalized odds difference · Average odds difference · Predictive parity difference ·
Balanced error rate difference · Odds ratio

**Statistical distance (10)**

Mean difference · Binomial proportion · Kolmogorov-Smirnov · Kruskal-Wallis ·
Earth Mover's Distance (Wasserstein-1) · Kullback-Leibler · Jensen-Shannon · Lp norm ·
Hellinger · Standardized mean difference

With `p_value=True`, each distance is accompanied by a p-value: Kolmogorov-Smirnov, Kruskal-Wallis,
and the binomial proportion use their own test, and the others use a permutation test of the group
labels. The Bonferroni correction is applied within the family of comparisons of each run.

**Inequality and diversity (5)**

Theil index · Shannon entropy · Gini impurity · Simpson concentration · Mutual information

(The Theil index applies only to numerical variables; the others apply to categorical variables.)

---

## Example dataset

The example template uses the *Diabetes 130-US Hospitals* hospital readmission dataset, publicly
available in the UC Irvine Machine Learning Repository:

`https://archive.ics.uci.edu/dataset/296/`

The dataset of the use case reported in the scientific article is owned by the Secretaría de Salud
Departamental del Cauca (Cauca Departmental Health Secretariat) and cannot be shared for
confidentiality reasons.

---

## Origin

FairCAM extends [fairlens](https://github.com/synthesized-io/fairlens), a library unsupported
since 2022 that does not run under Python 3.10 or later without modifications and bug fixes.
The new development comprises three new modules totaling 1,576 lines, equivalent to 32.9% of the
resulting package.

---

## License

This software is distributed under the **GNU Affero General Public License v3.0** (AGPL-3.0).

Any derivative work that is distributed or offered as a service must be released under the same
license. The full text is available in the `LICENSE` file.

**Commercial license.** Anyone who requires terms other than those established by the AGPL-3.0
may request a commercial license through the contact email below.

---

## How to cite

If FairCAM is used in academic work, please cite both the article and the software:

```
[Article reference, pending publication]

Millán González, C. A. (2026). FairCAM: Framework for Intersectional Analysis and
Quantification of Equity Metrics [Software]. Zenodo.
https://doi.org/10.5281/zenodo.24945875
```

The `CITATION.cff` file contains the citation metadata in machine-readable format.

---

## Author

César Alejandro Millán González · Universidad del Cauca

Telematics Engineering Research Group, Department of Telematics, Popayán, Colombia.

**Contact:** cesaramillan@unicauca.edu.co
