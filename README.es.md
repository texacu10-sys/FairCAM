# FairCAM

**Framework for Intersectional Analysis and Quantification of Equity Metrics**

Versión en inglés: [README.md](README.md)

FairCAM es un framework de código abierto en Python para el análisis interseccional exhaustivo
de equidad en conjuntos de datos multidimensionales tabulares. Identifica y cuantifica el sesgo
que surge de la intersección de atributos sensibles, el cual no es detectable mediante el
análisis de dichos atributos por separado.

El framework comprende 14 módulos funcionales con 4 792 líneas de código, organizados en cuatro
paquetes e integra cinco fases secuenciales con la capacidad de trabajar de forma
simultánea en el espacio de los datos y en el de las predicciones del modelo.

---

## Objetivo

La práctica actual para abordar la interseccionalidad se basa en el análisis de cada 
atributo sensible por separado y se promedian los valores medidos de disparidad que pueden 
tener signo opuesto, con lo cual la desigualdad queda oculta. FairCAM evalúa la totalidad 
de las combinaciones formadas por un subgrupo demográfico y una categoría de la variable objetivo, 
de manera que tiene la capacidad de detectar el comportamiento interseccional.

El framework es capaz de procesar atributos sensibles de naturaleza no binaria (sin restricción sobre el
número de categorías) y variables objetivo multiclase mediante descomposición One-vs-Rest.

---

## Instalación

```bash
git clone https://github.com/texacu10-sys/FairCAM.git
cd FairCAM
pip install -r requirements.txt
pip install .
```

Requiere Python 3.10 o superior.

---

## Uso

```python
import pandas as pd
from faircam import FairnessScorer

d = pd.read_csv("datos.csv")

scorer = FairnessScorer(
    df=d,
    target_attr="diagnostico",
    sensitive_attrs=["edad", "sexo", "etnia"],
    min_count=10,
    max_comb=3,
)

# Fase 2 · análisis distribucional
distrib = scorer.distribution_score(metric="auto", p_value=True)

# Fase 3 · evaluación de equidad del modelo
informe = scorer.fairness_report(
    true_label_col="y_true",
    pred_label_col="y_pred",
    min_group_count=50,
)
```

La plantilla `examples/faircam_diabetes_130us.ipynb` ejecuta las cinco fases sobre un conjunto
de datos público.

---

## Fases

| Fase | Objetivo |
|---|---|
| 1 | Configuración del analizador: variable objetivo, atributos sensibles, soporte mínimo y orden de intersección |
| 2 | Análisis distribucional: distancia de cada subgrupo frente al resto de la población, con valor p por permutación y corrección de Bonferroni |
| 3 | Evaluación de equidad del modelo: once métricas por combinación subgrupo-clase bajo One-vs-Rest |
| 4 | Análisis de desigualdad y asociación: caracterización interna de cada subgrupo |
| 5 | Etiquetado para mitigación: etiquetado de las combinaciones con disparidad |

---

## Arquitectura

| Paquete | Módulos | Líneas | Función |
|---|---|---|---|
| `faircam/` (raíz) | `scorer.py`, `utils.py`, `bias_labeling_helper.py` | 2 190 | Orquestación, utilidades transversales y etiquetado automatizado |
| `metrics/` | `fairness_metrics.py`, `distance.py`, `inequality_metrics.py`, `significance.py`, `correlation.py`, `unified.py` | 1 671 | 11 métricas de equidad, 10 de distancia estadística, 5 de desigualdad, pruebas de permutación y corrección de Bonferroni |
| `sensitive/` | `detection.py`, `correlation.py` | 458 | Detección de atributos sensibles y correlación entre ellos |
| `plot/` | `distr.py`, `heatmap.py`, `style.py` | 473 | Visualización de distribuciones y reportes |

---

## Métricas implementadas

**Equidad de grupo (11), con descomposición One-vs-Rest para variables multiclase**

Diferencia de paridad estadística · Razón de impacto dispar · Diferencia de igualdad de
oportunidad · Diferencia de tasa de falsos positivos · Diferencia de tasa de falsos negativos ·
Diferencia de tasa de verdaderos negativos · Diferencia de odds igualados · Diferencia de odds
promedio · Diferencia de paridad predictiva · Diferencia de error balanceado · Odds Ratio

**Distancia estadística (10)**

Diferencia de medias · Proporción binomial · Kolmogorov-Smirnov · Kruskal-Wallis ·
Earth Mover's Distance (Wasserstein-1) · Kullback-Leibler · Jensen-Shannon · Norma Lp ·
Hellinger · Diferencia de medias estandarizada

Con `p_value=True`, cada distancia se acompaña de un valor p: Kolmogorov-Smirnov, Kruskal-Wallis
y la proporción binomial emplean su propia prueba, y las demás, una prueba de permutación de las
etiquetas de grupo. La corrección de Bonferroni se aplica dentro de la familia de comparaciones de
cada ejecución.

**Desigualdad y diversidad (5)**

Índice de Theil · Entropía de Shannon · Impureza de Gini · Concentración de Simpson ·
Información mutua

(El índice de Theil solo para variables numéricas; otras sobre variables categóricas).

---

## Conjunto de datos del ejemplo

En la plantilla de ejemplo se usa el conjunto de datos correspondiente al registro de reingresos 
hospitalarios *Diabetes 130-US Hospitals*, de acceso público en el repositorio de aprendizaje 
automático de la Universidad de California en Irvine:

`https://archive.ics.uci.edu/dataset/296/`

El conjunto de datos del caso de uso que se reporta en el artículo científico es de 
titularidad de la Secretaría de Salud Departamental del Cauca y no puede compartirse 
por motivos de confidencialidad.

---

## Origen

FairCAM extiende [fairlens](https://github.com/synthesized-io/fairlens), librería sin soporte
desde 2022 y no ejecutable bajo Python 3.10 o superior sin ser sometida a modificaciones y corrección 
de errores. El desarrollo implementado, comprende tres módulos nuevos que suman 1 576 líneas, 
equivalentes al 32,9 % del paquete resultante.

---

## Licencia

Este software se distribuye bajo **GNU Affero General Public License v3.0** (AGPL-3.0).

Cualquier obra derivada que se distribuya o se ofrezca como servicio debe publicarse bajo la
misma licencia. El texto íntegro figura en el archivo `LICENSE`.

**Licencia comercial.** Quien requiera condiciones distintas a las que la AGPL-3.0 establece
puede solicitar una licencia comercial mediante el correo de contacto que figura más abajo.

---

## Cómo citar

Si se emplea FairCAM en un trabajo académico, cite el artículo y el software:

```
[Referencia del artículo, pendiente de publicación]

Millán González, C. A. (2026). FairCAM: Framework for Intersectional Analysis and Quantification of Equity Metrics [Software]. Zenodo. https://doi.org/10.5281/zenodo.24945875
```

El archivo `CITATION.cff` contiene los metadatos de cita en formato legible por máquina.

---

## Autores

César Alejandro Millán González · Universidad del Cauca

Grupo de Investigación en Ingeniería Telemática, Departamento de Telemática, Popayán, Colombia.

**Contacto:** cesaramillan@unicauca.edu.co
