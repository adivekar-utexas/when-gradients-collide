

<div align="center">

# Cuando los Gradientes Colisionan

### Modos de Fallo de la Optimización de Prompts Multi-Objetivo para Jueces LLM

**Parth Darshan &nbsp;&middot;&nbsp; Abhishek Divekar**

*ACL 2026 - CustomNLP4U Workshop*

[![arXiv](https://img.shields.io/badge/arXiv-2605.26046-b31b1b.svg)](https://arxiv.org/abs/2605.26046)
[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Results-ffc107.svg)](https://huggingface.co/datasets/adivekar/when-gradients-collide-results)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)

</div>

<hr />

> **Resumen:** *Los flujos de trabajo de jueces LLM dependen cada vez más de la optimización automática de prompts, donde un LLM externo lee comentarios textuales ("gradientes") sobre un juez interno y reescribe el prompt del juez. Cuando el juez puntúa múltiples dimensiones de calidad a la vez, el optimizador debe reconciliar varias señales de comentarios por tarea en una sola revisión. Estudiamos este problema de optimización de prompts multi-objetivo e identificamos dos modos de fallo recurrentes. **Dilución de gradiente**: concatenar comentarios de varias tareas en un solo gradiente textual hace que el LLM consumidor no pueda distinguir a qué tarea corresponde cada consejo, reduciendo el enfoque por tarea del gradiente en un 59% (de 9.0 a 3.7 en una escala de 1 a 10). **Interferencia de instrucciones**: las instrucciones por tarea optimizadas de forma aislada interfieren entre sí cuando se unen en un solo prompt multi-tarea, degradando el coeficiente de Spearman del conjunto de prueba de 0.305 a 0.220. Caracterizamos ambos fallos en cuatro modos de descomposición (SSS, SSC, SCC, CCC) en SummEval y BRIGHTER, utilizando TextGrad y OPRO.*

<hr />

## Descripción general

<p align="center">
  <img src="figures/overview.jpg" width="95%" alt="Overview of the four decomposition modes and the two failure modes." />
</p>

El prompt del juez se optimiza mediante un bucle de gradiente textual. Cada optimización multi-objetivo se parametriza mediante tres elecciones binarias: calcular **pérdida** (**S**eparada por tarea) o **C**ombinada, **gradiente** y **actualización del optimizador**. Los cuatro modos resultantes (SSS, SSC, SCC, CCC) abarcan el espacio desde totalmente descompuesto hasta totalmente agregado.

## Tabla de Contenidos

- [Hallazgos clave](#key-findings)
- [Instalación](#installation)
- [Inicio rápido](#quick-start)
- [Reproducción del artículo](#reproducing-the-paper)
- [Estructura del repositorio](#repository-structure)
- [Configuración](#configuration)
- [Citación](#citation)
- [Licencia](#license)

## Hallazgos clave

| Hallazgo | Resultado | Ubicación |
|---|---|---|
| **Dilución de gradiente** | El enfoque por tarea del gradiente cae un **59%** (9.0 → 3.7 / 10) cuando los comentarios por tarea se combinan en un solo gradiente | `eval_gradient_specificity.py` |
| **Interferencia de instrucciones** | Las mejores instrucciones por tarea se degradan de **0.305 → 0.220** Spearman cuando se unen en un solo prompt | `run_cherrypick.py` |
| **Alta adherencia** | El optimizador sigue fielmente el gradiente que recibe (7.7–8.8 / 10): el fallo ocurre aguas arriba | `eval_feedback_adherence.py` |
| **Orden de modos** | El rendimiento sigue **SSS > SSC > SCC > CCC**, por debajo del límite superior de una sola tarea | `run_decomposition_modes.py` |

## Instalación

Consulte [INSTALL.md](INSTALL.md) para obtener instrucciones completas. En resumen:

```bash
git clone https://github.com/adivekar-utexas/when-gradients-collide.git
cd when-gradients-collide

conda create -n wgc python=3.12 -y
conda activate wgc
pip install -e .
```

Luego configure una clave de API:

```bash
cp .env.example .env
# Edit .env and set OPENROUTER_API_KEY (or another provider key)
```

## Inicio rápido

```bash
# Download pre-computed results (~1 MB) from HuggingFace
python scripts/download_results.py --subset aggregates

# Regenerate a paper figure (no API calls needed)
python scripts/plot_gradient_specificity.py
```

## Reproducción del artículo

Proporcionamos dos vías. Consulte [EXPERIMENTS.md](EXPERIMENTS.md) para obtener comandos por figura y valores esperados.

**Vía rápida** — descargue los resultados precalculados y luego regenere tablas y figuras (sin llamadas a la API):

```bash
python scripts/download_results.py --subset aggregates
python scripts/make_main_results_table.py
python scripts/plot_gradient_specificity.py
python scripts/plot_trajectories.py
```

**Vía completa** — vuelva a ejecutar cada experimento desde cero (requiere claves de API, ~4–6 h/conjunto de datos):

| Paso | Comando | Artefacto del artículo |
|---|---|---|
| Modos de descomposición | `python scripts/run_decomposition_modes.py` | Tabla 1, Figura 2 |
| Especificidad de gradiente | `python scripts/eval_gradient_specificity.py` | Figura 3 |
| Adherencia a comentarios | `python scripts/eval_feedback_adherence.py` | Sección 5.3 |
| Selección manual | `python scripts/run_cherrypick.py` | Tabla 2 |

## Estructura del repositorio

```
when-gradients-collide/
├── data/                             # Datasets (SummEval, BRIGHTER)
├── figures/                          # Overview diagram + generated plots
├── scripts/                          # Experiment + analysis scripts
│   ├── download_results.py           #   Download pre-computed results from HuggingFace
│   ├── run_decomposition_modes.py    #   Run 4 modes (SSS/SSC/SCC/CCC)
│   ├── run_cherrypick.py             #   Cherry-pick best per-task instructions
│   ├── eval_gradient_specificity.py  #   Measure gradient task-focus
│   ├── eval_feedback_adherence.py    #   Measure optimizer adherence
│   ├── make_main_results_table.py    #   Generate the main results table
│   ├── plot_gradient_specificity.py  #   Specificity bar chart
│   └── plot_trajectories.py          #   Interactive trajectory plots
├── expt/configs/                     # JSON configuration files
│   ├── llm.json                      #   LLM config (models, endpoints, rate limits)
│   └── experiments/                  #   Experiment configs (LLM ref, dataset, steps)
├── src/when_gradients_collide/       # Main package
│   ├── algorithm/                    #   TextGrad, OPRO
│   ├── expt/                         #   runner, dataset, setup_datasets
│   ├── experiment_config.py          #   Typed config + load_config() JSON loader
│   ├── config.py                     #   Global runtime configuration
│   └── ...                           #   metrics, prompt template, observability, etc.
├── tests/                            # Unit tests
├── INSTALL.md                        # Installation guide
└── EXPERIMENTS.md                    # Reproduction guide
```

## Configuración

La configuración del LLM utiliza archivos JSON cargados mediante `load_config()` ([experiment_config.py](src/when_gradients_collide/experiment_config.py)).

**1. Configuración del LLM** (`expt/configs/llm.json`) — define modelos y puntos de conexión por rol:

```json
{
  "task_model": {"name": "openrouter/deepseek/deepseek-chat-v3-0324"},
  "optimizer_model": {"name": "openrouter/deepseek/deepseek-chat-v3-0324"},
  "gradient_model": {"name": "openrouter/deepseek/deepseek-chat-v3-0324"},
  "loss_model": {"name": "openrouter/deepseek/deepseek-chat-v3-0324"},
  "endpoints": {
    "endpoint_0": {
      "endpoint_id": "endpoint_0",
      "api_key": "${OPENROUTER_API_KEY}",
      "max_calls_5h": 10000,
      "budget_5h_usd": 100.0
    }
  }
}
```

**2. Configuración del experimento** (`expt/configs/experiments/summeval-openrouter-deepseek.json`) — hace referencia a la configuración del LLM y añade parámetros del experimento:

```json
{
  "llm": "../llm.json",
  "dataset": "SummEval",
  "steps": 12,
  "batch_size": 3
}
```

**3. Cargar en Python:**

```python
from when_gradients_collide.experiment_config import load_config

config = load_config("expt/configs/experiments/summeval-openrouter-deepseek.json")
# config.llm is a validated LLMConfig with all models and endpoints
```

Para personalizarlo, copie una configuración JSON existente y edítela. No se necesitan cambios en el código Python.

## Citación

```bibtex
@misc{darshan2026gradientscollidefailuremodes,
      title={When Gradients Collide: Failure Modes of Multi-Objective
             Prompt Optimization for {LLM} Judges},
      author={Darshan, Parth and Divekar, Abhishek},
      year={2026},
      eprint={2605.26046},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2605.26046},
}
```

## Licencia

Publicado bajo la [Licencia MIT](LICENSE).
