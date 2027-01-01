# GeoShift

[![Release](https://img.shields.io/badge/Release-v1.1.1-blue)](https://github.com/shahoismael/geoshift-cross-survey-geochemistry/releases/tag/v1.1.1)
[![Code DOI](https://img.shields.io/badge/Code_DOI-10.5281%2Fzenodo.25807582-blue)](https://doi.org/10.5281/zenodo.25807582)
[![Data DOI](https://img.shields.io/badge/Data_DOI-10.5281%2Fzenodo.25833885-blue)](https://doi.org/10.5281/zenodo.25833885)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-shahoismael%2Fgeoshift-yellow)](https://huggingface.co/datasets/shahoismael/geoshift)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/release/python-3110/)
[![Code license: MIT](https://img.shields.io/badge/Code_License-MIT-green)](LICENSE)
[![Data license: CC BY 4.0](https://img.shields.io/badge/Data_License-CC_BY_4.0-green)](https://creativecommons.org/licenses/by/4.0/)

A benchmark for cross-survey evaluation of geochemical machine learning under detection-limit censoring.

GeoShift harmonises three continental-scale geochemical surveys into an **observational arm** (GEMAS, Europe; NGSA, Australia; NASGL, conterminous USA; 8,280 samples, 39 shared elements) and adds the Tellus survey of Ireland as a **controlled arm** (5,643 samples, each analysed by two analytical routes). Cells carry censoring indicators, detection limits and limit provenance. Frozen fold definitions are released for random, spatially blocked, environmentally blocked and leave-one-survey-out validation.

> Hassen, S. I., Sulaiman, D. A., and Abdulkhader, S. I.: GeoShift: a four-survey geochemical benchmark for cross-survey evaluation under detection-limit censoring, *Environmental Data Science* (in preparation).

## Contents

| Folder | Contents |
|---|---|
| `harness/` | evaluation harness (`run_geoshift.py`, package `geoshift/`), input preparation (`prepare_inputs.py`), permutation pooling, simulation and feasibility checks |
| `audit/` | scripts that built the crosswalk, censoring metadata, detection-limit tables, strata, variogram ranges and folds |
| `folds/` | frozen fold definitions (seed 20260925), primary core element list, variogram ranges, NNDM distances |
| `metadata/` | element crosswalk, exclusions, detection-limit tables, environmental strata, Tellus censoring catalogue |
| `results/` | every reported result table, with one provenance sidecar per Task 1 run |
| `docs/preregistration/` | pre-registration, logged amendments and scored outcomes |

## Data

The harmonised tables are archived on Zenodo: https://doi.org/10.5281/zenodo.25833885 (mirror: https://huggingface.co/datasets/shahoismael/geoshift)

**GEMAS values are not redistributed.** They are published by Geological Survey Ireland on data.gov.ie under CC BY 4.0, and `harness/prepare_inputs.py` downloads them from there. GEMAS carries no censoring flags: values below the limit were replaced by a constant, and the script infers the flags and limits with a documented rule. NGSA (CC BY 4.0), NASGL (US public domain) and Tellus (CC BY 4.0) are redistributed in harmonised form.

## Reproducing the results

Python 3.11. Install with `pip install -r requirements.txt`, download the data archive from Zenodo, place the Tellus workbook in `data/tellus/` (or point the variables `GEOSHIFT_INTERIM`, `GEOSHIFT_TELLUS`, `GEOSHIFT_FOLDS`, `GEOSHIFT_METADATA`, `GEOSHIFT_RESULTS` elsewhere), then:

```
python harness/prepare_inputs.py --archive GeoShift-data-v1.1.0.zip   # builds data/interim/
python harness/run_geoshift.py --check
python harness/run_geoshift.py --task 1 --protocol loso --imputation half_lld --covariates environmental
python harness/run_geoshift.py --task 2 --protocol random_k3
python harness/run_geoshift.py --task 4
python harness/run_low_censoring_subset.py        # Task 1b
python harness/run_digestion_and_flag_checks.py   # Task 1c and the half-limit check of Task 2
```

Task 1 options: `--protocol` random_k10, random_k3, spatial_k3, environmental_k10, environmental_k3, loso, predictor_kmeans; `--imputation` half_lld, median_train, nan, maskreg; `--covariates` environmental, none, coords. Each run writes a CSV and a provenance sidecar (seed, library versions, input hashes).

## Status of specified components

Executed: Tasks 1, 2, 2p, 3, 4 and 4b, Tasks 1b and 1c (added after the main results), the stratified permutation control and paired route agreement. Characterised and not run on real data: fold-internal mask regression, which failed its simulation check (`results/maskreg-simulation-check.csv`). Specified and not executed: NNDM, Task 5, area of applicability, compositional imputation. Details in `docs/preregistration/prereg-outcomes.md`.

## Licence

Code: MIT (`LICENSE`). Data and derived tables: CC BY 4.0. Cite the original surveys when using the data.

## Contact

Shaho Ismael Hassen, Salahaddin University-Erbil, Erbil, Iraq | shaho.hassen@su.edu.krd | ORCID [0000-0002-6403-7748](https://orcid.org/0000-0002-6403-7748)
