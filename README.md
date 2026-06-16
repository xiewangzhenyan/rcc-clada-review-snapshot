# RCC-CLADA Review Snapshot

This repository is a review snapshot for the RCC-CLADA mHealth diagnostic reliability study. It contains derived metadata, split definitions, result tables, figure source data, and analysis scripts needed to audit the reported results.

## Scope

The snapshot supports review of:

- SHA256-filtered SPyDERMAN manifest construction.
- Patient-external split definitions.
- Main result tables for balanced accuracy, AUROC/AUPRC, calibration, AURC, risk-coverage, and selective deployment.
- Figure source CSV files used by the manuscript figures.
- Analysis scripts for consensus evaluation, calibration/risk-coverage summaries, and secondary decision-boundary audits.
- Core implementation snippets for CLADA, RCC consensus, reliability metrics, threshold selection, and split logic.

## Directory layout

| Directory | Contents |
|---|---|
| `manifests/` | SHA256-filtered manifest and overlap audit JSON. |
| `splits/` | Leave-one-target / patient-external split JSON files. |
| `configs/` | Training configuration YAML files for the primary protocol. |
| `results/` | Main manuscript and supplementary CSV result tables. |
| `figure_source_data/` | CSV files used to generate manuscript figures. |
| `scripts/` | Analysis scripts used to rebuild reliability and calibration summaries. |
| `src/` | Minimal source snippets for split construction, CLADA, consensus, reliability metrics, and thresholds. |

## Data note

This snapshot does not duplicate raw patient images. The original SPyDERMAN image release should be obtained from the source associated with the original mHealth viral diagnostics publication. The files here are derived artifacts for reproducibility review.

## Primary audit invariants

- SHA256 filtering removes four patient-public duplicate image rows.
- The final patient-external evaluation set contains 175 image rows.
- RCC-CLADA full-coverage BACC is reported as 0.9364.
- Unanimous-vote selective reporting retains 151/175 images at 0.9809 retained BACC.
- Coverage-constrained GMM90 retains 133/175 images at 0.9909 retained BACC.
- CDAN consensus is included as a generic-ensemble control.

## Citation and archival status

This review snapshot is intended for peer review. A permanent archival DOI can be minted after acceptance if required.
