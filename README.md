# BGC-Agent: Anonymous Review Snapshot

This repository is an anonymous, reproducible code snapshot for peer review.
It contains the BGC-Agent implementation, experiment specifications, analysis
generators, and tests. It does not contain author-identifying metadata, credentials,
participant records, raw interaction traces, or generated model checkpoints.

## Contents

- `src/`: classifiers, calibration, Dempster--Shafer mass functions, hierarchy
  handling, evidence combination, and experiment orchestration.
- `config/`: hierarchy assets and experiment specifications.
- `scripts/`: experiment runners, validation, table generation, and heatmap
  generation.
- `notebooks/xai_bgc_end_to_end.ipynb`: configurable end-to-end orchestration
  notebook. Set its Section 0 controls before running it.
- `tests/`: unit and research-invariant tests.

The canonical benchmark uses the fixed seed-42 specification in
`config/experiments/final.yaml`. The completed combination-rule ablation is
specified in `config/experiments/combination_rules_rerun.yaml`.

## Installation and verification

```bash
conda env create -f environment.yml
conda activate dsagent
python scripts/check_repo_health.py --dependencies
python scripts/experiments/validate_spec.py config/experiments/final.yaml
python -m pytest -q
python -m ruff check src scripts tests
```

The repository code and analysis generators can be inspected without API
credentials. Running an API-backed experiment requires the operator's own
credentials and the corresponding model access; credentials must never be
stored in this repository.

## Scope of this snapshot

This snapshot contains code only. Trained classifiers, embedding caches,
experiment outputs, interaction traces and participant data are not included
and are not required to inspect the implementation.

To regenerate results, run the canonical benchmark from the notebook with
`RUN_SCOPE = "full_benchmark"`. This trains the B1 classifiers from the public
datasets with seed 42 and writes them under `outputs/`. Sentence embeddings use
the public Hugging Face model `intfloat/e5-base`
(revision `b533fe4636f4a2507c08ddab40644d20b0006d6a`); set `OFFLINE = False`
in Section 0 for the first run so that it can be downloaded into the configured
Hugging Face cache. The combination-rule ablation expects the trained B1
artifacts at the notebook's `COMBINATION_ABLATION_BACKBONE_ROOT`
(`outputs/frozen_b1`). API-backed stages require the operator's own
credentials.

## Paper

The manuscript contains the complete methodological description and results
interpretation.
