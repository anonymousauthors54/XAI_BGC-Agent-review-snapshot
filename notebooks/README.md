# End-to-end notebook

`xai_bgc_end_to_end.ipynb` is the configurable orchestration notebook for the
canonical benchmark and the combination-rule ablation. It does not include
generated outputs or credentials.

Before running, set the controls in Section 0. In particular, choose the run
scope, datasets, classifiers, seed, experiment specification, and resume
flags. The notebook is designed so that `Run All` follows those controls; it
does not require a hidden environment-variable override.

Generated outputs are not part of this snapshot; the analysis generators in
`scripts/analysis/` run on the outputs a completed run writes under
`outputs/`. API-backed runs require the operator's own credentials.
