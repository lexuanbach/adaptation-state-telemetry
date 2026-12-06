# Endogenous BN-control registration

Date: 2026-09-04 (Asia/Ho_Chi_Minh)

The cyclic label-shift study is rerun with the four gradient-adaptation paths plus a batch-statistics-only control. The control performs train-mode forward passes using the current batch mean and variance with running statistics disabled; it takes no gradient or optimizer step. All data generation, seeds, counterfactual source predictions, incident definition, monitor training, and position-matching draws remain fixed. The primary diagnostic is adapted-minus-source regret at the first shifted batch and across the shifted segment for each method.
