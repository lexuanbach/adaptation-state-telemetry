# Replication renderer row-terminator correction

Date: 2026-09-04  
Scope: presentation only; no trace, estimator, metric, confidence interval, or scientific decision rule changed.

The frozen `render_replication.py` (SHA-256 `db4e01cb427754dd57f6c1217c2dcf60475a6f656ee0ac1b220e568f1e3754a9`) emitted a single LaTeX backslash at the end of rows in four descriptive tables: integrity, method transfer, fault transfer, and diagnosis. Detection, paired-delta, cross-dataset, and overhead rows were already correct.

The original renderer is preserved unchanged. `render_replication_v2.py` changes those four string literals so that each emitted row ends in `\\`; it also labels the eight-repeat overhead quantiles as an empirical 2.5--97.5% range rather than a confidence interval. Its SHA-256 is `7e9060a33dfd25160147ffb75433524de74f9cb72563ac3574f6da11ae5ce913`. Generated tables were checked mechanically to confirm that every data row ends with two backslashes. These presentation corrections are admissible after outcome inspection because they cannot change a number or a scientific conclusion.
